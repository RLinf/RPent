# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measured PandaOmron base and end-effector transforms."""

import numpy as np
from scipy.spatial.transform import Rotation


def body_offset(state: dict) -> np.ndarray:
    """Recover the body-origin offset from the yaw pivot using a read-only probe."""
    reference, rotated = state["probes"][0], state["probes"][3]
    a, b = [np.asarray(p["world_from_base"], dtype=float) for p in (reference, rotated)]
    delta = np.asarray(rotated["q"]) - np.asarray(reference["q"])
    if not np.allclose(delta, [0, 0, 0.01]):
        raise ValueError("invalid yaw calibration probe")
    offset = np.linalg.solve((b - a)[:2, :2], (b - a)[:2, 3])
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > 1:
        raise ValueError("invalid mobile body/pivot offset")
    return np.r_[offset, 0.0]


def planar_coordinates(state: dict, pose: np.ndarray) -> np.ndarray:
    """World pivot X/Y and yaw; body origin need not coincide with yaw pivot."""
    pose = np.asarray(pose)
    pivot = pose[:3, 3] - pose[:3, :3] @ body_offset(state)
    return np.r_[pivot[:2], Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")[2]]


def slide_axes(state: dict) -> np.ndarray:
    """Measured world directions of the two slides, including rotated resets."""
    q0 = np.asarray(state["q"], dtype=float)
    probes = state["probes"]
    if q0.shape != (3,) or not np.isfinite(q0).all() or len(probes) != 4:
        raise ValueError("three finite mobile coordinates and four probes required")
    origin = np.asarray(probes[0]["world_from_base"], dtype=float)
    if not np.allclose(probes[0]["q"], q0):
        raise ValueError("mobile probe reference differs from measured joints")
    axes = []
    for i in range(2):
        delta = np.asarray(probes[i + 1]["q"]) - q0
        if not np.allclose(delta, np.eye(3)[i] * 0.01):
            raise ValueError("unexpected mobile finite-difference probe")
        pose = np.asarray(probes[i + 1]["world_from_base"])
        if not np.allclose(pose[:3, :3], origin[:3, :3], atol=1e-7):
            raise ValueError("translation joint rotates the base")
        axes.append((pose[:3, 3] - origin[:3, 3]) / 0.01)
    axes = np.asarray(axes)
    if not (
        np.allclose(axes @ axes.T, np.eye(2), atol=1e-5)
        and np.allclose(np.cross(*axes), [0, 0, 1], atol=1e-5)
        and np.allclose(origin[:3, 2], [0, 0, 1], atol=1e-5)
    ):
        raise ValueError("mobile model requires orthonormal horizontal slides")
    return axes


def native_base_velocity_action(current: dict, velocity: np.ndarray) -> np.ndarray:
    """Map world-pivot velocity to the calibrated native base channels."""
    controller = current["controller"]
    if (
        controller["class"] != "LegacyMobileBaseJointVelocityController"
        or controller["impedance_mode"] != "fixed"
        or not np.allclose(controller["input_min"], [-1, -1, -1])
        or not np.allclose(controller["input_max"], [1, 1, 1])
        or not np.allclose(current["joint_axes"], np.eye(3))
        or "drive" not in current
    ):
        raise ValueError("unqualified native base controller")
    qvel = np.asarray(current.get("qvel"), dtype=float)
    if qvel.shape != (3,) or not np.isfinite(qvel).all():
        raise ValueError("navigation requires finite three-axis base velocity")
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("finite three-axis world base velocity required")
    measured = planar_coordinates(current, current["probes"][0]["world_from_base"])
    initial_yaw = Rotation.from_matrix(controller["init_ori"]).as_euler("xyz")[2]
    # The installed native controller rotates current-base actions into its
    # reset frame. Invert exactly that operation to command the XY slide joints.
    turn = Rotation.from_euler("z", -(measured[2] - initial_yaw)).as_matrix()
    joint_velocity = velocity.copy()
    joint_velocity[:2] = slide_axes(current)[:, :2] @ velocity[:2]
    # MuJoCo velocity actuators oppose joint friction. Compensate from owned
    # robot dynamics, without changing physics or raising the desired speed.
    drive = {
        key: np.asarray(value, dtype=float) for key, value in current["drive"].items()
    }
    gain, friction, damping = (
        drive[key] for key in ("gain", "frictionloss", "damping")
    )
    bounds = drive["ctrlrange"]
    if (
        any(a.shape != (3,) for a in (gain, friction, damping))
        or bounds.shape != (3, 2)
        or not all(np.isfinite(a).all() for a in drive.values())
        or np.any(gain <= 0)
        or np.any(friction < 0)
        or np.any(damping < 0)
        or np.any(bounds[:, 1] <= bounds[:, 0])
        or drive["bias"].shape != (3, 10)
        or not np.allclose(drive["bias"][:, :2], 0)
        or not np.allclose(drive["bias"][:, 2], -gain)
        or not np.allclose(drive["bias"][:, 3:], 0)
        or drive["gear"].shape != (3, 6)
        or not np.allclose(drive["gear"], np.tile([1, 0, 0, 0, 0, 0], (3, 1)))
    ):
        raise ValueError("unqualified mobile velocity actuator dynamics")
    sign = np.where(abs(joint_velocity) > 1e-5, np.sign(joint_velocity), 0.0)
    command = joint_velocity * (1 + damping / gain) + sign * friction / gain
    joint_velocity = (command - bounds.mean(axis=1)) / (
        (bounds[:, 1] - bounds[:, 0]) / 2
    )
    action = joint_velocity.copy()
    action[:2] = turn[:2, :2] @ joint_velocity[:2]
    # Match native RPent action saturation. Measured residual speed is audit
    # telemetry, not a separate rule forbidding environment interaction.
    return np.clip(action, -1.0, 1.0)


def rigid_pose(value: np.ndarray) -> np.ndarray:
    """Validate a homogeneous rigid transform."""
    pose = np.asarray(value, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("invalid rigid pose")
    return pose


def osc_delta_action(
    current_tcp: np.ndarray, goal_tcp: np.ndarray, controller: dict
) -> np.ndarray:
    """Invert the measured, fixed-impedance, achieved-relative OSC scaling."""

    current, goal = rigid_pose(current_tcp), rigid_pose(goal_tcp)
    if (
        controller.get("input_type") != "delta"
        or controller.get("impedance_mode") != "fixed"
        or controller.get("input_ref_frame") not in {"base", "world"}
    ):
        raise ValueError("expected fixed delta OSC in the base or world frame")
    low, high, out_low, out_high = [
        np.broadcast_to(np.asarray(controller[key], dtype=float), (6,))
        for key in ("input_min", "input_max", "output_min", "output_max")
    ]
    if (
        not np.isfinite([low, high, out_low, out_high]).all()
        or not np.allclose(low, -1)
        or not np.allclose(high, 1)
        or not np.allclose(out_low, -out_high)
        or np.any(out_high <= 0)
    ):
        raise ValueError("unqualified OSC action scaling")
    rotation = np.eye(3)
    if controller["input_ref_frame"] == "base":
        origin = np.eye(4)
        origin[:3, :3] = controller["origin_ori"]
        origin[:3, 3] = controller["origin_pos"]
        rotation = rigid_pose(origin)[:3, :3]
    delta_position = rotation.T @ (goal[:3, 3] - current[:3, 3])
    # Robosuite left-multiplies axis-angle deltas in the controller frame.
    delta_rotation = Rotation.from_matrix(
        rotation.T @ goal[:3, :3] @ current[:3, :3].T @ rotation
    ).as_rotvec()
    delta = np.concatenate([delta_position, delta_rotation])
    return np.clip(delta / out_high, -1.0, 1.0)
