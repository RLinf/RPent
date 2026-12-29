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

"""Read PandaOmron proprioception without advancing the live simulation."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

PAD_GEOM_SIDES: dict[str, str] = {
    "gripper0_right_finger1_pad_collision": "left",
    "gripper0_right_finger2_pad_collision": "right",
}


def read_pad_contacts(sim: Any, namespace: str, control_steps: int) -> dict:
    """Report anonymous external pad readings at a control boundary."""
    import mujoco

    model = sim.model._model
    data = sim.data._data
    contacts: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

    for index in range(int(data.ncon)):
        contact = data.contact[index]
        if not np.isfinite(contact.dist) or contact.dist > 0:
            continue
        for pad, other in (
            (contact.geom1, contact.geom2),
            (contact.geom2, contact.geom1),
        ):
            side = PAD_GEOM_SIDES.get(sim.model.geom_id2name(int(pad)))
            if side is None:
                continue
            body = int(model.geom_bodyid[int(other)])
            body_name = sim.model.body_id2name(body) or ""
            if body_name.startswith(("robot0_", "gripper0_", "mobilebase0_")):
                continue
            root = int(model.body_weldid[body])
            if root == 0:
                continue
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, index, force)
            if not np.isfinite(force).all() or float(force[0]) <= 0.02:
                continue
            token = hashlib.sha256(f"{namespace}:{root}".encode()).hexdigest()
            contacts[side].append(
                {
                    "token": token,
                    "world_contact_xyz": np.asarray(contact.pos, dtype=float).tolist(),
                    "normal_force_n": float(force[0]),
                }
            )

    return {
        "schema_version": "rpent.pad_contacts.v1",
        "control_steps": control_steps,
        "contacts": contacts,
    }


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3], matrix[:3, :3] = position, rotation.reshape(3, 3)
    return matrix


def robot_model_state(env: Any) -> dict:
    """Measure the OSC site with forward kinematics in private simulator data."""
    import mujoco

    sim, robot = env.sim, env.robots[0]
    site = robot.eef_site_id["right"]
    base = sim.model.body_name2id(robot.robot_model.naming_prefix + "link0")
    model = sim.model._model
    data = mujoco.MjData(model)
    data.qpos[:] = sim.data.qpos
    data.qvel[:] = sim.data.qvel
    mujoco.mj_forward(model, data)
    controller = robot.part_controllers["right"]
    composite = robot.composite_controller
    joint_idx = getattr(robot, "_ref_joint_pos_indexes", None)
    arm_q = (
        np.asarray(data.qpos[joint_idx], dtype=float).tolist()
        if joint_idx is not None and len(joint_idx) > 0
        else None
    )
    probe: dict[str, Any] = {
        "world_from_tcp": _pose(data.site_xpos[site], data.site_xmat[site])
    }
    state: dict[str, Any] = {
        "world_from_base": _pose(sim.data.body_xpos[base], sim.data.body_xmat[base]),
        "probes": [probe],
        "controller": {
            k: getattr(controller, k)
            for k in (
                "input_min",
                "input_max",
                "output_min",
                "output_max",
                "input_ref_frame",
                "input_type",
                "origin_pos",
                "origin_ori",
                "impedance_mode",
            )
        },
        "native_composite": {
            "name": composite.name,
            "action_dim": int(env.action_dim),
            "parts": {
                key: list(value)
                for key, value in composite._action_split_indexes.items()
            },
        },
    }
    if arm_q is not None:
        state["q"] = arm_q
    pad_contacts = read_pad_contacts(sim, "robot_model_state", 0)["contacts"]
    state["pad_contact"] = bool(pad_contacts["left"] or pad_contacts["right"])
    return state


def torso_state(env: Any) -> dict:
    """Read robot proprioception/CAD and controller scaling without stepping."""
    robot, sim = env.robots[0], env.sim
    name = robot.robot_model.base.naming_prefix + "joint_torso_height"
    joint = sim.model.joint_name2id(name)
    if int(sim.model.jnt_type[joint]) != 2 or not sim.model.jnt_limited[joint]:
        raise ValueError("torso requires a limited prismatic joint")
    controller = robot.part_controllers["torso"]
    limits = np.asarray(sim.model.jnt_range[joint], dtype=float).copy()
    controller_limits = getattr(controller, "position_limits", None)
    if controller_limits is not None:
        bounds = np.asarray(controller_limits, dtype=float).reshape(2)
        limits = np.array([max(limits[0], bounds[0]), min(limits[1], bounds[1])])
    return {
        "state": {
            "available": True,
            "position_m": float(sim.data.qpos[sim.model.get_joint_qpos_addr(name)]),
            "velocity_m_s": float(sim.data.qvel[sim.model.get_joint_qvel_addr(name)]),
            "limits_m": limits.tolist(),
            "scope": "torso joint coordinate, not world height; positive raises torso",
        },
        "controller": {
            "class": type(controller).__name__,
            **{
                key: getattr(controller, key, None)
                for key in (
                    "input_type",
                    "impedance_mode",
                    "input_min",
                    "input_max",
                    "output_min",
                    "output_max",
                )
            },
        },
    }


def mobile_model_state(env: Any) -> dict:
    """Calibrate base motion in private MuJoCo data and read torso telemetry."""
    import mujoco

    sim, robot = env.sim, env.robots[0]
    model = sim.model._model
    prefix = robot.robot_model.base.naming_prefix
    names = [prefix + "joint_mobile_" + suffix for suffix in ("forward", "side", "yaw")]
    indices = [sim.model.get_joint_qpos_addr(n) for n in names]
    ids = [sim.model.joint_name2id(n) for n in names]
    dofs = [int(model.jnt_dofadr[i]) for i in ids]
    actuators = []
    for joint in ids:
        matches = np.flatnonzero(
            (model.actuator_trntype == 0) & (model.actuator_trnid[:, 0] == joint)
        )
        if len(matches) != 1:
            raise ValueError("mobile joint must have exactly one joint actuator")
        actuators.append(int(matches[0]))
    base = sim.model.body_name2id(prefix + "base")

    data = mujoco.MjData(model)
    data.qpos[:] = sim.data.qpos
    q = np.asarray(sim.data.qpos[indices]).copy()
    probes = []
    for offset in (np.zeros(3), *np.eye(3) * 0.01):
        data.qpos[indices] = q + offset
        mujoco.mj_forward(model, data)
        probes.append(
            {
                "q": (q + offset).copy(),
                "world_from_base": _pose(data.xpos[base], data.xmat[base]),
            }
        )
    controller = robot.part_controllers["base"]
    return {
        "joint_axes": model.jnt_axis[ids].copy(),
        "q": q,
        "qvel": np.asarray(sim.data.qvel[dofs]).copy(),
        "drive": {
            "frictionloss": model.dof_frictionloss[dofs].copy(),
            "damping": model.dof_damping[dofs].copy(),
            "gain": model.actuator_gainprm[actuators, 0].copy(),
            "bias": model.actuator_biasprm[actuators].copy(),
            "gear": model.actuator_gear[actuators].copy(),
            "ctrlrange": model.actuator_ctrlrange[actuators].copy(),
        },
        "world_from_base": probes[0]["world_from_base"],
        "probes": probes,
        "torso": torso_state(env),
        "controller": {
            "class": type(controller).__name__,
            **{
                k: getattr(controller, k, None)
                for k in (
                    "input_min",
                    "input_max",
                    "init_ori",
                    "control_freq",
                    "impedance_mode",
                )
            },
        },
    }
