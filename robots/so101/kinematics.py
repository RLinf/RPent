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

"""Forward and inverse kinematics for the SO-101 arm, read from its URDF.

The chain and its link geometry come from ``assets/so101_new_calib.urdf``
(TheRobotStudio/SO-ARM100), the calibration RLinf and lerobot use, so the
numbers are not hand-copied and stay correct when the URDF is updated.

The five revolute joints cannot reach an arbitrary 6D pose. What a relative
Cartesian move needs is the fingertip position plus the elevation of the hand,
which is four constraints for four joints - pan, lift, elbow and wrist_flex -
while ``wrist_roll`` is held. :meth:`SO101Kinematics.inverse` solves that with a
damped least-squares iteration started from the current joints, which also
keeps the elbow on the branch the arm is already using.

Frames are the URDF base frame: +x forward from the arm, +y to its left, +z
up, origin at the base. The tip is ``gripper_frame_link``'s origin, which is
the midpoint between the fingertips.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: Revolute joints from the base to the gripper link, in chain order.
JOINT_CHAIN = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
#: Fixed joint from the gripper link to the fingertip midpoint.
TIP_JOINT = "gripper_frame_joint"
#: The five joints an arm command carries; the gripper is commanded separately.
ARM_JOINTS = JOINT_CHAIN
#: Joints the inverse kinematics moves; wrist_roll is held at its current value.
IK_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
#: Tilt the hand may give up, in degrees, when the exact pose has no solution.
#: A grasp tolerates a few degrees of tilt; it does not tolerate a tip that
#: stops short of the object, so position is never relaxed.
RELAX_PITCH_DEG = (5.0, 10.0, 15.0, 20.0)
#: Roll the gripper may give up, in degrees, once tilt alone is not enough.
RELAX_ROLL_DEG = (5.0, 10.0)
#: Weight of the pitch residual when no exact pose exists and the solver looks
#: for the nearest reachable position. Position has weight 1, so it wins: the
#: tilt only breaks ties among positions that are equally close.
NEAREST_PITCH_WEIGHT = 0.05

DEFAULT_URDF = Path(__file__).with_name("assets") / "so101_new_calib.urdf"


@dataclass(frozen=True)
class JointSpec:
    """One revolute joint: where its frame sits and which axis it turns."""

    name: str
    origin: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw rotation, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about a unit ``axis`` (Rodrigues)."""
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def load_joint_chain(urdf_path: Path | None = None) -> list[JointSpec]:
    """Read the joint chain from ``urdf_path``, defaulting to the packaged URDF."""
    path = Path(urdf_path) if urdf_path else DEFAULT_URDF
    root = ET.parse(path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    chain: list[JointSpec] = []
    for name in (*JOINT_CHAIN, TIP_JOINT):
        joint = joints[name]
        origin = joint.find("origin")
        xyz = origin.get("xyz", "0 0 0")
        rpy = origin.get("rpy", "0 0 0")
        axis = joint.find("axis")
        axis_xyz = axis.get("xyz", "0 0 1") if axis is not None else "0 0 1"
        limit = joint.find("limit")
        lower = float(limit.get("lower", "-3.14159")) if limit is not None else -math.pi
        upper = float(limit.get("upper", "3.14159")) if limit is not None else math.pi
        chain.append(
            JointSpec(
                name=name,
                origin=np.array([float(v) for v in xyz.split()], dtype=np.float64),
                rotation=_rpy_matrix(*[float(v) for v in rpy.split()]),
                axis=np.array([float(v) for v in axis_xyz.split()], dtype=np.float64),
                lower=lower,
                upper=upper,
            )
        )
    return chain


@dataclass(frozen=True)
class IKSolution:
    """Joints found for one request, and what had to be given up for them."""

    joints: np.ndarray
    pitch: float
    roll: float
    position_error: float
    #: ``{"pitch_rad": d, "roll_rad": d}`` for the freedoms relaxed, if any.
    relaxed: dict[str, float]
    #: Distance in metres from the requested position to the one these joints
    #: reach; 0 unless the request had no solution and the nearest was used.
    position_shift_m: float = 0.0
    #: Where the tip ends up for ``joints``.
    position: np.ndarray | None = None


class SO101Kinematics:
    """Forward kinematics and the position/pitch inverse kinematics."""

    #: Stop iterating once the residual is this small.
    TOLERANCE = 1e-4
    #: A solution also has to hold the requested hand angle within this, or the
    #: pose is reported as unreachable instead of as a move that never moved.
    PITCH_TOLERANCE = 0.02
    #: Damping keeps the step finite near singular configurations.
    DAMPING = 1e-3
    MAX_ITERATIONS = 80
    #: Finite-difference step for the numeric Jacobian, in radians.
    DIFFERENCE_STEP = 1e-4

    def __init__(self, urdf_path: Path | None = None) -> None:
        self._chain = load_joint_chain(urdf_path)
        self._index = {name: index for index, name in enumerate(ARM_JOINTS)}
        self.limits = np.array(
            [[spec.lower, spec.upper] for spec in self._chain[: len(ARM_JOINTS)]],
            dtype=np.float64,
        )

    # -- forward -------------------------------------------------------------

    def forward(self, joints: Any) -> dict[str, Any]:
        """Return the tip pose for five arm joints in radians.

        Returns ``position`` (metres, base frame), ``pitch`` (elevation of the
        hand, radians, positive upward), ``yaw`` (heading of the tip from +x)
        and ``roll`` (``wrist_roll``).
        """
        transform, frames = self._chain_transform(joints)
        tip = transform[:3, 3]
        # The gripper points from the gripper link out through the fingertips;
        # -90 deg is straight down onto the table.
        hand = tip - frames["gripper_link"][:3, 3]
        length = float(np.linalg.norm(hand))
        if length < 1e-9:
            raise ValueError("SO-101 hand vector is degenerate; check the URDF")
        pitch = math.asin(float(np.clip(hand[2] / length, -1.0, 1.0)))
        return {
            "position": tip,
            "pitch": pitch,
            "yaw": math.atan2(float(tip[1]), float(tip[0])),
            "roll": float(np.asarray(joints, dtype=np.float64)[4]),
            "transform": transform,
        }

    def gripper_pose(self, joints: Any) -> np.ndarray:
        """Return the 4x4 base-frame pose of ``gripper_link``.

        It is the last link that ``wrist_roll`` turns, so a camera mounted on
        the gripper is rigidly attached to it.
        """
        _, frames = self._chain_transform(joints)
        return frames["gripper_link"]

    def _chain_transform(self, joints: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Walk the URDF chain; the gripper joint is held at its zero."""
        values = np.asarray(joints, dtype=np.float64).reshape(-1)
        if values.shape != (len(ARM_JOINTS),):
            raise ValueError(
                f"SO-101 kinematics needs {len(ARM_JOINTS)} joints, "
                f"got shape {values.shape}"
            )
        transform = np.eye(4)
        frames: dict[str, np.ndarray] = {}
        for index, spec in enumerate(self._chain):
            step = np.eye(4)
            step[:3, :3] = spec.rotation
            step[:3, 3] = spec.origin
            transform = transform @ step
            frames[spec.name] = transform.copy()
            if index < len(ARM_JOINTS):
                motion = np.eye(4)
                motion[:3, :3] = _axis_rotation(spec.axis, float(values[index]))
                transform = transform @ motion
                if spec.name == ARM_JOINTS[-1]:
                    frames["gripper_link"] = transform.copy()
        return transform, frames

    def pan_toward(self, point: Any, joints: Any, *, pivot: Any | None = None) -> float:
        """Return the ``shoulder_pan`` at which the tip heads toward ``point``.

        The other four joints of ``joints`` fix the arm's shape. Seen from above,
        the result lines up ``pivot``, the tip and ``point``, with the tip on
        the point's side. ``pivot`` defaults to the pan axis, which sits a few
        centimetres in front of the base origin, so the arm's plane then
        passes through the point; pass the origin to match a heading measured
        from the base, as ``approach`` does.

        Raises:
            ValueError: If no pan within the joint limits faces the point.
        """
        target = np.asarray(point, dtype=np.float64).reshape(-1)[:2]
        centre = (
            self._chain[0].origin[:2]
            if pivot is None
            else np.asarray(pivot, dtype=np.float64).reshape(-1)[:2]
        )
        offset = target - centre
        shape = np.asarray(joints, dtype=np.float64).reshape(-1).copy()

        def heading(pan: float) -> np.ndarray:
            shape[0] = pan
            return self.forward(shape)["position"][:2] - centre

        def side(pan: float) -> float:
            direction = heading(pan)
            return float(direction[0] * offset[1] - direction[1] * offset[0])

        low, high = (float(bound) for bound in self.limits[0])
        side_low = side(low)
        if side_low * side(high) <= 0.0:
            for _ in range(60):
                middle = 0.5 * (low + high)
                side_middle = side(middle)
                if side_low * side_middle <= 0.0:
                    high = middle
                else:
                    low, side_low = middle, side_middle
            pan = 0.5 * (low + high)
            # The cross product also vanishes with the tip pointing away.
            if float(np.dot(heading(pan), offset)) > 0.0:
                return pan
        limit_low, limit_high = self.limits[0]
        raise ValueError(
            f"no shoulder_pan within [{limit_low:.2f}, {limit_high:.2f}] rad "
            f"faces {[round(float(v), 3) for v in target]} m"
        )

    # -- inverse -------------------------------------------------------------

    def inverse(
        self,
        position: Any,
        pitch: float,
        *,
        roll: float,
        reference: Any | None = None,
    ) -> np.ndarray:
        """Solve joints that put the tip at ``position`` with hand ``pitch``.

        Args:
            position: Target tip ``[x, y, z]`` in metres, base frame.
            pitch: Target hand elevation in radians, positive upward.
            roll: ``wrist_roll`` to keep, in radians.
            reference: Current joints; the solver starts here.
        """
        return self.solve(position, pitch, roll=roll, reference=reference).joints

    def solve(
        self,
        position: Any,
        pitch: float,
        *,
        roll: float,
        reference: Any | None = None,
        allow_relax: bool = False,
        max_shift_m: float = 0.0,
    ) -> IKSolution:
        """Solve a tip pose, giving up the lowest-priority freedoms first.

        Priority is position, then tilt, then roll. The exact pose is tried
        first; with ``allow_relax`` tilt and then roll are given up; with
        ``max_shift_m`` the position itself moves to the nearest reachable one
        as a last resort, so a target just beyond the arm's reach yields the
        closest pose instead of an error.

        The five joints cannot hold an arbitrary pose, so a target that is
        reachable in position may have no solution at exactly the requested
        tilt. With ``allow_relax``, a failed exact solve is retried with the
        hand tilted by up to ``RELAX_PITCH_DEG``, then with the gripper rolled
        by ``RELAX_ROLL_DEG``, before giving up. Position is never relaxed:
        stopping short of the object is what fails a grasp, while a few degrees
        of tilt or roll only changes how the jaws meet it.

        Args:
            position: Target tip ``[x, y, z]`` in metres, base frame.
            pitch: Target hand elevation in radians, positive upward.
            roll: ``wrist_roll`` to keep, in radians.
            reference: Current joints; the solver starts here.
            allow_relax: Retry with a small tilt or roll if the exact pose fails.
            max_shift_m: Largest distance the tip may be moved from the
                requested position to a reachable one; 0 never moves it.

        Raises:
            ValueError: If even the relaxed poses cannot be reached.
        """
        target = np.asarray(position, dtype=np.float64).reshape(-1)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError(f"SO-101 IK needs a finite [x, y, z], got {list(target)}")
        base = (
            np.zeros(len(ARM_JOINTS))
            if reference is None
            else np.asarray(reference, dtype=np.float64).reshape(-1).copy()
        )
        if base.shape != (len(ARM_JOINTS),):
            raise ValueError(
                f"SO-101 IK reference needs {len(ARM_JOINTS)} joints, "
                f"got shape {base.shape}"
            )

        attempts: list[tuple[float, float, dict[str, float]]] = [(0.0, 0.0, {})]
        if allow_relax:
            for degrees in RELAX_PITCH_DEG:
                step = math.radians(degrees)
                attempts.append((step, 0.0, {"pitch_rad": step}))
                attempts.append((-step, 0.0, {"pitch_rad": -step}))
            for degrees in RELAX_ROLL_DEG:
                step = math.radians(degrees)
                attempts.append((0.0, step, {"roll_rad": step}))
                attempts.append((0.0, -step, {"roll_rad": -step}))
            for pitch_step in (
                math.radians(RELAX_PITCH_DEG[1]),
                -math.radians(RELAX_PITCH_DEG[1]),
            ):
                for roll_step in (
                    math.radians(RELAX_ROLL_DEG[0]),
                    -math.radians(RELAX_ROLL_DEG[0]),
                ):
                    attempts.append(
                        (
                            pitch_step,
                            roll_step,
                            {"pitch_rad": pitch_step, "roll_rad": roll_step},
                        )
                    )

        last_error = 0.0
        for pitch_step, roll_step, relaxed in attempts:
            joints, error, pitch_error = self._solve_exact(
                target,
                float(pitch) + pitch_step,
                float(roll) + roll_step,
                base,
            )
            last_error = error
            if error <= self.TOLERANCE and pitch_error <= self.PITCH_TOLERANCE:
                return IKSolution(
                    joints=joints,
                    pitch=float(pitch) + pitch_step,
                    roll=float(roll) + roll_step,
                    position_error=error,
                    relaxed=dict(relaxed),
                    position=target.copy(),
                )

        if max_shift_m > 0.0:
            joints, shift, _pitch_error = self._solve_exact(
                target,
                float(pitch),
                float(roll),
                base,
                pitch_weight=NEAREST_PITCH_WEIGHT,
            )
            if shift <= max_shift_m:
                reached = self.forward(joints)
                return IKSolution(
                    joints=joints,
                    pitch=float(reached["pitch"]),
                    roll=float(roll),
                    position_error=shift,
                    relaxed={"pitch_rad": float(reached["pitch"]) - float(pitch)},
                    position_shift_m=shift,
                    position=np.asarray(reached["position"], dtype=np.float64),
                )
            last_error = shift

        gave_up = " even after relaxing tilt and roll" if allow_relax else ""
        if max_shift_m > 0.0:
            gave_up += f" and moving the tip up to {max_shift_m * 100:.0f} cm"
        raise ValueError(
            "SO-101 IK could not reach "
            f"{[round(float(v), 3) for v in target]} m with pitch "
            f"{math.degrees(float(pitch)):.0f} deg from the current pose"
            f"{gave_up} (best residual {last_error * 1000:.0f} mm); "
            "move closer in steps of at most 0.05 m"
        )

    def _solve_exact(
        self,
        target: np.ndarray,
        pitch: float,
        roll: float,
        base: np.ndarray,
        pitch_weight: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """Run one damped least-squares solve and return joints and residuals.

        Returns the joints, the remaining position error in metres, and the
        remaining pitch error in radians. Both are needed: the solver can land
        on the position while stalling a couple of degrees short on the pitch,
        and accepting that reports a turn that never happened.
        """
        free = [self._index[name] for name in IK_JOINTS]
        q = base.copy()
        q[4] = float(roll)

        def residual(values: np.ndarray) -> np.ndarray:
            pose = self.forward(values)
            return np.concatenate(
                [
                    pose["position"] - target,
                    [pitch_weight * (pose["pitch"] - float(pitch))],
                ]
            )

        residual_vector = residual(q)
        for _ in range(self.MAX_ITERATIONS):
            if float(np.linalg.norm(residual_vector)) < self.TOLERANCE:
                break
            jacobian = np.zeros((4, len(free)), dtype=np.float64)
            for column, joint_index in enumerate(free):
                probe = q.copy()
                probe[joint_index] += self.DIFFERENCE_STEP
                jacobian[:, column] = (
                    residual(probe) - residual_vector
                ) / self.DIFFERENCE_STEP
            normal = jacobian.T @ jacobian + self.DAMPING * np.eye(len(free))
            step = np.linalg.solve(normal, jacobian.T @ residual_vector)
            for column, joint_index in enumerate(free):
                low, high = self.limits[joint_index]
                q[joint_index] = float(
                    np.clip(q[joint_index] - step[column], low, high)
                )
            residual_vector = residual(q)
        return (
            q,
            float(np.linalg.norm(residual_vector[:3])),
            float(abs(residual_vector[3])),
        )
