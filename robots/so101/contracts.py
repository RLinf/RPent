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

"""Hardware-independent SO-101 wire contract shared by client and server.

The action and state layouts match RLinf's ``SO101Env``: five absolute arm
joint positions in radians followed by a gripper opening in ``0..1``
(``0`` closed, ``1`` open).
"""

from __future__ import annotations

from typing import Any

import numpy as np

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ARM_DOF = len(JOINT_NAMES)
ACTION_DIM = ARM_DOF + 1
MAIN_CAMERA = "wrist_1"
RLINF_TASK_ID = "SO101ReachEnv-v1"

#: Largest per-joint change one ``move_joint_delta`` call may request.
MAX_JOINT_DELTA_RAD = 0.1

#: Heading a look or staging pose may use. The joint reaches 1.92 rad; 1.5
#: keeps the forearm off the table edge. A policy's trained pan range is its
#: own business and is declared separately by ``vla.start_pans_rad``.
MAX_LOOK_PAN_RAD = 1.5

#: Largest shoulder_pan a trained policy may declare as a start heading. The
#: joint itself reaches about 1.91 rad; the look bound stays lower so the
#: forearm clears the table edge, but a checkpoint trained nearer the edge
#: must still be able to declare its headings and have them reached.
MAX_POLICY_PAN_RAD = 1.9

#: Default gripper openings for the hold classifier, measured on the reference
#: arm: an empty close settles near 0.02-0.05, and the thinnest object it picks
#: holds the jaws near 0.16. Per-arm calibration can override them in the robot
#: config as ``robot.gripper_empty_opening`` and ``robot.gripper_certain_opening``.
DEFAULT_GRIPPER_EMPTY = 0.045
DEFAULT_GRIPPER_CERTAIN = 0.09


def env_meta() -> dict[str, Any]:
    """Return the launch contract the client checks against the server."""
    return {
        "robot": "so101",
        "rlinf_task_id": RLINF_TASK_ID,
        "action_dim": ACTION_DIM,
        "state_dim": ACTION_DIM,
        "joint_names": list(JOINT_NAMES),
        "main_camera": MAIN_CAMERA,
    }


def robot_state(states: Any) -> dict[str, Any]:
    """Name the values of one ``(6,)`` state vector."""
    values = np.asarray(states, dtype=np.float64).reshape(-1)
    if values.shape != (ACTION_DIM,):
        raise ValueError(
            f"SO-101 states must have shape ({ACTION_DIM},), got {values.shape}"
        )
    return {
        "joint_names": list(JOINT_NAMES),
        "joint_position": values[:ARM_DOF].tolist(),
        "gripper_position": float(values[ARM_DOF]),
    }


def _finite_vector(values: Any, *, size: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"SO-101 {name} must have shape ({size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"SO-101 {name} must be finite, got {array.tolist()}")
    return array


def validate_joint_delta(values: Any) -> np.ndarray:
    """Return a bounded five-joint relative motion in radians."""
    delta = _finite_vector(values, size=ARM_DOF, name="joint delta")
    excess = np.abs(delta) > MAX_JOINT_DELTA_RAD
    if excess.any():
        names = [JOINT_NAMES[index] for index in np.flatnonzero(excess)]
        raise ValueError(
            f"SO-101 joint delta must stay within +/-{MAX_JOINT_DELTA_RAD} rad per "
            f"joint, got {delta.tolist()} (exceeded by {names})"
        )
    return delta


def validate_joint_target(values: Any) -> np.ndarray:
    """Return a finite five-joint absolute target in radians."""
    return _finite_vector(values, size=ARM_DOF, name="joint target")


def validate_gripper(value: Any) -> float:
    """Return a finite gripper opening in ``0..1``."""
    opening = float(value)
    if not np.isfinite(opening) or not 0.0 <= opening <= 1.0:
        raise ValueError(f"SO-101 gripper opening must be in [0, 1], got {value!r}")
    return opening


def validate_actions(actions: Any) -> np.ndarray:
    """Return a finite ``[N, 6]`` absolute action chunk.

    Joint limits are applied by RLinf's ``SO101Env`` exactly as during RLinf
    evaluation, so a policy chunk is not rejected for touching a limit.
    """
    array = np.asarray(actions, dtype=np.float32)
    if array.ndim == 1:
        array = array[None]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != ACTION_DIM:
        raise ValueError(
            f"SO-101 actions must have shape [N, {ACTION_DIM}] with N >= 1, "
            f"got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("SO-101 actions must be finite")
    return array
