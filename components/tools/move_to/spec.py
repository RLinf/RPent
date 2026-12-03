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

"""Contracts, robot specification, and adapter protocols for ``move_to``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

MoveMode = Literal["servo", "planned"]
QuatOrder = Literal["wxyz", "xyzw"]
OrientationMode = Literal["none", "yaw", "quat"]
StepNorm = Literal["linf", "l2"]
MoveStatus = Literal[
    "reached",
    "not_reached",
    "plan_failed",
    "episode_ended",
    "degenerate_orientation",
]


@dataclass(frozen=True)
class Pose:
    """Measured 3D position and optional ``wxyz`` quaternion."""

    xyz: np.ndarray
    quat_wxyz: np.ndarray | None = None


@dataclass(frozen=True)
class PlanResult:
    """Output returned by a motion-planning backend."""

    status: str
    path: np.ndarray | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ExecutionFeedback:
    """Step counts and backend payload from executing a planned joint path."""

    requested_steps: int
    executed_steps: int
    episode_ended: bool = False
    failed: bool = False
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MoveRequest:
    """Normalized ``move_to`` request consumed by the shared controllers."""

    xyz: Sequence[float] | np.ndarray
    arm: str | None = None
    quat_wxyz: Sequence[float] | np.ndarray | None = None
    target_yaw: float | None = None
    gripper: float | str | None = None
    pos_tol_m: float | None = None
    rot_tol_rad: float | None = None
    step_clip_m: float | None = None
    yaw_step_clip_rad: float | None = None
    action_scale: float | None = None
    max_steps: int | None = None
    substeps: int | None = None


@dataclass(frozen=True)
class MoveOutcome:
    """Standardized, JSON-safe outcome produced by every ``move_to`` backend."""

    reached: bool
    status: MoveStatus
    target_xyz: list[float]
    final_xyz: list[float] | None
    position_error_m: float | None
    steps_used: int
    iterations: int = 0
    max_steps: int | None = None
    target_quat_wxyz: list[float] | None = None
    final_quat_wxyz: list[float] | None = None
    orientation_error_rad: float | None = None
    yaw_error_rad: float | None = None
    waypoints: int | None = None
    arm: str | None = None
    frame_id: str = "world"
    error: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ServoMotionAdapter(Protocol):
    """Platform-owned atomic operations for closed-loop incremental ``move_to``."""

    def prepare(self, *, gripper: float | str | None) -> None:
        """Run pre-servo setup (such as snapshotting carry-safe gripper width) before step 0."""
        ...

    def get_position(self) -> np.ndarray:
        """Return the current end-effector position ``[x, y, z]``."""
        ...

    def get_orientation(self) -> np.ndarray:
        """Return the current end-effector quaternion in ``spec.quat_order``."""
        ...

    def is_done(self) -> bool:
        """Return whether the episode has terminated or truncated."""
        ...

    def step_towards(
        self,
        step_dxyz: np.ndarray,
        *,
        step_dyaw: float | None,
        action_scale: float,
        yaw_action_scale: float,
        gripper: float | str | None,
    ) -> None:
        """Apply one clipped servo step to the environment."""
        ...

    def check_cancelled(self) -> None:
        """Raise if the owning tool operation has been cancelled."""
        ...

    def diagnostics(self) -> dict[str, Any]:
        """Return platform-specific final state metadata (e.g. terminal flags)."""
        ...


class PlannedMotionAdapter(Protocol):
    """Platform-owned atomic operations for plan-and-execute ``move_to``."""

    def get_pose(self, arm: str) -> Pose:
        """Return the current ``Pose`` (with ``wxyz`` quaternion) of ``arm``."""
        ...

    def plan_path(self, arm: str, target_pose_wxyz: np.ndarray) -> PlanResult:
        """Plan a joint-space path for ``arm`` to ``[x, y, z, qw, qx, qy, qz]``."""
        ...

    def execute_path(
        self,
        arm: str,
        waypoints: np.ndarray,
        *,
        gripper: float | str | None,
    ) -> ExecutionFeedback:
        """Execute resampled joint waypoints on ``arm``."""
        ...

    def check_cancelled(self) -> None:
        """Raise if the owning tool operation has been cancelled."""
        ...


@dataclass(frozen=True)
class MoveToSpec:
    """Declarative per-robot ``move_to`` specification and adapter factory."""

    mode: MoveMode
    arms: tuple[str, ...] = ()
    frame_id: str = "world"
    quat_order: QuatOrder = "wxyz"
    orientation_mode: OrientationMode = "none"
    pos_tol_m: float = 0.012
    rot_tol_rad: float = 0.02
    # Servo defaults
    max_steps: int = 80
    step_clip_m: float = 0.025
    step_norm: StepNorm = "linf"
    yaw_step_clip_rad: float = 0.1
    action_scale: float = 0.05
    yaw_action_scale: float = 0.10
    # Planned defaults
    substeps: int = 25
    # Runtime hooks bound by each robot's ``tool_spec.py``.
    bind_adapter: Callable[..., ServoMotionAdapter | PlannedMotionAdapter] | None = None
    replay_actions: Callable[[Any, Sequence[dict[str, Any]]], None] | None = None
    # True when repeated env.reset() advances scene RNG instead of restoring the
    # initial seed, so replay evaluation respawns the env per case.
    respawn_env_per_case: bool = False
    # Scene-identifying CLI arg keys and observation.payload.data path (leading
    # 3 floats in ``frame_id``; ``{arm}`` expands to the active arm) for replay export.
    scene_arg_keys: tuple[str, ...] = ()
    obs_eef_xyz_path: tuple[str, ...] = ()
