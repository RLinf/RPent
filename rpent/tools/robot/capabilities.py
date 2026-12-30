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

"""Embodied robot capability protocols, arm kinematics spec, and snapshots."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from rpent.tools.robot.frame import CalibratedFrame

__all__ = [
    "ActionModelClient",
    "ActionModelDriver",
    "ArmDriver",
    "ArmSpec",
    "BoundedMotionDriver",
    "CalibratedFrame",
    "ChunkOutcome",
    "CoordinatedArmDriver",
    "EpisodeState",
    "GripperDriver",
    "ObservationProvider",
    "ObservationSource",
    "PoseArmDriver",
    "RobotSnapshot",
    "SnapshotStore",
    "StoredMask",
]


class ObservationProvider(Protocol):
    """Resolve camera names and steps without exposing environment file conventions."""

    def get_observation(self, *, camera: str, step: int) -> CalibratedFrame:
        """Return one aligned snapshot; resolve step=-1 to its recorded source step."""
        ...


@dataclass(frozen=True)
class RobotSnapshot:
    """Canonical robot observation emitted by any Sim or Real environment adapter."""

    step: int
    proprio: Mapping[str, Any]
    frames: Mapping[str, CalibratedFrame]
    terminated: bool = False
    truncated: bool = False
    success: bool = False
    extras: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class ObservationSource(Protocol):
    """Capture a fresh :class:`RobotSnapshot` from a live environment."""

    def capture(self) -> RobotSnapshot:
        """Capture the latest proprioception and calibrated camera frames."""
        ...


@dataclass(frozen=True)
class StoredMask:
    """Unpacked read-only segmentation mask bound to its source view."""

    step: int
    camera: str
    mask: np.ndarray


@runtime_checkable
class SnapshotStore(ObservationProvider, Protocol):
    """Persist and query :class:`RobotSnapshot` steps (disk or in-memory)."""

    def record(
        self,
        snapshot: RobotSnapshot,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
        lazy_capture: Callable[[str, int], CalibratedFrame] | None = None,
    ) -> int:
        """Persist ``snapshot`` (and optional lazy per-camera capture) and return its step index."""
        ...

    def latest_step_index(self) -> int | None:
        """Return the latest recorded step index, or ``None`` when empty."""
        ...

    def get_snapshot(self, step: int = -1) -> RobotSnapshot:
        """Return the recorded :class:`RobotSnapshot` at ``step`` (``-1`` = latest)."""
        ...

    def register_mask(self, *, step: int, camera: str, mask: np.ndarray) -> str:
        """Register a boolean segmentation mask for ``(step, camera)`` and return its ID."""
        ...

    def get_mask(self, mask_id: str) -> StoredMask | None:
        """Look up a previously registered segmentation mask by ID."""
        ...

    def reset(self) -> None:
        """Clear stored snapshots and cached observations."""
        ...


@dataclass(frozen=True)
class ArmSpec:
    """Kinematic and servo limits advertised by an :class:`ArmDriver`."""

    arms: tuple[str, ...] = ("default",)
    control_frame: str = "ee"
    grasp_site_description: str = ""
    dof_mode: Literal["3dof", "yaw_only", "6dof"] = "3dof"
    max_steps_per_move: int = 100
    default_max_steps: int | None = None
    position_tol_m: float = 0.005
    rotation_tol_rad: float = 0.02

    def __post_init__(self) -> None:
        if (
            not self.arms
            or any(not isinstance(a, str) or not a.strip() for a in self.arms)
            or len(set(self.arms)) != len(self.arms)
        ):
            raise ValueError(
                f"ArmSpec.arms must be a non-empty tuple of distinct names, got {self.arms!r}"
            )
        if self.dof_mode not in ("3dof", "yaw_only", "6dof"):
            raise ValueError(
                f"ArmSpec.dof_mode must be '3dof', 'yaw_only', or '6dof', got {self.dof_mode!r}"
            )
        if type(self.max_steps_per_move) is not int or self.max_steps_per_move < 1:
            raise ValueError(
                f"ArmSpec.max_steps_per_move must be a positive int, got {self.max_steps_per_move!r}"
            )
        if self.default_max_steps is not None and (
            type(self.default_max_steps) is not int
            or not 1 <= self.default_max_steps <= self.max_steps_per_move
        ):
            raise ValueError(
                "ArmSpec.default_max_steps must be None or an int in "
                f"[1, {self.max_steps_per_move}], got {self.default_max_steps!r}"
            )
        if not np.isfinite(self.position_tol_m) or self.position_tol_m <= 0:
            raise ValueError(
                f"ArmSpec.position_tol_m must be finite and positive, got {self.position_tol_m!r}"
            )
        if not np.isfinite(self.rotation_tol_rad) or self.rotation_tol_rad <= 0:
            raise ValueError(
                f"ArmSpec.rotation_tol_rad must be finite and positive, got {self.rotation_tol_rad!r}"
            )

    @property
    def resolved_default_max_steps(self) -> int:
        """Return the default per-call control-step budget for this arm."""
        return (
            self.max_steps_per_move
            if self.default_max_steps is None
            else self.default_max_steps
        )


@runtime_checkable
class ArmDriver(Protocol):
    """Cartesian arm control capability (strictly SI metres)."""

    @property
    def spec(self) -> ArmSpec:
        """Return arm names, kinematics frame metadata, and default servo limits."""
        ...

    def get_eef_pose(
        self, arm: str = "default"
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return ``(xyz_m, rotation_3x3_or_None)`` for ``arm``."""
        ...

    def step_cartesian(
        self,
        delta_xyz: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        """Apply one bounded Cartesian step; ``gripper`` is normalized ``[0.0=closed, 1.0=open]`` or ``None`` to hold."""
        ...

    def is_done(self) -> bool:
        """Return whether the underlying episode has terminated or truncated."""
        ...


@runtime_checkable
class PoseArmDriver(ArmDriver, Protocol):
    """6-DoF / yaw Cartesian arm driver supporting orientation deltas alongside XYZ."""

    def step_pose(
        self,
        delta_xyz: np.ndarray,
        delta_rotvec: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        """Apply one bounded 6-DoF Cartesian step (``delta_xyz`` in metres, ``delta_rotvec`` in radians)."""
        ...


@runtime_checkable
class CoordinatedArmDriver(ArmDriver, Protocol):
    """Multi-arm driver stepping all participating arms on the same control tick."""

    def step_arms(
        self,
        commands: Mapping[str, tuple[np.ndarray, np.ndarray | None, float | None]],
    ) -> None:
        """Step multiple arms synchronously with ``{arm: (delta_xyz, delta_rotvec_or_None, gripper_or_None)}``."""
        ...


@runtime_checkable
class BoundedMotionDriver(Protocol):
    """Optional server-side bounded motion executor avoiding per-step RPC round-trips."""

    def execute_move_to(
        self,
        target_xyz: np.ndarray,
        *,
        arm: str = "default",
        target_rotmat: np.ndarray | None = None,
        gripper: float | None = None,
        max_steps: int = 100,
        position_tol_m: float = 0.005,
        rotation_tol_rad: float = 0.02,
    ) -> Mapping[str, Any]:
        """Execute a bounded motion intent near the simulator/hardware controller."""
        ...


@runtime_checkable
class GripperDriver(Protocol):
    """Normalized gripper actuation capability (``0.0`` closed to ``1.0`` open)."""

    def set_gripper(
        self, value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        """Drive the gripper toward normalized ``value`` in ``[0.0, 1.0]`` and return status."""
        ...


@dataclass(frozen=True)
class EpisodeState:
    """Termination and truncation flags reported by an environment or driver."""

    terminated: bool = False
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.terminated, bool):
            raise ValueError(f"terminated must be a bool, got {self.terminated!r}")
        if not isinstance(self.truncated, bool):
            raise ValueError(f"truncated must be a bool, got {self.truncated!r}")

    @property
    def done(self) -> bool:
        """Return whether the episode has terminated or truncated."""
        return self.terminated or self.truncated


@dataclass(frozen=True)
class ChunkOutcome:
    """Objective result of executing one predicted action chunk on the robot/sim."""

    steps_executed: int
    terminated: bool = False
    truncated: bool = False
    stopped: bool = False
    stop_detail: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.steps_executed, int)
            or isinstance(self.steps_executed, bool)
            or self.steps_executed < 0
        ):
            raise ValueError(
                f"steps_executed must be a non-negative int, got {self.steps_executed!r}"
            )
        if not isinstance(self.terminated, bool):
            raise ValueError(f"terminated must be a bool, got {self.terminated!r}")
        if not isinstance(self.truncated, bool):
            raise ValueError(f"truncated must be a bool, got {self.truncated!r}")
        if not isinstance(self.stopped, bool):
            raise ValueError(f"stopped must be a bool, got {self.stopped!r}")
        if self.stop_detail is not None and not isinstance(self.stop_detail, str):
            raise ValueError(
                f"stop_detail must be a str or None, got {type(self.stop_detail).__name__}"
            )
        if not isinstance(self.details, Mapping):
            raise ValueError(
                f"details must be a mapping, got {type(self.details).__name__}"
            )

    @property
    def done(self) -> bool:
        """Return whether the episode terminated or truncated during this chunk."""
        return self.terminated or self.truncated


@runtime_checkable
class ActionModelDriver(Protocol):
    """Robot/environment capability required to run closed-loop action-model chunks."""

    def get_policy_observation(self) -> Any:
        """Return a fresh policy observation for the action model."""
        ...

    def execute_action_chunk(self, actions: Sequence[Any] | np.ndarray) -> ChunkOutcome:
        """Execute one predicted action chunk; cancellation is owned by the driver."""
        ...

    def episode_state(self) -> EpisodeState:
        """Return the current termination and truncation state of the episode."""
        ...


@runtime_checkable
class ActionModelClient(Protocol):
    """Minimal action-model client protocol consumed by :class:`ActionModelProvider`."""

    def predict(self, observation: Any) -> Any:
        """Predict an action chunk or prediction payload from an observation."""
        ...
