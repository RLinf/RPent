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

"""Pure simulator adapter interface for online rollout episodes.

A robot adapter owns only simulator state, camera capture, physical actions,
and task termination—never RGB-D frame history, SAM3 segmentation, JSON Schema
rewriting, or ``EnvState`` artifact storage.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from components.tools.rollout import prompts
from components.tools.rollout.actions import ActionBatch
from rpent.spatial.calibration import Coordinates

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["BaseRobotAdapter", "RobotAdapter"]


@runtime_checkable
class RobotAdapter(Protocol):
    """Minimal contract between a simulator adapter and :class:`RolloutToolkit`."""

    cameras: tuple[str, ...]
    coordinates: Coordinates
    env: Any
    env_steps: int
    default_image_size: int | None
    capture_every_step: bool
    merge_action_result_fields: bool
    private_state_fields: tuple[str, ...]
    extra_length_fields: frozenset[str]
    infrastructure_error: dict[str, Any] | None

    @property
    def ended(self) -> bool: ...

    @property
    def frame_version(self) -> int: ...

    @property
    def action_hint(self) -> str: ...

    def action_batch_type(self) -> type[ActionBatch]: ...

    def depth_cameras(self) -> tuple[str, ...]: ...

    def system_prompt(
        self, instructions: str, variables: Mapping[str, object] | None = None
    ) -> str: ...

    def coordinate_description(self) -> dict[str, Any]: ...

    def episode_options(self) -> dict[str, Any]: ...

    def native_success(self) -> bool: ...

    def progress(self) -> float | None: ...

    def ended_reason(self) -> str: ...

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]: ...

    def robot_state(self) -> dict[str, Any]: ...

    def jaw_mm(self) -> float | dict[str, float] | None: ...

    def refresh_coordinates(self) -> None: ...

    def record_failure(self, detail: dict[str, Any]) -> None: ...

    def capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]: ...

    def capture_all(
        self,
    ) -> dict[str, tuple[np.ndarray, np.ndarray | None, dict[str, Any]]]: ...

    def annotate(
        self,
        image: np.ndarray,
        calibration: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> np.ndarray: ...


class BaseRobotAdapter:
    """Default implementation of :class:`RobotAdapter` bookkeeping for simulators."""

    default_image_size: int | None = 512
    capture_every_step: bool = False
    merge_action_result_fields: bool = False
    private_state_fields: tuple[str, ...] = ()
    extra_length_fields: frozenset[str] = frozenset()
    action_batch: type[ActionBatch] = ActionBatch
    system_prompt = staticmethod(prompts.system_prompt)
    cameras: tuple[str, ...]
    coordinates: Coordinates

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None],
        max_episode_steps: int = 10000,
        on_failure: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.env = env
        self._check_cancelled = check_cancelled
        self._max_episode_steps = max_episode_steps
        self._on_failure = on_failure
        self.env_steps = 0
        self._success = False
        self.infrastructure_error: dict[str, Any] | None = None

    def action_batch_type(self) -> type[ActionBatch]:
        """Return the ``ActionBatch`` subclass exposing this robot's actions."""
        return self.action_batch

    def depth_cameras(self) -> tuple[str, ...]:
        """Return cameras exposed for depth queries; override with ``()`` if RGB-only."""
        return self.cameras

    @property
    def action_hint(self) -> str:
        """Describe valid arguments for the selected action batch on a retry."""
        return self.action_batch_type().argument_hint

    @property
    def frame_version(self) -> int:
        return self.coordinates.version

    @property
    def ended(self) -> bool:
        return self.native_success() or self.env_steps >= self._max_episode_steps

    def ended_reason(self) -> str:
        return "terminated" if self.native_success() else "truncated"

    def coordinate_description(self) -> dict[str, Any]:
        """Describe the coordinate frame exposed in model feedback."""
        coords = self.coordinates
        metadata = coords.metadata()
        return {
            "tcp": metadata["tcp"],
            "units": metadata["units"],
            "axes": metadata["axes"],
            "contract_version": "episode_coordinates_v2",
            "frame_version": coords.version,
            "orientation": (
                "fixed-axis XYZ RPY radians; tool +x closes the jaws, +z approaches"
            ),
            "table_height_above_base_m": None
            if coords.table_height_m is None
            else round(coords.table_height_m, 6),
            **(
                {
                    "support_surface": "floor",
                    "floor_height_above_base_m": round(coords.floor_height_m, 6),
                }
                if coords.floor_height_m is not None
                else {}
            ),
        }

    def episode_options(self) -> dict[str, Any]:
        """Return control options to include in prompts."""
        return {}

    def native_success(self) -> bool:
        raise NotImplementedError

    def progress(self) -> float | None:
        """Optional normalized process progress score in ``[0, 1]``."""
        return None

    def robot_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def jaw_mm(self) -> float | dict[str, float] | None:
        """Optional measured jaw clearance, per arm for dual-arm robots."""
        return None

    def refresh_coordinates(self) -> None:
        """Refresh dynamic mount coordinates before an action (no-op for fixed bases)."""

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Report the native success verdict and recorded step budget."""
        terminated = self.native_success()
        truncated = (not terminated) and (
            bool(state.get("truncated")) or self.env_steps >= self._max_episode_steps
        )
        return {"terminated": terminated, "truncated": truncated}

    def record_failure(self, detail: dict[str, Any]) -> None:
        """Latch an episode infrastructure failure and notify any artifact sink."""
        self.infrastructure_error = detail
        if self._on_failure is not None:
            self._on_failure(detail)

    def _record_infrastructure_error(
        self, error: Exception, *, execution_uncertain: bool
    ) -> None:
        self.record_failure(
            {
                "stop_reason": "runtime_failure",
                "error": f"{type(error).__name__}: {error}",
                "execution_uncertain": execution_uncertain,
            }
        )

    def capture(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        raise NotImplementedError

    def capture_all(
        self,
    ) -> dict[str, tuple[np.ndarray, np.ndarray | None, dict[str, Any]]]:
        return {camera: self.capture(camera) for camera in self.cameras}

    def annotate(
        self,
        image: np.ndarray,
        calibration: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Return a new array for overlays, or share the raw segmentation frame."""
        return image
