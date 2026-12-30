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

"""Embodied observation, snapshot, and snapshot-store protocols."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rpent.tools.robot.frame import CalibratedFrame

__all__ = [
    "CalibratedFrame",
    "Closable",
    "ObservationProvider",
    "ObservationSource",
    "RobotSnapshot",
    "SnapshotStore",
    "StoredMask",
]


@runtime_checkable
class Closable(Protocol):
    """Optional lifecycle teardown hook implemented by resource-owning adapters."""

    def close(self) -> None:
        """Release adapter-owned resources idempotently."""
        ...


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
