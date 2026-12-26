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

"""Thread-safe in-memory RGB-D observation store and bit-packed mask registry."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from components.tools.rgbd.observation import GeometryObservation

__all__ = ["InMemoryObservationStore", "StoredMask"]


def _is_int(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


class _SlotResetError(LookupError):
    """Internal signal that a pinned step slot was invalidated by ``reset()``."""


@dataclass(frozen=True)
class StoredMask:
    """Unpacked read-only segmentation mask bound to its source view."""

    step: int
    camera: str
    mask: np.ndarray


@dataclass
class _StepSlot:
    step: int
    observations: dict[str, GeometryObservation] = field(default_factory=dict)
    capture: Callable[[str, int], GeometryObservation] | None = None
    in_flight: dict[str, threading.Event] = field(default_factory=dict)


class InMemoryObservationStore:
    """In-memory ``ObservationProvider`` with RGB window compaction and bit-packed masks.

    Stores recorded :class:`GeometryObservation` snapshots in memory without
    writing to disk. Supports both eager observations and lazy per-camera
    capture on the latest step, releases uncompressed RGB arrays older than
    ``keep_rgb_steps`` while preserving compact depth and optional PNG bytes,
    and stores segmentation masks with ``numpy.packbits``.

    When ``cameras`` is ``None``, any nonempty camera name is accepted and
    :meth:`additional_observations` yields only views already captured for that
    step; configure ``cameras`` to allow multi-view lazy capture on the latest
    step.
    """

    def __init__(
        self,
        *,
        cameras: Sequence[str] | None = None,
        keep_rgb_steps: int | None = 2,
        keep_png: bool = True,
    ) -> None:
        if cameras is not None:
            if isinstance(cameras, (str, bytes)):
                raise ValueError(
                    f"cameras must be a sequence of camera names, not {type(cameras).__name__}"
                )
            camera_tuple = tuple(cameras)
            if (
                not camera_tuple
                or any(
                    not isinstance(name, str) or not name.strip()
                    for name in camera_tuple
                )
                or len(set(camera_tuple)) != len(camera_tuple)
            ):
                raise ValueError(
                    f"cameras must be a nonempty sequence of distinct names, got {cameras!r}"
                )
            self._cameras: tuple[str, ...] | None = camera_tuple
        else:
            self._cameras = None
        if keep_rgb_steps is not None and (
            not _is_int(keep_rgb_steps) or keep_rgb_steps < 1
        ):
            raise ValueError(
                f"keep_rgb_steps must be None or a positive int, got {keep_rgb_steps!r}"
            )
        self._keep_rgb_steps = None if keep_rgb_steps is None else int(keep_rgb_steps)
        self._keep_png = bool(keep_png)
        self._lock = threading.RLock()
        self._steps: list[_StepSlot] = []
        self._masks: dict[str, tuple[int, str, tuple[int, int], np.ndarray]] = {}
        self._mask_ids = itertools.count(1)

    @property
    def cameras(self) -> tuple[str, ...] | None:
        """Configured camera names in order, or ``None`` if unconstrained."""
        return self._cameras

    @property
    def step_count(self) -> int:
        """Number of recorded steps currently held in memory."""
        with self._lock:
            return len(self._steps)

    @property
    def latest_step(self) -> int:
        """Index of the most recently recorded step."""
        with self._lock:
            if not self._steps:
                raise LookupError("no observations have been recorded")
            return len(self._steps) - 1

    def record_step(
        self,
        observations: Mapping[str, GeometryObservation] | None = None,
        *,
        capture: Callable[[str, int], GeometryObservation] | None = None,
    ) -> int:
        """Append one step of eager observations and/or a lazy capture callback.

        Returns the newly assigned step index. Uncompressed RGB arrays outside
        the ``keep_rgb_steps`` sliding window are compacted atomically before
        the new step is committed.
        """
        if capture is not None and not callable(capture):
            raise TypeError(
                f"capture must be callable or None, got {type(capture).__name__}"
            )
        with self._lock:
            step_idx = len(self._steps)
            validated: dict[str, GeometryObservation] = {}
            if observations is not None:
                for camera, obs in observations.items():
                    self._validate_camera_name(camera)
                    self._validate_observation(obs, camera=camera, step=step_idx)
                    validated[camera] = obs
            if not validated and capture is None:
                raise ValueError(
                    "record_step requires at least one observation or a capture callback"
                )
            old_slot: _StepSlot | None = None
            compacted: dict[str, GeometryObservation] | None = None
            if (
                self._keep_rgb_steps is not None
                and len(self._steps) >= self._keep_rgb_steps
            ):
                old_slot = self._steps[-self._keep_rgb_steps]
                compacted = {
                    cam: obs.compact_rgb(keep_png=self._keep_png)
                    for cam, obs in old_slot.observations.items()
                }
            if old_slot is not None and compacted is not None:
                old_slot.observations = compacted
            if self._steps:
                # Historical steps can no longer be lazily rendered from the live env.
                self._steps[-1].capture = None
            self._steps.append(
                _StepSlot(step=step_idx, observations=validated, capture=capture)
            )
            return step_idx

    def get_observation(self, *, camera: str, step: int = -1) -> GeometryObservation:
        """Return the observation for ``(camera, step)``, resolving ``step=-1`` to latest."""
        if not _is_int(step) or step < -1:
            raise ValueError(f"step must be -1 or a nonnegative int, got {step!r}")
        step_i = int(step)
        self._validate_camera_name(camera)
        with self._lock:
            if not self._steps:
                raise LookupError("no observations have been recorded")
            resolved = len(self._steps) - 1 if step_i == -1 else step_i
            if not 0 <= resolved < len(self._steps):
                raise LookupError(
                    f"step {step_i} is not recorded (available: 0..{len(self._steps) - 1})"
                )
            slot = self._steps[resolved]
        return self._get_from_slot(slot, camera)

    def _get_from_slot(self, slot: _StepSlot, camera: str) -> GeometryObservation:
        """Resolve ``camera`` from a pinned ``_StepSlot`` with single-flight lazy capture."""
        resolved = slot.step
        while True:
            wait_event: threading.Event | None = None
            capture_fn: Callable[[str, int], GeometryObservation] | None = None
            with self._lock:
                if not (
                    0 <= resolved < len(self._steps) and self._steps[resolved] is slot
                ):
                    raise _SlotResetError(
                        f"step {resolved} is no longer valid after store reset"
                    )
                if camera in slot.observations:
                    return slot.observations[camera]
                if camera in slot.in_flight:
                    wait_event = slot.in_flight[camera]
                elif resolved == len(self._steps) - 1 and slot.capture is not None:
                    capture_fn = slot.capture
                    slot.in_flight[camera] = threading.Event()
                else:
                    raise LookupError(
                        f"camera {camera!r} was not captured at step {resolved}"
                    )
            if wait_event is not None:
                wait_event.wait()
                continue
            assert capture_fn is not None
            try:
                obs = capture_fn(camera, resolved)
                self._validate_observation(obs, camera=camera, step=resolved)
            except BaseException:
                with self._lock:
                    done = slot.in_flight.pop(camera, None)
                    if done is not None:
                        done.set()
                raise
            with self._lock:
                done = slot.in_flight.pop(camera, None)
                try:
                    if resolved < len(self._steps) and self._steps[resolved] is slot:
                        if (
                            self._keep_rgb_steps is not None
                            and resolved < len(self._steps) - self._keep_rgb_steps
                        ):
                            obs = obs.compact_rgb(keep_png=self._keep_png)
                        slot.observations[camera] = obs
                finally:
                    if done is not None:
                        done.set()
            return obs

    def additional_observations(
        self, primary: GeometryObservation
    ) -> Iterator[GeometryObservation]:
        """Yield other available views from the same step in camera order.

        When ``cameras`` was configured, uncaptured views on the latest step
        are captured lazily; when ``cameras`` is ``None``, only already-stored
        views from ``primary.step`` are yielded.
        """
        with self._lock:
            if not 0 <= primary.step < len(self._steps):
                return
            slot = self._steps[primary.step]
            recorded_primary = slot.observations.get(primary.camera)
            if (
                recorded_primary is None
                or recorded_primary.world_frame_id != primary.world_frame_id
            ):
                return
            is_latest_lazy = (
                primary.step == len(self._steps) - 1 and slot.capture is not None
            )
            if self._cameras is not None:
                candidates = [
                    (cam, cam not in slot.observations)
                    for cam in self._cameras
                    if cam != primary.camera
                    and (is_latest_lazy or cam in slot.observations)
                ]
            else:
                candidates = [
                    (cam, False) for cam in slot.observations if cam != primary.camera
                ]
        for cam, lazy_only in candidates:
            try:
                yield self._get_from_slot(slot, cam)
            except _SlotResetError:
                return
            except LookupError:
                if not lazy_only:
                    raise

    def register_mask(self, *, step: int, camera: str, mask: np.ndarray) -> str:
        """Store a bit-packed copy of ``mask`` for a captured view and return its ID."""
        if not _is_int(step) or step < 0:
            raise ValueError(f"step must be a nonnegative int, got {step!r}")
        step_i = int(step)
        self._validate_camera_name(camera)
        with self._lock:
            if not 0 <= step_i < len(self._steps):
                raise LookupError(f"step {step_i} is not recorded")
            slot = self._steps[step_i]
            if camera not in slot.observations:
                raise LookupError(
                    f"camera {camera!r} was not captured at step {step_i}"
                )
            obs = slot.observations[camera]
            arr = np.asarray(mask)
            if arr.dtype != np.bool_ or arr.shape != obs.image_shape:
                raise ValueError(
                    f"mask must be a boolean array with shape {obs.image_shape}, "
                    f"got dtype={arr.dtype} shape={arr.shape}"
                )
            packed = np.packbits(arr.ravel())
            packed.setflags(write=False)
            mask_id = f"m_{step_i}_{camera}_{next(self._mask_ids)}"
            self._masks[mask_id] = (step_i, camera, obs.image_shape, packed)
            return mask_id

    def get_mask(self, mask_id: str) -> StoredMask | None:
        """Unpack and return a previously registered mask, or ``None`` if unknown."""
        with self._lock:
            entry = self._masks.get(mask_id)
        if entry is None:
            return None
        step, camera, shape, packed = entry
        unpacked = (
            np.unpackbits(packed, count=shape[0] * shape[1]).view(bool).reshape(shape)
        )
        unpacked.setflags(write=False)
        return StoredMask(step=step, camera=camera, mask=unpacked)

    def reset(self) -> None:
        """Discard all recorded steps and masks so the store can be reused."""
        with self._lock:
            self._steps.clear()
            self._masks.clear()
            self._mask_ids = itertools.count(1)

    def _validate_camera_name(self, camera: str) -> None:
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError(f"camera must be a nonempty string, got {camera!r}")
        if self._cameras is not None and camera not in self._cameras:
            raise ValueError(
                f"unknown camera {camera!r}; expected one of {self._cameras}"
            )

    @staticmethod
    def _validate_observation(obs: Any, *, camera: str, step: int) -> None:
        if not isinstance(obs, GeometryObservation):
            raise ValueError(
                f"expected GeometryObservation for camera={camera!r}, "
                f"got {type(obs).__name__}"
            )
        if obs.camera != camera or obs.step != step:
            raise ValueError(
                f"observation mismatch: expected camera={camera!r} step={step}, "
                f"got camera={obs.camera!r} step={obs.step}"
            )
