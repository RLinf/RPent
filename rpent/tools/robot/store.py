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

"""Disk-backed and in-memory observation stores implementing ``SnapshotStore``."""

from __future__ import annotations

import itertools
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.tools.robot.capabilities import CalibratedFrame, RobotSnapshot, StoredMask

if TYPE_CHECKING:
    from rpent.session import EnvState

__all__ = ["DiskSnapshotStore", "InMemoryObservationStore", "StoredMask"]

_RESERVED_SNAPSHOT_KEYS = frozenset({"step", "terminated", "truncated", "success"})


def _is_int(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


class _SlotResetError(LookupError):
    """Internal signal that a pinned step slot was invalidated by ``reset()``."""


@dataclass
class _StepSlot:
    step: int
    observations: dict[str, CalibratedFrame] = field(default_factory=dict)
    snapshot_meta: (
        tuple[Mapping[str, Any], bool, bool, bool, Mapping[str, Any]] | None
    ) = None
    capture: Callable[[str, int], CalibratedFrame] | None = None
    in_flight: dict[str, threading.Event] = field(default_factory=dict)


class InMemoryObservationStore:
    """In-memory ``SnapshotStore`` & ``ObservationProvider`` with RGB window compaction.

    Stores recorded :class:`CalibratedFrame` / :class:`RobotSnapshot` steps in
    memory without writing to disk. Supports both eager observations and lazy
    per-camera capture on the latest step, releases uncompressed RGB arrays
    older than ``keep_rgb_steps`` while preserving compact depth and optional
    PNG bytes, and stores segmentation masks with ``numpy.packbits``.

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

    def latest_step_index(self) -> int | None:
        """Return the latest recorded step index, or ``None`` when empty."""
        with self._lock:
            return len(self._steps) - 1 if self._steps else None

    def record(
        self,
        snapshot: RobotSnapshot,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
        lazy_capture: Callable[[str, int], CalibratedFrame] | None = None,
    ) -> int:
        """Record a :class:`RobotSnapshot` in memory and return its assigned step index."""
        del command, result, elapsed_s
        with self._lock:
            step_idx = len(self._steps)
            rebound = {
                cam: frame if frame.step == step_idx else frame.with_step(step_idx)
                for cam, frame in snapshot.frames.items()
            }
            if rebound or lazy_capture is not None:
                assigned = self.record_step(rebound or None, capture=lazy_capture)
            else:
                if (
                    self._keep_rgb_steps is not None
                    and len(self._steps) >= self._keep_rgb_steps
                ):
                    old_slot = self._steps[-self._keep_rgb_steps]
                    old_slot.observations = {
                        cam: obs.compact_rgb(keep_png=self._keep_png)
                        for cam, obs in old_slot.observations.items()
                    }
                if self._steps:
                    self._steps[-1].capture = None
                assigned = step_idx
                self._steps.append(_StepSlot(step=assigned))
            self._steps[assigned].snapshot_meta = (
                dict(snapshot.proprio),
                snapshot.terminated,
                snapshot.truncated,
                snapshot.success,
                dict(snapshot.extras),
            )
            return assigned

    def get_snapshot(self, step: int = -1) -> RobotSnapshot:
        """Return the recorded :class:`RobotSnapshot` at ``step`` (``-1`` = latest)."""
        if not _is_int(step) or step < -1:
            raise ValueError(f"step must be -1 or a nonnegative int, got {step!r}")
        step_i = int(step)
        with self._lock:
            if not self._steps:
                raise LookupError("no observations have been recorded")
            resolved = len(self._steps) - 1 if step_i == -1 else step_i
            if not 0 <= resolved < len(self._steps):
                raise LookupError(
                    f"step {step_i} is not recorded (available: 0..{len(self._steps) - 1})"
                )
            slot = self._steps[resolved]
            frames = dict(slot.observations)
            meta = slot.snapshot_meta
        if meta is None:
            return RobotSnapshot(step=resolved, proprio={}, frames=frames)
        proprio, terminated, truncated, success, extras = meta
        return RobotSnapshot(
            step=resolved,
            proprio=dict(proprio),
            frames=frames,
            terminated=terminated,
            truncated=truncated,
            success=success,
            extras=dict(extras),
        )

    def record_step(
        self,
        observations: Mapping[str, CalibratedFrame] | None = None,
        *,
        capture: Callable[[str, int], CalibratedFrame] | None = None,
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
            validated: dict[str, CalibratedFrame] = {}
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
            compacted: dict[str, CalibratedFrame] | None = None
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

    def get_observation(self, *, camera: str, step: int = -1) -> CalibratedFrame:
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

    def _get_from_slot(self, slot: _StepSlot, camera: str) -> CalibratedFrame:
        """Resolve ``camera`` from a pinned ``_StepSlot`` with single-flight lazy capture."""
        resolved = slot.step
        while True:
            wait_event: threading.Event | None = None
            capture_fn: Callable[[str, int], CalibratedFrame] | None = None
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
        self, primary: CalibratedFrame
    ) -> Iterator[CalibratedFrame]:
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
        if not isinstance(obs, CalibratedFrame):
            raise ValueError(
                f"expected CalibratedFrame for camera={camera!r}, "
                f"got {type(obs).__name__}"
            )
        if obs.camera != camera or obs.step != step:
            raise ValueError(
                f"observation mismatch: expected camera={camera!r} step={step}, "
                f"got camera={obs.camera!r} step={obs.step}"
            )


@dataclass(frozen=True)
class _DiskStepMeta:
    """Lightweight per-step metadata kept in memory after heavy frames evict to disk."""

    step: int
    proprio: Mapping[str, Any]
    terminated: bool
    truncated: bool
    success: bool
    extras: Mapping[str, Any]
    cameras: tuple[str, ...]
    frame_refs: Mapping[str, Mapping[str, str]]
    frame_meta: Mapping[str, Mapping[str, Any]]


class DiskSnapshotStore:
    """Persist :class:`RobotSnapshot` steps to :class:`EnvState` with bounded RAM caching.

    Implements :class:`SnapshotStore`, :class:`ObservationProvider`, and
    ``MultiViewObservationProvider``. Writes pre-encoded PNG bytes once to
    ``EnvState`` (avoiding double PNG encoding), strips hidden oracle ``success``
    from model-facing ``EnvState`` blobs, bounds in-RAM depth/PNG retention via
    ``max_cached_steps`` with transparent disk reload, and supports bit-packed
    mask registration matching :class:`InMemoryObservationStore`.
    """

    def __init__(
        self,
        env_state: EnvState,
        *,
        cameras: Sequence[str] | None = None,
        keep_rgb_steps: int | None = 2,
        max_cached_steps: int | None = 8,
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
        if max_cached_steps is not None and (
            not _is_int(max_cached_steps) or max_cached_steps < 1
        ):
            raise ValueError(
                f"max_cached_steps must be None or a positive int, got {max_cached_steps!r}"
            )
        self._env_state = env_state
        self._keep_rgb_steps = None if keep_rgb_steps is None else int(keep_rgb_steps)
        self._max_cached_steps = (
            None if max_cached_steps is None else int(max_cached_steps)
        )
        self._keep_png = bool(keep_png)
        self._lock = threading.RLock()
        self._step_meta: dict[int, _DiskStepMeta] = {}
        self._frame_cache: OrderedDict[int, dict[str, CalibratedFrame]] = OrderedDict()
        self._order: list[int] = []
        self._masks: dict[str, tuple[int, str, tuple[int, int], np.ndarray]] = {}
        self._mask_ids = itertools.count(1)

    @property
    def cached_step_count(self) -> int:
        """Number of steps whose full frames are currently resident in RAM."""
        with self._lock:
            return len(self._frame_cache)

    def latest_step_index(self) -> int | None:
        """Return the latest recorded step index cached in this store, or ``None``."""
        with self._lock:
            return self._order[-1] if self._order else None

    def _compact_leaving_step_locked(self) -> None:
        if self._keep_rgb_steps is not None and len(self._order) > self._keep_rgb_steps:
            step_key = self._order[-self._keep_rgb_steps - 1]
            cached = self._frame_cache.get(step_key)
            if cached is not None:
                if self._keep_png:
                    self._frame_cache[step_key] = {
                        cam: frame.compact_rgb(keep_png=True)
                        for cam, frame in cached.items()
                    }
                else:
                    # Evict from RAM so future reads hydrate PNG bytes cleanly from EnvState.
                    self._frame_cache.pop(step_key, None)
        if self._max_cached_steps is not None:
            while len(self._frame_cache) > self._max_cached_steps:
                self._frame_cache.popitem(last=False)

    def _load_frame_from_disk(
        self, meta: _DiskStepMeta, camera: str
    ) -> CalibratedFrame:
        refs = meta.frame_refs[camera]
        cam_info = dict(meta.frame_meta.get(camera, {}))
        if "camera_meta" in refs:
            loaded_meta = self._env_state.load(refs["camera_meta"], step=meta.step)
            if isinstance(loaded_meta, Mapping):
                cam_info.update(loaded_meta)
        raw_png = self._env_state.load_bytes(refs["rgb"], step=meta.step)
        depth_m = (
            self._env_state.load(refs["depth"], step=meta.step)
            if "depth" in refs
            else None
        )
        world_xyz = (
            self._env_state.load(refs["world_xyz"], step=meta.step)
            if "world_xyz" in refs
            else None
        )
        valid_mask = (
            self._env_state.load(refs["valid_mask"], step=meta.step)
            if "valid_mask" in refs
            else None
        )
        intrinsics = (
            np.asarray(cam_info["intrinsics"], dtype=np.float64)
            if cam_info.get("intrinsics") is not None
            else None
        )
        camera_to_world = (
            np.asarray(cam_info["camera_to_world"], dtype=np.float64)
            if cam_info.get("camera_to_world") is not None
            else None
        )
        up_direction = (
            np.asarray(cam_info["up_direction"], dtype=np.float64)
            if cam_info.get("up_direction") is not None
            else None
        )
        return CalibratedFrame.from_png(
            camera=camera,
            step=meta.step,
            world_frame_id=str(cam_info.get("world_frame_id") or "world"),
            png_bytes=raw_png,
            world_xyz=world_xyz,
            depth_m=depth_m,
            intrinsics=intrinsics,
            camera_to_world=camera_to_world,
            up_direction=up_direction,
            valid_mask=valid_mask,
            source_refs=refs,
            camera_axes=str(cam_info.get("camera_axes") or "opencv"),  # type: ignore[arg-type]
            role=cam_info.get("role"),
            is_primary=bool(cam_info.get("is_primary", False)),
            require_3d=bool(cam_info.get("has_3d", True)),
        )

    def _frames_for_step_locked(self, step_idx: int) -> dict[str, CalibratedFrame]:
        cached = self._frame_cache.get(step_idx)
        if cached is not None:
            self._frame_cache.move_to_end(step_idx)
            return cached
        meta = self._step_meta[step_idx]
        reloaded = {cam: self._load_frame_from_disk(meta, cam) for cam in meta.cameras}
        if self._max_cached_steps is not None:
            self._frame_cache[step_idx] = reloaded
            while len(self._frame_cache) > self._max_cached_steps:
                self._frame_cache.popitem(last=False)
        return reloaded

    def record(
        self,
        snapshot: RobotSnapshot,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float = 0.0,
        lazy_capture: Callable[[str, int], CalibratedFrame] | None = None,
    ) -> int:
        """Persist ``snapshot`` to ``EnvState`` and cache its frames keyed by ``step_idx``."""
        if lazy_capture is not None:
            raise NotImplementedError(
                "DiskSnapshotStore persists frames eagerly; pass frames on "
                "RobotSnapshot or use InMemoryObservationStore for lazy_capture"
            )
        with self._lock:
            for camera, frame in snapshot.frames.items():
                if self._cameras is not None and camera not in self._cameras:
                    raise ValueError(
                        f"camera {camera!r} is not configured; expected one of {self._cameras}"
                    )
                if frame.camera != camera:
                    raise ValueError(
                        f"observation mismatch: expected camera={camera!r}, "
                        f"got camera={frame.camera!r}"
                    )
            # Never persist oracle ``success`` or let extras clobber reserved status fields.
            safe_extras = {
                k: v
                for k, v in snapshot.extras.items()
                if k not in _RESERVED_SNAPSHOT_KEYS
            }
            safe_proprio = {
                k: v
                for k, v in snapshot.proprio.items()
                if k not in _RESERVED_SNAPSHOT_KEYS
            }
            state_blob: dict[str, Any] = {
                **safe_proprio,
                **safe_extras,
                "terminated": snapshot.terminated,
                "truncated": snapshot.truncated,
            }
            frame_refs: dict[str, dict[str, str]] = {}
            frame_meta: dict[str, dict[str, Any]] = {}
            with self._env_state.record_step(
                state=state_blob,
                terminated=snapshot.terminated,
                truncated=snapshot.truncated,
                command=command,
                result=result,
                elapsed_s=elapsed_s,
                extras=safe_extras,
            ) as step_idx:

                def _save_required(name: str, payload: Any) -> str:
                    saved = self._env_state.save(name, payload, step=step_idx)
                    if saved is None:
                        raise OSError(
                            f"Failed to persist required artifact {name!r} for step {step_idx}"
                        )
                    return saved

                rebound_frames: dict[str, CalibratedFrame] = {}
                for camera, frame in snapshot.frames.items():
                    refs: dict[str, str] = {}
                    rgb_name = f"{camera}.png"
                    # Encode PNG once and reuse cached bytes for both disk and ToolResult.
                    refs["rgb"] = _save_required(rgb_name, frame.png_bytes())
                    if frame.depth_m is not None:
                        depth_name = f"{camera}_depth.npy"
                        refs["depth"] = _save_required(depth_name, frame.depth_m)
                    if frame.has_3d and (
                        frame._explicit_world_xyz
                        or frame.depth_m is None
                        or frame.intrinsics is None
                        or frame.camera_to_world is None
                    ):
                        world_name = f"{camera}_world_xyz.npy"
                        refs["world_xyz"] = _save_required(world_name, frame.world_xyz)
                    if frame.has_3d and not bool(frame.valid_mask.all()):
                        mask_name = f"{camera}_valid_mask.npz"
                        refs["valid_mask"] = _save_required(mask_name, frame.valid_mask)
                    meta_doc: dict[str, Any] = {
                        "camera": camera,
                        "world_frame_id": frame.world_frame_id,
                        "image_shape": list(frame.image_shape),
                        "camera_axes": "opencv",
                        "role": frame.role,
                        "is_primary": frame.is_primary,
                        "has_3d": frame.has_3d,
                    }
                    if frame.intrinsics is not None:
                        meta_doc["intrinsics"] = frame.intrinsics.tolist()
                    if frame.camera_to_world is not None:
                        meta_doc["camera_to_world"] = frame.camera_to_world.tolist()
                    if frame.up_direction is not None:
                        meta_doc["up_direction"] = frame.up_direction.tolist()
                    if (
                        frame.intrinsics is not None
                        or frame.camera_to_world is not None
                        or frame.up_direction is not None
                    ):
                        meta_name = f"{camera}_camera.json"
                        refs["camera_meta"] = _save_required(meta_name, meta_doc)
                    frame_refs[camera] = refs
                    frame_meta[camera] = meta_doc
                    rebound_frames[camera] = frame.with_step(step_idx, source_refs=refs)

            self._step_meta[step_idx] = _DiskStepMeta(
                step=step_idx,
                proprio=dict(safe_proprio),
                terminated=snapshot.terminated,
                truncated=snapshot.truncated,
                success=snapshot.success,
                extras=dict(safe_extras),
                cameras=tuple(rebound_frames),
                frame_refs=frame_refs,
                frame_meta=frame_meta,
            )
            self._frame_cache[step_idx] = rebound_frames
            self._order.append(step_idx)
            self._compact_leaving_step_locked()
            return step_idx

    def _resolve_step_locked(self, step: int) -> int:
        if not _is_int(step) or step < -1:
            raise ValueError(f"Expected -1 or a recorded step, got {step!r}.")
        resolved = int(step)
        if resolved == -1:
            latest = self.latest_step_index()
            if latest is None:
                raise LookupError("no observations have been recorded")
            resolved = latest
        if resolved not in self._step_meta:
            raise LookupError(f"step {resolved} is not recorded in DiskSnapshotStore")
        return resolved

    def get_snapshot(self, step: int = -1) -> RobotSnapshot:
        """Return the recorded :class:`RobotSnapshot` at ``step`` (``-1`` = latest)."""
        with self._lock:
            resolved = self._resolve_step_locked(step)
            meta = self._step_meta[resolved]
            frames = dict(self._frames_for_step_locked(resolved))
        return RobotSnapshot(
            step=meta.step,
            proprio=dict(meta.proprio),
            frames=frames,
            terminated=meta.terminated,
            truncated=meta.truncated,
            success=meta.success,
            extras=dict(meta.extras),
        )

    def get_observation(self, *, camera: str, step: int = -1) -> CalibratedFrame:
        """Return one recorded :class:`CalibratedFrame` by ``(camera, step)``."""
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError(f"camera must be a nonempty string, got {camera!r}")
        if self._cameras is not None and camera not in self._cameras:
            raise ValueError(
                f"unknown camera {camera!r}; expected one of {self._cameras}"
            )
        with self._lock:
            resolved = self._resolve_step_locked(step)
            meta = self._step_meta[resolved]
            if camera not in meta.cameras:
                raise LookupError(f"camera {camera!r} not recorded at step {resolved}")
            cached = self._frame_cache.get(resolved)
            if cached is not None and camera in cached:
                self._frame_cache.move_to_end(resolved)
                return cached[camera]
            return self._load_frame_from_disk(meta, camera)

    def additional_observations(
        self, primary: CalibratedFrame
    ) -> Iterator[CalibratedFrame]:
        """Yield other available views from the same pinned step in camera order."""
        with self._lock:
            meta = self._step_meta.get(primary.step)
            if meta is None or primary.camera not in meta.cameras:
                return
            primary_meta = meta.frame_meta.get(primary.camera, {})
            if primary_meta.get("world_frame_id") != primary.world_frame_id:
                return
            ordered = self._cameras if self._cameras is not None else meta.cameras
            other_cams = [
                cam for cam in ordered if cam != primary.camera and cam in meta.cameras
            ]
        for cam in other_cams:
            with self._lock:
                # Stop cleanly if reset() invalidated or replaced the pinned episode step.
                if self._step_meta.get(primary.step) is not meta:
                    return
                cached = self._frame_cache.get(primary.step)
                if cached is not None and cam in cached:
                    self._frame_cache.move_to_end(primary.step)
                    frame = cached[cam]
                else:
                    frame = self._load_frame_from_disk(meta, cam)
            yield frame

    def register_mask(self, *, step: int, camera: str, mask: np.ndarray) -> str:
        """Store a bit-packed copy of ``mask`` for a captured view and return its ID."""
        if not _is_int(step) or step < 0:
            raise ValueError(f"step must be a nonnegative int, got {step!r}")
        step_i = int(step)
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError(f"camera must be a nonempty string, got {camera!r}")
        if self._cameras is not None and camera not in self._cameras:
            raise ValueError(
                f"unknown camera {camera!r}; expected one of {self._cameras}"
            )
        with self._lock:
            meta = self._step_meta.get(step_i)
            if meta is None:
                raise LookupError(f"step {step_i} is not recorded")
            if camera not in meta.cameras:
                raise LookupError(
                    f"camera {camera!r} was not captured at step {step_i}"
                )
            raw_shape = meta.frame_meta[camera]["image_shape"]
            shape = (int(raw_shape[0]), int(raw_shape[1]))
            arr = np.asarray(mask)
            if arr.dtype != np.bool_ or arr.shape != shape:
                raise ValueError(
                    f"mask must be a boolean array with shape {shape}, "
                    f"got dtype={arr.dtype} shape={arr.shape}"
                )
            packed = np.packbits(arr.ravel())
            packed.setflags(write=False)
            mask_id = f"m_{step_i}_{camera}_{next(self._mask_ids)}"
            self._masks[mask_id] = (step_i, camera, shape, packed)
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
        """Clear cached frames, masks, and legacy ``EnvState`` step trace."""
        with self._lock:
            self._env_state.reset()
            self._step_meta.clear()
            self._frame_cache.clear()
            self._order.clear()
            self._masks.clear()
            self._mask_ids = itertools.count(1)
