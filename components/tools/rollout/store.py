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

"""Thread-safe in-memory RGB-D step history and packed mask registry."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from components.tools.rollout.frame import RGBDFrame, display_shape
from rpent.tools.observation import CameraMetadata
from rpent.tools.toolkit import ToolCancelled

if TYPE_CHECKING:
    from rpent.session import EnvState, StepRecord

__all__ = ["ObservationStore", "StepSnapshot", "view_image_pairs"]


def view_image_pairs(
    images: Sequence[bytes],
    summaries: Sequence[Mapping[str, Any]],
    *,
    step: int,
) -> list[tuple[bytes, CameraMetadata]]:
    """Pair collected PNG views with structured :class:`CameraMetadata`."""
    pairs: list[tuple[bytes, CameraMetadata]] = []
    for raw, summary in zip(images, summaries, strict=True):
        size = summary.get("size")
        shape = (
            (int(size[0]), int(size[1]))
            if isinstance(size, Sequence) and len(size) == 2
            else None
        )
        pairs.append(
            (
                raw,
                CameraMetadata(
                    camera=str(summary["camera"]),
                    step=step,
                    image_shape=shape,
                ),
            )
        )
    return pairs


RawCapture = tuple[np.ndarray, np.ndarray | None, dict[str, Any]]


@dataclass
class StepSnapshot:
    """Measured step state and any captured camera views."""

    state: dict[str, Any]
    terminated: bool
    truncated: bool
    frame_version: int
    cameras: dict[str, RGBDFrame] = field(default_factory=dict)


class ObservationStore:
    """Store step snapshots, lazy/eager RGB-D frames, and bit-packed masks in memory.

    Optionally persists annotated PNG frames and step records to an
    :class:`~rpent.session.EnvState` when ``record_artifacts`` is enabled.
    """

    def __init__(
        self,
        *,
        cameras: tuple[str, ...],
        capture: Callable[[str], RawCapture],
        capture_all: Callable[[], dict[str, RawCapture]] | None = None,
        annotate: Callable[
            [np.ndarray, dict[str, Any], dict[str, Any] | None], np.ndarray
        ]
        | None = None,
        state: EnvState | None = None,
        record_artifacts: bool = False,
        capture_every_step: bool = False,
        display_size: int | None = None,
        keep_raw_png: bool = False,
        refresh_after_capture: Callable[
            [dict[str, Any]], tuple[dict[str, Any], bool, bool] | None
        ]
        | None = None,
        on_capture_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.cameras = tuple(cameras)
        self._capture = capture
        self._capture_all = capture_all
        self._annotate = annotate
        self._state = state
        self.record_artifacts = record_artifacts and state is not None
        self.capture_every_step = capture_every_step
        self.display_size = display_size
        self.keep_raw_png = keep_raw_png
        self._refresh_after_capture = refresh_after_capture
        self._on_capture_error = on_capture_error

        self.lock = threading.RLock()
        self.frames: list[np.ndarray] = []
        self._steps: list[StepSnapshot] = []
        self._masks: dict[str, tuple[int, str, np.ndarray]] = {}
        self._mask_ids = itertools.count(1)

    @property
    def steps(self) -> list[StepSnapshot]:
        """Recorded step snapshots in chronological order."""
        return self._steps

    @property
    def latest_step(self) -> int:
        return len(self._steps) - 1

    @property
    def latest_snapshot(self) -> StepSnapshot:
        return self._steps[-1]

    def display_shape_for(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        """Return ``(height, width)`` capped to ``display_size`` when configured."""
        if self.display_size is None or max(native_shape) <= self.display_size:
            return native_shape
        return display_shape(native_shape, self.display_size)

    def _build_frame(
        self,
        raw_rgb: np.ndarray,
        world_or_depth: np.ndarray | None,
        calibration: dict[str, Any],
        state: dict[str, Any],
    ) -> RGBDFrame:
        raw = np.array(raw_rgb, dtype=np.uint8, copy=True)
        annotated_out = (
            raw if self._annotate is None else self._annotate(raw, calibration, state)
        )
        annotated = (
            raw
            if annotated_out is raw
            else np.array(annotated_out, dtype=np.uint8, copy=True)
        )
        geo = (
            None
            if world_or_depth is None
            else np.array(world_or_depth, dtype=np.float32, copy=True)
        )
        is_depth = geo is not None and geo.ndim == 2
        return RGBDFrame(
            raw,
            annotated,
            calibration=calibration,
            depth_m=geo if is_depth else None,
            world=None if is_depth else geo,
        )

    def _sync_after_capture(self, snapshot: StepSnapshot) -> None:
        if self._refresh_after_capture is None:
            return
        refreshed = self._refresh_after_capture(snapshot.state)
        if refreshed is not None:
            snapshot.state, snapshot.terminated, snapshot.truncated = refreshed

    def _capture_views(
        self,
        snapshot: StepSnapshot,
        camera: str | None = None,
    ) -> dict[str, RGBDFrame]:
        try:
            if camera is not None:
                frame = self._build_frame(*self._capture(camera), snapshot.state)
                frames = {camera: frame}
            elif self._capture_all is not None:
                rendered = self._capture_all()
                frames = {
                    name: self._build_frame(*rendered[name], snapshot.state)
                    for name in self.cameras
                }
            else:
                frames = {
                    name: self._build_frame(*self._capture(name), snapshot.state)
                    for name in self.cameras
                }
        except ToolCancelled:
            raise
        except Exception as error:
            if self._on_capture_error is not None:
                self._on_capture_error(error)
            raise
        self._sync_after_capture(snapshot)
        return frames

    def record(
        self,
        state: dict[str, Any],
        *,
        frame_version: int,
        terminated: bool,
        truncated: bool,
        env_steps: int = 0,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float | None = None,
    ) -> StepRecord | None:
        """Record one step snapshot, optionally capturing views and persisting artifacts."""
        snapshot = StepSnapshot(
            state=state,
            terminated=terminated,
            truncated=truncated,
            frame_version=frame_version,
        )
        self._steps.append(snapshot)
        if self.capture_every_step or self.record_artifacts:
            try:
                snapshot.cameras = self._capture_views(snapshot)
            except BaseException:
                self._steps.pop()
                raise
            if result is not None:
                result.update(
                    terminated=snapshot.terminated, truncated=snapshot.truncated
                )
        if len(self._steps) > 2:
            for cap in self._steps[-3].cameras.values():
                cap.release_uncompressed_rgb(keep_png=self.keep_raw_png)
        if not self.record_artifacts or self._state is None:
            return None

        captures = snapshot.cameras
        if self.cameras:
            ann = captures[self.cameras[0]].annotated_rgb
            if ann is not None:
                self.frames.append(ann)

        with self._state.record_step(
            state=snapshot.state,
            terminated=snapshot.terminated,
            truncated=snapshot.truncated,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            extras={"env_steps": env_steps},
        ) as step:
            for camera, cap in captures.items():
                if cap.annotated_rgb is not None:
                    self._state.save(f"{camera}.png", cap.annotated_rgb, step=step)
        return self._state.get(step)

    def frame_metadata(
        self, step: int, camera: str, *, current_frame_version: int
    ) -> dict[str, Any]:
        """Build frame/version metadata for a queried observation step."""
        snap = self._steps[step]
        return {
            "camera": camera,
            "step": step,
            "observation_step": step,
            "position_unit": "m",
            "capture_frame_version": snap.frame_version,
            "coordinate_step": self.latest_step,
            "frame_version": current_frame_version,
            "historical_geometry": step != self.latest_step,
        }

    def capture_at(self, camera: str, step: int) -> RGBDFrame:
        """Return the frame for ``(camera, step)``, lazily capturing on the latest step."""
        if camera not in self.cameras:
            raise ValueError(f"available cameras: {self.cameras}")
        if not 0 <= step < len(self._steps):
            raise ValueError(f"unknown step {step}")
        snapshot = self._steps[step]
        if camera not in snapshot.cameras:
            if step != self.latest_step:
                raise ValueError(
                    f"No RGB-D capture at step {step}. Use view_env on the current step."
                )
            snapshot.cameras.update(self._capture_views(snapshot, camera))
        return snapshot.cameras[camera]

    def query_view(
        self, camera: str, step: int, *, current_frame_version: int
    ) -> tuple[RGBDFrame, tuple[int, int], dict[str, Any]]:
        """Atomically resolve a frame, its displayed size, and frame metadata."""
        with self.lock:
            cap = self.capture_at(camera, step)
            displayed = self.display_shape_for(cap.shape)
            metadata = self.frame_metadata(
                step, camera, current_frame_version=current_frame_version
            )
            metadata["size"] = list(displayed)
            return cap, displayed, metadata

    def collect_views(self, camera: str) -> tuple[list[bytes], list[dict[str, Any]]]:
        """Read the latest views without replacing already published frames."""
        names = self.cameras if camera == "all" else (camera,)
        images: list[bytes] = []
        summaries: list[dict[str, Any]] = []
        with self.lock:
            snapshot = self.latest_snapshot
            if camera == "all" and not snapshot.cameras:
                snapshot.cameras.update(self._capture_views(snapshot))
            for name in names:
                cap = self.capture_at(name, self.latest_step)
                size = self.display_shape_for(cap.shape)
                images.append(cap.annotated_png(size))
                summaries.append({"camera": name, "size": list(size)})
        return images, summaries

    def register_mask(self, step: int, camera: str, mask: np.ndarray) -> str:
        """Store a bit-packed copy of ``mask`` and return its unique ``mask_id``."""
        with self.lock:
            mask_id = f"m_{step}_{camera}_{next(self._mask_ids)}"
            self._masks[mask_id] = (step, camera, np.packbits(mask))
            return mask_id

    def get_mask(self, mask_id: str) -> tuple[int, str, np.ndarray] | None:
        """Look up ``(step, camera, packed_bits)`` for ``mask_id``, if registered."""
        with self.lock:
            return self._masks.get(mask_id)
