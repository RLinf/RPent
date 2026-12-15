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

"""Shared RGB-D observation store and perception tools for all RL simulators."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import Field

from components.tools.r1 import geometry
from components.tools.r1.geometry import encode_png
from rpent.tools import ToolResult, tool
from rpent.utils.projection import (
    back_project_pixels,
    map_box,
    map_pixel,
    valid_depth,
    world_from_depth,
)

if TYPE_CHECKING:
    from rpent.session import EnvState, StepRecord

Pixel = Annotated[list[int], Field(min_length=2, max_length=2)]
Step = Annotated[int, Field(ge=0)]
MIN_REGION_POINTS = 8


@dataclass
class CameraCapture:
    """In-memory RGB-D capture with compact 2D metric depth & lazy PNG encoding.

    Supports either compact 2D ``depth_m`` (back-projecting only queried pixels via
    ``back_project_pixels``) or legacy 3D ``world`` point maps.
    """

    raw_rgb: np.ndarray | None
    annotated_rgb: np.ndarray | None
    world: np.ndarray | None = None
    calibration: dict[str, Any] = field(default_factory=dict)
    depth_m: np.ndarray | None = None
    shape: tuple[int, int] = field(init=False, default=(0, 0))
    _raw_png: bytes | None = field(init=False, default=None)
    _annotated_png: bytes | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        for frame in (self.annotated_rgb, self.raw_rgb, self.depth_m, self.world):
            if frame is not None:
                self.shape = frame.shape[:2]
                break

    @property
    def depth_shape(self) -> tuple[int, int]:
        depth = self.depth_m if self.depth_m is not None else self.world
        return depth.shape[:2] if depth is not None else (0, 0)

    def materialize_world(self) -> np.ndarray:
        """Return dense ``(H, W, 3)`` world coordinates (materializing lazily if needed)."""
        if self.world is not None:
            return self.world
        if self.depth_m is None:
            raise ValueError("CameraCapture has neither depth_m nor world point map")
        return world_from_depth(self.depth_m, self.calibration, dtype=np.float32)

    def sample_pixel(self, row: int, col: int) -> np.ndarray:
        if self.depth_m is not None:
            return back_project_pixels(
                self.depth_m,
                np.array([row], dtype=np.intp),
                np.array([col], dtype=np.intp),
                self.calibration,
            )[0]
        assert self.world is not None
        return self.world[row, col]

    def sample_box(self, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        if self.depth_m is not None:
            sub = self.depth_m[r0:r1, c0:c1]
            rr, cc = np.nonzero(valid_depth(sub))
            return back_project_pixels(self.depth_m, rr + r0, cc + c0, self.calibration)
        assert self.world is not None
        return self.world[r0:r1, c0:c1]

    def sample_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.depth_m is not None:
            rr, cc = np.nonzero(mask)
            return back_project_pixels(self.depth_m, rr, cc, self.calibration)
        assert self.world is not None
        return self.world[mask]

    def raw_png(self) -> bytes:
        if self._raw_png is None:
            if self.raw_rgb is None:
                raise RuntimeError("raw_rgb was released before PNG encoding")
            self._raw_png = encode_png(self.raw_rgb)
        return self._raw_png

    def annotated_png(self, display_shape: tuple[int, int]) -> bytes:
        if display_shape != self.shape:
            source = self.annotated_rgb
            if source is None:
                source = self._annotated_png or self.raw_png()
            return encode_png(source, size=display_shape[::-1])
        if self._annotated_png is None:
            if self.annotated_rgb is None or self.annotated_rgb is self.raw_rgb:
                return self.raw_png()
            self._annotated_png = encode_png(self.annotated_rgb)
        return self._annotated_png

    def release_uncompressed_rgb(self) -> None:
        """Keep lossless PNGs for SAM3 and annotated historical views."""
        if self.raw_rgb is not None:
            self.raw_png()
        if self.annotated_rgb is not None:
            self.annotated_png(self.shape)
        self.raw_rgb = self.annotated_rgb = None


@dataclass
class StepSnapshot:
    """Measured step state and any captured camera views."""

    state: dict[str, Any]
    terminated: bool
    truncated: bool
    frame_version: int
    cameras: dict[str, CameraCapture] = field(default_factory=dict)


class RecordedPerception:
    """Base class for all simulator adapters with lazy in-memory RGB-D queries."""

    default_image_size: int | None = 512
    merge_action_result_fields = False
    private_state_fields: tuple[str, ...] = ()
    finalize_on_exit = False
    has_depth = True
    retain_latest_view_only = False
    cameras: tuple[str, ...]
    display_size: int | None = None
    defer_unrecorded_capture = False
    native_joint_actions = False
    rgb_only_segmentation = False
    coordinates: geometry.Coordinates

    def coordinate_description(self) -> dict[str, Any]:
        """Describe the coordinate frame exposed in model feedback."""
        return self.coordinates.description()

    def episode_options(self) -> dict[str, Any]:
        """Return control options to include in prompts and rollout metadata."""
        return {}

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        check_cancelled: Callable[[], None],
        state: EnvState | None = None,
        record_artifacts: bool = False,
        max_episode_steps: int = 10000,
        segment_min_score: float = 0.2,
    ) -> None:
        self.env = env
        self._sam3 = sam3_client
        self._queries = ContextVar("r1_frame_queries", default=None)
        self._check_cancelled = check_cancelled
        self._state = state
        self.record_artifacts = record_artifacts and state is not None
        self._max_episode_steps = max_episode_steps
        self._segment_min_score = segment_min_score
        self.env_steps = 0
        self._success = False
        self.infrastructure_error: dict[str, Any] | None = None
        self.sam3_service_errors: list[dict[str, Any]] = []
        self.frames: list[np.ndarray] = []
        self._steps: list[StepSnapshot] = []
        self._masks: dict[str, tuple[int, str, np.ndarray]] = {}
        self._mask_ids = itertools.count(1)
        self._sam_calls = itertools.count(1)
        self._perception_lock = threading.RLock()

    @property
    def has_segmenter(self) -> bool:
        """Only offer segmentation when a model client is connected."""
        return self._sam3 is not None

    @property
    def latest_step(self) -> int:
        return len(self._steps) - 1

    @property
    def latest_snapshot(self) -> StepSnapshot:
        return self._steps[-1]

    @property
    def ended(self) -> bool:
        return self.native_success() or self.env_steps >= self._max_episode_steps

    @property
    def terminal_result(self) -> dict[str, Any] | None:
        """Return private terminal metrics for the episode client, never model text."""
        return None

    def native_success(self) -> bool:
        raise NotImplementedError

    def progress(self) -> float | None:
        """Optional normalized process progress score in ``[0, 1]`` (None if binary-only)."""
        return None

    def _ended_reason(self) -> str:
        return "terminated" if self.native_success() else "truncated"

    def robot_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def jaw_mm(self) -> float | dict[str, float] | None:
        """Optional measured jaw clearance, per arm for dual-arm robots."""
        return None

    def refresh_coordinates(self) -> None:
        """Refresh dynamic base/mount coordinates before an action (no-op for fixed bases)."""

    def _record_infrastructure_error(
        self, error: Exception, *, execution_uncertain: bool
    ) -> None:
        """Latch a simulator runtime failure and write ``infrastructure_error.json``."""
        self.infrastructure_error = {
            "stop_reason": "runtime_failure",
            "error": f"{type(error).__name__}: {error}",
            "execution_uncertain": execution_uncertain,
        }
        self._save_artifact(
            "infrastructure_error.json", self.infrastructure_error, step=None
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

    def _coordinates_metadata(self) -> dict[str, Any]:
        return self.coordinates.metadata()

    def _save_artifact(self, name: str, value: Any, step: int | None) -> None:
        if self.record_artifacts and self._state is not None:
            self._state.save(name, value, step=step)

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Report the native success verdict and the recorded step budget."""
        terminated = self.native_success()
        truncated = (not terminated) and bool(
            state.get("truncated", self.env_steps >= self._max_episode_steps)
        )
        return {"terminated": terminated, "truncated": truncated}

    def _build_capture(
        self,
        raw_rgb: np.ndarray,
        world_or_depth: np.ndarray | None,
        calibration: dict[str, Any],
        state: dict[str, Any],
    ) -> CameraCapture:
        raw = np.asarray(raw_rgb, dtype=np.uint8)
        annotated = np.asarray(self.annotate(raw, calibration, state), dtype=np.uint8)
        geo = (
            None
            if world_or_depth is None
            else np.asarray(world_or_depth, dtype=np.float32)
        )
        is_depth = geo is not None and geo.ndim == 2
        return CameraCapture(
            raw,
            annotated,
            calibration=calibration,
            depth_m=geo if is_depth else None,
            world=None if is_depth else geo,
        )

    def _capture_views(self, state: dict[str, Any]) -> dict[str, CameraCapture]:
        rendered = self.capture_all()
        return {
            name: self._build_capture(*rendered[name], state) for name in self.cameras
        }

    def record_observation(
        self,
        *,
        state: dict[str, Any] | None = None,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float | None = None,
    ) -> StepRecord | None:
        """Record measured state, optionally deferring RGB-D until a query."""
        if state is None:
            state = self.robot_state()
        flags = self.terminal_flags(state)
        captures = (
            {}
            if self.defer_unrecorded_capture and not self.record_artifacts
            else self._capture_views(state)
        )
        if self.retain_latest_view_only and self._steps:
            self._steps[-1].cameras.clear()
            self._masks.clear()
        self._steps.append(
            StepSnapshot(
                state=state,
                terminated=flags["terminated"],
                truncated=flags["truncated"],
                frame_version=self.frame_version,
                cameras=captures,
            )
        )
        if not self.record_artifacts or self._state is None:
            # Only the frame leaving the two-step window needs encoding.
            if len(self._steps) > 2:
                for cap in self._steps[-3].cameras.values():
                    cap.release_uncompressed_rgb()
            return None

        if self.cameras and not self.retain_latest_view_only:
            ann = captures[self.cameras[0]].annotated_rgb
            if ann is not None:
                self.frames.append(ann)

        with self._state.record_step(
            state=state,
            terminated=flags["terminated"],
            truncated=flags["truncated"],
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            extras={"env_steps": self.env_steps},
        ) as step:
            self._state.save(
                "step_coordinates.json", self._coordinates_metadata(), step=step
            )
            for camera, cap in captures.items():
                if (
                    cap.raw_rgb is not None
                    and cap.annotated_rgb is not None
                    and cap.raw_rgb is not cap.annotated_rgb
                    and not np.array_equal(cap.raw_rgb, cap.annotated_rgb)
                ):
                    self._state.save(f"{camera}_raw.png", cap.raw_rgb, step=step)
                if cap.annotated_rgb is not None:
                    self._state.save(f"{camera}.png", cap.annotated_rgb, step=step)
                if cap.depth_shape != (0, 0):
                    self._state.save(
                        f"{camera}_world.npz", cap.materialize_world(), step=step
                    )
                self._state.save(
                    f"{camera}_calibration.json", cap.calibration, step=step
                )
        return self._state.get(step)

    @property
    def frame_version(self) -> int:
        return 0 if self.native_joint_actions else self.coordinates.version

    def _surface_points(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> np.ndarray:
        native = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
        # Joint targets have no arm frame. Calibrated depth is already in world metres.
        points = native[np.isfinite(native).all(axis=1)]
        if not self.native_joint_actions:
            points = self.coordinates.points(points)
        if z_range_m is None:
            return points
        low, high = z_range_m
        return points[(low <= points[:, 2]) & (points[:, 2] <= high)]

    def _frame_metadata(self, step: int, camera: str) -> dict[str, Any]:
        snap = self._steps[step]
        return {
            "camera": camera,
            "step": step,
            "observation_step": step,
            "position_unit": "m",
            "capture_frame_version": snap.frame_version,
            "coordinate_step": self.latest_step,
            "frame_version": self.frame_version,
            "historical_geometry": step != self.latest_step,
        }

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        if self.display_size is None or max(native_shape) <= self.display_size:
            return native_shape
        return geometry.display_shape(native_shape, self.display_size)

    def _capture_at(self, camera: str, step: int) -> CameraCapture:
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
            snapshot.cameras[camera] = self._build_capture(
                *self.capture(camera), snapshot.state
            )
        return snapshot.cameras[camera]

    def _query_view(
        self, camera: str, step: int
    ) -> tuple[CameraCapture, tuple[int, int], dict[str, Any]]:
        with self._perception_lock:
            cap = self._capture_at(camera, step)
            displayed = self._display_shape(cap.shape)
            metadata = self._frame_metadata(step, camera)
            metadata["size"] = list(displayed)
            return cap, displayed, metadata

    def collect_views(self, camera: str) -> tuple[list[bytes], list[dict[str, Any]]]:
        """Read the latest views without replacing an already published camera."""
        names = self.cameras if camera == "all" else (camera,)
        images, summaries = [], []
        with self._perception_lock:
            snapshot = self.latest_snapshot
            if camera == "all" and not snapshot.cameras:
                snapshot.cameras.update(self._capture_views(snapshot.state))
            for name in names:
                cap = self._capture_at(name, self.latest_step)
                size = self._display_shape(cap.shape)
                images.append(cap.annotated_png(size))
                summaries.append({"camera": name, "size": list(size)})
        return images, summaries

    def _audit_sam(
        self,
        step: int,
        camera: str,
        query: dict[str, Any],
        *,
        result: Any = None,
        error: Exception | None = None,
    ) -> None:
        with self._perception_lock:
            if error is not None:
                self.sam3_service_errors.append(
                    {
                        "step": step,
                        "camera": camera,
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                )
            if not self.record_artifacts:
                return
            name = f"sam3_detection_{next(self._sam_calls)}"
            data: dict[str, Any] = {
                "step": step,
                "camera": camera,
                "query": query,
                "min_score": self._segment_min_score,
                "category": "service_error" if error is not None else "not_found",
                "found": False if result is None else result.found,
                "score": None if result is None else result.score,
                "box_xyxy": None if result is None else result.box,
                "reason": None if result is None else result.reason,
            }
            if error is not None:
                data["error"] = {"type": type(error).__name__, "message": str(error)}
            if result is not None and result.mask is not None:
                mask_name = f"{name}-mask.png"
                self._save_artifact(mask_name, result.mask.astype(np.uint8) * 255, step)
                data.update(mask=mask_name, mask_shape=list(result.mask.shape))
            if result is not None and result.found:
                data["category"] = "detected"
            self._save_artifact(f"{name}.json", data, step)

    @tool(readonly=True)
    def view_env(self, camera: str = "all") -> ToolResult:
        """Read the latest recorded RGB and image dimensions. Request a named camera or all. Each view uses its own height and width; use the returned step and camera for perception."""
        try:
            images, summaries = self.collect_views(camera)
        except ValueError as exc:
            return _error(str(exc))
        return ToolResult(
            data={
                **self._frame_metadata(self.latest_step, camera),
                "images": summaries,
            },
            images=images,
        )

    @contextmanager
    def group_text_queries(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> Iterator[None]:
        """Group only text queries. Native capture and result publication stay ordered."""
        groups = {}
        if callable(getattr(self._sam3, "segment_texts", None)):
            for name, args in calls:
                text = args.get("prompt")
                if (
                    name == "segment"
                    and text
                    and len(text) <= 120
                    and args.get("point") is None
                ):
                    step = args.get("step")
                    key = (
                        self.latest_step if step is None else step,
                        args.get("camera") or self.cameras[0],
                    )
                    groups.setdefault(key, {})[text] = None
        token = self._queries.set(
            {key: g for key, g in groups.items() if 2 <= len(g) <= 8}
        )
        try:
            yield
        finally:
            self._queries.reset(token)

    def _segment_frame(self, index, camera, raw_png, prompt, point):
        queries = (self._queries.get() or {}).get((index, camera), {})
        if point is not None or prompt not in queries:
            return self._sam3.segment(
                raw_png,
                text_prompt=prompt,
                point=point,
                min_score=self._segment_min_score,
            )
        if queries[prompt] is None:
            try:
                results = self._sam3.segment_texts(
                    raw_png, list(queries), min_score=self._segment_min_score
                )
                queries.update(dict(zip(queries, results, strict=True)))
            except Exception as exc:
                for key in queries:
                    queries[key] = exc
        result = queries[prompt]
        if isinstance(result, Exception):
            raise result
        return result

    @tool(readonly=True)
    def segment(
        self,
        prompt: str | None = None,
        point: Pixel | None = None,
        camera: str | None = None,
        step: Step | None = None,
    ) -> ToolResult:
        """Segment one object with SAM3 in a recorded image and measure its visible surface. Provide exactly one non-empty prompt or point, not both. Returns mask_id, box [row_min, col_min, row_max, col_max] (max exclusive), and geometry in the current result frame of the visible points: world_xyz (per-axis median), top_z_m (95th-percentile z), size_xyz_m (5th to 95th percentile extent), and axis_yaw (major xy direction in [-pi/2, pi/2), null when the surface is not elongated).

        Args:
            prompt: Non-empty text naming one visible object; omit point. Example: {"prompt":"red cup"}.
            point: One pixel [row, col] on the target in the named image; omit prompt and provide that image's step.
            camera: Named camera; defaults to the overview.
            step: Recorded observation step matching the image; required for point. Text queries default to latest when omitted.
        """
        if (prompt is None) == (point is None):
            return _error(
                "Provide exactly one non-empty prompt or one point [row,col], not both. Correct the query and try again."
            )
        if prompt is not None and not prompt.strip():
            return _error(
                "Provide a non-empty object description in prompt, or a point [row,col]."
            )
        if point is not None and step is None:
            return _error("point requires step")
        index = self.latest_step if step is None else step
        camera = self.cameras[0] if camera is None else camera
        try:
            cap, displayed, metadata = self._query_view(camera, index)
        except ValueError as exc:
            return _error(str(exc))
        if point is not None:
            if not _inside(point, displayed):
                return _error("point outside the image", **metadata)
            point = list(map_pixel(point, displayed, cap.shape))
        missing_depth = cap.depth_shape == (0, 0)
        if self.has_depth and not missing_depth and cap.depth_shape != cap.shape:
            raise ValueError("recorded image and depth dimensions differ")
        with self._perception_lock:
            raw_png = cap.raw_png()
        query = {"prompt": prompt, "point": point}
        try:
            segmentation = self._segment_frame(index, camera, raw_png, prompt, point)
        except Exception as exc:
            self._audit_sam(index, camera, query, error=exc)
            return _error(f"segmentation_failed: {exc}", **metadata)
        self._audit_sam(index, camera, query, result=segmentation)
        if not segmentation.found:
            return ToolResult(
                data={
                    **metadata,
                    "code": "not_found",
                    "message": "Try a clearer object description, a point on the object, or another camera.",
                }
            )
        mask = segmentation.mask
        if mask is None or mask.shape != cap.shape or not mask.any():
            return _error(
                "SAM3 mask dimensions differ from the selected image", **metadata
            )
        with self._perception_lock:
            mask_id = f"m_{index}_{camera}_{next(self._mask_ids)}"
            self._masks[mask_id] = (index, camera, mask)
        data = {**metadata, "mask_id": mask_id}
        native_box = (
            geometry.box_from_xyxy(segmentation.box, mask.shape)
            if segmentation.box is not None
            else geometry.box_from_mask(mask)
        )
        data["box"] = list(map_box(native_box, cap.shape, displayed))
        if not self.has_depth:
            data["geometry_unavailable"] = "RGB-only camera"
        elif missing_depth:
            data["geometry_unavailable"] = (
                "RGB-only observation"
                if self.rgb_only_segmentation
                else "missing_depth"
            )
        else:
            surface = geometry.surface_geometry(
                self._surface_points(cap.sample_mask(mask))
            )
            if surface is None:
                data.update(
                    dict.fromkeys(("world_xyz", "top_z_m", "size_xyz_m", "axis_yaw")),
                    geometry_unavailable="insufficient depth points",
                )
            else:
                data.update(surface)
        if self.record_artifacts:
            with self._perception_lock:
                self._save_artifact(
                    f"{mask_id}.png", _overlay(cap.annotated_rgb, mask), index
                )
        return ToolResult(data=data)

    @tool(readonly=True)
    def back_project(
        self,
        pixel: Pixel | None = None,
        box: Annotated[list[int], Field(min_length=4, max_length=4)] | None = None,
        mask_id: str | None = None,
        camera: str | None = None,
        step: Step | None = None,
        z_range_m: Annotated[list[float], Field(min_length=2, max_length=2)]
        | None = None,
    ) -> ToolResult:
        """Return the current-frame position of a pixel's surface point, or the per-axis median of the valid points in a box or segment mask. Box regions include any background they cover.

        Args:
            pixel: [row, col]; requires step.
            box: [row_min, col_min, row_max, col_max], max exclusive; requires step.
            mask_id: A mask_id from segment; it binds the step and camera (omit them or pass matching values).
            camera: Named camera for pixel and box (optional matching camera for mask_id); defaults to the overview.
            step: Observation step for pixel and box (optional matching step for mask_id).
            z_range_m: For box or mask, keep points with result-frame z in [low, high].
        """
        if sum(value is not None for value in (pixel, box, mask_id)) != 1:
            return _error("provide exactly one of pixel, box, or mask_id")
        mask = None
        if mask_id is not None:
            with self._perception_lock:
                entry = self._masks.get(mask_id)
            if entry is None:
                return _error(f"unknown mask_id {mask_id}")
            bound_step, bound_camera, mask = entry
            if camera is not None and camera != bound_camera:
                return _error(
                    f"mask_id {mask_id} belongs to camera {bound_camera!r}, got {camera!r}"
                )
            if step is not None and step != bound_step:
                return _error(
                    f"mask_id {mask_id} belongs to step {bound_step}, got {step}"
                )
            step, camera = bound_step, bound_camera
        elif step is None:
            return _error("pixel and box require step")
        camera = self.cameras[0] if camera is None else camera
        try:
            cap, displayed, metadata = self._query_view(camera, step)
        except ValueError as exc:
            return _error(str(exc))
        if not self.has_depth:
            return _error("Camera has no depth", **metadata)
        if cap.depth_shape == (0, 0):
            return _error("missing_depth: recorded view has no depth map", **metadata)
        if cap.depth_shape != cap.shape:
            raise ValueError("recorded image and depth dimensions differ")

        if pixel is not None:
            if z_range_m is not None:
                return _error("z_range_m applies to box and mask")
            if not _inside(pixel, displayed):
                return _error("pixel outside the image", **metadata)
            row, col = map_pixel(pixel, displayed, cap.shape)
            samples = cap.sample_pixel(row, col)
        elif box is not None:
            if not (
                0 <= box[0] < box[2] <= displayed[0]
                and 0 <= box[1] < box[3] <= displayed[1]
            ):
                return _error("box outside the image or empty", **metadata)
            r0, c0, r1, c1 = map_box(box, displayed, cap.shape)
            samples = cap.sample_box(r0, c0, r1, c1)
        else:
            samples = cap.sample_mask(mask)

        points = self._surface_points(samples, z_range_m)
        needed = 1 if pixel is not None else MIN_REGION_POINTS
        if len(points) < needed:
            return _error(f"insufficient depth: {len(points)} valid points", **metadata)
        return ToolResult(
            data={
                **metadata,
                "world_xyz": [round(float(v), 4) for v in np.median(points, axis=0)],
            }
        )


def _error(message: str, **metadata: Any) -> ToolResult:
    return ToolResult(data={**metadata, "error": message})


def _inside(pixel: list[int], shape: tuple[int, ...]) -> bool:
    return 0 <= pixel[0] < shape[0] and 0 <= pixel[1] < shape[1]


def _overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = np.asarray(image)[..., :3].copy()
    overlay[mask] = (0.55 * overlay[mask] + [0.45 * 255, 0, 0]).astype(np.uint8)
    return overlay
