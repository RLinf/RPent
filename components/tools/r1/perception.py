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
from components.tools.r1.geometry import encode_png, map_box, map_pixel
from components.tools.r1.sim2real import (
    Sim2RealPerturbationConfig,
    Sim2RealPerturber,
    erode_mask,
    filter_robust_points,
    is_wrist_camera,
)
from rpent.tools import ToolResult, tool
from rpent.utils.projection import back_project_pixels, world_from_depth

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
    _shape: tuple[int, int] = (0, 0)
    _raw_png: bytes | None = None
    _annotated_png: bytes | None = None

    def __post_init__(self) -> None:
        if self._shape == (0, 0):
            if self.annotated_rgb is not None:
                self._shape = (
                    int(self.annotated_rgb.shape[0]),
                    int(self.annotated_rgb.shape[1]),
                )
            elif self.raw_rgb is not None:
                self._shape = (int(self.raw_rgb.shape[0]), int(self.raw_rgb.shape[1]))
            elif self.depth_m is not None:
                self._shape = (int(self.depth_m.shape[0]), int(self.depth_m.shape[1]))
            elif self.world is not None:
                self._shape = (int(self.world.shape[0]), int(self.world.shape[1]))

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def depth_shape(self) -> tuple[int, int]:
        if self.depth_m is not None:
            return (int(self.depth_m.shape[0]), int(self.depth_m.shape[1]))
        if self.world is not None:
            return (int(self.world.shape[0]), int(self.world.shape[1]))
        return (0, 0)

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
            rr, cc = np.nonzero(np.isfinite(sub) & (sub > 0.0))
            if rr.size == 0:
                return np.empty((0, 3), dtype=np.float64)
            return back_project_pixels(self.depth_m, rr + r0, cc + c0, self.calibration)
        assert self.world is not None
        return self.world[r0:r1, c0:c1]

    def sample_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.depth_m is not None:
            rr, cc = np.nonzero(mask)
            if rr.size == 0:
                return np.empty((0, 3), dtype=np.float64)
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
        if display_shape == self.shape:
            if self._annotated_png is None:
                if self.annotated_rgb is None:
                    return self.raw_png()
                if self.annotated_rgb is self.raw_rgb and self._raw_png is not None:
                    self._annotated_png = self._raw_png
                else:
                    self._annotated_png = encode_png(self.annotated_rgb)
            return self._annotated_png
        if self.annotated_rgb is None:
            import io

            from PIL import Image

            with Image.open(io.BytesIO(self.raw_png())) as pil:
                height, width = display_shape
                resized = pil.resize((width, height), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                resized.save(buf, format="PNG", compress_level=1)
                return buf.getvalue()
        height, width = display_shape
        return encode_png(self.annotated_rgb, size=(width, height))

    def release_uncompressed_rgb(self) -> None:
        """Compact uncompressed uint8 frames into PNG bytes for older history steps."""
        if self.raw_rgb is None and self.annotated_rgb is None:
            return
        if self._raw_png is None and self.raw_rgb is not None:
            self._raw_png = encode_png(self.raw_rgb)
        if (
            self._annotated_png is None
            and self.annotated_rgb is not None
            and self.annotated_rgb is not self.raw_rgb
        ):
            self._annotated_png = encode_png(self.annotated_rgb)
        self.raw_rgb = None
        self.annotated_rgb = None


@dataclass
class StepSnapshot:
    """Measured step state and any captured camera views."""

    step_idx: int
    state: dict[str, Any]
    terminated: bool
    truncated: bool
    frame_version: int
    cameras: dict[str, CameraCapture] = field(default_factory=dict)


class RecordedPerception:
    """Base class for all simulator adapters with lazy in-memory RGB-D queries."""

    default_image_size: int | None = 512
    merge_action_result_fields = False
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

    @property
    def _perception_lock(self) -> threading.RLock:
        return self._state_lock

    def _init_perception(
        self,
        *,
        env: Any,
        sam3_client: Any,
        check_cancelled: Callable[[], None],
        state: EnvState | None = None,
        record_artifacts: bool = False,
        max_episode_steps: int = 10000,
        segment_min_score: float = 0.2,
        sim2real: Sim2RealPerturbationConfig | dict[str, Any] | None = None,
    ) -> None:
        self.env = env
        self._sam3 = sam3_client
        self._queries = ContextVar("r1_frame_queries", default=None)
        self._check_cancelled = check_cancelled
        self._state = state
        self.record_artifacts = record_artifacts and state is not None
        self._max_episode_steps = max_episode_steps
        self._segment_min_score = segment_min_score
        if isinstance(sim2real, Sim2RealPerturbationConfig):
            self._sim2real_cfg = sim2real
        elif isinstance(sim2real, dict):
            self._sim2real_cfg = Sim2RealPerturbationConfig.from_mapping(sim2real)
        else:
            self._sim2real_cfg = Sim2RealPerturbationConfig()
        init_seed = 0
        last_info = getattr(env, "last_info", None)
        if isinstance(last_info, dict) and last_info.get("init_state_id") is not None:
            try:
                init_seed = int(last_info["init_state_id"])
            except (TypeError, ValueError):
                init_seed = 0
        self._perturber = Sim2RealPerturber(
            self._sim2real_cfg,
            episode_seed=init_seed,
            has_wrist_camera=self._episode_has_wrist_camera(),
        )
        self.env_steps = 0
        self._success = False
        self.infrastructure_error: dict[str, Any] | None = None
        self.sam3_service_errors: list[dict[str, Any]] = []
        self.frames: list[np.ndarray] = []
        self._steps: list[StepSnapshot] = []
        self._masks: dict[str, tuple[int, str, np.ndarray]] = {}
        self._mask_ids = itertools.count(1)
        self._sam_calls = itertools.count(1)
        self._state_lock = threading.RLock()

    def _episode_has_wrist_camera(self) -> bool:
        cams = self.cameras
        return any(is_wrist_camera(str(c)) for c in cams) if cams else True

    def configure_sim2real(
        self,
        sim2real: Sim2RealPerturbationConfig | dict[str, Any] | None = None,
        *,
        episode_seed: int | None = None,
    ) -> None:
        """Override the Sim2Real perturbation config and/or deterministic episode seed."""
        if sim2real is not None:
            if isinstance(sim2real, Sim2RealPerturbationConfig):
                self._sim2real_cfg = sim2real
            elif isinstance(sim2real, dict):
                self._sim2real_cfg = Sim2RealPerturbationConfig.from_mapping(sim2real)
            else:
                raise TypeError(f"Unsupported sim2real config type: {type(sim2real)!r}")
        seed = (
            int(episode_seed)
            if episode_seed is not None
            else getattr(self._perturber, "_episode_seed", 0)
        )
        self._perturber = Sim2RealPerturber(
            self._sim2real_cfg,
            episode_seed=seed,
            has_wrist_camera=self._episode_has_wrist_camera(),
        )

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

    def model_robot_state(self) -> dict[str, Any]:
        """Return robot state exposed to the VLM (defaults to ``robot_state()``)."""
        return self.robot_state()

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

    def _aspect_display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        """Scale ``native_shape`` so its longest edge fits ``self.display_size``."""
        if self.display_size is None or max(native_shape) <= self.display_size:
            return native_shape
        height, width = native_shape
        scale = self.display_size / max(native_shape)
        return max(1, round(height * scale)), max(1, round(width * scale))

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
        camera: str,
        raw_rgb: np.ndarray,
        world_or_depth: np.ndarray | None,
        calibration: dict[str, Any],
        state: dict[str, Any],
        *,
        step_idx: int,
    ) -> CameraCapture:
        perturber = getattr(self, "_perturber", None)
        if perturber is not None and perturber.config.enabled:
            raw_rgb, world_or_depth, calibration = perturber.perturb_capture(
                camera,
                raw_rgb,
                world_or_depth,
                calibration,
                step_idx=step_idx,
                has_wrist_camera=self._episode_has_wrist_camera(),
            )
        raw = np.asarray(raw_rgb, dtype=np.uint8)
        annotated = self.annotate(raw, calibration, state)
        annotated_arr = (
            raw if annotated is raw else np.asarray(annotated, dtype=np.uint8)
        )
        geo = (
            np.asarray(world_or_depth, dtype=np.float32)
            if world_or_depth is not None
            else None
        )
        if geo is not None and geo.ndim == 2:
            return CameraCapture(
                raw_rgb=raw,
                annotated_rgb=annotated_arr,
                world=None,
                calibration=calibration,
                depth_m=geo,
            )
        return CameraCapture(
            raw_rgb=raw,
            annotated_rgb=annotated_arr,
            world=geo,
            calibration=calibration,
            depth_m=None,
        )

    def _capture_views(
        self, state: dict[str, Any], *, step_idx: int | None = None
    ) -> dict[str, CameraCapture]:
        captures: dict[str, CameraCapture] = {}
        rendered = self.capture_all()
        resolved_step = len(self._steps) if step_idx is None else int(step_idx)
        for camera in self.cameras:
            raw_rgb, world_or_depth, calibration = rendered[camera]
            captures[camera] = self._build_capture(
                camera,
                raw_rgb,
                world_or_depth,
                calibration,
                state,
                step_idx=resolved_step,
            )
        return captures

    def _capture_single_view(
        self, camera: str, state: dict[str, Any], *, step_idx: int
    ) -> CameraCapture:
        raw_rgb, world_or_depth, calibration = self.capture(camera)
        return self._build_capture(
            camera,
            raw_rgb,
            world_or_depth,
            calibration,
            state,
            step_idx=step_idx,
        )

    def _compact_old_steps(self) -> None:
        """Release uncompressed RGB buffers on steps older than the latest two."""
        if self.record_artifacts or len(self._steps) <= 2:
            return
        for snap in self._steps[:-2]:
            for cap in snap.cameras.values():
                cap.release_uncompressed_rgb()

    def record_observation(
        self,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float | None = None,
    ) -> StepRecord | None:
        """Record measured state, optionally deferring RGB-D until a query."""
        state = self.robot_state()
        flags = self.terminal_flags(state)
        step_idx = len(self._steps)
        frame_version = getattr(getattr(self, "coordinates", None), "version", 0)
        captures = (
            {}
            if self.defer_unrecorded_capture and not self.record_artifacts
            else self._capture_views(state, step_idx=step_idx)
        )
        if self.record_artifacts and self.cameras and not self.retain_latest_view_only:
            ann = captures[self.cameras[0]].annotated_rgb
            if ann is not None:
                self.frames.append(ann)

        if self.retain_latest_view_only and self._steps:
            self._steps[-1].cameras.clear()
            self._masks.clear()
        self._steps.append(
            StepSnapshot(
                step_idx=step_idx,
                state=state,
                terminated=flags["terminated"],
                truncated=flags["truncated"],
                frame_version=frame_version,
                cameras=captures,
            )
        )
        self._compact_old_steps()
        if not self.record_artifacts or self._state is None:
            return None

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

    def _model_points(self, native: np.ndarray) -> np.ndarray:
        return self.coordinates.points(native)

    def _surface_sample(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        native = geometry.valid_points(samples, zero_is_invalid=False)
        points = self._model_points(native)
        if z_range_m is not None:
            low, high = z_range_m
            keep = (low <= points[:, 2]) & (points[:, 2] <= high)
            points = points[keep]
        s2r = getattr(self, "_sim2real_cfg", None)
        if (
            s2r is not None
            and s2r.robust_point_filter
            and len(points) >= MIN_REGION_POINTS
        ):
            points = filter_robust_points(
                points, mad_sigma=s2r.mad_sigma, min_keep=MIN_REGION_POINTS
            )
        center = np.median(points, axis=0) if len(points) else None
        return points, center

    def _frame_metadata(self, step: int, camera: str) -> dict[str, Any]:
        snap = self._steps[step]
        return {
            "camera": camera,
            "step": step,
            "observation_step": step,
            "position_unit": "m",
            "capture_frame_version": snap.frame_version,
            "coordinate_step": self.latest_step,
            "frame_version": getattr(getattr(self, "coordinates", None), "version", 0),
            "historical_geometry": step != self.latest_step,
        }

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        return self._aspect_display_shape(native_shape)

    def _query_view(
        self, camera: str | None, step: int | None
    ) -> tuple[
        int, str, CameraCapture, tuple[int, int], tuple[int, int], dict[str, Any]
    ]:
        with self._perception_lock:
            camera = self.cameras[0] if camera is None else camera
            if camera not in self.cameras:
                raise ValueError(f"available cameras: {self.cameras}")
            idx = self.latest_step if step is None else step
            if not 0 <= idx < len(self._steps):
                raise ValueError(f"unknown step {step}")
            snapshot = self._steps[idx]
            if camera not in snapshot.cameras:
                if idx != self.latest_step:
                    raise ValueError(
                        f"No RGB-D capture at step {idx}. Use view_env on the current step."
                    )
                snapshot.cameras[camera] = self._capture_single_view(
                    camera, snapshot.state, step_idx=idx
                )
            cap = snapshot.cameras[camera]
            native_shape = cap.shape
            displayed = self._display_shape(native_shape)
            metadata = self._frame_metadata(idx, camera)
            metadata["size"] = list(displayed)
            return idx, camera, cap, native_shape, displayed, metadata

    def _audit_sam(
        self,
        *,
        step: int,
        camera: str,
        query: dict[str, Any],
        min_score: float,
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
                "min_score": min_score,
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
        names = self.cameras if camera == "all" else (camera,)
        step = self.latest_step
        if camera == "all":
            snapshot = self._steps[step]
            if not all(name in snapshot.cameras for name in self.cameras):
                snapshot.cameras.update(
                    self._capture_views(snapshot.state, step_idx=step)
                )
        images, summaries = [], []
        for name in names:
            try:
                _, _, cap, _, displayed, metadata = self._query_view(name, step)
            except ValueError as exc:
                return _error(str(exc))
            images.append(cap.annotated_png(displayed))
            summaries.append({"camera": name, "size": metadata["size"]})
        return ToolResult(
            data={**self._frame_metadata(step, camera), "images": summaries},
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
        try:
            index, camera, cap, native_shape, displayed, metadata = self._query_view(
                camera, step
            )
        except ValueError as exc:
            return _error(str(exc))
        if point is not None:
            if not _inside(point, displayed):
                return _error("point outside the image", **metadata)
            point = map_pixel(point, displayed, native_shape)
        depth_shape = cap.depth_shape
        missing_depth = depth_shape == (0, 0)
        rgb_only_seg = self.rgb_only_segmentation and missing_depth
        if self.has_depth and not missing_depth and depth_shape != native_shape:
            raise ValueError("recorded image and depth dimensions differ")
        with self._perception_lock:
            raw_png = cap.raw_png()
        try:
            segmentation = self._segment_frame(index, camera, raw_png, prompt, point)
        except Exception as exc:
            self._audit_sam(
                step=index,
                camera=camera,
                query={"prompt": prompt, "point": point},
                min_score=self._segment_min_score,
                error=exc,
            )
            return _error(f"segmentation_failed: {exc}", **metadata)
        return self._finalize_segment_result(
            index=index,
            camera=camera,
            cap=cap,
            native_shape=native_shape,
            displayed=displayed,
            metadata=metadata,
            query={"prompt": prompt, "point": point},
            segmentation=segmentation,
            missing_depth=missing_depth,
            rgb_only_seg=rgb_only_seg,
        )

    def _finalize_segment_result(
        self,
        *,
        index: int,
        camera: str,
        cap: CameraCapture,
        native_shape: tuple[int, int],
        displayed: tuple[int, int],
        metadata: dict[str, Any],
        query: dict[str, Any],
        segmentation: Any,
        missing_depth: bool,
        rgb_only_seg: bool,
    ) -> ToolResult:
        self._audit_sam(
            step=index,
            camera=camera,
            query=query,
            min_score=self._segment_min_score,
            result=segmentation,
        )
        if not segmentation.found:
            return ToolResult(
                data={
                    **metadata,
                    "code": "not_found",
                    "message": "Try a clearer object description, a point on the object, or another camera.",
                }
            )
        mask = segmentation.mask
        if mask is None or mask.shape != native_shape or not mask.any():
            return _error(
                "SAM3 mask dimensions differ from the selected image", **metadata
            )
        with self._perception_lock:
            mask_id = f"m_{index}_{camera}_{next(self._mask_ids)}"
            self._masks[mask_id] = (index, camera, mask)
        data = dict(metadata)
        data["mask_id"] = mask_id
        native_box = (
            geometry.box_from_xyxy(segmentation.box, mask.shape)
            if segmentation.box is not None
            else geometry.box_from_mask(mask)
        )
        data["box"] = (
            None if native_box is None else map_box(native_box, native_shape, displayed)
        )
        if not self.has_depth:
            data["geometry_unavailable"] = "RGB-only camera"
        elif rgb_only_seg:
            data["geometry_unavailable"] = "RGB-only observation"
        elif missing_depth:
            data["geometry_unavailable"] = "missing_depth"
        else:
            s2r = getattr(self, "_sim2real_cfg", None)
            query_mask = (
                erode_mask(mask, s2r.mask_erode_px)
                if s2r is not None and s2r.mask_erode_px > 0
                else mask
            )
            points, center = self._surface_sample(cap.sample_mask(query_mask))
            surface = geometry.surface_geometry(points, center=center)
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
        try:
            step, camera, cap, native_shape, displayed, metadata = self._query_view(
                camera, step
            )
        except ValueError as exc:
            return _error(str(exc))
        if not self.has_depth:
            return _error("Camera has no depth", **metadata)
        if cap.depth_shape == (0, 0):
            return _error("missing_depth: recorded view has no depth map", **metadata)
        if cap.depth_shape != native_shape:
            raise ValueError("recorded image and depth dimensions differ")

        if pixel is not None:
            if z_range_m is not None:
                return _error("z_range_m applies to box and mask")
            if not _inside(pixel, displayed):
                return _error("pixel outside the image", **metadata)
            row, col = map_pixel(pixel, displayed, native_shape)
            samples = cap.sample_pixel(row, col)
        elif box is not None:
            if not (
                0 <= box[0] < box[2] <= displayed[0]
                and 0 <= box[1] < box[3] <= displayed[1]
            ):
                return _error("box outside the image or empty", **metadata)
            r0, c0, r1, c1 = map_box(box, displayed, native_shape)
            samples = cap.sample_box(r0, c0, r1, c1)
        else:
            samples = cap.sample_mask(mask)

        points, center = self._surface_sample(samples, z_range_m)
        needed = 1 if pixel is not None else MIN_REGION_POINTS
        if center is None or len(points) < needed:
            return _error(f"insufficient depth: {len(points)} valid points", **metadata)
        return ToolResult(
            data={
                **metadata,
                "world_xyz": [round(float(v), 4) for v in center],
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
