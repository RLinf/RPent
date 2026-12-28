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

"""Rollout perception tools (``view_env``, ``segment``, ``back_project``).

Composes a :class:`~components.tools.rollout.adapter.RobotAdapter`, an
:class:`~components.tools.rollout.store.ObservationStore`, and an optional SAM3
client without coupling simulator adapters to perception or frame storage.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from components.tools.rollout.adapter import RobotAdapter
from components.tools.rollout.frame import segment_box, surface_geometry
from components.tools.rollout.store import ObservationStore, view_image_pairs
from rpent.spatial.projection import map_box, map_pixel
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import ToolCancelled

__all__ = ["MIN_REGION_POINTS", "PerceptionTools", "Pixel", "Step"]

Pixel = Annotated[list[int], Field(min_length=2, max_length=2)]
Step = Annotated[int, Field(ge=0)]
MIN_REGION_POINTS = 8


class PerceptionTools:
    """Expose ``view_env``, ``segment``, and ``back_project`` over an ``ObservationStore``."""

    def __init__(
        self,
        adapter: RobotAdapter,
        store: ObservationStore,
        *,
        sam3_client: Any = None,
        segment_min_score: float = 0.2,
    ) -> None:
        self._adapter = adapter
        self._store = store
        self._sam3 = sam3_client
        self._segment_min_score = segment_min_score
        self._queries: ContextVar[dict[tuple[int, str], dict[str, Any]] | None] = (
            ContextVar("rollout_frame_queries", default=None)
        )
        self.service_errors: list[dict[str, Any]] = []

    @property
    def has_segmenter(self) -> bool:
        """Only offer segmentation when a model client is connected."""
        return self._sam3 is not None

    def _surface_points(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> np.ndarray:
        native = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
        points = self._adapter.coordinates.points(
            native[np.isfinite(native).all(axis=1)]
        )
        if z_range_m is None:
            return points
        low, high = z_range_m
        return points[(low <= points[:, 2]) & (points[:, 2] <= high)]

    @tool(readonly=True)
    def view_env(self, camera: str = "all") -> ToolResult:
        """Read the latest recorded RGB and image dimensions. Request a named camera or all. Each view uses its own height and width; use the returned step and camera for perception."""
        try:
            images, summaries = self._store.collect_views(camera)
        except ValueError as exc:
            return _error(str(exc))
        step = self._store.latest_step
        return ToolResult.from_images(
            data={
                **self._store.frame_metadata(
                    step,
                    camera,
                    current_frame_version=self._adapter.frame_version,
                ),
                "images": summaries,
            },
            images=view_image_pairs(images, summaries, step=step),
            recorded_step=step,
        )

    @contextmanager
    def group_text_queries(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> Iterator[None]:
        """Group only text queries. Native capture and result publication stay ordered."""
        groups: dict[tuple[int, str], list[str]] = {}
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
                        self._store.latest_step if step is None else step,
                        args.get("camera") or self._adapter.cameras[0],
                    )
                    groups.setdefault(key, []).append(text)
        token = self._queries.set(
            {key: dict.fromkeys(g) for key, g in groups.items() if 2 <= len(g) <= 8}
        )
        try:
            yield
        finally:
            self._queries.reset(token)

    def _segment_frame(
        self,
        index: int,
        camera: str,
        raw_png: bytes,
        prompt: str | None,
        point: list[int] | None,
    ) -> Any:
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
            except ToolCancelled:
                raise
            except Exception as exc:
                for key in queries:
                    queries[key] = exc
        result = queries[prompt]
        if isinstance(result, Exception):
            raise result
        return result

    @tool(readonly=True, parallel_batchable=True)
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
        index = self._store.latest_step if step is None else step
        camera = self._adapter.cameras[0] if camera is None else camera
        try:
            cap, displayed, metadata = self._store.query_view(
                camera, index, current_frame_version=self._adapter.frame_version
            )
        except ValueError as exc:
            return _error(str(exc))
        if point is not None:
            if not _inside(point, displayed):
                return _error("point outside the image", **metadata)
            point = list(map_pixel(point, displayed, cap.shape))
        missing_depth = cap.depth_shape == (0, 0)
        if not missing_depth and cap.depth_shape != cap.shape:
            raise ValueError("recorded image and depth dimensions differ")
        with self._store.lock:
            raw_png = cap.raw_png()
        try:
            segmentation = self._segment_frame(index, camera, raw_png, prompt, point)
        except ToolCancelled:
            raise
        except Exception as exc:
            with self._store.lock:
                self.service_errors.append(
                    {
                        "step": index,
                        "camera": camera,
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    }
                )
            return _error(f"segmentation_failed: {exc}", **metadata)
        if not segmentation.found:
            return ToolResult(
                data={
                    **metadata,
                    "code": "not_found",
                    "message": "Try a clearer object description, a point on the object, or another camera.",
                }
            )
        mask = segmentation.mask
        if (
            mask is None
            or mask.dtype != np.bool_
            or mask.shape != cap.shape
            or not mask.any()
        ):
            return _error(
                "SAM3 mask dimensions differ from the selected image", **metadata
            )
        mask_id = self._store.register_mask(index, camera, mask)
        data: dict[str, Any] = {**metadata, "mask_id": mask_id}
        native_box = segment_box(mask, segmentation.box)
        data["box"] = list(map_box(native_box, cap.shape, displayed))
        if missing_depth:
            data["geometry_unavailable"] = "missing_depth"
        else:
            surface = surface_geometry(self._surface_points(cap.sample_mask(mask)))
            if surface is None:
                data.update(
                    dict.fromkeys(("world_xyz", "top_z_m", "size_xyz_m", "axis_yaw")),
                    geometry_unavailable="insufficient depth points",
                )
            else:
                data.update(surface)
        return ToolResult(data=data)

    @tool(readonly=True, parallel_batchable=True)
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
        if mask_id is not None:
            entry = self._store.get_mask(mask_id)
            if entry is None:
                return _error(f"unknown mask_id {mask_id}")
            bound_step, bound_camera, packed = entry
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
        camera = self._adapter.cameras[0] if camera is None else camera
        try:
            cap, displayed, metadata = self._store.query_view(
                camera, step, current_frame_version=self._adapter.frame_version
            )
        except ValueError as exc:
            return _error(str(exc))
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
            h, w = cap.shape
            mask = np.unpackbits(packed, count=h * w).view(bool).reshape(h, w)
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
