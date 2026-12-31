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

"""Compact SI-metre RGB-D perception provider without overlay image rendering."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from copy import deepcopy
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from jsonschema import Draft202012Validator
from pydantic import Field, create_model, model_validator

from rpent.spatial.projection import map_box, map_pixel
from rpent.tools.base import Tool, ToolResult, tool
from rpent.tools.execution import ToolCancelled
from rpent.tools.media import CameraMetadata, display_shape, encode_frame_pair
from rpent.tools.perception import (
    MIN_REGION_POINTS,
    Segmenter,
    _BatchKey,
    _SegmentBatchMixin,
    _TextBatchBucket,
)
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import SnapshotStore
from rpent.tools.robot.frame import CalibratedFrame, _is_int

if TYPE_CHECKING:
    from rpent.spatial.calibration import Coordinates

__all__ = [
    "MIN_SURFACE_POINTS",
    "CompactPerceptionToolProvider",
    "segment_box",
    "surface_geometry",
]

MIN_SURFACE_POINTS = 10
_AXIS_RATIO = 2.0

Pixel = Annotated[list[int], Field(min_length=2, max_length=2)]
Step = Annotated[int, Field(ge=0)]


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(value), 4) for value in values]


def surface_geometry(
    points: np.ndarray, *, min_points: int = MIN_SURFACE_POINTS
) -> dict[str, Any] | None:
    """Summarize visible 3-D surface points as median, top-z, extent, and major XY yaw."""
    if len(points) < min_points:
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    variances, axes = np.linalg.eigh(xy.T @ xy / len(xy))
    axis_yaw = None
    size = _rounded(high - low)
    if any(size[:2]) and variances[1] > _AXIS_RATIO * variances[0]:
        heading = math.atan2(axes[1, 1], axes[0, 1])
        axis_yaw = round((heading + math.pi / 2) % math.pi - math.pi / 2, 3)
    return {
        "world_xyz": _rounded(np.median(points, axis=0)),
        "top_z_m": round(float(high[2]), 4),
        "size_xyz_m": size,
        "axis_yaw": axis_yaw,
    }


def segment_box(mask: np.ndarray, box: list[float] | None) -> list[int]:
    """Clip an ``xyxy`` box to ``mask`` bounds, falling back to the nonempty mask extent."""
    height, width = mask.shape
    if box is not None and len(box) == 4 and np.isfinite(box).all():
        left, right = max(box[0], 0), min(box[2], width)
        top, bottom = max(box[1], 0), min(box[3], height)
        if left < right and top < bottom:
            return [
                math.floor(top),
                math.floor(left),
                math.ceil(bottom),
                math.ceil(right),
            ]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return [0, 0, 0, 0]
    return [int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1]


def _inside(pixel: list[int], shape: tuple[int, ...]) -> bool:
    return 0 <= pixel[0] < shape[0] and 0 <= pixel[1] < shape[1]


def _compact_selector_branches(
    props: Mapping[str, Any],
    base_required: Sequence[str],
    selectors: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Build expanded JSON Schema ``oneOf`` branches for compact perception tools."""
    branches: list[dict[str, Any]] = []
    for selected in selectors:
        branch_props = deepcopy(dict(props))
        required = [*base_required, selected]
        for other in selectors:
            if other != selected and other in branch_props:
                branch_props[other]["type"] = "null"
        if selected in {"point", "pixel", "box"}:
            required.append("step")
            branch_props[selected]["type"] = "array"
            branch_props["step"]["type"] = "integer"
        else:
            branch_props[selected]["type"] = "string"
        if selected == "pixel" and "z_range_m" in branch_props:
            branch_props["z_range_m"]["type"] = "null"
        branches.append(
            {
                "type": "object",
                "properties": branch_props,
                "required": required,
                "additionalProperties": False,
            }
        )
    return branches


def _bind_compact_tool(
    declaration: Tool,
    *,
    cameras: tuple[str, ...],
    selectors: tuple[str, ...] | None = None,
    description: str | None = None,
    schema_override: dict[str, Any] | None = None,
) -> Tool:
    """Bind camera enums, non-negative pixel/non-empty string bounds, and ``oneOf`` rules."""
    schema = declaration.input_schema if schema_override is None else schema_override
    props = schema["properties"]
    name = declaration.name
    if cameras and "camera" in props:
        props["camera"]["enum"] = [*cameras, "all" if name == "view_env" else None]
    for key in ("prompt", "mask_id"):
        if key in props:
            props[key].update(minLength=1, pattern=r"^[\s\S]*\S[\s\S]*$")
    for key in ("point", "pixel", "box"):
        if key in props:
            props[key]["items"]["minimum"] = 0
    schema["additionalProperties"] = False
    if selectors is not None:
        schema["oneOf"] = _compact_selector_branches(
            props, schema.get("required", ()), selectors
        )

    contract = Draft202012Validator(schema)

    def _validate(raw: Any) -> Any:
        err = next(contract.iter_errors(raw), None)
        if err is not None:
            path = ".".join(str(k) for k in err.absolute_path)
            raise ValueError(f"{path or name}: {err.message}")
        if isinstance(raw, Mapping):
            box = raw.get("box")
            if isinstance(box, list) and len(box) == 4:
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError(
                        "box must have row_min < row_max and col_min < col_max"
                    )
            z = raw.get("z_range_m")
            if isinstance(z, list) and len(z) == 2 and z[0] > z[1]:
                raise ValueError("z_range_m must be [low,high] with low <= high")
        return raw

    assert declaration.args_schema is not None
    bound_model = create_model(
        f"{declaration.args_schema.__name__}Bound",
        __base__=declaration.args_schema,
        __validators__={
            "check_compact_input": model_validator(mode="before")(_validate)
        },
    )
    return declaration.wrap(
        description=declaration.description if description is None else description,
        args_schema=bound_model,
        input_schema=schema,
    )


class CompactPerceptionToolProvider(_SegmentBatchMixin, BaseToolProvider):
    """Compact SI-metre perception provider (``view_env``, ``segment``, ``back_project``).

    Reuses :class:`SnapshotStore`, :class:`CalibratedFrame`, and the shared
    :class:`BatchSegmenter` coalescing helper without emitting red overlay images.
    Supports optional mounting-frame coordinate transforms via
    :class:`~rpent.spatial.calibration.Coordinates` and display-size pixel mapping.
    """

    def __init__(
        self,
        store: SnapshotStore,
        *,
        cameras: Sequence[str],
        depth_cameras: Sequence[str] | None = None,
        segmenter: Segmenter | None = None,
        segment_min_score: float = 0.2,
        display_size: int | None = None,
        coordinates: Callable[[], Coordinates | None] | None = None,
        include_view_env: bool = True,
    ) -> None:
        super().__init__("perception.compact")
        self._store = store
        self._cameras = tuple(cameras)
        if not self._cameras:
            raise ValueError(
                "CompactPerceptionToolProvider requires at least one camera"
            )
        self._depth_cameras = (
            self._cameras if depth_cameras is None else tuple(depth_cameras)
        )
        unknown_depth = [c for c in self._depth_cameras if c not in self._cameras]
        if unknown_depth:
            raise ValueError(
                f"depth_cameras must be a subset of cameras {self._cameras}, "
                f"got unknown {unknown_depth!r}"
            )
        if display_size is not None and (
            isinstance(display_size, bool) or display_size < 1
        ):
            raise ValueError(f"display_size must be positive, got {display_size!r}")
        self._segmenter = segmenter
        self._segment_min_score = float(segment_min_score)
        self._display_size = display_size
        self._coordinates = coordinates
        self._include_view_env = bool(include_view_env)
        self._lock = threading.Lock()
        self._batch_scopes: list[dict[_BatchKey, _TextBatchBucket]] = []
        self.service_errors: list[dict[str, Any]] = []

    @property
    def has_segmenter(self) -> bool:
        """Whether a segmentation backend is attached."""
        return self._segmenter is not None

    @property
    def cameras(self) -> tuple[str, ...]:
        """Configured camera names in display order."""
        return self._cameras

    @property
    def depth_cameras(self) -> tuple[str, ...]:
        """Cameras supporting 3-D ``back_project`` queries."""
        return self._depth_cameras

    def _current_coordinates(self) -> Coordinates | None:
        return None if self._coordinates is None else self._coordinates()

    def _current_frame_version(self) -> int:
        coords = self._current_coordinates()
        return 0 if coords is None else coords.version

    def _frame_metadata(
        self, step: int, camera: str, *, size: tuple[int, int] | None = None
    ) -> dict[str, Any]:
        snap = self._store.get_snapshot(step)
        latest = self._store.latest_step_index()
        coord_step = step if latest is None else latest
        capture_version = int(snap.extras.get("frame_version", 0))
        current_version = self._current_frame_version()
        meta: dict[str, Any] = {
            "camera": camera,
            "step": step,
            "observation_step": step,
            "position_unit": "m",
            "capture_frame_version": capture_version,
            "coordinate_step": coord_step,
            "frame_version": current_version,
            "historical_geometry": step != coord_step,
        }
        if size is not None:
            meta["size"] = list(size)
        return meta

    def _resolve_view(
        self, camera: str | None, step: int
    ) -> tuple[CalibratedFrame, tuple[int, int], dict[str, Any]] | ToolResult:
        resolved_camera = self._cameras[0] if camera is None else camera
        if resolved_camera not in self._cameras:
            return ToolResult(
                data={
                    "error": f"Unknown camera {resolved_camera!r}; choose from {', '.join(self._cameras)}"
                }
            )
        try:
            frame = self._store.get_observation(camera=resolved_camera, step=step)
            displayed = display_shape(frame.image_shape, self._display_size)
            metadata = self._frame_metadata(frame.step, resolved_camera, size=displayed)
        except (ValueError, LookupError) as exc:
            return ToolResult(data={"error": str(exc)})
        return frame, displayed, metadata

    def _transform_points(
        self, samples: np.ndarray, z_range_m: list[float] | None = None
    ) -> np.ndarray:
        native = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
        finite = native[np.isfinite(native).all(axis=1)]
        coords = self._current_coordinates()
        points = finite if coords is None else coords.points(finite)
        if z_range_m is None:
            return points
        low, high = z_range_m
        return points[(low <= points[:, 2]) & (points[:, 2] <= high)]

    def tools(self) -> Sequence[Tool]:
        """Return camera-bound ``view_env``, optional ``segment``, and ``back_project``."""
        items: list[Tool] = []
        if self._include_view_env:
            items.append(_bind_compact_tool(self.view_env, cameras=self._cameras))
        if self.has_segmenter:
            items.append(
                _bind_compact_tool(
                    self.segment,
                    cameras=self._cameras,
                    selectors=("prompt", "point"),
                )
            )
        if self._depth_cameras:
            projection = self.back_project
            schema = projection.input_schema
            description = projection.description
            selectors: tuple[str, ...] = ("pixel", "box", "mask_id")
            if not self.has_segmenter:
                props = schema["properties"]
                props.pop("mask_id", None)
                props["camera"]["description"] = (
                    "Named camera, defaults to the overview."
                )
                props["step"]["description"] = "Observation step of the pixel or box."
                props["z_range_m"]["description"] = (
                    "For a box, keep points with result-frame z in [low, high]."
                )
                description = (
                    "Return a pixel's surface position or the median position of "
                    "visible points in a box."
                )
                selectors = ("pixel", "box")
            items.append(
                _bind_compact_tool(
                    projection,
                    cameras=self._depth_cameras,
                    selectors=selectors,
                    description=description,
                    schema_override=schema,
                )
            )
        return tuple(items)

    def readonly_batch_scope(
        self, calls: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> AbstractContextManager[None]:
        """Coalesce same-frame text ``segment`` queries during a readonly batch."""
        if self._segmenter is None:
            return self._activate_text_buckets({})
        latest = self._store.latest_step_index()
        groups: dict[_BatchKey, list[str]] = {}
        for name, args in calls:
            if name != "segment" or not isinstance(args, Mapping):
                continue
            prompt = args.get("prompt")
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or len(prompt) > 120
                or args.get("point") is not None
            ):
                continue
            step = args.get("step")
            if step is None:
                if latest is None:
                    continue
                step_i = latest
            elif _is_int(step) and int(step) >= 0:
                step_i = int(step)
            else:
                continue
            camera = args.get("camera") or self._cameras[0]
            if not isinstance(camera, str):
                continue
            groups.setdefault((camera, step_i, self._segment_min_score), []).append(
                prompt
            )
        return self._activate_text_buckets(groups, max_batch=8)

    @tool(readonly=True, lock_group="robot", observation_mode="none")
    def view_env(self, camera: str = "all") -> ToolResult:
        """Read the latest recorded RGB and image dimensions. Request a named camera or all. Each view uses its own height and width; use the returned step and camera for perception."""
        latest = self._store.latest_step_index()
        if latest is None:
            return ToolResult(data={"error": "no observations have been recorded"})
        if camera == "all":
            names = self._cameras
        elif camera in self._cameras:
            names = (camera,)
        else:
            return ToolResult(
                data={
                    "error": f"Unknown camera {camera!r}; choose from {', '.join(self._cameras)}"
                }
            )
        pairs: list[tuple[bytes, CameraMetadata]] = []
        summaries: list[dict[str, Any]] = []
        for name in names:
            frame = self._store.get_observation(camera=name, step=latest)
            raw, meta = encode_frame_pair(
                name, frame, step=latest, display_size=self._display_size
            )
            pairs.append((raw, meta))
            summaries.append(
                {"camera": name, "size": list(meta.image_shape or frame.image_shape)}
            )
        return ToolResult.from_images(
            data={
                **self._frame_metadata(latest, camera),
                "images": summaries,
            },
            images=pairs,
            recorded_step=latest,
        )

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
    )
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
        if self._segmenter is None:
            return ToolResult(data={"error": "segmenter is not configured"})
        if (prompt is None) == (point is None):
            return ToolResult(
                data={
                    "error": (
                        "Provide exactly one non-empty prompt or one point [row,col], "
                        "not both. Correct the query and try again."
                    )
                }
            )
        if prompt is not None and not prompt.strip():
            return ToolResult(
                data={
                    "error": (
                        "Provide a non-empty object description in prompt, or a point [row,col]."
                    )
                }
            )
        if point is not None and step is None:
            return ToolResult(data={"error": "point requires step"})
        latest = self._store.latest_step_index()
        if latest is None:
            return ToolResult(data={"error": "no observations have been recorded"})
        index = latest if step is None else step
        resolved = self._resolve_view(camera, index)
        if isinstance(resolved, ToolResult):
            return resolved
        frame, displayed, metadata = resolved
        resolved_camera = metadata["camera"]
        native_point = point
        if native_point is not None:
            if not _inside(native_point, displayed):
                return ToolResult(data={"error": "point outside the image", **metadata})
            native_point = list(map_pixel(native_point, displayed, frame.image_shape))
        try:
            result = self._run_segmenter(
                frame.png_bytes(),
                prompt=prompt,
                point=native_point,
                min_score=self._segment_min_score,
                batch_key=(resolved_camera, index, self._segment_min_score),
            )
        except ToolCancelled:
            raise
        except Exception as exc:
            self.service_errors.append(
                {
                    "step": index,
                    "camera": resolved_camera,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
            return ToolResult(data={**metadata, "error": f"segmentation_failed: {exc}"})
        if not result.found:
            return ToolResult(
                data={
                    **metadata,
                    "code": "not_found",
                    "message": (
                        "Try a clearer object description, a point on the object, "
                        "or another camera."
                    ),
                }
            )
        mask = result.mask
        if (
            mask is None
            or not isinstance(mask, np.ndarray)
            or mask.dtype != np.bool_
            or mask.shape != frame.image_shape
            or not mask.any()
        ):
            return ToolResult(
                data={
                    **metadata,
                    "error": "SAM3 mask dimensions differ from the selected image",
                }
            )
        mask_id = self._store.register_mask(
            step=index, camera=resolved_camera, mask=mask
        )
        box = list(map_box(segment_box(mask, result.box), frame.image_shape, displayed))
        payload: dict[str, Any] = {
            **metadata,
            "mask_id": mask_id,
            "box": box,
        }
        if not frame.has_3d:
            payload["geometry_unavailable"] = "missing_depth"
            return ToolResult(data=payload)
        geometry = surface_geometry(self._transform_points(frame.sample_mask(mask)))
        if geometry is None:
            payload.update(
                dict.fromkeys(("world_xyz", "top_z_m", "size_xyz_m", "axis_yaw")),
                geometry_unavailable="insufficient depth points",
            )
            return ToolResult(data=payload)
        payload.update(geometry)
        return ToolResult(data=payload)

    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
    )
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
        if sum(v is not None for v in (pixel, box, mask_id)) != 1:
            return ToolResult(
                data={"error": "provide exactly one of pixel, box, or mask_id"}
            )
        if z_range_m is not None and z_range_m[0] > z_range_m[1]:
            return ToolResult(
                data={"error": "z_range_m must be [low,high] with low <= high"}
            )
        stored = None
        if mask_id is not None:
            if not mask_id.strip():
                return ToolResult(data={"error": "mask_id must be non-empty"})
            stored = self._store.get_mask(mask_id)
            if stored is None:
                return ToolResult(data={"error": f"unknown mask_id {mask_id}"})
            if camera is not None and camera != stored.camera:
                return ToolResult(
                    data={
                        "error": (
                            f"mask_id {mask_id} belongs to camera {stored.camera!r}, "
                            f"got {camera!r}"
                        )
                    }
                )
            if step is not None and step != stored.step:
                return ToolResult(
                    data={
                        "error": (
                            f"mask_id {mask_id} belongs to step {stored.step}, "
                            f"got {step}"
                        )
                    }
                )
            step, camera = stored.step, stored.camera
        elif step is None:
            return ToolResult(data={"error": "pixel and box require step"})
        elif camera is None:
            camera = self._depth_cameras[0]

        if camera not in self._depth_cameras:
            return ToolResult(
                data={
                    "error": (
                        f"Camera {camera!r} does not support 3-D back_project; "
                        f"choose from {', '.join(self._depth_cameras)}"
                    )
                }
            )
        resolved = self._resolve_view(camera, step)
        if isinstance(resolved, ToolResult):
            return resolved
        frame, displayed, metadata = resolved
        if not frame.has_3d:
            return ToolResult(
                data={
                    **metadata,
                    "error": "missing_depth: recorded view has no depth map",
                }
            )

        if pixel is not None:
            if z_range_m is not None:
                return ToolResult(data={"error": "z_range_m applies to box and mask"})
            if not _inside(pixel, displayed):
                return ToolResult(data={**metadata, "error": "pixel outside the image"})
            r, c = map_pixel(pixel, displayed, frame.image_shape)
            pts, valid = frame.sample_pixels([r], [c])
            samples = pts[valid]
        elif box is not None:
            r0, c0, r1, c1 = box
            h, w = displayed
            if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
                return ToolResult(
                    data={**metadata, "error": "box outside the image or empty"}
                )
            nr0, nc0, nr1, nc1 = map_box(box, displayed, frame.image_shape)
            samples = frame.sample_box(nr0, nc0, nr1, nc1)
        else:
            assert stored is not None
            samples = frame.sample_mask(stored.mask)

        points = self._transform_points(samples, z_range_m)
        needed = 1 if pixel is not None else MIN_REGION_POINTS
        if len(points) < needed:
            return ToolResult(
                data={
                    **metadata,
                    "error": f"insufficient depth: {len(points)} valid points",
                }
            )
        return ToolResult(
            data={
                **metadata,
                "world_xyz": _rounded(np.median(points, axis=0)),
            }
        )
