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

"""Observation view artifacts and read-only queries over saved world maps."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from rpent.session import EnvState, StepRecord
from rpent.spatial.projection import (
    CameraAxes,
    back_project_pixels,
    validate_calibration,
)
from rpent.tools.base import ToolResult, tool, tool_error
from rpent.tools.media import CameraMetadata, recorded_image

_ARTIFACT_SUFFIXES = {
    "rgb": ".png",
    "depth": ".npy",
    "world_xyz": ".npy",
    "camera_meta": ".json",
}
_LAZY_ARTIFACT_FIELDS = ("rgb", "depth", "camera_meta")


def artifact_name(view: str, field: str) -> str:
    """Return the persisted filename for a view and observation field.

    Args:
        view: Artifact view name.
        field: One of rgb, depth, world_xyz, or camera_meta.

    Returns:
        Filename with the field's storage extension.
    """
    return f"{view}_{field}{_ARTIFACT_SUFFIXES[field]}"


def prepare_view_artifacts(
    env_state: EnvState, views: dict[str, dict[str, Any]], *, step: int
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]], list[tuple[str, Any]]]:
    """Build paths, view specs and ordered files for one recorded observation.

    Values are borrowed from the views. The caller saves them inside its
    record_step block, after adding any platform-specific metadata.
    """
    paths: dict[str, dict[str, str]] = {}
    view_specs: dict[str, dict[str, Any]] = {}
    files: list[tuple[str, Any]] = []
    for view_name, view in views.items():
        view_paths = {}
        for field in _LAZY_ARTIFACT_FIELDS:
            if field in view:
                name = artifact_name(view_name, field)
                view_paths[field] = str(env_state.artifact_path(name, step=step))
                files.append((name, view[field]))
        paths[view_name] = view_paths
        shape_source = next(
            (np.asarray(view[field]) for field in ("rgb", "depth") if field in view),
            None,
        )
        if shape_source is not None and shape_source.ndim >= 2:
            view_specs[view_name] = {
                "coordinate_space": view_name,
                "image_shape": [int(shape_source.shape[0]), int(shape_source.shape[1])],
                "pixel_order": "row_col",
            }
    return paths, view_specs, files


@runtime_checkable
class WorldSource(Protocol):
    """On-demand projection source over a single recorded view."""

    @property
    def shape(self) -> tuple[int, int]: ...

    def project_pixels(
        self, rows: np.ndarray | list[int], cols: np.ndarray | list[int]
    ) -> np.ndarray: ...

    def project_region(
        self, row_start: int, col_start: int, row_end: int, col_end: int
    ) -> np.ndarray: ...


class DepthSourceBuilder(Protocol):
    """Factory that builds a custom :class:`WorldSource` from depth and camera metadata."""

    def __call__(
        self,
        depth: np.ndarray,
        camera_meta: Any,
        shape: tuple[int, int],
        *,
        view: str,
        step_idx: int,
    ) -> tuple[WorldSource | None, ToolResult | None]: ...


@dataclass(frozen=True)
class DepthWorldSource:
    """Lazy view over depth.npy + camera_meta.json with zero full-map caching."""

    depth: np.ndarray
    intrinsic: np.ndarray
    cam2world: np.ndarray
    camera_axes: CameraAxes = "opengl"
    mask_invalid: bool = True

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.depth.shape[0]), int(self.depth.shape[1])

    def project_pixels(
        self, rows: np.ndarray | list[int], cols: np.ndarray | list[int]
    ) -> np.ndarray:
        return back_project_pixels(
            self.depth,
            rows,
            cols,
            self.intrinsic,
            self.cam2world,
            camera_axes=self.camera_axes,
            mask_invalid=self.mask_invalid,
        )

    def project_region(
        self, row_start: int, col_start: int, row_end: int, col_end: int
    ) -> np.ndarray:
        rows_grid, cols_grid = np.indices((row_end - row_start, col_end - col_start))
        return self.project_pixels(
            (rows_grid + row_start).ravel(),
            (cols_grid + col_start).ravel(),
        ).reshape(row_end - row_start, col_end - col_start, 3)


def _extract_camera_calibration(
    camera_meta: Any, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, str]:
    if not isinstance(camera_meta, dict):
        raise ValueError("camera metadata must be a JSON object")
    raw_k = camera_meta.get("intrinsic_K")
    if raw_k is None:
        raw_k = camera_meta.get("intrinsic_matrix")
    raw_pose = camera_meta.get("cam2world_gl")
    if raw_pose is None:
        raw_pose = camera_meta.get("extrinsic_matrix")
    camera_axes = camera_meta.get("camera_axes", "opengl")
    if raw_k is None:
        raise ValueError("camera metadata missing 'intrinsic_K' or 'intrinsic_matrix'")
    if raw_pose is None:
        raise ValueError("camera metadata missing 'cam2world_gl' or 'extrinsic_matrix'")
    if camera_axes == "opencv":
        axes: CameraAxes = "opencv"
    elif camera_axes == "opengl":
        axes = "opengl"
    else:
        raise ValueError(
            f"camera_axes must be 'opencv' or 'opengl', got {camera_axes!r}"
        )
    intrinsic, cam2world_cv = validate_calibration(raw_k, raw_pose, axes)
    height, width = shape
    if "height" in camera_meta or "width" in camera_meta:
        meta_height = camera_meta.get("height")
        meta_width = camera_meta.get("width")
        if (
            isinstance(meta_height, bool)
            or isinstance(meta_width, bool)
            or meta_height != height
            or meta_width != width
        ):
            raise ValueError(
                "depth shape does not match camera metadata: "
                f"depth={shape}, metadata=({meta_height}, {meta_width})"
            )
    return intrinsic, cam2world_cv, "opencv"


def _validate_view_spec(
    state: dict[str, Any],
    *,
    view: str,
    actual_step: int,
    shape: tuple[int, int],
) -> ToolResult | None:
    specs = state.get("view_specs", {})
    spec = specs.get(view, {}) if isinstance(specs, dict) else None
    expected = {
        "coordinate_space": view,
        "image_shape": list(shape),
        "pixel_order": "row_col",
    }
    if (
        not isinstance(spec, dict)
        or type(state.get("step_idx")) is not int
        or state["step_idx"] != actual_step
        or any(key in spec and spec[key] != value for key, value in expected.items())
    ):
        return tool_error(
            "world_xyz_mismatch",
            "Recorded view metadata does not match the world map.",
            step_idx=actual_step,
            expected=expected,
            actual=spec,
        )
    return None


@dataclass(frozen=True)
class WorldMapQueries:
    """Read saved world maps with a platform's error messages and sampling policy."""

    missing_state_message: str = "The requested state artifact does not exist."
    missing_view_message: str = "The requested view is unavailable in this state."
    missing_world_message: str = "The requested view has no persisted world map."
    invalid_shape_message: str = "A world map must have shape [H,W,3]."
    per_axis_median: bool = False
    mask_invalid: bool = True

    @tool(readonly=True, exclude=("env_state",))
    def sample_world_xyz(
        self,
        env_state: EnvState,
        *,
        view: str,
        pixels: Annotated[
            list[Annotated[list[int], Field(min_length=2, max_length=2)]],
            Field(min_length=1, max_length=256),
        ],
        step: int | None = None,
        neighborhood: Annotated[
            int, Field(ge=0, le=32, json_schema_extra={"default": 1})
        ] = 1,
    ) -> ToolResult:
        """Project same-frame world xyz around [row,col] pixels on demand. The view is also the pixel coordinate space: use the exact view whose RGB supplied the pixels. The current state's view_specs gives each view's [height,width]. This is read-only and does not render or move the robot.

        Args:
            view: Artifact view and pixel coordinate space. It must match the RGB image used to choose pixels.
        """
        state, source, error = load_world_source(
            env_state, view=view, step=step, queries=self
        )
        if error is not None:
            return error
        assert state is not None and source is not None
        return _sample_pixels(
            source, state, view, pixels, neighborhood, per_axis=self.per_axis_median
        )

    @tool(readonly=True, exclude=("env_state",))
    def query_world_map(
        self,
        env_state: EnvState,
        *,
        view: str,
        bbox: Annotated[list[int], Field(min_length=4, max_length=4)],
        step: int | None = None,
        max_points: Annotated[
            int, Field(ge=1, le=4096, json_schema_extra={"default": 256})
        ] = 256,
    ) -> ToolResult:
        """Project deterministic world-xyz samples from a half-open [row_start,col_start,row_end,col_end] region on demand. The view is also the bbox coordinate space and must match the source RGB artifact; view_specs gives [height,width]. This is read-only.

        Args:
            view: Artifact view and bbox coordinate space. It must match the RGB image used to choose the bbox.
        """
        state, source, error = load_world_source(
            env_state, view=view, step=step, queries=self
        )
        if error is not None:
            return error
        assert state is not None and source is not None
        return _query_box(source, state, view, bbox, max_points)


_default_queries = WorldMapQueries()
sample_world_xyz = _default_queries.sample_world_xyz
query_world_map = _default_queries.query_world_map


def view_images(
    state: EnvState, record: StepRecord, views: tuple[str, ...]
) -> Iterator[tuple[bytes, CameraMetadata]]:
    """Load the available RGB images in the robot's display order."""
    for view in views:
        name = artifact_name(view, "rgb")
        if name in record.artifacts:
            try:
                raw = state.load_bytes(name, step=record.step_idx)
            except FileNotFoundError:
                continue
            yield recorded_image(
                raw,
                record,
                view,
                name,
                world=artifact_name(view, "world_xyz"),
                depth=artifact_name(view, "depth"),
            )


def load_world_source(
    env_state: EnvState,
    *,
    view: str,
    step: int | None,
    queries: WorldMapQueries = _default_queries,
    depth_source_builder: DepthSourceBuilder | None = None,
) -> tuple[dict[str, Any] | None, WorldSource | np.ndarray | None, ToolResult | None]:
    """Open a lazy depth+camera_meta source, falling back to legacy world_xyz.npy."""
    requested_step = -1 if step is None else step
    if type(requested_step) is not int:
        return (
            None,
            None,
            tool_error("state_not_found", "Expected an integer step.", step=step),
        )
    try:
        record = env_state.get(requested_step)
    except Exception:
        return (
            None,
            None,
            tool_error(
                "state_not_found",
                queries.missing_state_message,
                step=requested_step,
            ),
        )
    state = record.state
    actual_step = record.step_idx
    views = state.get("artifacts", {})
    if view not in views:
        return (
            None,
            None,
            tool_error(
                "view_not_found",
                queries.missing_view_message,
                view=view,
                available_views=sorted(views) if isinstance(views, dict) else [],
            ),
        )
    depth_name = artifact_name(view, "depth")
    meta_name = artifact_name(view, "camera_meta")
    if depth_name in record.artifacts and meta_name in record.artifacts:
        try:
            depth = np.load(
                env_state.artifact_path(depth_name, step=actual_step), mmap_mode="r"
            )
            camera_meta = env_state.load(meta_name, step=actual_step)
        except Exception as error:
            return (
                None,
                None,
                tool_error(
                    "world_xyz_invalid",
                    "The persisted depth or camera metadata cannot be read.",
                    detail=str(error),
                ),
            )
        if depth.ndim != 2:
            return (
                None,
                None,
                tool_error(
                    "world_xyz_shape",
                    "A depth map must have shape [H,W].",
                    actual_shape=list(depth.shape),
                ),
            )
        shape = (int(depth.shape[0]), int(depth.shape[1]))
        if depth_source_builder is not None:
            source, error = depth_source_builder(
                depth, camera_meta, shape, view=view, step_idx=actual_step
            )
            if error is not None:
                return None, None, error
            spec_error = _validate_view_spec(
                state, view=view, actual_step=actual_step, shape=shape
            )
            if spec_error is not None:
                return None, None, spec_error
            return state, source, None
        try:
            intrinsic, cam2world, camera_axes = _extract_camera_calibration(
                camera_meta, shape
            )
        except Exception as error:
            return (
                None,
                None,
                tool_error(
                    "world_xyz_invalid",
                    "The persisted camera calibration is invalid.",
                    detail=str(error),
                ),
            )
        spec_error = _validate_view_spec(
            state, view=view, actual_step=actual_step, shape=shape
        )
        if spec_error is not None:
            return None, None, spec_error
        return (
            state,
            DepthWorldSource(
                depth=depth,
                intrinsic=intrinsic,
                cam2world=cam2world,
                camera_axes=camera_axes,
                mask_invalid=queries.mask_invalid,
            ),
            None,
        )
    return load_world_xyz(env_state, view=view, step=step, queries=queries)


def load_world_xyz(
    env_state: EnvState,
    *,
    view: str,
    step: int | None,
    queries: WorldMapQueries = _default_queries,
) -> tuple[dict[str, Any] | None, np.ndarray | None, ToolResult | None]:
    """Load a saved world map without rendering or accessing the environment.

    Args:
        env_state: Recorded observations and their artifacts.
        view: View whose world map should be loaded.
        step: Recorded step index, or None for the latest observation.
        queries: Error messages for this set of recorded views.

    Returns:
        State and world map on success, or a structured tool error.
    """
    requested_step = -1 if step is None else step
    if type(requested_step) is not int:
        return (
            None,
            None,
            tool_error("state_not_found", "Expected an integer step.", step=step),
        )
    try:
        record = env_state.get(requested_step)
    except Exception:
        return (
            None,
            None,
            tool_error(
                "state_not_found",
                queries.missing_state_message,
                step=requested_step,
            ),
        )
    state = record.state
    actual_step = record.step_idx
    views = state.get("artifacts", {})
    if view not in views:
        return (
            None,
            None,
            tool_error(
                "view_not_found",
                queries.missing_view_message,
                view=view,
                available_views=sorted(views) if isinstance(views, dict) else [],
            ),
        )
    world_name = artifact_name(view, "world_xyz")
    if world_name not in record.artifacts:
        return (
            None,
            None,
            tool_error(
                "world_xyz_not_found",
                queries.missing_world_message,
                view=view,
                step_idx=actual_step,
            ),
        )
    try:
        world = env_state.load(world_name, step=actual_step)
    except Exception as error:
        return (
            None,
            None,
            tool_error(
                "world_xyz_invalid",
                "The persisted world map cannot be read.",
                detail=str(error),
            ),
        )
    if world.ndim != 3 or world.shape[2] != 3:
        return (
            None,
            None,
            tool_error(
                "world_xyz_shape",
                queries.invalid_shape_message,
                actual_shape=list(world.shape),
            ),
        )
    spec_error = _validate_view_spec(
        state,
        view=view,
        actual_step=actual_step,
        shape=(int(world.shape[0]), int(world.shape[1])),
    )
    if spec_error is not None:
        return None, None, spec_error
    return state, np.asarray(world), None


def pixel_statistics(
    world: np.ndarray,
    row: int,
    col: int,
    radius: int,
    *,
    per_axis: bool = False,
) -> tuple[list[float], int, list[int]] | None:
    """Return median XYZ, complete point count and axis counts for a clipped window.

    By default only complete points contribute. With per_axis, each axis can
    use a different set of pixels. Return None if any axis lacks a usable value.
    """
    height, width = world.shape[:2]
    region = world[
        max(0, row - radius) : min(height, row + radius + 1),
        max(0, col - radius) : min(width, col + radius + 1),
    ].reshape(-1, 3)
    finite = np.isfinite(region)
    complete = finite.all(axis=1)
    valid_points = int(complete.sum())
    counts = finite.sum(axis=0).tolist() if per_axis else [valid_points] * 3
    if not all(counts):
        return None
    xyz = (
        np.nanmedian(region, axis=0)
        if per_axis
        else np.median(region[complete], axis=0)
    )
    return xyz.tolist(), valid_points, counts


def box_statistics(
    world: np.ndarray, bbox: list[int], max_points: int
) -> dict[str, Any] | None:
    """Summarize complete points in a validated half-open box, or return None if empty.

    The sample limit affects only the returned points. Statistics cover every
    finite XYZ triple in the box.
    """
    row_start, col_start, row_end, col_end = bbox
    region = world[row_start:row_end, col_start:col_end]
    local_rows, local_cols = np.nonzero(np.isfinite(region).all(axis=2))
    if not len(local_rows):
        return None
    xyz = region[local_rows, local_cols]
    if len(xyz) > max_points:
        indices = np.linspace(0, len(xyz) - 1, max_points).astype(int)
    else:
        indices = np.arange(len(xyz))
    points = [
        {
            "pixel": [
                int(row_start + local_rows[index]),
                int(col_start + local_cols[index]),
            ],
            "xyz": xyz[index].tolist(),
        }
        for index in indices
    ]
    return {
        "valid_points": int(len(xyz)),
        "returned_points": len(points),
        "xyz_min": np.min(xyz, axis=0).tolist(),
        "xyz_max": np.max(xyz, axis=0).tolist(),
        "xyz_median": np.median(xyz, axis=0).tolist(),
        "points": points,
    }


def _slice_region(
    source: WorldSource | np.ndarray,
    row_start: int,
    col_start: int,
    row_end: int,
    col_end: int,
) -> np.ndarray:
    if isinstance(source, WorldSource):
        return source.project_region(row_start, col_start, row_end, col_end)
    return source[row_start:row_end, col_start:col_end]


def _sample_pixels(
    world: WorldSource | np.ndarray,
    state: dict[str, Any],
    view: str,
    pixels: list[list[int]],
    neighborhood: int,
    *,
    per_axis: bool,
) -> ToolResult:
    radius = int(neighborhood)
    if radius < 0 or radius > 32:
        return tool_error(
            "invalid_neighborhood",
            "neighborhood must be an integer from 0 through 32.",
        )
    if not isinstance(pixels, list) or not pixels or len(pixels) > 256:
        return tool_error(
            "invalid_pixels",
            "pixels must contain between 1 and 256 [row,col] pairs.",
        )
    height, width = world.shape[:2]
    samples: list[dict[str, Any]] = []
    for pixel in pixels:
        if (
            not isinstance(pixel, (list, tuple))
            or len(pixel) != 2
            or not all(isinstance(value, (int, np.integer)) for value in pixel)
        ):
            return tool_error(
                "invalid_pixel",
                "Every pixel must be an integer [row,col] pair.",
                pixel=pixel,
            )
        row, col = (int(pixel[0]), int(pixel[1]))
        if row < 0 or row >= height or col < 0 or col >= width:
            return tool_error(
                "pixel_out_of_bounds",
                "The pixel is outside this view's world map. Use the exact "
                "artifact view whose RGB supplied the pixel; do not reuse "
                "high-resolution pixels with a base-resolution view.",
                pixel=[row, col],
                shape=[height, width],
                view=view,
                coordinate_space=view,
                valid_row_range=[0, height - 1],
                valid_col_range=[0, width - 1],
            )
        r0 = max(0, row - radius)
        r1 = min(height, row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(width, col + radius + 1)
        try:
            region = _slice_region(world, r0, c0, r1, c1)
        except (ValueError, RuntimeError) as error:
            return tool_error(
                "world_xyz_invalid",
                "The persisted depth or camera calibration cannot be projected.",
                detail=str(error),
            )
        stats = pixel_statistics(region, 0, 0, max(r1 - r0, c1 - c0), per_axis=per_axis)
        if stats is None:
            return tool_error(
                "no_valid_world_points",
                "The requested pixel neighborhood has no finite xyz coordinate.",
                pixel=[row, col],
                neighborhood=radius,
            )
        xyz, valid_points, valid_coordinates = stats
        samples.append(
            {
                "pixel": [row, col],
                "valid": True,
                "xyz": xyz,
                "valid_points": valid_points,
                "valid_coordinates": valid_coordinates,
            }
        )
    return ToolResult(
        data={
            "success": True,
            "step_idx": state["step_idx"],
            "view": view,
            "coordinate_space": view,
            "image_shape": [height, width],
            "pixel_order": "row_col",
            "coordinate_order": "xyz",
            "frame": "world",
            "unit": "metre",
            "neighborhood": radius,
            "samples": samples,
        }
    )


def _query_box(
    world: WorldSource | np.ndarray,
    state: dict[str, Any],
    view: str,
    bbox: list[int],
    max_points: int,
) -> ToolResult:
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not all(isinstance(value, (int, np.integer)) for value in bbox)
    ):
        return tool_error(
            "invalid_bbox",
            "bbox must be [row_start,col_start,row_end,col_end].",
        )
    bounds = list(map(int, bbox))
    row_start, col_start, row_end, col_end = bounds
    height, width = world.shape[:2]
    if not (0 <= row_start < row_end <= height and 0 <= col_start < col_end <= width):
        return tool_error(
            "bbox_out_of_bounds",
            "bbox must be a non-empty half-open region inside this view's "
            "world map. Use the exact artifact view whose RGB supplied the "
            "bbox coordinates.",
            bbox=bounds,
            shape=[height, width],
            view=view,
            coordinate_space=view,
            valid_bbox=[0, 0, height, width],
        )
    limit = int(max_points)
    if limit < 1 or limit > 4096:
        return tool_error(
            "invalid_max_points",
            "max_points must be an integer from 1 through 4096.",
        )
    if isinstance(world, WorldSource):
        try:
            region = world.project_region(row_start, col_start, row_end, col_end)
        except (ValueError, RuntimeError) as error:
            return tool_error(
                "world_xyz_invalid",
                "The persisted depth or camera calibration cannot be projected.",
                detail=str(error),
            )
        stats = box_statistics(
            region, [0, 0, row_end - row_start, col_end - col_start], limit
        )
        if stats is not None:
            for point in stats["points"]:
                point["pixel"] = [
                    point["pixel"][0] + row_start,
                    point["pixel"][1] + col_start,
                ]
    else:
        stats = box_statistics(world, bounds, limit)
    if stats is None:
        return tool_error(
            "no_valid_world_points",
            "The requested region contains no finite world coordinates.",
            bbox=bounds,
        )
    return ToolResult(
        data={
            "success": True,
            "step_idx": state["step_idx"],
            "view": view,
            "coordinate_space": view,
            "image_shape": [height, width],
            "bbox": bounds,
            "bbox_interval": "half_open",
            "pixel_order": "row_col",
            "coordinate_order": "xyz",
            "frame": "world",
            "unit": "metre",
            **stats,
        }
    )
