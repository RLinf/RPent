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
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from rpent.session import EnvState, StepRecord
from rpent.tools.base import ToolResult, tool, tool_error
from rpent.tools.observation import CameraMetadata, png_shape, recorded_image

_ARTIFACT_SUFFIXES = {
    "rgb": ".png",
    "depth": ".npy",
    "world_xyz": ".npy",
    "camera_meta": ".json",
}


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
        for field in _ARTIFACT_SUFFIXES:
            if field in view:
                name = artifact_name(view_name, field)
                view_paths[field] = str(env_state.artifact_path(name, step=step))
                files.append((name, view[field]))
        paths[view_name] = view_paths
        shape_source = next(
            (
                np.asarray(view[field])
                for field in ("rgb", "world_xyz", "depth")
                if field in view
            ),
            None,
        )
        if shape_source is not None and shape_source.ndim >= 2:
            view_specs[view_name] = {
                "coordinate_space": view_name,
                "image_shape": [int(shape_source.shape[0]), int(shape_source.shape[1])],
                "pixel_order": "row_col",
            }
    return paths, view_specs, files


@dataclass(frozen=True)
class WorldMapQueries:
    """Read saved world maps with a platform's error messages and sampling policy."""

    missing_state_message: str = "The requested state artifact does not exist."
    invalid_shape_message: str = "A world map must have shape [H,W,3]."
    per_axis_median: bool = False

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
        """Read persisted same-frame world xyz around [row,col] pixels. The view is also the pixel coordinate space: use the exact view whose RGB supplied the pixels. The current state's view_specs gives each view's [height,width]. This is read-only and does not render or move the robot.

        Args:
            view: Artifact view and pixel coordinate space. It must match the RGB image used to choose pixels.
        """
        state, world, error = load_world_xyz(
            env_state, view=view, step=step, queries=self
        )
        if error is not None:
            return error
        assert state is not None and world is not None
        return _sample_pixels(
            world, state, view, pixels, neighborhood, per_axis=self.per_axis_median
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
        """Read deterministic world-xyz samples from a half-open [row_start,col_start,row_end,col_end] region. The view is also the bbox coordinate space and must match the source RGB artifact; view_specs gives [height,width]. This is read-only.

        Args:
            view: Artifact view and bbox coordinate space. It must match the RGB image used to choose the bbox.
        """
        state, world, error = load_world_xyz(
            env_state, view=view, step=step, queries=self
        )
        if error is not None:
            return error
        assert state is not None and world is not None
        return _query_box(world, state, view, bbox, max_points)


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
                raw, record, view, name, world=artifact_name(view, "world_xyz")
            )


def validate_world_map(
    state: EnvState, record: StepRecord, image: str, world: np.ndarray
) -> None:
    """Check a native world map against the recorded RGB header when available."""
    if world.ndim != 3 or world.shape[2] != 3:
        raise ValueError(f"Expected world map shape [H,W,3], got {world.shape}")
    if image in record.artifacts:
        with state.artifact_path(image, step=record.step_idx).open("rb") as file:
            shape = png_shape(file.read(24))
        if shape != world.shape[:2]:
            raise ValueError(
                f"{image} shape {shape} does not match world map {world.shape[:2]}"
            )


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
                "The requested view is unavailable in this state.",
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
                "The requested view has no persisted world map.",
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
    specs = state.get("view_specs", {})
    spec = specs.get(view, {}) if isinstance(specs, dict) else None
    expected = {
        "coordinate_space": view,
        "image_shape": list(world.shape[:2]),
        "pixel_order": "row_col",
    }
    if (
        not isinstance(spec, dict)
        or type(state.get("step_idx")) is not int
        or state["step_idx"] != actual_step
        or any(key in spec and spec[key] != value for key, value in expected.items())
    ):
        return (
            None,
            None,
            tool_error(
                "world_xyz_mismatch",
                "Recorded view metadata does not match the world map.",
                step_idx=actual_step,
                expected=expected,
                actual=spec,
            ),
        )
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


def _sample_pixels(
    world: np.ndarray,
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
        stats = pixel_statistics(world, row, col, radius, per_axis=per_axis)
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
    world: np.ndarray,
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
