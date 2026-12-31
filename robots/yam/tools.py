# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""YAM tool schemas and observation artifact helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from robots.yam.contracts import YAM_CAMERA_NAMES
from robots.yam.projection import (
    validate_camera_meta,
    validate_camera_meta_header,
    world_from_depth_region,
)
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.world_coordinates import (
    WorldMapQueries,
    WorldSource,
    box_statistics,
    load_world_source,
    pixel_statistics,
    prepare_view_artifacts,
    view_images,
)

_MAP_ERROR_MESSAGES = {
    "state_not_found": "The requested YAM state does not exist.",
    "view_not_found": "The requested view is unavailable.",
    "world_xyz_not_found": "This view has no persisted world map.",
    "world_xyz_shape": "A YAM world map must have shape [H,W,3].",
}

_YAM_QUERIES = WorldMapQueries(
    missing_state_message=_MAP_ERROR_MESSAGES["state_not_found"],
    missing_view_message=_MAP_ERROR_MESSAGES["view_not_found"],
    missing_world_message=_MAP_ERROR_MESSAGES["world_xyz_not_found"],
    invalid_shape_message=_MAP_ERROR_MESSAGES["world_xyz_shape"],
)


def _tool_error(code: str, message: str | None = None, **details: Any) -> ToolResult:
    resolved = message if message else _MAP_ERROR_MESSAGES.get(code, code)
    return ToolResult(
        data={"success": False, "error": {"code": code, "message": resolved, **details}}
    )


@dataclass(frozen=True)
class YamDepthWorldSource:
    """Lazy distortion-aware YAM world source backed by depth + camera_meta."""

    depth: np.ndarray
    camera_meta: dict[str, Any]

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.depth.shape[0]), int(self.depth.shape[1])

    def project_pixels(
        self, rows: np.ndarray | list[int], cols: np.ndarray | list[int]
    ) -> np.ndarray:
        rows_raw = np.asarray(rows)
        cols_raw = np.asarray(cols)
        if rows_raw.ndim != 1 or cols_raw.ndim != 1 or rows_raw.shape != cols_raw.shape:
            raise ValueError(
                "rows and cols must be 1D sequences of the same length, got shapes "
                f"{rows_raw.shape} and {cols_raw.shape}"
            )
        if rows_raw.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        if not np.issubdtype(rows_raw.dtype, np.integer) or not np.issubdtype(
            cols_raw.dtype, np.integer
        ):
            raise ValueError("rows and cols must contain integer pixel indices")
        row_arr = rows_raw.astype(np.intp, copy=False)
        col_arr = cols_raw.astype(np.intp, copy=False)
        height, width = self.shape
        if (
            (row_arr < 0).any()
            or (row_arr >= height).any()
            or (col_arr < 0).any()
            or (col_arr >= width).any()
        ):
            raise IndexError(
                f"pixel indices must be within [0, {height}) x [0, {width})"
            )
        transform, rays = validate_camera_meta(self.depth.shape, self.camera_meta)
        depth_values = np.asarray(self.depth[row_arr, col_arr], dtype=np.float32)
        world = (rays[row_arr, col_arr] * depth_values[:, None]) @ transform[
            :3, :3
        ].T + transform[:3, 3]
        world[~np.isfinite(depth_values) | (depth_values <= 0)] = np.nan
        return world.astype(np.float32)

    def project_region(
        self, row_start: int, col_start: int, row_end: int, col_end: int
    ) -> np.ndarray:
        return world_from_depth_region(
            self.depth, self.camera_meta, row_start, col_start, row_end, col_end
        )


def _build_yam_source(
    depth: np.ndarray,
    camera_meta: Any,
    shape: tuple[int, int],
    *,
    view: str,
    step_idx: int,
) -> tuple[WorldSource | None, ToolResult | None]:
    if not isinstance(camera_meta, dict):
        return (
            None,
            _tool_error(
                "world_xyz_invalid",
                "Recorded camera metadata must be a mapping.",
                view=view,
                step_idx=step_idx,
            ),
        )
    if camera_meta.get("projection_valid") is False:
        return (
            None,
            _tool_error(
                "projection_invalid",
                str(
                    camera_meta.get(
                        "projection_limitation", "frame and FK are not aligned"
                    )
                ),
                view=view,
                step_idx=step_idx,
            ),
        )
    if tuple(depth.shape) != tuple(shape):
        return (
            None,
            _tool_error(
                "world_xyz_shape",
                "A depth map must have shape [H,W].",
                actual_shape=list(depth.shape),
                expected_shape=list(shape),
                view=view,
                step_idx=step_idx,
            ),
        )
    try:
        validate_camera_meta_header(depth.shape, camera_meta)
    except ValueError as exc:
        return (
            None,
            _tool_error(
                "world_xyz_invalid",
                "The persisted camera calibration is invalid.",
                detail=str(exc),
                view=view,
                step_idx=step_idx,
            ),
        )
    return YamDepthWorldSource(depth=depth, camera_meta=camera_meta), None


def _load_view_source(
    env_state: EnvState,
    *,
    view: str,
    step: int | None,
) -> tuple[
    dict[str, Any] | None,
    WorldSource | np.ndarray | None,
    ToolResult | None,
]:
    """Load depth + camera_meta for lazy distortion-aware projection, or fall back to world_xyz."""
    state, source, error = load_world_source(
        env_state,
        view=view,
        step=step,
        queries=_YAM_QUERIES,
        depth_source_builder=_build_yam_source,
    )
    if error is not None:
        return None, None, error
    assert state is not None and source is not None
    return state, source, None


@tool(readonly=True, exclude=("env_state",))
def sample_world_xyz(
    env_state: EnvState,
    *,
    view: Literal["top", "left", "right"],
    pixels: Annotated[
        list[Annotated[list[int], Field(min_length=2, max_length=2)]],
        Field(min_length=1, max_length=256),
    ],
    step: int | None = None,
    neighborhood: Annotated[
        int, Field(ge=0, le=32, json_schema_extra={"default": 1})
    ] = 1,
) -> ToolResult:
    """Project same-frame YAM world xyz around [row,col] pixels on demand."""
    state, source, error = _load_view_source(env_state, view=view, step=step)
    if error is not None:
        return error
    assert state is not None and source is not None
    radius = int(neighborhood)
    if radius < 0 or radius > 32:
        return _tool_error("invalid_neighborhood", "neighborhood must be 0 through 32.")
    if not isinstance(pixels, list) or not pixels or len(pixels) > 256:
        return _tool_error(
            "invalid_pixels", "pixels must contain 1 to 256 [row,col] pairs."
        )
    height, width = source.shape[:2]
    is_array = isinstance(source, np.ndarray)
    samples = []
    for pixel in pixels:
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            return _tool_error(
                "invalid_pixel", "Every pixel must be [row,col].", pixel=pixel
            )
        row, col = int(pixel[0]), int(pixel[1])
        if row < 0 or row >= height or col < 0 or col >= width:
            return _tool_error(
                "pixel_out_of_bounds",
                "The pixel is outside this view's world map.",
                pixel=[row, col],
                shape=[height, width],
                view=view,
                valid_row_range=[0, height - 1],
                valid_col_range=[0, width - 1],
            )
        if is_array:
            stats = pixel_statistics(source, row, col, radius)
        else:
            r0 = max(0, row - radius)
            r1 = min(height, row + radius + 1)
            c0 = max(0, col - radius)
            c1 = min(width, col + radius + 1)
            try:
                patch = source.project_region(r0, c0, r1, c1)
            except (ValueError, RuntimeError) as exc:
                return _tool_error(
                    "projection_invalid",
                    str(exc),
                    view=view,
                    step_idx=state["step_idx"],
                )
            stats = pixel_statistics(patch, row - r0, col - c0, radius)
        if stats is None:
            return _tool_error(
                "no_valid_world_points",
                "The requested pixel neighborhood has no finite xyz.",
                pixel=[row, col],
            )
        xyz, valid_points, _ = stats
        samples.append(
            {
                "pixel": [row, col],
                "valid": True,
                "xyz": xyz,
                "valid_points": valid_points,
            }
        )
    payload = {
        "success": True,
        "step_idx": state["step_idx"],
        "view": view,
        "coordinate_space": view,
        "image_shape": [height, width],
        "pixel_order": "row_col",
        "coordinate_order": "xyz",
        "frame": "left_base",
        "unit": "metre",
        "neighborhood": radius,
        "samples": samples,
    }
    return ToolResult(data=payload)


@tool(readonly=True, exclude=("env_state",))
def query_world_map(
    env_state: EnvState,
    *,
    view: Literal["top", "left", "right"],
    bbox: Annotated[list[int], Field(min_length=4, max_length=4)],
    step: int | None = None,
    max_points: Annotated[
        int, Field(ge=1, le=4096, json_schema_extra={"default": 256})
    ] = 256,
) -> ToolResult:
    """Project deterministic world-xyz samples from a half-open bbox on demand."""
    state, source, error = _load_view_source(env_state, view=view, step=step)
    if error is not None:
        return error
    assert state is not None and source is not None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return _tool_error(
            "invalid_bbox", "bbox must be [row_start,col_start,row_end,col_end]."
        )
    bounds = list(map(int, bbox))
    row_start, col_start, row_end, col_end = bounds
    height, width = source.shape[:2]
    if not (0 <= row_start < row_end <= height and 0 <= col_start < col_end <= width):
        return _tool_error(
            "bbox_out_of_bounds",
            "bbox must be a non-empty half-open region inside the view.",
            bbox=bounds,
            shape=[height, width],
        )
    limit = int(max_points)
    if limit < 1 or limit > 4096:
        return _tool_error("invalid_max_points", "max_points must be 1 through 4096.")
    if isinstance(source, np.ndarray):
        stats = box_statistics(source, bounds, limit)
    else:
        try:
            patch = source.project_region(row_start, col_start, row_end, col_end)
        except (ValueError, RuntimeError) as exc:
            return _tool_error(
                "projection_invalid",
                str(exc),
                view=view,
                step_idx=state["step_idx"],
            )
        stats = box_statistics(
            patch, [0, 0, row_end - row_start, col_end - col_start], limit
        )
        if stats is not None:
            stats["points"] = [
                {
                    "pixel": [p["pixel"][0] + row_start, p["pixel"][1] + col_start],
                    "xyz": p["xyz"],
                }
                for p in stats["points"]
            ]
    if stats is None:
        return _tool_error(
            "no_valid_world_points",
            "The requested region contains no finite world coordinates.",
            bbox=bounds,
        )
    payload = {
        "success": True,
        "step_idx": state["step_idx"],
        "view": view,
        "coordinate_space": view,
        "image_shape": [height, width],
        "bbox": bounds,
        "bbox_interval": "half_open",
        "pixel_order": "row_col",
        "coordinate_order": "xyz",
        "frame": "left_base",
        "unit": "metre",
        **stats,
    }
    return ToolResult(data=payload)


def dump_observation(
    observation: dict[str, Any],
    *,
    env_state: EnvState,
    status: dict[str, Any],
    log: dict[str, Any] | None,
) -> StepRecord:
    step_idx = 0 if env_state.latest_step is None else env_state.latest_step + 1
    paths, view_specs, files = prepare_view_artifacts(
        env_state, observation["views"], step=step_idx
    )
    for view_name, spec in view_specs.items():
        view = observation["views"][view_name]
        if "world_xyz_limitation" in view:
            spec["world_xyz_limitation"] = view["world_xyz_limitation"]

    state = {
        "step_idx": step_idx,
        "task_id": observation["task_id"],
        "task_language": observation["task_language"],
        "robot_state": observation["robot_state"],
        "episode_status": status,
        "artifacts": paths,
        "view_specs": view_specs,
        "log": log,
    }
    with env_state.record_step(
        state=state,
        terminated=status.get("eval_success") is True,
        truncated=bool(
            status.get("terminal_event") in {"failure", "abort"}
            or status.get("stop_requested")
            or int(status["take_action_cnt"]) >= int(status["step_lim"])
        ),
        command=(log or {}).get("command"),
        result=(log or {}).get("result"),
        elapsed_s=(log or {}).get("elapsed_s"),
        extras={"task_language": observation.get("task_language")},
    ) as recorded_step:
        for name, value in files:
            env_state.save(name, value, step=recorded_step)
    return env_state.get(step_idx)


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read one synchronized YAM state and image artifacts."""
    try:
        record = state.get(step)
    except Exception as error:
        payload = {"error": f"state step not available: {error}"}
        return ToolResult(data=payload)
    result = {
        "step": record.step_idx,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "state": record.state,
        "artifacts": sorted(record.artifacts),
        "task_language": record.extras.get("task_language"),
        "log": {
            "command": record.command,
            "result": record.result,
            "elapsed_s": record.elapsed_s,
        },
    }
    return ToolResult.from_images(result, view_images(state, record, YAM_CAMERA_NAMES))
