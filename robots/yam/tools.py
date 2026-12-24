# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""YAM tool schemas and observation artifact helpers."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from robots.yam.contracts import YAM_CAMERA_NAMES
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.world_coordinates import (
    artifact_name,
    box_statistics,
    load_world_xyz,
    pixel_statistics,
    prepare_view_artifacts,
)

_MAP_ERROR_MESSAGES = {
    "state_not_found": "The requested YAM state does not exist.",
    "view_not_found": "The requested view is unavailable.",
    "world_xyz_not_found": "This view has no persisted world map.",
    "world_xyz_shape": "A YAM world map must have shape [H,W,3].",
}


def _tool_error(code: str, message: str, **details: Any) -> ToolResult:
    message = _MAP_ERROR_MESSAGES.get(code, message)
    return ToolResult(
        data={"success": False, "error": {"code": code, "message": message, **details}}
    )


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
    """Read persisted same-frame YAM world xyz around [row,col] pixels."""
    state, world, error = load_world_xyz(env_state, view=view, step=step)
    if error is not None:
        return _tool_error(**error.data["error"])
    assert state is not None and world is not None
    radius = int(neighborhood)
    if radius < 0 or radius > 32:
        return _tool_error("invalid_neighborhood", "neighborhood must be 0 through 32.")
    if not isinstance(pixels, list) or not pixels or len(pixels) > 256:
        return _tool_error(
            "invalid_pixels", "pixels must contain 1 to 256 [row,col] pairs."
        )
    height, width = world.shape[:2]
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
        stats = pixel_statistics(world, row, col, radius)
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
    """Read deterministic world-xyz samples from a half-open bbox."""
    state, world, error = load_world_xyz(env_state, view=view, step=step)
    if error is not None:
        return _tool_error(**error.data["error"])
    assert state is not None and world is not None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return _tool_error(
            "invalid_bbox", "bbox must be [row_start,col_start,row_end,col_end]."
        )
    bounds = list(map(int, bbox))
    row_start, col_start, row_end, col_end = bounds
    height, width = world.shape[:2]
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
    stats = box_statistics(world, bounds, limit)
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
    cameras = ((view, artifact_name(view, "rgb")) for view in YAM_CAMERA_NAMES)
    images = [image for _, _, image in state.iter_recorded_images(record, cameras)]
    return ToolResult(data=result, images=images)
