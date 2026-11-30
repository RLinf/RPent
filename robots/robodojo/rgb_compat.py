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

"""RGB estimation handlers for the existing RoboDojo coordinate tools."""

from itertools import product
from typing import Literal

import numpy as np

from robots.robodojo.rgb_geometry import estimate_rgb_xyz
from rpent.session import EnvState
from rpent.tools.base import ToolResult, tool_error

MAX_SEARCH_PIXELS = 32
_BATCH_SIZE = 8


def _candidate_xyz(point: dict) -> list[float] | None:
    xyz = point["world_xyz"]
    if point["status"] == "candidate" and xyz is not None and np.isfinite(xyz).all():
        return xyz
    return None


def back_project(
    state: EnvState,
    row: int,
    col: int,
    camera: Literal["cam_head", "cam_left_wrist", "cam_right_wrist"] = "cam_head",
    step: int | None = None,
) -> ToolResult:
    """Estimate one visible surface point from same-step RGB and calibration.

    Use the source camera and saved step. The result gives a candidate in world
    metres. If no match passes, world_xyz is null. Inspect the matching overlays.
    """
    result = estimate_rgb_xyz(
        state,
        view=camera.removeprefix("cam_"),
        pixels=[[row, col]],
        step=-1 if step is None else step,
    )
    if result.is_error:
        return result
    point = result.data.pop("points")[0]
    xyz = _candidate_xyz(point)
    result.data.update(point, camera=camera, pixel=[row, col], world_xyz=xyz)
    if xyz is None:
        result.data["status"] = "uncertain"
        result.data.update(
            tool_error("no_valid_world_points", "No consistent RGB match.").data
        )
    return result


def sample_world_xyz(
    env_state: EnvState,
    *,
    view: str,
    pixels: list[list[int]],
    step: int | None = None,
    neighborhood: int = 1,
) -> ToolResult:
    """Estimate world XYZ for saved [row,col] pixels from RGB and calibration.

    For each pixel, return the median of candidate points in its clipped square
    neighborhood. A radius of zero queries only the given pixels. One call may
    search at most 32 distinct pixels across all neighborhoods. Samples with
    no consistent match have null xyz. Inspect the matching overlays.
    """
    if type(neighborhood) is not int or not 0 <= neighborhood <= 32:
        return tool_error(
            "invalid_neighborhood", "Expected a radius from 0 through 32."
        )
    if not isinstance(pixels, list) or not 1 <= len(pixels) <= 256:
        return tool_error("invalid_pixels", "Provide 1–256 integer [row,col] pairs.")
    try:
        record = env_state.get(-1 if step is None else step)
    except (IndexError, KeyError, ValueError) as exc:
        return tool_error("missing_frame", str(exc))
    shape = record.state.get("view_specs", {}).get(view, {}).get("image_shape")
    if shape is None:
        return tool_error("view_not_found", "Saved RGB view unavailable.", view=view)
    height, width = shape
    windows, requested = [], set()
    for pixel in pixels:
        if (
            not isinstance(pixel, (list, tuple))
            or len(pixel) != 2
            or any(type(value) is not int for value in pixel)
        ):
            return tool_error("invalid_pixel", "Expected integer [row,col] pairs.")
        row, col = pixel
        if not (0 <= row < height and 0 <= col < width):
            return tool_error(
                "pixel_out_of_bounds",
                "Pixel is outside the saved RGB view.",
                pixel=pixel,
                shape=shape,
            )
        rows = range(max(0, row - neighborhood), min(height, row + neighborhood + 1))
        cols = range(max(0, col - neighborhood), min(width, col + neighborhood + 1))
        window = list(product(rows, cols))
        requested.update(window)
        if len(requested) > MAX_SEARCH_PIXELS:
            return tool_error(
                "rgb_search_limit",
                f"RGB localization can search {MAX_SEARCH_PIXELS} distinct pixels per call. "
                "Reduce neighborhood or split pixels across calls.",
            )
        windows.append(window)

    locations = sorted(requested)
    candidates, overlays, images = {}, [], []
    for start in range(0, len(locations), _BATCH_SIZE):
        batch = [list(pixel) for pixel in locations[start : start + _BATCH_SIZE]]
        result = estimate_rgb_xyz(
            env_state, view=view, pixels=batch, step=record.step_idx
        )
        if result.is_error:
            return result
        for point in result.data["points"]:
            xyz = _candidate_xyz(point)
            if xyz is not None:
                candidates[tuple(point["pixel_rc"])] = xyz
        overlays.extend(result.data.get("overlays", []))
        images.extend(result.images)
    samples = []
    for pixel, window in zip(pixels, windows, strict=True):
        points = [candidates[location] for location in window if location in candidates]
        samples.append(
            {
                "pixel": list(pixel),
                "valid": bool(points),
                "xyz": np.median(points, axis=0).tolist() if points else None,
                "valid_points": len(points),
                "valid_coordinates": [len(points)] * 3,
                "searched_points": len(window),
            }
        )
    data = result.to_dict()
    data.pop("points")
    data.update(
        success=bool(candidates),
        view=view,
        coordinate_space=view,
        image_shape=shape,
        pixel_order="row_col",
        coordinate_order="xyz",
        frame="world",
        unit="metre",
        neighborhood=neighborhood,
        samples=samples,
        overlays=overlays,
    )
    if not data["success"]:
        data.update(
            tool_error("no_valid_world_points", "No consistent RGB matches.").data
        )
    return ToolResult(data=data, images=images)
