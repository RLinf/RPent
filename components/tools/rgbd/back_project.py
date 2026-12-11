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

"""Read measured surfaces from a provider's calibrated image."""

from typing import Annotated, Any

import numpy as np
from pydantic import Field

from components.tools.rgbd.observation import (
    GeometryObservation,
    ImageSelection,
    MultiResolutionObservationProvider,
    ObservationProvider,
)
from rpent.tools import ToolResult, tool
from rpent.tools.world_coordinates import sample_world_map_region

_DEFAULT_MAX_POINTS = 32
_MAX_POINTS = 256


@tool(readonly=True, exclude=("observations",))
def back_project(
    camera: Annotated[str, Field(min_length=1, max_length=128)],
    selection: ImageSelection,
    step: Annotated[int, Field(ge=-1)] = -1,
    *,
    max_points: Annotated[
        int, Field(strict=True, ge=1, le=_MAX_POINTS)
    ] = _DEFAULT_MAX_POINTS,
    observations: ObservationProvider,
) -> ToolResult:
    """Read metric surface coordinates at known pixels without model inference.

    Set image_shape to the [height, width] of the recorded RGB image used to
    pick the coordinates. The camera and step must have a matching RGB-D
    observation at that size. Supply either points_rc (up to 16 [row, col]
    pairs in order) or a half-open box_rc [top, left, bottom, right]. The
    exclusive bottom and right edges may equal the image height and width.
    Invalid point queries keep their slot as null. A box returns up to
    max_points valid pixel/XYZ pairs in row-major order. The default is 32
    and the limit is 256. Larger sets are sampled evenly in that order.
    n_valid and visible_bounds_xyz describe all valid pixels. Confirm the
    intended object before using its coordinates.
    """
    try:
        selection = ImageSelection.model_validate(selection)
        if isinstance(observations, MultiResolutionObservationProvider):
            observation = observations.get_observation_at_shape(
                camera=camera, step=step, image_shape=selection.image_shape
            )
        else:
            observation = observations.get_observation(camera=camera, step=step)
        if observation.camera != camera or (step >= 0 and observation.step != step):
            raise ValueError("Provider returned a different camera or step.")
        data = measure_selection(observation, selection, max_points=max_points)
    except (ValueError, LookupError, OSError, RuntimeError) as exc:
        return ToolResult(data={"status": "error", "error": str(exc)})
    return ToolResult(data=data)


def measure_selection(
    obs: GeometryObservation,
    selection: ImageSelection,
    *,
    max_points: int = _DEFAULT_MAX_POINTS,
) -> dict:
    """Read the world map at the recorded pixels supplied by the caller."""
    image_shape = list(obs.rgb.shape[:2])
    if selection.image_shape != image_shape:
        raise ValueError(
            f"Use image_shape {image_shape} for the recorded {obs.camera} image "
            f"at step {obs.step}. Got {selection.image_shape}."
        )
    points, box = selection.points_rc, selection.box_rc
    result: dict[str, Any] = {
        "definition": "selected_surface_only",
        "evidence_status": "identity_unchecked",
        "image_shape": image_shape,
        "selection_image_shape": selection.image_shape,
        "world_frame_id": obs.world_frame_id,
        "step": obs.step,
        "camera": obs.camera,
        "units": "m",
    }
    if box is not None:
        if not 1 <= max_points <= _MAX_POINTS:
            raise ValueError(f"max_points must be between 1 and {_MAX_POINTS}.")
        top, left, bottom, right = box
        window = (slice(top, bottom), slice(left, right))
        xyz, box_points = sample_world_map_region(
            obs.world_xyz[window],
            obs.valid_mask[window],
            row_start=top,
            col_start=left,
            max_points=max_points,
        )
        result.update(
            box_rc=box,
            points=box_points,
            n_valid=len(xyz),
            returned_points=len(box_points),
        )
        if len(xyz):
            result.update(
                status="sampled",
                visible_bounds_xyz=[xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
            )
        else:
            result.update(
                status="need_observation", reason="no_valid_3d_in_selected_box"
            )
        return result

    assert points is not None
    rows, cols = np.asarray(points).T
    samples = obs.world_xyz[rows, cols]
    valid = obs.valid_mask[rows, cols]
    result["points_rc"] = points
    result["samples_xyz"] = [
        sample.tolist() if ok else None for sample, ok in zip(samples, valid)
    ]
    if valid.any():
        result["status"] = "sampled"
    else:
        result.update(
            status="need_observation", reason="no_valid_3d_at_selected_pixels"
        )
    return result
