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


@tool(readonly=True, exclude=("observations",))
def back_project(
    camera: Annotated[str, Field(min_length=1, max_length=128)],
    selection: ImageSelection,
    step: Annotated[int, Field(ge=-1)] = -1,
    *,
    observations: ObservationProvider,
) -> ToolResult:
    """Read visible surface coordinates in meters from one recorded RGB-D frame.

    Match camera, step and selection.image_shape [height, width]. Batch up to
    16 interior [row, col] pixels in points_rc. Each samples_xyz entry matches
    its input pixel, with null for invalid depth.

    Alternatively, use a tight half-open box_rc [top, left, bottom, right].
    All valid pixels count, including background. With n_valid >= 8, median_xyz
    gives axis medians and center_xyz uses the XY bounds midpoint with median Z.
    Verify object identity in the image before acting.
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
        data = measure_selection(observation, selection)
    except (ValueError, LookupError, OSError, RuntimeError) as exc:
        return ToolResult(data={"status": "error", "error": str(exc)})
    return ToolResult(data=data)


def measure_selection(obs: GeometryObservation, selection: ImageSelection) -> dict:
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
        top, left, bottom, right = box
        window = (slice(top, bottom), slice(left, right))
        xyz = obs.world_xyz[window][obs.valid_mask[window]]
        result.update(box_rc=box, n_valid=len(xyz))
        if len(xyz) < 8:
            result.update(
                status="need_observation", reason="insufficient_valid_surface_samples"
            )
            return result

        xy = xyz[:, :2]
        center_xy = (xy.min(axis=0) + xy.max(axis=0)) / 2.0
        median_xyz = np.median(xyz, axis=0).round(4).tolist()
        result.update(
            status="sampled",
            center_xyz=[*center_xy.round(4).tolist(), median_xyz[2]],
            median_xyz=median_xyz,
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
