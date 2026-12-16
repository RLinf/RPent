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


"""Adapt recorded LIBERO camera views to the shared RGB-D observation interface."""

from __future__ import annotations

from collections.abc import Iterable
from uuid import uuid4

import numpy as np
from PIL import Image

from components.tools.rgbd.observation import GeometryObservation
from rpent.session import EnvState, StepRecord


def recorded_rgbd_artifacts(
    state: EnvState, record: StepRecord, camera: str
) -> Iterable[tuple[str, str, str]]:
    """Yield complete RGB, world map and calibration artifacts, high resolution first."""
    for suffix in ("_high", ""):
        rgb_name = f"{camera}{suffix}.png"
        world_name = f"{camera}_world{suffix}.npz"
        meta_name = f"{camera}_metadata{suffix}.json"
        if meta_name not in record.artifacts:
            meta_name = f"{camera}_metadata.json"
        names = (rgb_name, world_name, meta_name)
        if all(
            name in record.artifacts and state.exists(name, step=record.step_idx)
            for name in names
        ):
            yield names


class LiberoGeometryObservations:
    """Read only RGB, metric points and calibration at the requested recorded step."""

    def __init__(self, state: EnvState):
        self.state = state
        self.world_frame = f"libero_world/{uuid4().hex}"

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        """Load the first available calibrated image pair for the camera and step."""
        return self.get_observation_at_shape(camera=camera, step=step, image_shape=None)

    def get_observation_at_shape(
        self, *, camera: str, step: int, image_shape: list[int] | None
    ) -> GeometryObservation:
        """Load the saved RGB-D pair at the requested size or the default pair."""
        if camera not in {"agentview", "wrist"}:
            raise ValueError("LIBERO geometry cameras are agentview and wrist")
        record = self.state.get(step)
        nn = record.step_idx
        available_shapes = []
        for names in recorded_rgbd_artifacts(self.state, record, camera):
            rgb_name, world_name, meta_name = names
            with Image.open(self.state.artifact_path(rgb_name, step=nn)) as image:
                w, h = image.size
                available_shapes.append([h, w])
                if image_shape is not None and image_shape != [h, w]:
                    continue
                rgb = np.array(image)
            meta = self.state.load(meta_name, step=nn)
            if w * meta["height"] != h * meta["width"]:
                raise ValueError("recorded calibration and RGB aspect ratios differ")
            scale = np.diag([w / meta["width"], h / meta["height"], 1.0])
            return GeometryObservation(
                camera=camera,
                step=nn,
                world_frame_id=self.world_frame,
                rgb=rgb,
                world_xyz=self.state.load(world_name, step=nn),
                intrinsics=scale @ meta["intrinsic_K"],
                camera_to_world=meta["extrinsic_cam2world"],
                up_direction=np.array([0.0, 0.0, 1.0]),
                source_refs={
                    name: str(self.state.artifact_path(name, step=nn)) for name in names
                },
            )
        message = f"no matching calibrated RGB-D pair for {camera} at step {nn}"
        if image_shape is not None:
            message += f" with image_shape {image_shape}. Available shapes: {available_shapes}."
        raise ValueError(message)

    def additional_observations(
        self, primary: GeometryObservation
    ) -> Iterable[GeometryObservation]:
        """Read the other calibrated camera from this exact state record."""
        other = "wrist" if primary.camera == "agentview" else "agentview"
        if not any(
            name in self.state.get(primary.step).artifacts
            for name in (f"{other}_high.png", f"{other}.png")
        ):
            return
        yield self.get_observation(camera=other, step=primary.step)
