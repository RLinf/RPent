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
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from rpent.session import EnvState, StepRecord

if TYPE_CHECKING:
    from components.tools.rgbd.observation import GeometryObservation


def rgbd_artifact_pairs(camera: str) -> tuple[tuple[str, str], ...]:
    """Return the image and world map names in resolution preference order."""
    return (
        (f"{camera}_high.png", f"{camera}_world_high.npz"),
        (f"{camera}.png", f"{camera}_world.npz"),
    )


def select_rgbd_artifacts(
    state: EnvState, record: StepRecord, camera: str
) -> tuple[str | None, str | None]:
    """Prefer a matched pair. Keep a lone RGB image for viewing if no pair exists."""
    fallback = None
    for image, world in rgbd_artifact_pairs(camera):
        if image not in record.artifacts or not state.exists(
            image, step=record.step_idx
        ):
            continue
        if world in record.artifacts and state.exists(world, step=record.step_idx):
            return image, world
        if fallback is None:
            fallback = image
    return fallback, None


def camera_metadata_name(record: StepRecord, camera: str, image: str | None) -> str:
    """Prefer the selected image's calibration. Older records only have base metadata."""
    high = f"{camera}_metadata_high.json"
    if image == f"{camera}_high.png" and high in record.artifacts:
        return high
    return f"{camera}_metadata.json"


class LiberoGeometryObservations:
    """Read only RGB, metric points and calibration at the requested recorded step."""

    def __init__(self, state: EnvState):
        self.state = state
        self.world_frame = f"libero_world/{uuid4().hex}"

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        """Load the selected RGB-D pair and its calibration at the recorded step."""
        from components.tools.rgbd.observation import GeometryObservation

        if camera not in {"agentview", "wrist"}:
            raise ValueError("LIBERO geometry cameras are agentview and wrist")
        record = self.state.get(step)
        nn = record.step_idx
        rgb_name, world_name = select_rgbd_artifacts(self.state, record, camera)
        meta_name = camera_metadata_name(record, camera, rgb_name)
        if rgb_name is None or world_name is None or meta_name not in record.artifacts:
            raise ValueError(
                f"no matching calibrated RGB-D pair for {camera} at step {nn}"
            )
        rgb = self.state.load(rgb_name, step=nn)
        meta = self.state.load(meta_name, step=nn)
        h, w = rgb.shape[:2]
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
                name: str(self.state.artifact_path(name, step=nn))
                for name in (rgb_name, world_name, meta_name)
            },
        )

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
