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

from robots.libero.tools import validate_libero_calibration
from rpent.session import EnvState
from rpent.tools.media import png_shape
from rpent.tools.robot import CalibratedFrame


class LiberoGeometryObservations:
    """Read only RGB, metric points and calibration at the requested recorded step."""

    def __init__(self, state: EnvState):
        self.state = state
        self.world_frame = f"libero_world/{uuid4().hex}"

    def get_observation(self, *, camera: str, step: int) -> CalibratedFrame:
        """Return the highest available calibrated resolution."""
        return self.get_observation_at_shape(camera=camera, step=step, image_shape=None)

    def get_observation_at_shape(
        self,
        *,
        camera: str,
        step: int,
        image_shape: list[int] | None,
    ) -> CalibratedFrame:
        """Prefer an exact recording over rescaling a different camera raster."""
        if camera not in {"agentview", "wrist"}:
            raise ValueError("LIBERO geometry cameras are agentview and wrist")
        record = self.state.get(step)
        nn = record.step_idx
        suffixes = ("_high", "")
        if image_shape is not None:
            # A recorded RGB-only view cannot borrow another resolution's world map.
            for suffix in suffixes:
                name = f"{camera}{suffix}.png"
                if name not in record.artifacts:
                    continue
                with self.state.artifact_path(name, step=nn).open("rb") as file:
                    if png_shape(file.read(24)) == tuple(image_shape):
                        suffixes = (suffix,)
                        break
        for suffix in suffixes:
            rgb_name = f"{camera}{suffix}.png"
            depth_name = f"{camera}_depth{suffix}.npy"
            meta_name = f"{camera}_metadata{suffix}.json"
            if meta_name not in record.artifacts:
                meta_name = f"{camera}_metadata.json"
            names = [rgb_name, depth_name, meta_name]
            if not set(names).issubset(record.artifacts):
                continue
            rgb = self.state.load(rgb_name, step=nn)
            depth = np.asarray(self.state.load(depth_name, step=nn))
            if depth.ndim == 3 and depth.shape[2] == 1:
                depth = depth[..., 0]
            if depth.shape != rgb.shape[:2]:
                raise ValueError(
                    f"{depth_name} shape {depth.shape} does not match "
                    f"{rgb_name} shape {rgb.shape[:2]}"
                )
            meta = self.state.load(meta_name, step=nn)
            h, w = rgb.shape[:2]
            intrinsics, camera_to_world = validate_libero_calibration(meta, h, w)
            return CalibratedFrame(
                camera=camera,
                step=nn,
                world_frame_id=self.world_frame,
                rgb=rgb,
                depth_m=depth,
                intrinsics=intrinsics,
                camera_to_world=camera_to_world,
                valid_mask=np.isfinite(depth) & (depth > 0) & (depth <= 10),
                up_direction=np.array([0.0, 0.0, 1.0]),
                source_refs={
                    name: str(self.state.artifact_path(name, step=nn)) for name in names
                },
            )
        raise ValueError(f"no matching calibrated RGB-D pair for {camera} at step {nn}")

    def additional_observations(
        self, primary: CalibratedFrame
    ) -> Iterable[CalibratedFrame]:
        """Read the other calibrated camera from this exact state record."""
        other = "wrist" if primary.camera == "agentview" else "agentview"
        if not any(
            name in self.state.get(primary.step).artifacts
            for name in (f"{other}_high.png", f"{other}.png")
        ):
            return
        yield self.get_observation(camera=other, step=primary.step)
