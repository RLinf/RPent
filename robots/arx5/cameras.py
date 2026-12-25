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

"""Collect native RGB-D and measured arm state for one planner observation."""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from robots.arx5.observation import CAMERAS, compress_pixels
from rpent.utils.logging import get_logger

logger = get_logger("arx5.cameras")

if TYPE_CHECKING:
    from rlinf.robotics.parts.cameras import RealSenseCamera

    from robots.arx5.observation import ArxConfig


@contextmanager
def open_cameras(config: ArxConfig) -> Iterator[dict[str, RealSenseCamera]]:
    """Own the three devices on the edge for the lifetime of the environment."""
    from rlinf.robotics.parts.cameras import Camera, CameraInfo

    cameras = {}
    with ExitStack() as stack:
        for name in CAMERAS:
            profile = config.cameras[name]
            camera = Camera.of(
                CameraInfo(
                    name=name,
                    serial_number=profile.serial,
                    enable_depth=True,
                    resolution=profile.size,
                )
            )
            camera.connect()
            stack.callback(camera.disconnect)
            camera.get_frame(timeout=8)
            cameras[name] = camera
        yield cameras


def capture_observation(
    cameras: dict[str, RealSenseCamera],
    read_poses: Callable[[], dict],
    *,
    after_s: float | None = None,
    previous: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Refresh both arms, then collect recent RGB-D frames on the same edge host."""
    import pyrealsense2 as rs

    if after_s is not None:
        elapsed = time.monotonic() - after_s
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Expected an action boundary on the edge monotonic clock")
        # RLinf applies one fixed max_age throughout each blocking read. Allow a
        # frame period for delivery before bounding cache age by the action time.
        period = max(1 / camera.camera_info.fps for camera in cameras.values())
        if elapsed < period:
            time.sleep(period - elapsed)
    # RLinf timestamps the combined array. A new colour frame can still
    # arrive with exactly the same depth, so check both streams separately.
    poses = read_poses()
    readings = {}
    for name, camera in cameras.items():
        # RLinf measures cache age from host capture, including for queued frames.
        max_age = 0.5
        if after_s is not None:
            max_age = min(max_age, time.monotonic() - after_s)
        reading = camera.get_observation(timeout=0.5, max_age=max_age)
        if previous is not None:
            prior = previous.get(name)
            for attempt in range(2):
                rgb = zlib.crc32(np.ascontiguousarray(reading["frame"]))
                depth = zlib.crc32(np.ascontiguousarray(reading["depth"]))
                if (
                    after_s is None
                    or prior is None
                    or (rgb != prior[0] and depth != prior[1])
                ):
                    break
                logger.warning(
                    "%s repeated RGB=%s depth=%s attempt=%d",
                    name,
                    rgb == prior[0],
                    depth == prior[1],
                    attempt + 1,
                )
                if attempt:
                    if rgb == prior[0]:
                        raise RuntimeError(f"{name}: no new RGB after resampling")
                    # Keep the current colour for inspection but never project old depth.
                    reading = {**reading, "depth": np.zeros_like(reading["depth"])}
                    break
                period = 1 / camera.camera_info.fps
                time.sleep(period)
                reading = camera.get_observation(timeout=0.5, max_age=period)
            previous[name] = (rgb, depth)
        readings[name] = reading

    views = {}
    for name, reading in readings.items():
        camera = cameras[name]
        intr = (
            camera.profile.get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )
        views[name] = {
            "serial": camera.camera_info.serial_number,
            "intrinsics": {
                "fx": intr.fx,
                "fy": intr.fy,
                "cx": intr.ppx,
                "cy": intr.ppy,
                "model": str(intr.model).split(".")[-1],
                "coeffs": intr.coeffs,
            },
            "rgb_zlib": compress_pixels(
                np.ascontiguousarray(reading["frame"][..., ::-1])
            ),
            "depth_m_zlib": compress_pixels(reading["depth"].astype("<f4", copy=False)),
        }
    return {"observation_id": uuid4().hex, "views": views, "poses": poses}
