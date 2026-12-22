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
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from io import BytesIO
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from PIL import Image

from robots.arx5.observation import CAMERAS, compress_pixels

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
) -> dict:
    """Refresh both arms, then collect recent RGB-D frames on the same edge host."""
    from components.tools.rgbd.realsense import realsense_color_intrinsics

    if after_s is not None:
        elapsed = time.monotonic() - after_s
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Expected an action boundary on the edge monotonic clock")
        # RLinf applies one fixed max_age throughout each blocking read. Allow a
        # frame period for delivery before bounding cache age by the action time.
        period = max(1 / camera.camera_info.fps for camera in cameras.values())
        if elapsed < period:
            time.sleep(period - elapsed)
    poses = read_poses()
    started = time.monotonic()
    views = {}
    for name, camera in cameras.items():
        # RLinf measures cache age from host capture, including for queued frames.
        max_age = 0.5
        if after_s is not None:
            max_age = min(max_age, time.monotonic() - after_s)
        reading = camera.get_observation(timeout=0.5, max_age=max_age)
        intr = realsense_color_intrinsics(camera)
        views[name] = {
            "serial": camera.camera_info.serial_number,
            "intrinsics": {
                "fx": intr["fx"],
                "fy": intr["fy"],
                "cx": intr["ppx"],
                "cy": intr["ppy"],
                "model": intr["distortion_model"].split(".")[-1],
                "coeffs": intr["coeffs"],
            },
            "rgb_zlib": compress_pixels(
                np.ascontiguousarray(reading["frame"][..., ::-1])
            ),
            "depth_m_zlib": compress_pixels(reading["depth"].astype("<f4", copy=False)),
        }
    return {
        "observation_id": uuid4().hex,
        "views": views,
        "poses": poses,
        "capture_encode_ms": (time.monotonic() - started) * 1000,
    }


class CameraFrameHub:
    """Sample RLinf's continuously published RGB-D pairs without consuming its queue."""

    def __init__(self, cameras: dict[str, RealSenseCamera], config: ArxConfig):
        for name, camera in cameras.items():
            if not hasattr(camera, "_latest_frame"):
                raise RuntimeError(
                    f"{name}: RLinf camera lacks the timestamped frame cache. "
                    "Install the documented RLinf revision or disable live_observation.enabled."
                )
        self._cameras = cameras
        self._config = config
        self._history = deque(maxlen=config.live_observation.history_size)
        self._lock = Lock()
        self._encoding = Lock()

    def _sample(self, name: str) -> tuple[float, np.ndarray, float]:
        camera = self._cameras[name]
        # RLinf publishes a new (monotonic timestamp, BGR-Z16 copy) tuple
        # atomically. Its public get_frame discards the timestamp and may reopen
        # a stalled device. Only the formal observation path owns recovery.
        latest = camera._latest_frame
        scale = camera.depth_scale
        if latest is None or scale is None or not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"{name}: timestamped RGB-D cache unavailable")
        stamp, frame = latest
        profile = self._config.cameras[name]
        w, h = profile.size
        age = time.monotonic() - stamp
        if (
            frame.shape != (h, w, 4)
            or camera.camera_info.serial_number != profile.serial
            or not 0 <= age <= self._config.live_observation.max_age_s
        ):
            raise ValueError(f"{name}: stale frame or incorrect RGB-D profile")
        return stamp, frame, scale

    def live(self) -> dict:
        """Encode only colour for the observer and retain its exact aligned depth."""
        if not self._encoding.acquire(blocking=False):
            raise RuntimeError("Live camera encoder busy")
        try:
            start = time.monotonic()
            config = self._config.live_observation
            samples = {name: self._sample(name) for name in CAMERAS}
            views = {}
            for name, (stamp, frame, _) in samples.items():
                image = Image.fromarray(frame[..., 2::-1].astype(np.uint8))
                image.thumbnail(
                    (config.max_width, image.height), Image.Resampling.BILINEAR
                )
                output = BytesIO()
                image.save(output, "JPEG", quality=config.jpeg_quality)
                views[name] = {
                    "serial": self._config.cameras[name].serial,
                    "captured_at_s": stamp,
                    "width": image.width,
                    "height": image.height,
                    "jpeg": np.frombuffer(output.getvalue(), dtype=np.uint8),
                }
            frame_id = uuid4().hex
            with self._lock:
                self._history.append((frame_id, samples))
            return {
                "observation_id": frame_id,
                "views": views,
                "encode_ms": (time.monotonic() - start) * 1000,
            }
        finally:
            self._encoding.release()

    def depth(self, *, frame_id: str, camera: str) -> dict:
        """Return original-resolution depth for one live view, never a newer frame."""
        with self._lock:
            samples = next(
                (pair for key, pair in self._history if key == frame_id), None
            )
        if samples is None or camera not in samples:
            raise ValueError("Expired frame ID or unknown camera")
        stamp, frame, scale = samples[camera]
        return {
            "observation_id": frame_id,
            "camera": camera,
            "captured_at_s": stamp,
            "depth_m_zlib": compress_pixels(frame[..., 3].astype("<f4") * scale),
        }
