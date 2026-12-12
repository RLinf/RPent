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

"""Acquire registered RGB-D from a continuously streaming Femto and wrist D435."""

import json
import os
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rpent.utils.logging import get_logger


class NativeCameras:
    """Capture registered global RGB-D and the configured wrist view."""

    def __init__(
        self, config: dict[str, Any], stack: ExitStack, recording: Path | None = None
    ) -> None:

        self.lock = threading.Lock()
        self.folder = Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="rpent-femto-"))
        )
        sdk = Path(config["orbbec_sdk"]).expanduser().resolve()
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(sdk / "lib"), env.get("LD_LIBRARY_PATH")))
        )
        output = subprocess.DEVNULL
        if recording is not None:
            encoder = subprocess.Popen(
                [
                    "ffmpeg",
                    "-n",
                    "-loglevel",
                    "error",
                    "-f",
                    "mjpeg",
                    "-framerate",
                    "30",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    str(recording),
                ],
                stdin=subprocess.PIPE,
            )
            stack.push(partial(self._finish_encoder, encoder))
            output = encoder.stdin
        self.stream = subprocess.Popen(
            [
                str(Path(config["femto_bridge"]).expanduser().resolve()),
                str(sdk / "lib/extensions"),
                config["camera_serial"],
                str(self.folder),
                "--mjpeg" if recording is not None else "--on-request",
                "--rotation-deg",
                str(config["femto_rotation_deg"]),
            ],
            env=env,
            stdout=output,
        )
        stack.callback(self._stop_femto)
        if recording is not None:
            encoder.stdin.close()
        self.meta = {}
        self.offset = config.get("global_depth_offset_base_m", [0, 0, 0])
        self.fisheye = None
        if config["wrist_camera_type"] == "xvisio_fisheye":
            from robots.franka.native.fisheye import FisheyeCamera

            self.fisheye = FisheyeCamera(
                {
                    **config,
                    "camera_capture_directory": self.folder,
                }
            )
            stack.callback(self.fisheye.disconnect)
            self.fisheye.connect()
            return
        import pyrealsense2 as rs

        ctx = rs.context()
        deadline = time.monotonic() + 15
        serial = config["wrist_camera_serial"]
        while serial not in {
            d.get_info(rs.camera_info.serial_number) for d in ctx.devices
        }:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Wrist RealSense {serial} missing after 15 s")
            time.sleep(0.25)
        self.wrist = rs.pipeline(ctx)
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 15)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
        profile = self.wrist.start(cfg)
        stack.callback(self.wrist.stop)
        self.align = rs.align(rs.stream.color)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.intr = (
            profile.get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )

    @staticmethod
    def _finish_encoder(encoder, exc_type, exc, tb):
        encoder.stdin.close()
        try:
            code = encoder.wait(timeout=8)
        except subprocess.TimeoutExpired:
            encoder.kill()
            code = encoder.wait()
            if exc is None:
                raise
        if code and exc is not None:
            get_logger("franka_camera").warning(
                "Femto encoder exited with code %s during error cleanup", code
            )
        elif code:
            raise RuntimeError(f"Femto encoder exited with code {code}")

    def _stop_femto(self):
        self.stream.terminate()
        try:
            self.stream.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.stream.kill()
            self.stream.wait()

    def _femto(self):
        stamp = str(time.monotonic_ns())
        folder = self.folder / stamp
        folder.mkdir()
        request = self.folder / "request.tmp"
        request.write_text(stamp)
        request.replace(self.folder / "snapshot.request")
        metadata = folder / "femto_native.json"
        deadline = time.monotonic() + 30
        while not metadata.is_file():
            if self.stream.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Femto failed to publish a matched RGB-D frame")
            time.sleep(0.01)
        meta = json.loads(metadata.read_text())
        image = cv2.cvtColor(cv2.imread(str(folder / "femto.jpg")), cv2.COLOR_BGR2RGB)
        depth = np.fromfile(folder / "femto_sdk_d2c_u16.bin", "<u2").reshape(
            image.shape[:2]
        )
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
        return image, depth.astype(np.float32) * (meta["d2c_scale_mm"] / 1000), meta

    @staticmethod
    def _sample(rgb, depth, intrinsics, distortion):
        height, width = depth.shape
        size = 512
        rows = ((np.arange(size) + 0.5) * height / size).astype(int)
        cols = ((np.arange(size) + 0.5) * width / size).astype(int)
        fx, fy, cx, cy = intrinsics
        meta = {
            "native_intrinsic_K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "intrinsic_K": [
                [fx * size / width, 0, (cx + 0.5) * size / width - 0.5],
                [0, fy * size / height, (cy + 0.5) * size / height - 0.5],
                [0, 0, 1],
            ],
            "native_size": [width, height],
            "distortion": list(distortion),
        }
        return rgb[np.ix_(rows, cols)], depth[np.ix_(rows, cols)], meta

    def capture(self) -> dict[str, Any]:
        """Capture the next camera observation."""
        with self.lock:
            rgb, depth, meta = self._femto()
            external, ed, em = self._sample(
                rgb, depth, meta["color_intrinsics"], meta["color_distortion"]
            )
            if self.fisheye is not None:
                wrist = cv2.resize(
                    self.fisheye.capture(),
                    (512, 512),
                    interpolation=cv2.INTER_NEAREST_EXACT,
                )
                wd, wm = None, {"image_only": True}
            else:
                frames = self.align.process(self.wrist.wait_for_frames(5000))
                color, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth_frame:
                    raise RuntimeError("Missing registered RealSense wrist frame")
                rgb = np.asanyarray(color.get_data())
                depth = (
                    np.asanyarray(depth_frame.get_data()).astype(np.float32)
                    * self.scale
                )
                k = self.intr
                wrist, wd, wm = self._sample(
                    rgb, depth, [k.fx, k.fy, k.ppx, k.ppy], k.coeffs
                )
                wm["rs_distortion_model"] = str(k.model)
            em["offset_base_m"] = self.offset
            self.meta = {
                "observation_camera_map": {"main": "wrist", "extra_0": "external"},
                "cameras": {"wrist": wm, "external": em},
            }
            return {
                "main_images": wrist,
                **({"main_depths": wd} if wd is not None else {}),
                "extra_view_images": external[None],
                "extra_view_depths": ed[None],
            }
