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

"""Uncalibrated XVisio wrist images for visual observation only."""

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class FisheyeCamera:
    """Read image-only wrist observations through the XVisio bridge."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.process = None
        self.directory = None
        self.log = None

    def connect(self) -> None:
        """Start the SDK bridge and wait for camera readiness."""
        binary = self.config["xvisio_bridge"]
        parent = Path(self.config["camera_capture_directory"])
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="xvisio-", dir=parent))
        self.log = (self.directory / "sdk.log").open("w")
        self.process = subprocess.Popen(
            [
                str(binary),
                self.config["wrist_camera_serial"],
                str(self.directory / "ready"),
            ],
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=self.log,
            text=True,
        )
        self._wait(self.directory / "ready", 15)

    def _wait(self, path, timeout):
        deadline = time.monotonic() + timeout
        while not path.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(
                    f"XVisio capture failed; see {self.directory / 'sdk.log'}"
                )
            time.sleep(0.02)

    def capture(self) -> np.ndarray:
        """Capture the next camera observation."""
        path = self.directory / "latest.bin"
        path.unlink(missing_ok=True)
        self.process.stdin.write(str(path) + "\n")
        self.process.stdin.flush()
        self._wait(path, 12)
        with path.open("rb") as source:
            codec, width, height, size = map(int, source.readline().split())
            data = np.frombuffer(source.read(size), dtype=np.uint8)
        if codec == 2:
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif codec in (1, 3):
            # The SDK can return odd-sized YUV420. Convert the planes rather
            # than handing odd dimensions to its toRgb() converter.
            if width % 2 or height % 2:
                y_size = width * height
                cw, ch = width // 2, height // 2
                c_size = cw * ch
                y = data[:y_size].reshape(height, width)
                if codec == 1:
                    u = data[y_size : y_size + c_size].reshape(ch, cw)
                    v = data[y_size + c_size : y_size + 2 * c_size].reshape(ch, cw)
                else:
                    uv = data[y_size : y_size + 2 * c_size].reshape(ch, cw, 2)
                    u, v = uv[..., 0], uv[..., 1]
                u = (
                    cv2.resize(
                        u, (width, height), interpolation=cv2.INTER_LINEAR
                    ).astype(np.float32)
                    - 128
                )
                v = (
                    cv2.resize(
                        v, (width, height), interpolation=cv2.INTER_LINEAR
                    ).astype(np.float32)
                    - 128
                )
                y = 1.164383 * (y.astype(np.float32) - 16)
                rgb = np.clip(
                    np.stack(
                        [
                            y + 1.596027 * v,
                            y - 0.391762 * u - 0.812968 * v,
                            y + 2.017232 * u,
                        ],
                        axis=-1,
                    ),
                    0,
                    255,
                ).astype(np.uint8)
            else:
                yuv = data.reshape(height * 3 // 2, width)
                rgb = cv2.cvtColor(
                    yuv,
                    cv2.COLOR_YUV2RGB_I420 if codec == 1 else cv2.COLOR_YUV2RGB_NV12,
                )
        elif codec == 0:
            rgb = cv2.cvtColor(data.reshape(height, width, 2), cv2.COLOR_YUV2RGB_YUY2)
        else:
            raise RuntimeError(f"Unsupported XVisio image codec {codec}")
        # Keep the native fisheye projection; no borrowed D435 calibration.
        return np.rot90(
            rgb, self.config.get("wrist_fisheye_rotation_quarters", 0)
        ).copy()

    def disconnect(self) -> None:
        """Stop the camera bridge and release its process resources."""
        if self.process is not None:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        if self.log is not None:
            self.log.close()
