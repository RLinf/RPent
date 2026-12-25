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

"""Real-time RGB recording on the local dual-Franka camera workers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

CAMERA_VIDEOS = {
    "base_0_rgb": "overview.mp4",
    "left_wrist_0_rgb": "left_wrist.mp4",
    "right_wrist_0_rgb": "right_wrist.mp4",
}


class OriginRecorder:
    """Sample the camera's latest immutable BGR-D snapshot on a wall-clock timeline.

    Each camera has its own encoder thread. Reading the published reference never
    consumes an observation or blocks the capture loop on disk or pipe writes.
    """

    def __init__(
        self,
        marker: Path,
        camera: str,
        fps: int,
        latest: Callable[[], tuple[float, np.ndarray] | None],
    ) -> None:
        self.marker = marker
        self.path = marker.parent / CAMERA_VIDEOS[camera]
        self.fps = fps
        self.latest = latest
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._encode, daemon=True)
        self._error: Exception | None = None
        self.frames = 0
        self.stale_frames = 0

    def start(self, start_time: float) -> None:
        """Validate the local run and open a new video before starting motion."""
        if not re.fullmatch(r"\.origin-[0-9a-f]{32}", self.marker.name):
            raise ValueError("Invalid recording marker")
        if (
            not self.marker.is_absolute()
            or self.marker.is_symlink()
            or not self.marker.is_file()
            or self.marker.stat().st_uid != os.getuid()
        ):
            raise ValueError(
                "The runner and camera workers must share a local run directory"
            )
        self._owner = Path("/proc") / str(int(self.marker.read_text()))
        if not self._owner.exists() or abs(time.monotonic() - start_time) > 10:
            raise RuntimeError("The recorder requires a local evaluation process")
        current = self.latest()
        if current is None or time.monotonic() - current[0] > 1:
            raise RuntimeError(f"No fresh color frame for {self.path.name}")
        if self.path.exists():
            raise FileExistsError(self.path)
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        height, width = current[1].shape[:2]
        self._initial = current
        self._start = start_time
        self._process = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(self.fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "ultrafast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
            start_new_session=True,
        )
        self._thread.start()
        if not self._ready.wait(5) or self._error is not None:
            self.stop()
            raise RuntimeError(f"Encoder did not start for {self.path.name}")

    def _encode(self) -> None:
        process = self._process
        captured, image = self._initial
        try:
            with process.stdin as pipe:
                while not self._stop.is_set():
                    deadline = self._start + self.frames / self.fps
                    if self._stop.wait(max(0, deadline - time.monotonic())):
                        break
                    # A disconnected/killed runner must not fill the control PC's disk.
                    if self.frames % self.fps == 0 and (
                        not self.marker.exists() or not self._owner.exists()
                    ):
                        break
                    current = self.latest()
                    if current is not None:
                        captured, image = current
                    if current is None or time.monotonic() - captured > 0.5:
                        self.stale_frames += 1
                    # RealSense appends uint16 depth as channel 4 on this rig.
                    bgr = np.ascontiguousarray(image[..., :3], dtype=np.uint8)
                    pipe.write(bgr.data)
                    self.frames += 1
                    self._ready.set()
        except Exception as exc:
            self._error = exc
        finally:
            try:
                code = process.wait(timeout=8)
                if code and self._error is None:
                    self._error = RuntimeError(f"FFmpeg exited with status {code}")
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                self._error = exc
            self._ready.set()

    @property
    def active(self) -> bool:
        """Whether this worker is still recording or finalizing its file."""
        return self._thread.is_alive()

    def stop(self) -> dict[str, int]:
        """Finalize the MP4 and report any encoding or storage error."""
        self._stop.set()
        self._thread.join(timeout=10)
        if self.active:
            self._process.kill()
            self._thread.join(timeout=2)
            raise TimeoutError(f"FFmpeg failed to stop for {self.path.name}")
        if self._error:
            raise RuntimeError(f"{self.path.name}: {self._error}") from self._error
        if not self.frames or not self.path.stat().st_size:
            raise RuntimeError(f"No video written to {self.path}")
        return {
            "frames": self.frames,
            "fps": self.fps,
            "stale_frames": self.stale_frames,
        }
