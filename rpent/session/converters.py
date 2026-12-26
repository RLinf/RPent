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

"""Explicit lossy conversions applied before lossless artifact writes."""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np


def _prepare_png_image(value: Any) -> np.ndarray:
    """Convert a camera image to the canonical uint8 2D/3D PNG layout."""
    array = np.asarray(value, dtype=np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    valid = (len(array.shape) == 2 and array.shape[0] > 0 and array.shape[1] > 0) or (
        len(array.shape) == 3
        and array.shape[0] > 0
        and array.shape[1] > 0
        and array.shape[2] in (3, 4)
    )
    if not valid:
        raise ValueError("PNG artifacts require shape (H, W), (H, W, 3), or (H, W, 4)")
    return array


def encode_jpeg(image: np.ndarray, *, quality: int = 75) -> bytes:
    """Encode a camera image as lossy JPEG bytes."""
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError(f"JPEG quality must be an integer in [1, 100]: {quality!r}")
    prepared = _prepare_png_image(image)
    buffer = io.BytesIO()
    imageio.imwrite(buffer, prepared, format="JPEG", quality=quality)
    return buffer.getvalue()


def decode_jpeg(data: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode JPEG bytes into pixels."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("JPEG data must be bytes-like")
    return imageio.imread(io.BytesIO(bytes(data)), format="JPEG")


def encode_mp4(frames: Iterable[np.ndarray], *, fps: int = 20) -> bytes:
    """Encode camera frames as an H.264 MP4 byte stream."""
    if type(fps) is not int or fps <= 0:
        raise ValueError(f"MP4 fps must be a positive integer: {fps!r}")
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("MP4 encoding requires at least one frame")
    # Avoid imageio-ffmpeg preexec_fn fork() deadlock from worker threads.
    os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "video.mp4"
        imageio.mimwrite(path, frame_list, fps=fps, codec="libx264")
        return path.read_bytes()
