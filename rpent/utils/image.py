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

"""Helpers for encoding image payloads and inferring MIME media types."""

from __future__ import annotations

import io
from pathlib import Path
from struct import unpack_from
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def infer_image_media_type(data: bytes, *, fallback_name: str | None = None) -> str:
    """Infer MIME media type from image header magic bytes or filename suffix."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if fallback_name is not None:
        suffix = Path(fallback_name).suffix.lower()
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/png")
    return "image/png"


def png_shape(data: bytes) -> tuple[int, int] | None:
    """Read [height, width] from the PNG header without decoding the raster."""
    if (
        len(data) >= 24
        and data.startswith(b"\x89PNG\r\n\x1a\n")
        and data[12:16] == b"IHDR"
    ):
        width, height = unpack_from(">II", data, 16)
        return height, width
    return None


def read_image_shape(data: bytes) -> tuple[int, int] | None:
    """Read (height, width) without decoding pixels, keeping PNG independent of Pillow."""
    if (shape := png_shape(data)) is not None:
        return shape
    try:
        from PIL import Image
    except ImportError:
        return None

    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.height, image.width
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def encode_png_bytes(image: np.ndarray, *, compress_level: int = 1) -> bytes:
    """Encode a NumPy image array as PNG bytes."""
    import imageio.v2 as imageio

    buffer = io.BytesIO()
    imageio.imwrite(buffer, image, format="png", compress_level=compress_level)
    return buffer.getvalue()


def decode_rgb_png(data: bytes) -> np.ndarray:
    """Decode PNG bytes into a contiguous ``[H, W, 3]`` ``uint8`` RGB array."""
    if png_shape(data) is None:
        raise ValueError("expected PNG image bytes")
    import imageio.v2 as imageio
    import numpy as np

    raw = np.asarray(imageio.imread(io.BytesIO(data), format="png"))
    if raw.dtype == np.bool_:
        arr = raw.astype(np.uint8) * np.uint8(255)
    elif raw.dtype == np.uint16:
        arr = (raw >> 8).astype(np.uint8)
    elif raw.dtype == np.uint8:
        arr = raw
    else:
        raise ValueError(
            f"expected 1-, 8-, or 16-bit unsigned PNG array, got dtype {raw.dtype}"
        )
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 2:
        arr = np.repeat(arr[..., :1], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB-convertible PNG array, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def encode_image_bytes(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> bytes:
    """Return raw bytes for an image, encoding NumPy arrays as PNG."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    import numpy as np

    if isinstance(image, np.ndarray):
        return encode_png_bytes(image)
    return bytes(image)
