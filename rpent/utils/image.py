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

"""Helpers for encoding/decoding image payloads and inferring MIME media types."""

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
    """Encode a NumPy image array as PNG bytes without eager imaging imports."""
    import imageio.v2 as imageio
    import numpy as np

    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Expected a NumPy array to encode as PNG, got {type(image).__name__}"
        )
    buffer = io.BytesIO()
    imageio.imwrite(buffer, image, format="png", compress_level=compress_level)
    return buffer.getvalue()


def display_shape(
    native_shape: tuple[int, int], max_size: int | None
) -> tuple[int, int]:
    """Return ``(height, width)`` after bounding the longest edge to ``max_size``."""
    height, width = native_shape
    if max_size is None or max(height, width) <= max_size:
        return height, width
    scale = max_size / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def encode_display_png(
    image: np.ndarray,
    *,
    max_size: int | None = None,
    compress_level: int = 1,
) -> bytes:
    """Encode an RGB array as PNG, optionally downscaling its long edge with Lanczos."""
    import numpy as np

    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Expected a NumPy array to encode as PNG, got {type(image).__name__}"
        )
    target_h, target_w = display_shape(
        (int(image.shape[0]), int(image.shape[1])), max_size
    )
    needs_resize = (target_h, target_w) != (int(image.shape[0]), int(image.shape[1]))
    try:
        from PIL import Image
    except ImportError:
        if needs_resize:
            raise ImportError(
                "Resizing display PNGs requires Pillow; install pillow or pass display_size=None"
            ) from None
        return encode_png_bytes(image, compress_level=compress_level)

    frame = Image.fromarray(image)
    if needs_resize:
        frame = frame.resize((target_w, target_h), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    frame.save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def decode_rgb_png(data: bytes | bytearray | memoryview) -> np.ndarray:
    """Decode PNG bytes into a contiguous ``[H, W, 3]`` ``uint8`` RGB array.

    Non-PNG payloads are rejected before decoding. Boolean masks scale to
    ``{0, 255}``, ``uint16`` rasters downscale by ``>> 8``, and 1/2/3/4-channel
    images normalize to 3-channel RGB.

    Args:
        data: Raw PNG bytes.

    Returns:
        Contiguous ``uint8`` RGB array with shape ``[H, W, 3]``.

    Raises:
        TypeError: When ``data`` is not a bytes-like object.
        ValueError: When ``data`` is not a valid PNG or has an unsupported dtype/shape.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"Expected bytes-like PNG payload, got {type(data).__name__}")
    raw = bytes(data)
    if png_shape(raw) is None:
        raise ValueError("Expected PNG image bytes with a valid IHDR header")

    import imageio.v2 as imageio
    import numpy as np

    try:
        decoded = np.asarray(imageio.imread(io.BytesIO(raw), format="png"))
    except Exception as exc:
        raise ValueError(f"Failed to decode PNG bytes: {exc}") from exc

    if decoded.dtype == np.bool_:
        scaled = decoded.astype(np.uint8) * np.uint8(255)
    elif decoded.dtype == np.uint16:
        scaled = (decoded >> 8).astype(np.uint8)
    elif decoded.dtype == np.uint8:
        scaled = decoded
    else:
        raise ValueError(
            f"Unsupported PNG pixel dtype {decoded.dtype}; expected bool, uint8, or uint16"
        )

    if scaled.ndim == 2:
        rgb = np.repeat(scaled[..., None], 3, axis=-1)
    elif scaled.ndim == 3 and scaled.shape[2] == 1:
        rgb = np.repeat(scaled, 3, axis=-1)
    elif scaled.ndim == 3 and scaled.shape[2] == 2:
        rgb = np.repeat(scaled[..., :1], 3, axis=-1)
    elif scaled.ndim == 3 and scaled.shape[2] == 3:
        rgb = scaled
    elif scaled.ndim == 3 and scaled.shape[2] == 4:
        rgb = scaled[..., :3]
    else:
        raise ValueError(
            f"Unsupported PNG raster shape {scaled.shape}; expected [H, W] or [H, W, 1..4]"
        )

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def encode_image_bytes(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> bytes:
    """Return raw bytes for an image, encoding NumPy arrays as PNG."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        return bytes(image)
    import imageio.v2 as imageio
    import numpy as np

    if isinstance(image, np.ndarray):
        buffer = io.BytesIO()
        imageio.imwrite(buffer, image, format="png")
        return buffer.getvalue()
    return bytes(image)
