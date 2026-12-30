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

"""Offline CPU contracts for ``rpent.utils.image``."""

from __future__ import annotations

import io

import imageio.v2 as imageio
import numpy as np
import pytest

from rpent.utils.image import decode_rgb_png, encode_image_bytes, encode_png_bytes


def test_encode_image_bytes_handles_buffers_and_numpy_arrays() -> None:
    assert encode_image_bytes(b"png-bytes") == b"png-bytes"
    assert encode_image_bytes(bytearray(b"abc")) == b"abc"
    assert encode_image_bytes(memoryview(b"xyz")) == b"xyz"

    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    rgb[1, 2] = [10, 20, 30]
    encoded = encode_image_bytes(rgb)
    decoded = np.asarray(imageio.imread(io.BytesIO(encoded)))
    np.testing.assert_array_equal(decoded, rgb)


def test_encode_and_decode_rgb_png_normalizes_channels_and_rejects_invalid_bytes() -> (
    None
):
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    rgb[1, 2] = [10, 20, 30]
    png = encode_png_bytes(rgb)
    np.testing.assert_array_equal(decode_rgb_png(png), rgb)

    # Grayscale and RGBA PNGs normalize to contiguous [H, W, 3] uint8 RGB.
    gray = np.full((3, 4), 120, dtype=np.uint8)
    decoded_gray = decode_rgb_png(encode_png_bytes(gray))
    assert decoded_gray.shape == (3, 4, 3)
    assert decoded_gray.dtype == np.uint8
    assert int(decoded_gray[0, 0, 2]) == 120

    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[..., 0] = 77
    rgba[..., 3] = 255
    decoded_rgba = decode_rgb_png(encode_png_bytes(rgba))
    assert decoded_rgba.shape == (2, 3, 3)
    assert int(decoded_rgba[0, 0, 0]) == 77

    with pytest.raises(TypeError, match="bytes-like"):
        decode_rgb_png("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="IHDR"):
        decode_rgb_png(b"not-a-png")
    with pytest.raises(TypeError, match="NumPy array"):
        encode_png_bytes(b"already-bytes")  # type: ignore[arg-type]
