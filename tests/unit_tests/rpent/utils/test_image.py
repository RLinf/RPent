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
import subprocess
import sys

import imageio.v2 as imageio
import numpy as np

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


def test_encode_and_decode_rgb_png_roundtrip_and_channel_normalization() -> None:
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[0, 1] = [12, 34, 56]
    rgb[2, 3] = [200, 150, 100]
    raw_rgb = encode_png_bytes(rgb, compress_level=1)
    assert raw_rgb.startswith(b"\x89PNG\r\n\x1a\n")
    decoded_rgb = decode_rgb_png(raw_rgb)
    assert decoded_rgb.dtype == np.uint8
    assert decoded_rgb.flags.c_contiguous
    np.testing.assert_array_equal(decoded_rgb, rgb)

    rgba = np.full((2, 3, 4), 255, dtype=np.uint8)
    rgba[..., :3] = [7, 8, 9]
    decoded_rgba = decode_rgb_png(encode_png_bytes(rgba))
    assert decoded_rgba.shape == (2, 3, 3)
    np.testing.assert_array_equal(decoded_rgba, rgba[..., :3])

    gray = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    decoded_gray = decode_rgb_png(encode_png_bytes(gray))
    assert decoded_gray.shape == (2, 2, 3)
    np.testing.assert_array_equal(decoded_gray, np.repeat(gray[..., None], 3, axis=-1))


def test_import_rpent_utils_image_stays_stdlib_only() -> None:
    code = (
        "import sys, rpent.utils.image; "
        "heavy = [m for m in ('numpy', 'imageio', 'PIL') if m in sys.modules]; "
        "assert not heavy, heavy"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
