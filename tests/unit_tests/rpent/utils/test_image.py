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

from rpent.utils.image import encode_image_bytes


def test_encode_image_bytes_handles_buffers_and_numpy_arrays() -> None:
    assert encode_image_bytes(b"png-bytes") == b"png-bytes"
    assert encode_image_bytes(bytearray(b"abc")) == b"abc"
    assert encode_image_bytes(memoryview(b"xyz")) == b"xyz"

    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    rgb[1, 2] = [10, 20, 30]
    encoded = encode_image_bytes(rgb)
    decoded = np.asarray(imageio.imread(io.BytesIO(encoded)))
    np.testing.assert_array_equal(decoded, rgb)
