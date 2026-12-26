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

"""Helpers for encoding image payloads into wire-ready bytes."""

from __future__ import annotations

import io

import imageio.v2 as imageio
import numpy as np


def encode_image_bytes(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> bytes:
    """Return raw bytes for an image, encoding NumPy arrays as PNG."""
    if isinstance(image, np.ndarray):
        buffer = io.BytesIO()
        imageio.imwrite(buffer, image, format="png")
        return buffer.getvalue()
    return bytes(image)
