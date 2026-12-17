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

"""Binary camera attachments for the Franka SSH reply channel."""

import io
import json
import math
import struct
import zlib
from typing import Any, BinaryIO

import numpy as np
from PIL import Image

from rpent.utils.rpc.http_rpc import _NumpyEncoder

VERSION = "franka-rgbd-1"
_LIMIT = 32 << 20
_RGB = {"main_images", "extra_view_images"}
_DEPTH = {"main_depths", "extra_view_depths"}


def _pack(key, array, live):
    if key in _RGB:
        if array.ndim not in (3, 4) or array.dtype != np.uint8 or array.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB")
        image = Image.fromarray(array[0] if array.ndim == 4 else array)
        if live:
            image.thumbnail((336, 336), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        image.save(
            buf, "JPEG", quality=85 if live else 95, subsampling=2 if live else 0
        )
        shape = (*array.shape[:-3], image.height, image.width, 3)
        return shape, buf.getvalue()
    # Group equal bytes of adjacent float values without quantizing depth.
    data = np.ascontiguousarray(array).view(np.uint8).reshape(-1, array.itemsize)
    return array.shape, zlib.compress(data.T.tobytes(), 1)


def encode(seq: int, response: dict[str, Any], *, live: bool = False) -> bytes:
    """Encode one response without changing the camera buffers."""
    blobs = []
    specs = []
    result = response.get("result")
    if isinstance(result, dict):
        result = dict(result)
        for key in _RGB | _DEPTH:
            array = result.get(key)
            if not isinstance(array, np.ndarray):
                continue
            if key in _RGB and array.ndim == 4 and len(array) != 1:
                raise ValueError("Expected one Franka camera per view")
            if array.dtype.kind not in "uif" or array.nbytes > _LIMIT:
                raise ValueError("Invalid camera array")
            shape, data = _pack(key, array, live)
            specs.append([key, shape, array.dtype.str, len(data)])
            blobs.append(data)
            del result[key]
        response = {**response, "result": result}
    header = json.dumps([seq, response, specs], cls=_NumpyEncoder).encode()
    if len(header) + sum(map(len, blobs)) > _LIMIT:
        raise ValueError("Oversized Franka reply")
    return b"".join([struct.pack(">I", len(header)), header, *blobs])


def _read(reader, size):
    data = reader.read(size)
    if len(data) != size:
        raise EOFError("Incomplete Franka reply")
    return data


def receive(reader: BinaryIO) -> tuple[int, dict[str, Any]]:
    """Read exactly one framed reply and reconstruct RGB and lossless depth."""
    size = struct.unpack(">I", _read(reader, 4))[0]
    if size > _LIMIT:
        raise ValueError("Invalid Franka header length")
    seq, response, specs = json.loads(_read(reader, size))
    for key, shape, dtype, length in specs:
        dt = np.dtype(dtype)
        size += length
        count = math.prod(shape) * dt.itemsize
        if (
            key not in _RGB | _DEPTH
            or dt.kind not in "uif"
            or not 0 < length
            or size > _LIMIT
            or not 0 < count <= _LIMIT
            or min(shape) <= 0
        ):
            raise ValueError("Invalid camera attachment")
        data = _read(reader, length)
        if key in _RGB:
            if (
                len(shape) not in (3, 4)
                or shape[-1] != 3
                or (len(shape) == 4 and shape[0] != 1)
                or dt != np.uint8
            ):
                raise ValueError("Unexpected camera RGB shape or dtype")
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (shape[-2], shape[-3]) or image.mode != "RGB":
                    raise ValueError("Unexpected camera image format")
                array = np.array(image).reshape(shape)
        else:
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(data, count + 1)
            except zlib.error as exc:
                raise ValueError("Invalid depth payload") from exc
            if len(raw) != count or not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid depth payload")
            data = np.frombuffer(raw, np.uint8).reshape(dt.itemsize, -1)
            array = data.T.copy().view(dt).reshape(shape)
        response["result"][key] = array
    return seq, response
