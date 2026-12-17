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

"""Framed RPC replies with binary attachments selected by result path.

Both peers agree on the field codecs before exchanging frames. A frame is a
four-byte big-endian JSON header length, [sequence, response, attachments],
then the attachment bytes in order. Each descriptor contains the key (a list
for nested dictionaries), shape, NumPy dtype string and encoded byte count.
Other fields retain the HTTP RPC NumPy JSON representation.
"""

from __future__ import annotations

import io
import json
import math
import struct
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Literal, Mapping

import numpy as np

from rpent.utils.rpc.http_rpc import _NumpyEncoder

_LIMIT = 32 << 20


@dataclass(frozen=True)
class Jpeg:
    """Explicit lossy RGB policy. A size limit preserves aspect ratio."""

    quality: int = 95
    subsampling: int = 0
    max_side: int | None = None


Codec = Literal["lossless", "raw"] | Jpeg


def _validate(shape: tuple, dtype: np.dtype, codec: Codec) -> int:
    if not shape or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError(f"Expected positive array dimensions, got {shape!r}")
    if dtype.kind not in "uif":
        raise ValueError(f"Expected numeric pixels, got {dtype}")
    if isinstance(codec, Jpeg):
        if (
            len(shape) not in (3, 4)
            or shape[-1] != 3
            or (len(shape) == 4 and shape[0] != 1)
            or dtype != np.uint8
        ):
            raise ValueError(f"Expected uint8 RGB, got {shape} {dtype}")
    elif codec not in ("lossless", "raw"):
        raise ValueError(f"Unknown array codec {codec!r}")
    return math.prod(shape) * dtype.itemsize


def _pack(array: np.ndarray, codec: Codec) -> tuple[tuple, bytes]:
    if isinstance(codec, Jpeg):
        from PIL import Image

        image = Image.fromarray(array[0] if array.ndim == 4 else array)
        if codec.max_side is not None:
            image.thumbnail((codec.max_side, codec.max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=codec.quality, subsampling=codec.subsampling)
        return (*array.shape[:-3], image.height, image.width, 3), buf.getvalue()
    if codec == "raw":
        return array.shape, array.tobytes()
    # Group bytes by significance without quantizing floats or changing byte order.
    data = np.ascontiguousarray(array).view(np.uint8).reshape(-1, array.itemsize)
    return array.shape, zlib.compress(data.T.tobytes(), 1)


def _unpack(
    data: bytes, shape: tuple, dtype: np.dtype, codec: Codec, count: int
) -> np.ndarray:
    if isinstance(codec, Jpeg):
        from PIL import Image

        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            if image.size != (shape[-2], shape[-3]) or image.mode != "RGB":
                raise ValueError(f"Expected RGB {shape}, got {image.mode} {image.size}")
            return np.array(image).reshape(shape)
    if codec == "raw":
        if len(data) != count:
            raise ValueError(f"Expected {count} bytes, got {len(data)}")
        return np.frombuffer(data, dtype).reshape(shape).copy()
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, count + 1)
    except zlib.error as exc:
        raise ValueError(f"Invalid compressed array: {exc}") from exc
    if len(raw) != count or not decoder.eof or decoder.unused_data:
        raise ValueError(f"Expected one complete {count}-byte array")
    planes = np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1)
    return planes.T.copy().view(dtype).reshape(shape)


def _read(reader: BinaryIO, size: int) -> bytes:
    data = reader.read(size)
    if len(data) != size:
        raise EOFError(f"Expected {size} bytes, got {len(data)}")
    return data


@dataclass(frozen=True)
class ArrayWire:
    """Attach selected arrays under response['result'] to a buffered stream.

    Paths are tuples of dictionary keys. Use 'raw' for already encoded bytes,
    'lossless' for exact numeric values, and Jpeg only for disposable RGB.
    """

    fields: Mapping[tuple[str, ...], Codec]

    def __post_init__(self) -> None:
        for path in self.fields:
            if (
                not isinstance(path, tuple)
                or not path
                or not all(isinstance(k, str) for k in path)
            ):
                raise ValueError(f"Expected a nonempty tuple of keys, got {path!r}")

    def encode(self, seq: int, response: dict) -> bytes:
        """Encode one response without modifying its dictionaries or buffers."""
        blobs = []
        specs = []
        result = response.get("result")
        budget = _LIMIT
        if isinstance(result, dict):
            result = result.copy()
            for path, codec in self.fields.items():
                parent = result
                for key in path[:-1]:
                    if not isinstance(parent.get(key), dict):
                        break
                    parent[key] = parent[key].copy()
                    parent = parent[key]
                else:
                    array = parent.get(path[-1])
                    if not isinstance(array, np.ndarray):
                        continue
                    budget -= _validate(array.shape, array.dtype, codec)
                    if budget < 0:
                        raise ValueError(f"Decoded attachments exceed {_LIMIT} bytes")
                    shape, data = _pack(array, codec)
                    specs.append(
                        [
                            path[0] if len(path) == 1 else path,
                            shape,
                            array.dtype.str,
                            len(data),
                        ]
                    )
                    blobs.append(data)
                    del parent[path[-1]]
            response = {**response, "result": result}
        header = json.dumps([seq, response, specs], cls=_NumpyEncoder).encode()
        if len(header) + sum(map(len, blobs)) > _LIMIT:
            raise ValueError(f"Encoded reply exceeds {_LIMIT} bytes")
        return b"".join([struct.pack(">I", len(header)), header, *blobs])

    def receive(self, reader: BinaryIO) -> tuple[int, dict]:
        """Read one reply, leaving tagged JSON metadata for the RPC client."""
        size = struct.unpack(">I", _read(reader, 4))[0]
        if size > _LIMIT:
            raise ValueError(f"Header exceeds {_LIMIT} bytes: {size}")
        try:
            return self._decode(reader, size)
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid array descriptor: {exc}") from exc

    def _decode(self, reader: BinaryIO, size: int) -> tuple[int, dict]:
        seq, response, specs = json.loads(_read(reader, size))
        if (
            type(seq) is not int
            or not isinstance(response, dict)
            or not isinstance(specs, list)
        ):
            raise ValueError(
                "Expected [integer sequence, reply object, attachment list]"
            )
        budget = _LIMIT
        for key, shape, dtype, length in specs:
            path = (key,) if isinstance(key, str) else tuple(key)
            if path not in self.fields:
                raise ValueError(f"Unexpected attachment path {path!r}")
            codec = self.fields[path]
            if not isinstance(dtype, str) or not isinstance(shape, list):
                raise ValueError(f"Expected shape list and dtype string for {path!r}")
            dt = np.dtype(dtype)
            count = _validate(shape, dt, codec)
            budget -= count
            if budget < 0 or type(length) is not int or not 0 < length <= _LIMIT - size:
                raise ValueError(f"Invalid attachment size {length} for {path!r}")
            size += length
            parent = response.get("result")
            for name in path[:-1]:
                if not isinstance(parent, dict):
                    break
                parent = parent.get(name)
            if not isinstance(parent, dict) or path[-1] in parent:
                raise ValueError(f"Missing parent or duplicate attachment {path!r}")
            parent[path[-1]] = _unpack(_read(reader, length), shape, dt, codec, count)
        return seq, response
