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

"""2-tier RPC wire codec: binary ``msgpack`` (Tier 1) and JSON (Tier 2)."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

JSON_MEDIA_TYPE = "application/json"
MSGPACK_V1_MEDIA_TYPE = "application/vnd.rpent.msgpack.v1"
_UNHANDLED = object()


def _encode_leaf(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        item = obj.item()
        return (
            {"__npscalar__": item, "dtype": str(obj.dtype)}
            if obj.dtype.kind in "biuf"
            else item
        )
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    return _UNHANDLED


def _msgpack_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data": arr.tobytes(),
        }
    if isinstance(obj, memoryview):
        return bytes(obj)
    if (leaf := _encode_leaf(obj)) is not _UNHANDLED:
        return leaf
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack-serializable")


def restore_wire_value(value: Any) -> Any:
    """Restore tagged wire dicts into writable NumPy arrays, scalars, and bytes."""
    if isinstance(value, Mapping):
        if "__ndarray__" in value:
            marker = value["__ndarray__"]
            payload = value["data"] if marker is True else marker
            raw = (
                bytes(payload)
                if isinstance(payload, (bytes, bytearray))
                else base64.b64decode(payload)
            )
            return (
                np.frombuffer(raw, dtype=np.dtype(value["dtype"]))
                .reshape(value["shape"])
                .copy()
            )
        if "__npscalar__" in value:
            return np.dtype(value["dtype"]).type(value["__npscalar__"])
        if value.get("__bytes__") is True:
            return base64.b64decode(value["data"])
        return {str(k): restore_wire_value(v) for k, v in value.items()}
    return [restore_wire_value(v) for v in value] if isinstance(value, list) else value


class NumpyJsonEncoder(json.JSONEncoder):
    """JSON encoder that tags NumPy arrays, raw bytes, scalars, Enums, and Paths."""

    def default(self, obj: Any) -> Any:
        """Encode NumPy and path/enum leaf types into JSON-safe markers."""
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                "__ndarray__": base64.b64encode(arr.tobytes()).decode("ascii"),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
            }
        if isinstance(obj, (bytes, bytearray, memoryview)):
            return {
                "__bytes__": True,
                "data": base64.b64encode(bytes(obj)).decode("ascii"),
            }
        if (leaf := _encode_leaf(obj)) is not _UNHANDLED:
            return leaf
        return super().default(obj)


def encode_payload(payload: Any, *, binary: bool) -> bytes:
    """Serialize an RPC payload into msgpack (``binary=True``) or UTF-8 JSON bytes."""
    if binary:
        return bytes(
            msgpack.packb(payload, use_bin_type=True, default=_msgpack_default)
        )
    return json.dumps(payload, cls=NumpyJsonEncoder).encode("utf-8")


def decode_payload(raw: bytes, *, binary: bool) -> Any:
    """Deserialize msgpack or UTF-8 JSON wire bytes and restore NumPy values."""
    obj = (
        msgpack.unpackb(raw, raw=False, strict_map_key=False)
        if binary
        else json.loads(raw.decode("utf-8"))
    )
    return restore_wire_value(obj)
