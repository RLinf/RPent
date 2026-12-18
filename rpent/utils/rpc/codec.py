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


def restore_wire_value(value: Any) -> Any:
    """Restore tagged wire structures back into NumPy arrays, scalars, and bytes.

    Args:
        value: Decoded JSON or msgpack object tree.

    Returns:
        Value tree with ``__ndarray__``, ``__npscalar__``, and ``__bytes__``
        tags materialized as writable NumPy arrays, scalars, or ``bytes``.
    """

    def _walk(item: Any) -> Any:
        if isinstance(item, Mapping):
            if "__ndarray__" in item:
                marker = item["__ndarray__"]
                payload = item["data"] if marker is True else marker
                raw = (
                    bytes(payload)
                    if isinstance(payload, (bytes, bytearray))
                    else base64.b64decode(payload)
                )
                return (
                    np.frombuffer(raw, dtype=np.dtype(item["dtype"]))
                    .reshape(item["shape"])
                    .copy()
                )
            if "__npscalar__" in item:
                return np.dtype(item["dtype"]).type(item["__npscalar__"])
            if item.get("__bytes__") is True:
                return base64.b64decode(item["data"])
            return {str(k): _walk(v) for k, v in item.items()}
        return [_walk(v) for v in item] if isinstance(item, list) else item

    return _walk(value)


class NumpyJsonEncoder(json.JSONEncoder):
    """JSON encoder that tags NumPy arrays, raw bytes, scalars, Enums, and Paths."""

    def default(self, obj: Any) -> Any:
        """Encode NumPy and path/enum leaf types into JSON-safe markers.

        Args:
            obj: Object encountered during JSON serialization.

        Returns:
            JSON-serializable dict or primitive for *obj*.
        """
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
    """Serialize an RPC payload into msgpack or UTF-8 JSON bytes.

    Args:
        payload: RPC request or response structure.
        binary: When ``True``, use binary msgpack; otherwise encode UTF-8 JSON.

    Returns:
        Encoded wire bytes ready for HTTP transport.
    """
    if not binary:
        return json.dumps(payload, cls=NumpyJsonEncoder).encode("utf-8")

    def _prepare(item: Any) -> Any:
        if isinstance(item, np.ndarray):
            arr = np.ascontiguousarray(item)
            return {
                "__ndarray__": True,
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "data": arr.tobytes(),
            }
        if isinstance(item, (bytes, bytearray, memoryview)):
            return bytes(item)
        if (leaf := _encode_leaf(item)) is not _UNHANDLED:
            return leaf
        if isinstance(item, Mapping):
            return {str(k): _prepare(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_prepare(v) for v in item]
        return item

    return bytes(msgpack.packb(_prepare(payload), use_bin_type=True))


def decode_payload(raw: bytes, *, binary: bool) -> Any:
    """Deserialize msgpack or UTF-8 JSON wire bytes and restore NumPy values.

    Args:
        raw: Wire bytes received over HTTP.
        binary: When ``True``, decode msgpack; otherwise decode UTF-8 JSON.

    Returns:
        Decoded Python/NumPy object tree.
    """
    if binary:
        obj = msgpack.unpackb(raw, raw=False)
    else:
        obj = json.loads(raw.decode("utf-8"))
    return restore_wire_value(obj)
