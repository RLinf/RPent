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

"""Zero-Base64 binary HTTP framing for SimPool open/execute responses."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any

BINARY_EXECUTE_MEDIA_TYPE = "application/vnd.rpent.execute+octet-stream"


def pack_execute_response(meta: dict[str, Any], images: Sequence[bytes]) -> bytes:
    """Pack execute metadata JSON + raw PNG byte payloads without Base64."""
    meta_bytes = json.dumps(
        meta, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    parts = [
        struct.pack("!I", len(meta_bytes)),
        meta_bytes,
        struct.pack("!I", len(images)),
    ]
    for img in images:
        parts.extend((struct.pack("!I", len(img)), img))
    return b"".join(parts)


def unpack_execute_response(payload: bytes) -> tuple[dict[str, Any], list[bytes]]:
    """Unpack binary execute payload into ``(meta_dict, raw_png_images)``."""
    view = memoryview(payload)
    offset = 0

    def read_uint() -> int:
        nonlocal offset
        if offset + 4 > len(view):
            raise ValueError("Truncated binary execute header")
        (value,) = struct.unpack_from("!I", view, offset)
        offset += 4
        return value

    def read_bytes() -> bytes:
        nonlocal offset
        size = read_uint()
        end = offset + size
        if end > len(view):
            raise ValueError("Truncated binary execute payload")
        data = bytes(view[offset:end])
        offset = end
        return data

    meta = json.loads(read_bytes().decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Expected a JSON object as result metadata")
    images = [read_bytes() for _ in range(read_uint())]
    if offset != len(view):
        raise ValueError("Trailing bytes in binary execute response")
    return meta, images


def pack_execute_batch_response(
    results: Sequence[dict[str, Any]],
    images_per_call: Sequence[Sequence[bytes]],
) -> bytes:
    """Pack a batch of execute metadata dicts + per-call raw PNG byte payloads without Base64."""
    if len(results) != len(images_per_call):
        raise ValueError("results and images_per_call must have identical lengths")
    flat_images: list[bytes] = []
    counts: list[int] = []
    for imgs in images_per_call:
        counts.append(len(imgs))
        flat_images.extend(imgs)
    envelope = {"batch": list(results), "image_counts": counts}
    return pack_execute_response(envelope, flat_images)


def unpack_execute_batch_response(
    payload: bytes,
) -> list[tuple[dict[str, Any], list[bytes]]]:
    """Unpack binary batch execute payload into ``[(meta_dict, raw_png_images), ...]``."""
    envelope, flat_images = unpack_execute_response(payload)
    items = envelope.get("batch")
    counts = envelope.get("image_counts")
    if (
        not isinstance(items, list)
        or not isinstance(counts, list)
        or len(items) != len(counts)
    ):
        raise ValueError("Malformed binary batch execute metadata")
    out: list[tuple[dict[str, Any], list[bytes]]] = []
    offset = 0
    for meta, count in zip(items, counts, strict=True):
        if not isinstance(meta, dict) or type(count) is not int or count < 0:
            raise ValueError("Malformed binary batch execute item")
        end = offset + count
        if end > len(flat_images):
            raise ValueError("Truncated binary batch execute image list")
        out.append((meta, flat_images[offset:end]))
        offset = end
    if offset != len(flat_images):
        raise ValueError("Trailing images in binary batch execute response")
    return out
