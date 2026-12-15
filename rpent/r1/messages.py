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


"""R1 planner messages. Keep PNG bytes separate until an HTTP API needs them."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

TOOL_RESPONSE_OPEN = "<tool_response>\n"
TOOL_RESPONSE_CLOSE = "\n</tool_response>"
IMAGE_PLACEHOLDER_PREFIX = "rpent-image://"
PATCH_SIZE = 16
MERGE_SIZE = 2
MIN_IMAGE_PIXELS = 65536  # Qwen3.5 preprocessor_config.json shortest_edge
MAX_IMAGE_PIXELS = 16777216  # Qwen3.5 preprocessor_config.json longest_edge
DEFAULT_IMAGE_TOKENS = 256  # Fallback when PNG bytes cannot be decoded (512x512 = 256)


def file_id_for(png_bytes: bytes) -> str:
    """Match pydantic-ai's 6-character SHA-1 identifier for binary tool files."""
    return hashlib.sha1(png_bytes).hexdigest()[:6]


def smart_resize_dimensions(
    height: int,
    width: int,
    *,
    factor: int = PATCH_SIZE * MERGE_SIZE,
    min_pixels: int = MIN_IMAGE_PIXELS,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[int, int]:
    """Match Qwen3.5 HF ``Qwen2VLImageProcessor`` ``smart_resize`` dimensions."""
    if height <= 0 or width <= 0:
        return factor, factor
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def count_image_tokens_from_size(width: int, height: int) -> int:
    """Return exact Qwen3.5 merged visual token count for an image of ``(width, height)``."""
    block = PATCH_SIZE * MERGE_SIZE
    h_bar, w_bar = smart_resize_dimensions(height, width, factor=block)
    return (h_bar // block) * (w_bar // block)


def count_image_tokens(png_bytes: bytes) -> int:
    """Return exact Qwen3.5 vision tokens for one image (32x32 merged patch grid)."""
    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            width, height = img.size
    except (ValueError, OSError):
        return DEFAULT_IMAGE_TOKENS
    return count_image_tokens_from_size(width, height)


@dataclass(frozen=True)
class LogicalMessage:
    """One Pydantic-AI-equivalent logical message unit for compaction.

    ``wire`` stores lightweight template-ready dicts without embedded Base64
    image strings; raw PNG payloads are kept directly in ``images``.
    """

    kind: str  # "opening", "assistant", "tool"
    wire: tuple[dict[str, Any], ...]
    tool_call_ids: tuple[str, ...] = ()
    images: tuple[bytes, ...] = ()
    image_tokens: int = 0


def parse_opening_cameras(
    initial_observation_text: str, count: int, explicit: Sequence[str] = ()
) -> list[str]:
    if len(explicit) == count:
        return [str(c) for c in explicit]
    try:
        parsed = json.loads(initial_observation_text)
        imgs = parsed.get("images")
        if isinstance(imgs, list) and len(imgs) == count:
            return [str(item.get("camera", f"cam_{i}")) for i, item in enumerate(imgs)]
    except (ValueError, AttributeError):
        pass
    return [f"cam_{i}" for i in range(count)]


def opening_message(
    system_prompt: str,
    user_message: str,
    initial_observation_text: str,
    initial_images: Sequence[bytes] = (),
    initial_image_cameras: Sequence[str] = (),
) -> LogicalMessage:
    """Build the opening [system, user] logical message (with optional step=0 images)."""
    opening_text = f"{user_message}\n\n{initial_observation_text}"
    if not initial_images:
        return LogicalMessage(
            kind="opening",
            wire=(
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": opening_text},
            ),
        )
    raw_images = tuple(bytes(img) for img in initial_images)
    fids = [file_id_for(img) for img in raw_images]
    cameras = parse_opening_cameras(
        initial_observation_text, len(raw_images), initial_image_cameras
    )
    user_parts: list[dict[str, Any]] = [{"type": "text", "text": f"{opening_text}\n"}]
    total_img_tokens = 0
    for img, fid, cam in zip(raw_images, fids, cameras, strict=True):
        total_img_tokens += count_image_tokens(img)
        user_parts.extend(
            [
                {
                    "type": "text",
                    "text": f'<observation step="0" camera="{cam}" file_id="{fid}">',
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"{IMAGE_PLACEHOLDER_PREFIX}{fid}"},
                },
                {"type": "text", "text": "</observation>"},
            ]
        )
    return LogicalMessage(
        kind="opening",
        wire=(
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
        ),
        images=raw_images,
        image_tokens=total_img_tokens,
    )


def assistant_message(
    *,
    content: str | None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> LogicalMessage:
    """Preserve the Qwen assistant response and its tool call IDs."""
    clean_content = (
        content.strip() if isinstance(content, str) and content.strip() else None
    )
    clean_reasoning = (
        reasoning_content.strip()
        if isinstance(reasoning_content, str) and reasoning_content.strip()
        else None
    )
    msg: dict[str, Any] = {"role": "assistant", "content": clean_content}
    if clean_reasoning is not None:
        msg["reasoning_content"] = clean_reasoning
    call_ids: list[str] = []
    if tool_calls:
        msg["tool_calls"] = tool_calls
        call_ids = [str(call.get("id") or "") for call in tool_calls]
    return LogicalMessage(kind="assistant", wire=(msg,), tool_call_ids=tuple(call_ids))


def tool_return_message(
    *,
    tool_name: str,
    tool_call_id: str,
    text: str,
    images: Sequence[bytes] = (),
) -> LogicalMessage:
    """Build a tool return logical message (with optional framed Qwen image turn)."""
    if not images:
        payload = json.dumps([text], separators=(",", ":"), ensure_ascii=False)
        return LogicalMessage(
            kind="tool",
            wire=({"role": "tool", "tool_call_id": tool_call_id, "content": payload},),
            tool_call_ids=(tool_call_id,),
        )

    raw_images = tuple(bytes(img) for img in images)
    fids = [file_id_for(img) for img in raw_images]
    tool_payload = json.dumps(
        [text, *(f"See file {fid}." for fid in fids)],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    user_parts: list[dict[str, Any]] = [{"type": "text", "text": TOOL_RESPONSE_OPEN}]
    total_img_tokens = 0
    for img, fid in zip(raw_images, fids, strict=True):
        total_img_tokens += count_image_tokens(img)
        user_parts.extend(
            [
                {
                    "type": "text",
                    "text": (
                        f'<tool_result tool_name="{tool_name}" '
                        f'tool_call_id="{tool_call_id}" file_id="{fid}">'
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"{IMAGE_PLACEHOLDER_PREFIX}{fid}"},
                },
                {"type": "text", "text": "</tool_result>"},
            ]
        )
    user_parts.append({"type": "text", "text": TOOL_RESPONSE_CLOSE})
    return LogicalMessage(
        kind="tool",
        wire=(
            {"role": "tool", "tool_call_id": tool_call_id, "content": tool_payload},
            {"role": "user", "content": user_parts},
        ),
        tool_call_ids=(tool_call_id,),
        images=raw_images,
        image_tokens=total_img_tokens,
    )


def materialize_openai_wire(msg: LogicalMessage) -> list[dict[str, Any]]:
    """Expand ``rpent-image://`` placeholders to Base64 data URIs once for JSON APIs."""
    if not msg.images:
        return list(msg.wire)
    img_iter = iter(msg.images)
    out: list[dict[str, Any]] = []
    for item in msg.wire:
        content = item.get("content")
        if not isinstance(content, list):
            out.append(item)
            continue
        new_parts: list[dict[str, Any]] = []
        for part in content:
            if part.get("type") == "image_url":
                raw = next(img_iter)
                b64 = base64.b64encode(raw).decode("ascii")
                new_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )
            else:
                new_parts.append(part)
        out.append({**item, "content": new_parts})
    return out
