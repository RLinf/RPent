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

"""Native Codex trace builders shared by capture and export tests."""

import json
import struct
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import NamedTuple

_DEFAULT_MODEL = "gpt-5.5"


class CodexTrace(NamedTuple):
    """A native trace directory and its payload and event writers."""

    root: Path
    payload: Callable[..., dict]
    event: Callable[..., None]


def make_trace(
    root: Path, *, schema_version: int = 1, sharded: bool = False
) -> CodexTrace:
    """Write native Codex events one second apart with payloads in the same bundle."""
    payload_ids = count(1)
    (root / "payloads").mkdir(parents=True)
    sequence = count(1)

    def payload(kind, data, *, parts=(), shard=1, capture=None):
        name = f"payload-{next(payload_ids)}"
        if sharded:
            import zstandard

            raw_id = name.encode()
            body = json.dumps(data, ensure_ascii=False).encode()
            framed = struct.pack("<HQ", len(raw_id), len(body)) + raw_id + body
            with (root / "payloads" / f"{shard:06d}.zst").open("ab") as file:
                file.write(zstandard.ZstdCompressor().compress(framed))
            reference = {
                "raw_payload_id": name,
                "kind": {"type": kind},
                "shard": shard,
            }
            if parts:
                reference["parts"] = list(parts)
            if capture is not None:
                reference["capture"] = capture
            return reference
        path = f"payloads/{name}.json"
        (root / path).write_text(json.dumps(data), encoding="utf-8")
        return {"raw_payload_id": name, "kind": {"type": kind}, "path": path}

    def event(event_type, *, thread_id="thread-1", codex_turn_id="turn-1", **data):
        seq = next(sequence)
        if event_type == "inference_started":
            data = {
                "thread_id": thread_id,
                "codex_turn_id": codex_turn_id,
                "model": _DEFAULT_MODEL,
                "provider_name": "test",
                **data,
            }
        elif event_type == "tool_call_started":
            data = {
                "model_visible_call_id": None,
                "code_mode_runtime_tool_id": None,
                "requester": {"type": "model"},
                "kind": {"type": "other", "name": "test_tool"},
                "summary": {
                    "type": "generic",
                    "label": "test_tool",
                    "input_preview": None,
                    "output_preview": None,
                },
                **data,
            }
        row = {
            "schema_version": schema_version,
            "seq": seq,
            "wall_time_unix_ms": 1000 * seq,
            "rollout_id": "rollout-1",
            "thread_id": thread_id,
            "codex_turn_id": codex_turn_id if thread_id is not None else None,
            "payload": {"type": event_type, **data},
        }
        with (root / "trace.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    return CodexTrace(root, payload, event)


def record_inference(
    trace: CodexTrace,
    call_id: str,
    request: dict,
    output: list[dict],
    *,
    thread_id: str = "thread-1",
    turn: str = "turn-1",
    cancelled: bool = False,
) -> None:
    """Record a request and its complete or interrupted model response."""
    ids = {
        "thread_id": thread_id,
        "codex_turn_id": turn,
        "inference_call_id": call_id,
    }
    trace.event(
        "inference_started",
        **ids,
        model=request.get("model", _DEFAULT_MODEL),
        request_payload=trace.payload("inference_request", request),
    )
    response = trace.payload("inference_response", {"output_items": output})
    if cancelled:
        trace.event("inference_cancelled", **ids, partial_response_payload=response)
    else:
        trace.event(
            "inference_completed",
            **ids,
            response_id=f"response-{call_id}",
            response_payload=response,
        )
