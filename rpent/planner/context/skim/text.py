# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Select public text and completed tool results, retaining live evidence."""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from rpent.planner.base import strip_mcp_prefix

from .features import Features
from .selection import select_by_score_mass

FILE_TOOLS = ("read_file", "read_text_file", "list_dir")
_OUTPUT_LIMIT = "[Code Mode session output limit reached: omitted "
_COMPLETED_WRAPPER = re.compile(
    r"\A(?:Script completed\r?\n)?Wall time:?[ \t]+\d+(?:\.\d+)? seconds"
    r"\r?\nOutput:[ \t]*(?:\r?\n|\Z)"
)


def is_plain_text(block: Any) -> bool:
    """Only rewrite plain input text without extra metadata."""
    return (
        isinstance(block, dict)
        and block.get("type") == "input_text"
        and isinstance(block.get("text"), str)
        and block.keys() == {"type", "text"}
    )


def mcp_payload(value: Any) -> Any:
    """Unwrap a successful tool result containing a single JSON text block."""
    value = result_envelope(value)
    if (
        not isinstance(value, dict)
        or value.get("isError")
        or value.keys() - {"content", "isError"}
    ):
        return value
    parts = value.get("content")
    if not isinstance(parts, list) or len(parts) != 1:
        return value
    part = parts[0]
    if (
        not isinstance(part, dict)
        or part.get("type") != "text"
        or not isinstance(part.get("text"), str)
    ):
        return value
    try:
        return json.loads(part["text"])
    except ValueError:
        return value


def result_envelope(value: Any) -> Any:
    """Unwrap a successful Promise.allSettled result without changing its wire format."""
    if (
        isinstance(value, dict)
        and value.get("status") == "fulfilled"
        and "value" in value
    ):
        return value["value"]
    return value


def is_projection(value: Any) -> bool:
    """Recognize single and batched localization evidence independently of the call."""
    return (
        isinstance(value, dict)
        and {"camera", "step"} <= value.keys()
        and bool(
            value.keys()
            & {
                "world_xyz",
                "center_xyz",
                "median_xyz",
                "point_xyz",
                "samples_xyz",
                "results",
            }
        )
    )


def truncated_observation(blocks: list[dict]) -> tuple[dict, list[dict]] | None:
    """Recover a complete state only when Codex cut through the following MCP image."""
    if len(blocks) != 3 or not all(map(is_plain_text, blocks)):
        return None
    head, notice, tail = (b["text"] for b in blocks)
    if not notice.startswith(_OUTPUT_LIMIT):
        return None
    header = re.match(
        r"Warning: truncated output \(original token count: \d+\)\s+Total output lines: (\d+)\s+",
        head,
    )
    if not header:
        return None
    # Codex can append complete projection results after a truncated image.
    tail, *lines = tail.split("\n")
    missing = int(header[1]) - len(lines) - 1 if len(header[1]) < 10 else -1
    if missing and (missing < 0 or f"discarded {missing} text segments," not in notice):
        return None
    # Replace only the two encoded fragments with an empty string, then validate
    # the surviving envelope. Never concatenate or decode incomplete image bytes.
    start = head.rfind('"data":"')
    end = tail.find('"')
    if start < 0 or end < 1:
        return None
    start += len('"data":"')
    if not re.fullmatch(
        r"[A-Za-z0-9+/=]+…\d+ tokens truncated…", head[start:]
    ) or not re.fullmatch(r"[A-Za-z0-9+/=]+", tail[:end]):
        return None
    try:
        outer = json.loads(head[header.end() : start] + tail[end:])
        if (
            not isinstance(outer, dict)
            or outer.get("isError") is not False
            or set(outer) != {"content", "isError"}
        ):
            return None
        parts = outer["content"]
        if (
            not isinstance(parts, list)
            or len(parts) != 2
            or not all(isinstance(b, dict) for b in parts)
        ):
            return None
        state, image = parts
        if (
            state.get("type") != "text"
            or image.get("type") != "image"
            or image.get("data") != ""
        ):
            return None
        payload = json.loads(state.get("text", ""))
        if not all(is_projection(mcp_payload(json.loads(line))) for line in lines):
            return None
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if missing:
        # The state precedes the cut. Never infer a second action from the image tail.
        lines.insert(0, notice)
    return payload, [{"type": "input_text", "text": line} for line in lines]


def normalize_output(item: dict[str, Any], *, mixed_read=False) -> dict[str, Any]:
    """Strip only completed SDK envelopes; preserve pending handles and failures."""
    output = item["output"]
    scalar = isinstance(output, str)
    blocks = [{"type": "input_text", "text": output}] if scalar else output
    if not isinstance(blocks, list):
        return item
    kept = []
    for b in blocks:
        if is_plain_text(b):
            text = b["text"]
            if _COMPLETED_WRAPPER.match(text) and not execution_status(text):
                text = _COMPLETED_WRAPPER.sub("", text)
                if not text and len(blocks) > 1:
                    continue
                b = {**b, "text": text}
            # A single Codex cut can span an image and a different file.
            # Leave the partial file opaque and expose subsequent complete reads.
            if (
                mixed_read
                and not scalar
                and text.startswith("Warning: truncated output")
            ):
                cleaned, removed = re.subn(
                    r'("type":"image","data":")(?:iVBORw0KGgo|/9j/)[A-Za-z0-9+/]{256,}(?=…\d+ tokens truncated…)',
                    r"\1",
                    text,
                    count=1,
                )
                if removed:
                    head, marker, tail = cleaned.partition("tokens truncated…")
                    first, *lines = tail.split("\n")
                    kept.append({**b, "text": head + marker + first})
                    kept.extend({**b, "text": line} for line in lines)
                    continue
        kept.append(b)
    if not kept or (not scalar and kept == blocks):
        return item
    return {**item, "output": kept}


def execution_status(text: str) -> bool:
    """Keep transport failures and pending execution handles out of selection."""
    return bool(
        re.search(
            r"(?mi)^(?:Script running\b|Process (?:still running|running)\b"
            r"|.*\b(?:cell|session) ID\b|Process exited with code [1-9]\d*\b"
            r"|(?:Error|[A-Za-z]+Error|Exception):|Traceback \(most recent call last\))",
            text,
        )
    )


@dataclass(frozen=True)
class _Text:
    item: int
    text: str
    protected: bool
    blocks: tuple[int, ...] = ()


def public_text(item: dict[str, Any]) -> str | None:
    content = item.get("content")
    if (
        item.get("role") == "assistant"
        and item.get("type", "message") == "message"
        and not item.keys() - {"type", "role", "id", "content", "phase", "status"}
        and isinstance(content, list)
        and content
        and all(
            isinstance(block, dict)
            and block.get("type") == "output_text"
            and isinstance(block.get("text"), str)
            and not block.keys() - {"type", "text", "annotations", "logprobs"}
            and not block.get("annotations")
            and not block.get("logprobs")
            for block in content
        )
    ):
        return "\n".join(block["text"] for block in content)
    return None


def tool_failed(value: dict[str, Any]) -> bool:
    """Recognize failure flags on MCP and robot tool results."""
    results = value.get("results")
    return bool(
        value.get("error")
        or value.get("isError")
        or value.get("ok") is False
        or value.get("success") is False
        or (
            isinstance(results, list)
            and any(tool_failed(r) for r in results if isinstance(r, dict))
        )
    )


def _evidence(value: Any) -> bool:
    if isinstance(value, list):
        return any(_evidence(v) for v in value)
    if not isinstance(value, dict):
        return False
    return bool(
        tool_failed(value)
        or {"state", "step"} <= value.keys()
        or {"camera", "step"} <= value.keys()
        or "path" in value
        or "inputSchema" in value
        or ("name" in value and ("parameters" in value or "description" in value))
    )


def _tool_text(
    index, output, skip, protected, projections, *, projection_match, reads=False
):
    """Keep a short label and its adjacent structured result together."""
    label = None
    for pos, block in enumerate(output):
        if pos == skip or not is_plain_text(block) or not block["text"]:
            continue
        text = block["text"]
        if text.startswith(_OUTPUT_LIMIT) or execution_status(text):
            if label is not None:
                yield label
                label = None
            yield _Text(index, text, True, (pos,))
            continue
        if re.search(
            r"(?mi)^\s*(?:declare\s+const\s+tools\s*:\s*\{|Tool name\s*:)", text
        ):
            continue
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        payload = mcp_payload(value)
        if is_projection(payload) or (projection_match and projection_match(payload)):
            projections.add(index)
            continue
        failed = isinstance(payload, dict) and tool_failed(payload)
        # In a mixed read, structured file receipts carry their own path.
        # Keep unstructured file fragments opaque when provenance is ambiguous.
        if (reads and not isinstance(value, (dict, list))) or (
            not failed and (_evidence(payload) or _evidence(value))
        ):
            continue
        if label is not None:
            if label.blocks[0] == pos - 1 and isinstance(value, (dict, list)):
                yield _Text(
                    index, label.text + "\n" + text, protected or failed, (pos - 1, pos)
                )
                label = None
                continue
            yield label
            label = None
        record = _Text(index, text, protected or failed, (pos,))
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_. -]{0,79}", text.strip()):
            label = record
        else:
            yield record
    if label is not None:
        yield label


def text_candidates(
    items: list[dict[str, Any]],
    pairs: dict[int, int],
    snapshots: dict[int, tuple[int, dict[str, Any]]],
    recent_start: int,
    task: str,
    *,
    preserve_tool_outputs=False,
    projection_match=None,
):
    """Prepare the same candidates for fixed and learned thresholds."""
    public = {
        i: t
        for i, item in enumerate(items)
        if item.get("id") and item.get("type") == "message" and (t := public_text(item))
    }
    recent = set(list(public)[-2:])
    while recent_start > 0 and (
        recent_start - 1 in public or items[recent_start - 1].get("type") == "reasoning"
    ):
        recent_start -= 1
    last_outputs = set(list(pairs)[-2:])
    paired = set(pairs.values())
    recent_calls = {pairs[i] for i in last_outputs}
    previous = None
    assistant_seen = False
    latest_user = ""
    updates = []
    for i, item in enumerate(items):
        if item.get("role") == "assistant":
            assistant_seen = True
        if i in public:
            previous = i
        if item.get("role") == "user":
            content = item.get("content", [])
            if isinstance(content, str):
                latest_user = content
            elif isinstance(content, list):
                latest_user = "\n".join(
                    b["text"]
                    for b in content
                    if isinstance(b, dict) and isinstance(b.get("text"), str)
                )
            if assistant_seen:
                updates.append(latest_user)
        if previous is None:
            continue
        if item.get("type") not in {"custom_tool_call", "function_call"}:
            continue
        if i not in paired or i in recent_calls:
            recent.add(previous)
    task = task + "\n" + "\n".join(updates) if task else latest_user
    events = {
        items[i]["call_id"]
        for i, (_, result) in snapshots.items()
        if isinstance(result.get("success"), bool) or result.get("error")
    }
    projections = {
        i
        for i, call in pairs.items()
        if strip_mcp_prefix(items[call].get("name", ""))
        in {"back_project", "back_project_batch"}
    }
    # v01 includes completed non-action scripts in the novelty window, but
    # never edits the code or lets it compete for the selection budget.
    scripts = {call for output, call in pairs.items() if output not in snapshots}
    records = []
    for i, item in enumerate(items):
        if (
            not preserve_tool_outputs
            and i in scripts
            and item.get("type") == "custom_tool_call"
        ):
            code = item.get("input")
            if isinstance(code, str) and code:
                records.append(_Text(i, code, True, (-1,)))
        if i in public:
            records.append(
                _Text(
                    i,
                    public[i],
                    i >= recent_start
                    or len(public[i])
                    <= len("[Earlier assistant text omitted by context selection.]"),
                )
            )
        if preserve_tool_outputs or i not in pairs:
            continue
        call = items[pairs[i]]
        name = call.get("name", "")
        tool = strip_mcp_prefix(name)
        if tool == "write_text_file" and isinstance(item["output"], list):
            # A write receipt contributes to the policy's text history but
            # must stay paired with the tool call, even after the next action.
            for pos, block in enumerate(item["output"]):
                if is_plain_text(block) and not execution_status(block["text"]):
                    records.append(_Text(i, block["text"], True, (pos,)))
            continue
        if tool in FILE_TOOLS:
            continue
        script = call.get("input", "")
        if (
            name
            and not name.startswith("mcp__rpent__")
            and name not in {"exec", "wait"}
            and i not in snapshots
        ):
            continue
        output = item["output"]
        if not isinstance(output, list):
            continue
        records.extend(
            _tool_text(
                i,
                output,
                snapshots[i][0] if i in snapshots else None,
                i >= recent_start or i in last_outputs,
                projections,
                projection_match=projection_match,
                reads=any(tool in str(script) for tool in FILE_TOOLS),
            )
        )

    for index in projections:
        j = pairs[index] - 1
        while j >= 0 and items[j].get("type") == "reasoning":
            j -= 1
        recent.add(j)

    return records, recent, task, events


def select_text(candidates, features: Features, rho: float, feedback=None):
    """Return omitted message and block positions in the original request."""
    records, recent, task, events = candidates
    history: deque[str] = deque(maxlen=8)
    scores = {}
    for j, record in enumerate(records):
        eligible = not record.protected and record.item not in recent
        if eligible or feedback is not None:
            relevance = features.similarity(record.text, task)
            novelty = 1 - max(
                (features.similarity(record.text, old) for old in history),
                default=1.0,
            )
            event = not record.blocks and any(key in record.text for key in events)
            score = (relevance + int(event) + relevance * novelty) / 3
            if eligible:
                scores[str(j)] = score
            if feedback is not None:
                feedback[str(j)].update(
                    relevance=relevance,
                    novelty=novelty if history else None,
                    event=int(event),
                    score=score,
                )
        history.append(record.text)
    keep = select_by_score_mass(scores, rho)
    if feedback is not None:
        for key in scores.keys() - keep:
            feedback[key]["selected"] = False
    messages, blocks = set(), set()
    for key in scores.keys() - keep:
        record = records[int(key)]
        if record.blocks:
            blocks.update((record.item, pos) for pos in record.blocks)
        else:
            messages.add(record.item)
    return messages, blocks, {"candidates": len(scores), "kept": len(keep)}
