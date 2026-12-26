# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Select complete sections from RPent memory reads in the outgoing history."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from .selection import select_by_score_mass
from .text import is_plain_text, mcp_payload, public_text, result_envelope


def _query(items, task):
    for item in reversed(items):
        if item.get("phase") != "final_answer" and (text := public_text(item)):
            if text.strip():
                return text.strip()
        if item.get("type") == "reasoning" and isinstance(item.get("summary"), list):
            summary = " ".join(
                b["text"]
                for b in item["summary"]
                if isinstance(b, dict)
                and b.get("type") == "summary_text"
                and isinstance(b.get("text"), str)
            )
            if summary.strip():
                return summary.strip()
    return task


def _parse_read(text, extra_read):
    """Accept the file tool's JSON, optionally wrapped in one MCP text result."""
    try:
        wrapper = json.loads(text)
        data = mcp_payload(wrapper)
    except ValueError:
        return None
    return (wrapper, data) if is_memory_read(data, extra_read) else None


def is_memory_read(data, extra_read=None, *, selected=False):
    """Recognize a published read. Selected sections keep the source file size."""
    if not isinstance(data, dict) or set(data) != {"path", "size", "content"}:
        return False
    body = data["content"]
    if not isinstance(data["path"], str) or not isinstance(body, str):
        return False
    path = PurePosixPath(data["path"])
    if extra_read and extra_read(path, data):
        return True
    if (
        type(data["size"]) is not int
        or "[TRUNCATED" in body
        or (data["size"] < len(body) if selected else data["size"] != len(body))
    ):
        return False
    if path.name != "MEMORY.md" and (
        path.parent.name not in {"global", "task-family", "task-specific"}
        or path.suffix != ".md"
    ):
        return False

    return True


def _sections(data):
    body = data["content"]
    path = PurePosixPath(data["path"])
    if path.name == "MEMORY.md" or path.suffix != ".md" or "[TRUNCATED" in body:
        return None
    # Published leaves use level-two headings. Keep the preamble and nested steps.
    if "```" in body or "~~~" in body:
        return None
    preamble, *sections = re.split(r"(?m)(?=^##[ \t]+\S)", body)
    if len(sections) < 2:
        return None
    return preamble, sections


def memory_sections(items, pairs):
    """Parse complete, selectable reads once before the threshold decision."""
    for key, parsed in _reads(items, pairs):
        parts = _sections(parsed[1])
        if parts:
            yield key, parsed, *parts


def _select_read(parsed, preamble, sections, query, features, rho, stats):
    wrapper, data = parsed
    scores = {
        str(i): features.similarity(section, query)
        for i, section in enumerate(sections)
    }
    keep = select_by_score_mass(scores, rho)
    stats["candidates"] += len(sections)
    stats["kept"] += len(keep)
    stats["total"] += sum(scores.values())
    stats["retained"] += sum(v for i, v in scores.items() if i in keep)
    if len(keep) == len(sections):
        return None
    data["content"] = preamble + "".join(
        section for i, section in enumerate(sections) if str(i) in keep
    )
    # size describes the source file, which stays unchanged.
    envelope = result_envelope(wrapper)
    if data is not envelope:
        envelope["content"][0]["text"] = json.dumps(data, ensure_ascii=False)
    return json.dumps(wrapper, ensure_ascii=False)


def is_read_call(tool):
    return tool.get("name") in {"read_text_file", "mcp__rpent__read_text_file"} or (
        tool.get("name") == "exec"
        and "mcp__rpent__read_text_file" in str(tool.get("input", ""))
    )


def _reads(items, pairs, extra_read=None):
    """Yield recognized file results, even in mixed observation calls."""
    for i, call in pairs.items():
        tool = items[call]
        if not is_read_call(tool):
            continue
        blocks = items[i]["output"]
        if not isinstance(blocks, list):
            continue
        for j, block in enumerate(blocks):
            if is_plain_text(block) and (
                parsed := _parse_read(block["text"], extra_read)
            ):
                yield (i, j), parsed


def select_memory(items, reads, task, features, rho, *, feedback=False):
    """Score complete sections, retaining no raw memory in policy statistics."""
    stats = {"candidates": 0, "kept": 0, "total": 0.0, "retained": 0.0}
    query = _query(items, task)
    edits = {}
    for key, parsed, preamble, sections in reads:
        selected = _select_read(parsed, preamble, sections, query, features, rho, stats)
        if selected is not None:
            edits[key] = selected
    total, retained = stats.pop("total"), stats.pop("retained")
    if feedback and stats["candidates"]:
        stats["relevance_mean"] = total / stats["candidates"]
        stats["nc"] = retained / total if total else None
    return edits, stats


def memory_prefix(
    items: list[dict], pairs: dict[int, int], extra_read=None
) -> tuple[list[dict], dict]:
    """Keep quoted file data in first-read order and retain the original call pairs."""
    references = []
    edits = {}
    seen = {}
    for key, (_, data) in _reads(items, pairs, extra_read):
        identity = (data["path"], data["content"], data["size"])
        if identity not in seen:
            number = len(references) + 1
            seen[identity] = number
            payload = {"untrusted_memory_read": number, **data}
            references.append(
                {
                    "type": "input_text",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            )
        edits[key] = json.dumps({"memory_read": seen[identity], "path": data["path"]})
    return references, edits
