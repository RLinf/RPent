# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep session-local robot declarations stable across Codex requests."""

from __future__ import annotations

import json

from rpent.planner.base import add_mcp_prefix
from rpent.utils.templates import substitute

from .text import is_plain_text


def tool_reference(declarations, names):
    """Use the same resolved descriptions and input schemas as the MCP server."""
    return {
        add_mcp_prefix(t.name): {
            "description": str(t.description),
            "inputSchema": substitute(t.input_schema),
        }
        for t in sorted(declarations, key=lambda t: t.name)
        if t.name in names
    }


def _trim(tools):
    kept = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            if tool.get("name") in ("clock", "collaboration"):
                continue
            if tool.get("name") == "functions" and isinstance(tool.get("tools"), list):
                tool = {
                    **tool,
                    "tools": [
                        t
                        for t in tool["tools"]
                        if not isinstance(t, dict)
                        or t.get("name")
                        not in ("request_user_input", "request_user_input_async")
                    ],
                }
        kept.append(tool)
    return kept


def _type_name(schema):
    """Match only the simple TypeScript shapes used by robot primitives."""
    if "enum" in schema:
        return " | ".join(json.dumps(value) for value in schema["enum"])
    if "const" in schema:
        return json.dumps(schema["const"])
    if "anyOf" in schema:
        return " | ".join(_type_name(option) for option in schema["anyOf"])
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(_type_name({**schema, "type": t}) for t in kind)
    if kind == "array":
        return f"Array<{_type_name(schema.get('items', {}))}>"
    if kind == "integer":
        return "number"
    return kind if kind in ("number", "string", "boolean", "null") else ""


def _covered(entry, reference):
    if not isinstance(entry, dict) or entry.keys() != {"name", "description"}:
        return False
    name, text = entry["name"], entry["description"]
    if not isinstance(name, str) or name not in reference or not isinstance(text, str):
        return False
    spec = reference[name]
    schema = spec["inputSchema"]
    lines = [
        spec["description"],
        "",
        "exec tool declaration:",
        "```ts",
        f"declare const tools: {{ {name}(args: {{",
    ]
    for key, prop in sorted(schema.get("properties", {}).items()):
        optional = "" if key in schema.get("required", ()) else "?"
        lines.extend(
            "  // " + line for line in prop.get("description", "").splitlines()
        )
        bound = f" /* maximum: {prop['maximum']} */" if "maximum" in prop else ""
        lines.append(f"  {key}{optional}: {_type_name(prop)}{bound};")
    lines.extend(["}): Promise<CallToolResult>; };", "```"])
    return text == "\n".join(lines)


def _listing(text, reference):
    if not text.lstrip().startswith(("[", "{")) or "exec tool declaration:" not in text:
        return text
    try:
        entries = json.loads(text)
    except (ValueError, RecursionError):
        return text

    # A lookup must still report which tools matched, even if every
    # declaration already appears in the prefix.
    def receipt(entry):
        return {"name": entry["name"]} if _covered(entry, reference) else entry

    compact = (
        receipt(entries) if isinstance(entries, dict) else [receipt(t) for t in entries]
    )
    return text if compact == entries else json.dumps(compact, ensure_ascii=False)


def _standalone_runtime_block(block):
    if not is_plain_text(block):
        return False
    text = block["text"].strip()
    for tag in ("multi_agent_role", "multi_agent_mode"):
        opening, closing = f"<{tag}>", f"</{tag}>"
        if text.startswith(opening) and text.endswith(closing):
            body = text[len(opening) : -len(closing)]
            return "<multi_agent_" not in body and "</multi_agent_" not in body
    return False


def apply_prefix(request, pairs, reference):
    """Trim unused runtime blocks and deduplicate only matched tool lookups."""
    result = dict(request)
    if isinstance(request.get("tools"), list):
        result["tools"] = _trim(request["tools"])
    items = []
    for i, item in enumerate(request["input"]):
        if item.get("type") == "additional_tools" and isinstance(
            item.get("tools"), list
        ):
            item = {**item, "tools": _trim(item["tools"])}
        elif item.get("role") == "developer" and isinstance(item.get("content"), list):
            content = [b for b in item["content"] if not _standalone_runtime_block(b)]
            if not content and item["content"]:
                continue
            item = {**item, "content": content}
        elif reference and i in pairs:
            call = request["input"][pairs[i]]
            if call.get("name") == "exec" and "ALL_TOOLS" in str(call.get("input")):
                output = item["output"]
                if isinstance(output, list):
                    item = {
                        **item,
                        "output": [
                            {**b, "text": _listing(b["text"], reference)}
                            if is_plain_text(b)
                            else b
                            for b in output
                        ],
                    }
                elif isinstance(output, str):
                    item = {**item, "output": _listing(output, reference)}
        items.append(item)
    if not reference:
        return {**result, "input": items}
    text = json.dumps(
        [{"name": name, **spec} for name, spec in reference.items()],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    message = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }
    index = next(
        (
            i
            for i, t in enumerate(items)
            if t.get("role") not in ("developer", "system")
            and t.get("type") != "additional_tools"
        ),
        len(items),
    )
    if message not in items:
        items.insert(index, message)
    return {**result, "input": items}
