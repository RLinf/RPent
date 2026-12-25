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

"""Google-style docstring parser for tool descriptions and parameter docs."""

from __future__ import annotations

import inspect
import re

_PARAM_SECTION_HEADERS = frozenset(
    {
        "args",
        "arguments",
        "params",
        "parameters",
        "keyword args",
        "keyword arguments",
    }
)

_RETURN_SECTION_HEADERS = frozenset({"returns", "return"})

_OTHER_SECTION_HEADERS = frozenset(
    {
        "other args",
        "other arguments",
        "other params",
        "other parameters",
        "yields",
        "yield",
        "receives",
        "raises",
        "raise",
        "exceptions",
        "warns",
        "warnings",
        "warning",
        "attributes",
        "examples",
        "example",
        "notes",
        "note",
        "references",
        "see also",
    }
)

_ALL_SECTION_HEADERS = (
    _PARAM_SECTION_HEADERS | _RETURN_SECTION_HEADERS | _OTHER_SECTION_HEADERS
)

_SECTION_RE = re.compile(r"^([A-Za-z][A-Za-z ]*):\s*$")
_PARAM_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<stars>\*{0,2})(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*\([^)]*\))?\s*:\s*(?P<desc>.*)$"
)


def _indent_width(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _dedent_lines(lines: list[str]) -> str:
    """Strip common leading indentation and surrounding blank lines."""
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1
    body = lines[start:end]
    if not body:
        return ""
    min_indent = min(_indent_width(line) for line in body if line.strip())
    return "\n".join(line[min_indent:] if line.strip() else "" for line in body)


def _parse_parameter_section(lines: list[str]) -> dict[str, str]:
    """Parse indented ``name: description`` entries from a Google Args block."""
    params: dict[str, str] = {}
    base_indent: int | None = None
    current_name: str | None = None
    current_first: str = ""
    current_rest: list[str] = []

    def _flush() -> None:
        nonlocal current_name, current_first, current_rest
        if current_name is None:
            return
        rest_text = _dedent_lines(current_rest)
        if current_first and rest_text:
            params[current_name] = f"{current_first}\n{rest_text}"
        elif current_first:
            params[current_name] = current_first
        else:
            params[current_name] = rest_text
        current_name = None
        current_first = ""
        current_rest = []

    for line in lines:
        if not line.strip():
            if current_name is not None:
                current_rest.append("")
            continue
        indent = _indent_width(line)
        if base_indent is None:
            match = _PARAM_LINE_RE.match(line)
            if match is None:
                continue
            base_indent = indent
            current_name = match.group("name")
            current_first = match.group("desc").strip()
            current_rest = []
            continue
        if indent <= base_indent:
            match = _PARAM_LINE_RE.match(line)
            if match is not None:
                _flush()
                base_indent = indent
                current_name = match.group("name")
                current_first = match.group("desc").strip()
                current_rest = []
                continue
        if current_name is not None:
            current_rest.append(line)

    _flush()
    return params


def parse_google_docstring(docstring: str | None) -> tuple[str, dict[str, str]]:
    """Extract the main description and parameter descriptions from a Google docstring.

    Section detection mirrors Google-style docstrings used by RPent tools:
    non-standard capitalized headings (for example ``TYPICAL USES:``) remain in
    the main description, while recognized Google sections (``Args:``,
    ``Returns:``, ``Raises:``, etc.) split out cleanly.

    Args:
        docstring: Raw function docstring, or ``None``.

    Returns:
        ``(description, parameter_descriptions)`` where ``description`` is the
        dedented main text and ``parameter_descriptions`` maps parameter names
        to their extracted descriptions.
    """
    if not docstring:
        return "", {}

    cleaned = inspect.cleandoc(docstring)
    lines = cleaned.splitlines()

    sections: list[tuple[str, list[str]]] = []
    current_kind = "text"
    current_lines: list[str] = []

    index = 0
    while index < len(lines):
        line = lines[index]
        match = _SECTION_RE.match(line) if _indent_width(line) == 0 else None
        if match is not None:
            header = match.group(1).strip().lower()
            next_is_indented = (
                index + 1 < len(lines)
                and bool(lines[index + 1].strip())
                and _indent_width(lines[index + 1]) > 0
            )
            if header in _ALL_SECTION_HEADERS and next_is_indented:
                sections.append((current_kind, current_lines))
                if header in _PARAM_SECTION_HEADERS:
                    current_kind = "parameters"
                elif header in _RETURN_SECTION_HEADERS:
                    current_kind = "returns"
                else:
                    current_kind = "other"
                current_lines = []
                index += 1
                continue
        current_lines.append(line)
        index += 1

    sections.append((current_kind, current_lines))

    main_desc = ""
    params: dict[str, str] = {}
    returns_desc = ""

    for kind, body in sections:
        if kind == "text" and not main_desc:
            main_desc = "\n".join(body).strip()
        elif kind == "parameters":
            params.update(_parse_parameter_section(body))
        elif kind == "returns" and not returns_desc:
            returns_desc = _dedent_lines(body)

    if returns_desc:
        return_xml = f"<returns>\n<description>{returns_desc}</description>\n</returns>"
        if main_desc:
            main_desc = f"<summary>{main_desc}</summary>\n{return_xml}"
        else:
            main_desc = return_xml

    return main_desc, params
