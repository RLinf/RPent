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

"""Python prompt rendering primitives."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rpent.utils.templates import substitute_text


@dataclass(frozen=True)
class BulletList:
    """Render items as Markdown bullets."""

    items: tuple[Any, ...]

    def __init__(self, items: Sequence[Any]):
        """Create a bullet list from prompt nodes."""
        object.__setattr__(self, "items", tuple(items))


@dataclass(frozen=True)
class Numbered:
    """Render items as a numbered Markdown list."""

    items: tuple[Any, ...]

    def __init__(self, items: Sequence[Any]):
        """Create a numbered list from prompt nodes."""
        object.__setattr__(self, "items", tuple(items))


PromptNode = str | Mapping[str, Any] | Sequence[Any] | BulletList | Numbered


def format_prompt(
    prompt: PromptNode,
    *,
    variables: Mapping[str, object] | None = None,
) -> str:
    """Render a Python prompt tree into final prompt text.

    ``{{tool_prefix}}`` defaults to ``"robo."`` in code mode and ``""`` otherwise.
    Use it only for robot proxy methods. Leave top-level tools such as
    ``python``, ``request_scene_reset`` and ``request_operator_verdict`` unprefixed.
    """
    vars_ = {k: str(v) for k, v in (variables or {}).items()}
    vars_.setdefault(
        "tool_prefix", "robo." if vars_.get("policy_mode") == "code" else ""
    )
    return _render(prompt, vars_, depth=0).strip() + "\n"


def render_template(prompt: PromptNode, *, depth: int = 1) -> str:
    """Render a prompt tree to Markdown without substituting template variables."""
    return _render(prompt, None, depth=depth).strip()


def _render(value: Any, variables: Mapping[str, str] | None, *, depth: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        cleaned = _clean_text(value)
        if variables is None:
            return cleaned
        return substitute_text(cleaned, variables, strict=True)
    if isinstance(value, BulletList):
        return _render_list(value.items, variables, depth=depth, ordered=False)
    if isinstance(value, Numbered):
        return _render_list(value.items, variables, depth=depth, ordered=True)
    if isinstance(value, Mapping):
        return _render_mapping(value, variables, depth=depth)
    if isinstance(value, Sequence):
        return _render_list(value, variables, depth=depth, ordered=False)
    return str(value)


def _render_mapping(
    value: Mapping[str, Any],
    variables: Mapping[str, str] | None,
    *,
    depth: int,
) -> str:
    r"""Render mapping entries as titled prompt sections.

    Example:
        ``{"INSPECT": "Check the image."}`` at depth 0 renders as::

            ═══════════════════════════════════════════════════════════════════════
            INSPECT
            ═══════════════════════════════════════════════════════════════════════

            Check the image.
    """
    parts: list[str] = []
    for title, body in value.items():
        rendered = _render(body, variables, depth=depth + 1).strip()
        if not rendered:
            continue
        if depth == 0:
            section = [
                "═" * 71,
                title,
                "═" * 71,
                "",
                rendered,
            ]
            parts.append("\n".join(section))
        else:
            parts.append(f"{'#' * min(depth + 2, 6)} {title}\n\n{rendered}")
    return "\n\n\n".join(parts)


def _render_list(
    items: Sequence[Any],
    variables: Mapping[str, str] | None,
    *,
    depth: int,
    ordered: bool,
) -> str:
    r"""Render prompt nodes as a Markdown list.

    Example:
        >>> item = "inspect title\nmulti-line inspect content"
        >>> _render_list([item], {}, depth=0, ordered=True)
        '1. inspect title\n   multi-line inspect content'

        The rendered Markdown aligns the continuation line with the first line's
        content::

            1. inspect title
               multi-line inspect content
    """
    rendered_items = [
        _render(item, variables, depth=depth + 1).strip() for item in items
    ]
    rendered_items = [item for item in rendered_items if item]
    blocks: list[str] = []
    for index, item in enumerate(rendered_items, 1):
        marker = f"{index}." if ordered else "-"
        first_line, *continuation_lines = item.splitlines()
        continuation_indent = " " * (len(marker) + 1)
        indented_continuations = [
            continuation_indent + line for line in continuation_lines
        ]
        blocks.append("\n".join([f"{marker} {first_line}", *indented_continuations]))
    separator = "\n\n" if ordered else "\n"
    return separator.join(blocks)


def _clean_text(text: str) -> str:
    return textwrap.dedent(text).strip()
