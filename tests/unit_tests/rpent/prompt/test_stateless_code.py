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

"""Unit tests for ``rpent.prompt.stateless_code``."""

from __future__ import annotations

from rpent.prompt.stateless_code import (
    adapt_stateless_system_prompt,
    system_prompt,
)


def test_adapt_stateless_system_prompt_codex_rewrites_guidance_and_is_idempotent() -> (
    None
):
    raw = (
        "Submit one `python` or `python(code)` call per turn.\n\n"
        "API REFERENCE:\n"
        "Keep `python` and `python(code)` untouched here.\n"
    )
    adapted = adapt_stateless_system_prompt(raw, python_tool_format=True)

    head, remainder = adapted.split("API REFERENCE:", 1)
    tail_protected, guidance = remainder.split("Tool call formatting rules:", 1)

    assert "`tools.mcp__rpent__python`" in head
    assert "`tools.mcp__rpent__python(code)`" in head
    assert "Keep `python` and `python(code)` untouched here." in tail_protected
    assert "`tools.mcp__rpent__python`" in guidance
    assert "`python`" not in guidance
    assert "```python ... ```" in guidance
    assert adapt_stateless_system_prompt(adapted, python_tool_format=True) == adapted


def test_system_prompt_includes_execution_limits() -> None:
    sections = system_prompt({"timeout_s": 600, "max_act_calls": 32, "max_cells": 120})
    limits = sections["Workspace and execution limits"]
    assert "600s" in limits
    assert "32" in limits
    assert "120" in limits


def test_default_protected_section_regex_matches_prompt_module() -> None:
    from rpent.planner.codex_lento.history import DEFAULT_PROTECTED_SECTION_RE
    from rpent.prompt.stateless_code import PROTECTED_SECTION_RE

    assert DEFAULT_PROTECTED_SECTION_RE.pattern == PROTECTED_SECTION_RE.pattern
