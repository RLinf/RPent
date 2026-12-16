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

import pytest

from rpent.prompt.stateless_code import (
    PYTHON_TOOL_FORMAT_GUIDANCE,
    PYTHON_TOOL_FORMAT_GUIDANCE_WITH_OPERATOR_TOOLS,
    adapt_stateless_system_prompt,
)


@pytest.mark.parametrize("has_operator_tools", [False, True])
def test_adapt_stateless_system_prompt_codex_rewrites_guidance_and_is_idempotent(
    has_operator_tools: bool,
) -> None:
    raw = (
        "Submit one `python` or `python(code)` call per turn.\n\n"
        "API REFERENCE:\n"
        "Keep `python` and `python(code)` untouched here.\n"
    )
    adapted = adapt_stateless_system_prompt(
        raw,
        transport="codex",
        python_tool_format=True,
        has_operator_tools=has_operator_tools,
    )

    head, remainder = adapted.split("API REFERENCE:", 1)
    tail_protected, guidance = remainder.split("Tool call formatting rules:", 1)

    assert "`tools.mcp__rpent__python`" in head
    assert "`tools.mcp__rpent__python(code)`" in head
    assert "Keep `python` and `python(code)` untouched here." in tail_protected
    assert "`tools.mcp__rpent__python`" in guidance
    assert "`python`" not in guidance
    assert "```python ... ```" in guidance

    # Repeated adaptation must be strictly idempotent.
    assert (
        adapt_stateless_system_prompt(
            adapted,
            transport="codex",
            python_tool_format=True,
            has_operator_tools=has_operator_tools,
        )
        == adapted
    )

    api_adapted = adapt_stateless_system_prompt(
        raw,
        transport="api",
        python_tool_format=True,
        has_operator_tools=has_operator_tools,
    )
    expected_guidance = (
        PYTHON_TOOL_FORMAT_GUIDANCE_WITH_OPERATOR_TOOLS
        if has_operator_tools
        else PYTHON_TOOL_FORMAT_GUIDANCE
    )
    assert expected_guidance in api_adapted
