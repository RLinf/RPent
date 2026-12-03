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

"""Unit tests for the shared planner workflow in ``rpent.prompt``."""

from __future__ import annotations

from types import MappingProxyType

from rpent.prompt import evaluate, explore
from rpent.prompt.utils import BulletList, Numbered, format_prompt
from rpent.prompt.workflow import Workflow, user_prompt


def test_evaluate_system_prompt_has_all_seven_sections() -> None:
    sections = evaluate.system_prompt()
    assert list(sections) == [
        "ROLE AND TASK",
        "RUNTIME AND SAFETY",
        "INITIALIZATION AND MEMORY",
        "PERCEPTION AND LOCALIZATION",
        "ACTION AND VERIFICATION",
        "RECOVERY AND BUDGET",
        "SUCCESS AND REPORTING",
    ]


def test_workflow_omits_sections_when_none() -> None:
    sections = evaluate.system_prompt(
        role="Local role.",
        runtime=None,
        initialization=None,
        perception=None,
        action="Local action.",
        recovery=None,
        success=None,
    )
    assert list(sections) == ["ROLE AND TASK", "ACTION AND VERIFICATION"]


def test_workflow_supports_prompt_nodes_and_variables() -> None:
    sections = evaluate.system_prompt(
        role=MappingProxyType({"Sub": {"Nested": "Detail"}}),
        initialization=Numbered(["Inspect {{step}}", "", "Read {{mem}}"]),
        action=BulletList(["Use tool A\ncheck output", "Verify state"]),
        recovery="""
            Indented line 1
            Indented line 2
        """,
    )
    rendered = format_prompt(sections, variables={"step": "step=0", "mem": "MEMORY.md"})
    assert "### Sub\n\n#### Nested\n\nDetail" in rendered
    assert "1. Inspect step=0" in rendered
    assert "2. Read MEMORY.md" in rendered
    assert "- Use tool A\n  check output" in rendered
    assert "- Verify state" in rendered
    assert "Indented line 1\nIndented line 2" in rendered


def test_runtime_guardrails_present() -> None:
    sections = evaluate.system_prompt()
    runtime = str(sections["RUNTIME AND SAFETY"])
    assert "plan mode" in runtime
    assert "unrelated built-in tools" in runtime
    assert "previous episode" in runtime


def test_explore_yaml_evidence_fields_nested() -> None:
    sections = explore.system_prompt()
    success = str(sections["SUCCESS AND REPORTING"])
    assert "evidence:" in success
    assert "  cells:" in success
    assert "  # attempts:" in success
    assert "  # solved_seeds:" in success
    assert "  # failed_seeds:" in success


def test_custom_workflow_and_user_prompt() -> None:
    wf = Workflow(objective="Custom objective.")
    sections = wf.system_prompt(
        role="Extra.",
        runtime="   ",
        action="local control",
        action_model_guidance="Use model X.",
    )
    assert "Custom objective." in str(sections["ROLE AND TASK"])
    assert "Extra." in str(sections["ROLE AND TASK"])
    assert sections["RUNTIME AND SAFETY"] == wf.system_prompt()["RUNTIME AND SAFETY"]
    assert str(sections["ACTION AND VERIFICATION"]).endswith(
        "local control\n\nUse model X."
    )
    for module in (evaluate, explore):
        rendered = format_prompt(module.system_prompt())
        assert "{{" not in rendered
    up = user_prompt("Task body", "Begin body")
    assert up == {"TASK": "Task body", "BEGIN": "Begin body"}
