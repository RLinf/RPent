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

from pathlib import Path
from types import MappingProxyType

from rpent.memory import MemoryManager
from rpent.prompt import Workflow as PackageWorkflow
from rpent.prompt import evaluate, explore
from rpent.prompt import user_prompt as package_user_prompt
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


def test_explore_yaml_evidence_fields_and_memory_manager_schema(
    tmp_path: Path,
) -> None:
    sections = explore.system_prompt(
        proposal=explore.proposal_frontmatter(
            suite="robocasa",
            regime="target",
            task_id="OpenDrawer",
            cell="OpenDrawer_target_s1",
            seed="1",
        )
    )
    success = sections["SUCCESS AND REPORTING"]
    assert "suite: robocasa" in success
    assert '  cells: ["OpenDrawer_target_s1"]' in success
    assert "  attempts: <attempt count>" in success
    assert "  solved_seeds: [1]" in success
    assert "  failed_seeds: []" in success

    blocks = [block.strip() for block in success.split("---") if "scope:" in block]
    assert len(blocks) == 2
    task_yaml = blocks[0].replace("<attempt count>", "2")
    global_yaml = (
        blocks[1]
        .replace("<primitive|perception|strategy|failure|infra>", "strategy")
        .replace("<attempt count>", "2")
    )

    memory = MemoryManager(
        tmp_path / "memory",
        memory_access="inbox_write",
        inbox_cell_tag="OpenDrawer_target_s1",
    )
    inbox = tmp_path / "memory" / "_internal" / "inbox" / "OpenDrawer_target_s1"
    inbox.mkdir(parents=True)
    (inbox / "task-family_draft.md").write_text(
        f"---\n{task_yaml}\n---\nWinning procedure.\n"
    )
    (inbox / "global_strategy_drawer_draft.md").write_text(
        f"---\n{global_yaml}\n---\nDrawer lesson.\n"
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "OpenDrawer_target_s1.json").write_text("{}")
    (run_dir / "OpenDrawer_target_s1_recipe.jsonl").write_text("{}\n")

    result = memory.merge_memory(
        cell_tag="OpenDrawer_target_s1",
        run_state_dir=run_dir,
        solved=True,
    )
    assert result["task-family"] == 1
    assert result["global"] == 1
    assert result["skipped"] == []
    assert (
        tmp_path
        / "memory"
        / "task-family"
        / "task-family_robocasa_target_tOpenDrawer.md"
    ).is_file()


def test_explore_post_reset_guidance_uses_fresh_observation() -> None:
    sections = explore.system_prompt()
    recovery = sections["RECOVERY AND BUDGET"]
    assert "step=-1" in recovery
    assert "re-inspect step 0" not in recovery


def test_custom_workflow_and_user_prompt() -> None:
    assert PackageWorkflow is Workflow
    assert package_user_prompt is user_prompt
    assert evaluate.user_prompt is user_prompt
    assert explore.user_prompt is user_prompt

    wf = Workflow(objective="Custom objective.")
    sections = wf.system_prompt(
        role="Extra.",
        runtime="   ",
        action="local control\n\nUse model X.",
    )
    assert all(isinstance(value, str) for value in sections.values())
    assert "Custom objective." in sections["ROLE AND TASK"]
    assert "Extra." in sections["ROLE AND TASK"]
    assert sections["RUNTIME AND SAFETY"] == wf.system_prompt()["RUNTIME AND SAFETY"]
    assert sections["ACTION AND VERIFICATION"].endswith("local control\n\nUse model X.")
    for module in (evaluate, explore):
        rendered = format_prompt(module.system_prompt())
        assert "{{" not in rendered
    up = user_prompt("Task body", "Begin body")
    assert up == {"TASK": "Task body", "BEGIN": "Begin body"}
