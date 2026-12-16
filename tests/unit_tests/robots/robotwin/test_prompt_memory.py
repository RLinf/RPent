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

"""Tests for the curated RoboTwin prompt."""

from __future__ import annotations

import re

import pytest

from components.tools.rgbd.back_project import back_project
from components.tools.rgbd.segment import SegmentTool
from robots.robotwin.prompt_bundle import code_system_prompt, system_prompt, user_prompt
from rpent.prompt.utils import format_prompt


def test_prompts_render_with_memory_relative_paths():
    variables = {
        "task_name": "beat_block_hammer",
        "task_config": "demo_randomized",
        "seed": 100000,
        "memory_dir": "memory/robotwin",
        "reference_tag": "robotwin_beat_block_hammer_demo_randomized_s0",
    }

    system = format_prompt(system_prompt(), variables=variables)
    user = format_prompt(user_prompt(), variables=variables)

    assert "GUIDE_RPENT.md" not in system
    assert (
        "memory/robotwin/task-specific/robotwin_beat_block_hammer_demo_randomized_s0.json"
        in system
    )
    assert (
        "memory/robotwin/task-specific/robotwin_beat_block_hammer_demo_randomized_s0_recipe.jsonl"
        in system
    )
    assert "memory/robotwin/MEMORY.md" in system
    assert "task: beat_block_hammer" in user
    assert "seed: 100000" in user
    assert "task_config: demo_randomized" in user
    assert "{{" not in system + user


@pytest.mark.parametrize(
    "generic_tools,sam3_enabled", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("policy_mode", ["tools", "code"])
def test_coordinate_guidance_matches_registered_tool_mode(
    generic_tools, sam3_enabled, policy_mode
):
    variables = {
        "policy_kind": "vla",
        "policy_mode": policy_mode,
        "generic_tools": generic_tools,
        "sam3_enabled": sam3_enabled,
        "task_name": "place_empty_cup",
        "task_config": "demo_randomized",
        "seed": 100000,
        "memory_dir": "memory/robotwin",
        "reference_tag": "place_empty_cup_s0",
    }
    system = code_system_prompt if policy_mode == "code" else system_prompt
    guidance = format_prompt(system(variables), variables=variables)
    user = format_prompt(user_prompt(variables), variables=variables)
    prompt = guidance + user
    assert ("COORDINATE TOOLS" in user) is generic_tools

    for name, enabled in (("back_project", generic_tools), ("segment", sam3_enabled)):
        assert (f"`{name}`" in prompt) is enabled
        assert (f"`{name}`" in guidance) is (enabled and policy_mode == "tools")
    for name in ("sample_world_xyz", "query_world_map"):
        assert (f"`{name}`" in guidance) is not generic_tools
        assert f"`{name}`" not in user

    examples = re.findall(r"- `(back_project|segment)`[^\n]*\n +`(\{.+\})`", user)
    if not generic_tools:
        assert not examples
        return

    expected = ["back_project", "back_project"] + (["segment"] if sam3_enabled else [])
    assert [name for name, _ in examples] == expected
    batch_args, box_args = (args for _, args in examples[:2])
    batch = back_project.args_schema.model_validate_json(batch_args, strict=True)
    box = back_project.args_schema.model_validate_json(box_args, strict=True)
    assert len(batch.selection.points_rc) > 1
    assert box.selection.box_rc is not None
    assert box.selection.image_shape == batch.selection.image_shape
    if sam3_enabled:
        point = SegmentTool.segment.args_schema.model_validate_json(
            examples[2][1], strict=True
        )
        assert point.point is not None and not point.prompt
        assert point.image_shape == batch.selection.image_shape


@pytest.mark.parametrize("mode", ["eval", "explore"])
def test_uniwam_prompt_selects_wam_tool_and_memory_for_mode(mode):
    variables = {
        "policy_backend": "uniwam",
        "policy_kind": "wam",
        "mode": mode,
        "memory_dir": "shared-memory",
        "task_name": "beat_block_hammer",
        "task_config": "demo_randomized",
        "seed": 7,
        "reference_tag": "beat_block_hammer_s0",
        "recipe_tag": "test",
        "session_number": 1,
        "session_max": 3,
        "memory_inbox": "shared-memory/inbox",
        "explore_attempts_per_session": 5,
        "output_dir": "output",
    }
    system = format_prompt(system_prompt(variables), variables=variables)
    user = format_prompt(user_prompt(variables), variables=variables)
    assert "GUIDE_RPENT.md" not in system
    assert "{{" not in system + user
    assert "wam_act" in system + user
    assert "lingbot_act" not in system + user
    assert "VLA chunk cadence" not in system
    if mode == "eval":
        assert "shared-memory/MEMORY.md" in system
        assert "Stop acting on native success or step exhaustion" in system
    else:
        assert "shared-memory/inbox/wip/" in system
        assert "Stop acting on native success or step exhaustion" not in system
        assert "step_lim is exhausted while attempts remain" in system


@pytest.mark.parametrize("backend", ["fast-wam", "wam", "custom-wam", None])
def test_compact_wam_prompt_retains_wam_act_guidance(backend):
    variables: dict[str, object] = {
        "policy_kind": "wam",
        "task_config": "demo_randomized",
        "memory_dir": "memory/robotwin/wam",
    }
    if backend is not None:
        variables["policy_backend"] = backend

    sections = system_prompt(variables)
    assert len(sections) == 2
    system = format_prompt(sections, variables=variables)
    user = format_prompt(user_prompt(variables), variables=variables)

    assert "wam_act" in system
    assert "lingbot_act" not in system
    assert "memory/robotwin/wam" in system
    assert "memory/robotwin/wam" in user
    assert "GUIDE_RPENT.md" not in system
    assert "{{" not in system + user


def test_lingbot_explore_prompt_uses_exploration_closeout_and_memory():
    variables = {
        "policy_backend": "lingbot",
        "policy_kind": "vla",
        "mode": "explore",
        "memory_dir": "memory/robotwin",
        "task_name": "beat_block_hammer",
        "task_config": "demo_randomized",
        "seed": 7,
        "reference_tag": "beat_block_hammer_s0",
        "recipe_tag": "robotwin_beat_block_hammer_demo_randomized_s7",
        "session_number": 1,
        "session_max": 3,
        "memory_inbox": "memory/robotwin/_internal/inbox/test",
        "explore_attempts_per_session": 5,
        "output_dir": "output",
    }

    system = format_prompt(system_prompt(variables), variables=variables)
    user = format_prompt(user_prompt(variables), variables=variables)

    assert "lingbot_act" in system
    assert "wam_act" not in system
    assert "memory/robotwin/_internal/inbox/test/wip/" in system
    assert "output/robotwin_beat_block_hammer_demo_randomized_s7.json" in system
    assert "step_lim is exhausted while attempts remain" in system
    assert "Stop acting on native success or step exhaustion" not in system
    assert "task: beat_block_hammer" in user
    assert "{{" not in system + user
