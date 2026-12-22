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

import pytest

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


@pytest.mark.parametrize("backend", ["lingbot", "fast-wam", "uniwam"])
def test_motion_prompts_explain_signed_grip_and_default_arm(backend):
    variables = {
        "policy_backend": backend,
        "policy_kind": "vla" if backend == "lingbot" else "wam",
        "default_arm": "left",
        "task_config": "demo_randomized",
        "memory_dir": "memory",
        "reference_tag": "test",
    }
    for prompt in (system_prompt, code_system_prompt):
        rendered = format_prompt(prompt(variables), variables=variables)
        assert "move_delta" in rendered and "rotation_vector_world" in rendered
        assert "0 closes and 1 opens" in rendered
        assert "0 holds" in rendered and "left arm" in rendered


def test_code_prompt_distinguishes_cached_tcp_state_from_native_pose_order():
    rendered = format_prompt(code_system_prompt({"policy_kind": None}))
    assert "robo.data_state()" in rendered
    assert "eef_quaternion_xyzw" in rendered
    assert "robo.observe()" not in rendered
