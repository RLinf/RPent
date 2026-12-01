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

from robots.robotwin.prompt_bundle import system_prompt, user_prompt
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

    assert "robots/robotwin/guides/GUIDE_RPENT.md" in system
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
    assert "GUIDE_RPENT.md" in system
    assert "{{" not in system + user
    assert "wam_act" in system + user
    assert "lingbot_act" not in system + user
    if mode == "eval":
        assert "shared-memory/MEMORY.md" in system
    else:
        assert "shared-memory/inbox/wip/" in system


def test_wam_skips_hf_preparation(monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    from robots.robotwin import memory
    from robots.robotwin.robot_spec import get_robot_spec
    from rpent.cli.main import _build_argparser
    from rpent.memory.loading import prepare_run_memory

    monkeypatch.delenv("LINGBOT_MODEL_PATH", raising=False)
    sync, fetch = Mock(), Mock()
    monkeypatch.setattr(memory.MemoryManager, "sync", sync)
    monkeypatch.setattr(memory, "prepare_explicit_source", fetch)
    spec = get_robot_spec()
    parser = _build_argparser()
    spec.add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        [
            "--robot",
            "robotwin",
            "--task-name",
            "beat_block_hammer",
            "--seed",
            "1",
            "--am-backend",
            "fast-wam",
            "--am-endpoint",
            "http://localhost:8117",
            "--memory-profile",
            "local",
        ]
    )
    spec.validate_args(args)
    config = spec.parse_config(args)
    prepare_run_memory(args, spec, config)
    assert Path(config.prompt_vars["memory_dir"]).name == "fast-wam"
    assert args.memory_dir is None
    sync.assert_not_called()
    fetch.assert_not_called()
