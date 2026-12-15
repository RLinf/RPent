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

"""Unit tests for the generic FlashPlanner runner."""

from __future__ import annotations

from types import SimpleNamespace

from rpent.planner.flash import FlashPlanner


def test_flash_planner_rejects_robot_without_replay_hook(monkeypatch):
    monkeypatch.setattr(
        "rpent.planner.flash.get_robot_spec",
        lambda _name: SimpleNamespace(run_flash=None),
    )
    result = FlashPlanner(recipe_tag="pick_l2", robot_name="demo").solve(
        system_prompt="unused",
        user_message="unused",
        toolkit=SimpleNamespace(),
        max_turns=0,
    )
    assert result.error is not None
    assert "nothing to replay" in result.error


def test_flash_planner_delegates_to_robot_run_flash_hook(monkeypatch):
    recorded = []

    def fake_run_flash(toolkit, recipe_tag, log_fn):
        recorded.append((toolkit, recipe_tag))
        log_fn("step 1")
        return {"done": True}

    monkeypatch.setattr(
        "rpent.planner.flash.get_robot_spec",
        lambda _name: SimpleNamespace(run_flash=fake_run_flash),
    )
    toolkit = SimpleNamespace(name="tk")
    result = FlashPlanner(recipe_tag="pick_s0", robot_name="demo").solve(
        system_prompt="unused",
        user_message="unused",
        toolkit=toolkit,
        max_turns=0,
    )
    assert result.error is None
    assert result.stats["turns_used"] == 0
    assert result.stats["total_input_tokens"] == 0
    assert recorded == [(toolkit, "pick_s0")]
