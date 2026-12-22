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

"""EFE prompt composition contracts."""

from __future__ import annotations

from robots.efe.prompt_bundle import code_system_prompt, system_prompt
from rpent.prompt.utils import format_prompt

_VARIABLES = {
    "memory_dir": "/memory",
}


def _render(**flags) -> str:
    variables = {**_VARIABLES, **flags}
    return format_prompt(system_prompt(variables), variables=variables)


def _render_code(**flags) -> str:
    variables = {**_VARIABLES, **flags}
    return format_prompt(code_system_prompt(variables), variables=variables)


def test_prompt_guidance_matches_the_run_configuration():
    default = _render()
    restricted = _render(restricted_shell=True)

    assert "move_to_pose" in default
    assert "move_to_pose" not in _render(skills=False)
    assert "no network access" not in default
    assert "no network access" in restricted


def test_skill_guidance_follows_the_run_variables():
    variables = {**_VARIABLES, "skills": False}

    text = format_prompt(system_prompt(variables), variables=variables)

    assert "move_to_pose" not in text


def test_capabilities_follow_the_run_variables_for_the_generic_entry():
    variables = {
        **_VARIABLES,
        "skills": False,
        "reset": True,
        "end_episode": True,
    }

    text = format_prompt(system_prompt(variables), variables=variables)

    assert "efe_submit" in text
    assert "move_to_pose" not in text
    assert "efe_reset" in text
    assert "efe_end_episode" in text
    assert "no reset" not in text
    assert "ends at success" not in text


def test_episode_controls_follow_the_task_capabilities():
    assert "efe_reset" not in _render()
    assert "efe_end_episode" not in _render()

    text = _render(reset=True, end_episode=True)

    assert "efe_reset" in text
    assert "efe_end_episode" in text


def test_role_does_not_deny_a_reset_the_task_grants():
    text = _render(reset=True)

    assert "no reset" not in text
    assert "efe_reset" in text


def test_role_does_not_promise_a_success_signal_the_service_hides():
    text = _render(end_episode=True)

    assert "ends at success" not in text
    assert "efe_end_episode" in text


def test_role_keeps_the_single_episode_statement_when_nothing_is_granted():
    text = _render()

    assert "no reset" in text
    assert "ends at success" in text


def test_role_states_both_capabilities_together():
    text = _render(reset=True, end_episode=True)

    assert "no reset" not in text
    assert "ends at success" not in text
    assert "limited number of resets" in text


def test_recorded_state_tool_is_documented():
    assert "view_env_state" in _render()


def test_hidden_success_tells_the_agent_to_end_the_episode():
    text = _render(end_episode=True)

    assert "may already be over" not in text
    assert "call `efe_end_episode`" in text


def test_code_system_prompt_emits_robo_calls_and_system_prompt_keeps_tool_names():
    code_default = _render_code()
    assert "call `robo.efe_observe(...)`" in code_default
    assert "Call `robo.efe_spec()` once to read the action layouts and limits." in (
        code_default
    )
    assert "call `robo.efe_recover(timeout_s=30)`" in code_default
    assert "smaller timeout_s" not in code_default
    # An unbounded recover wait outlasts one Python cell, so the rule bounds it
    # using the configured cell timeout.
    assert "robo.efe_recover()" not in code_default
    short = _render_code(execution_limits={"timeout_s": 10.0})
    assert "call `robo.efe_recover(timeout_s=5)`" in short
    tiny = _render_code(execution_limits={"timeout_s": 1.5})
    assert "call `robo.efe_recover(timeout_s=0.75)`" in tiny
    long = _render_code(execution_limits={"timeout_s": 600.0})
    assert "call `robo.efe_recover(timeout_s=30)`" in long
    assert "`robo.finish(...)` ends your session" in code_default
    assert "robo.efe_end_episode()" not in code_default
    assert "no network access" not in code_default
    assert "may already be over" in code_default

    code_end = _render_code(end_episode=True, restricted_shell=True)
    assert "call `robo.efe_end_episode()`" in code_end
    assert "so `robo.efe_end_episode()` ends the episode" in code_end
    assert "`efe_end_episode`" not in code_end
    assert "may already be over" not in code_end
    assert "Act on the robot only through the `robo` API." in code_end

    tools_end = _render(end_episode=True, restricted_shell=True)
    assert "call `efe_observe`" in tools_end
    assert "Use the action layout the service reports. Never assume a fixed width." in (
        tools_end
    )
    assert "robo.efe_spec()" not in tools_end
    assert "call `efe_recover`" in tools_end
    assert "`finish` ends your session" in tools_end
    assert "call `efe_end_episode`" in tools_end
    assert "Act on the robot only through the tools above." in tools_end
    assert "robo." not in tools_end
