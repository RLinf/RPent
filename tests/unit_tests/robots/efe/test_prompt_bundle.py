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

from robots.efe.prompt_bundle import system_prompt
from rpent.prompt.utils import format_prompt

_VARIABLES = {
    "memory_dir": "/memory",
}


def _render(**flags) -> str:
    variables = {**_VARIABLES, **flags}
    return format_prompt(system_prompt(variables), variables=variables)


def test_default_prompt_renders_with_core_tools():
    text = _render()

    assert "{memory_dir}" not in text
    assert "efe_observe" in text
    assert "view_env_state" in text
    assert "move_to_pose" in text
    assert "efe_reset" not in text
    assert "efe_end_episode" not in text


def test_capability_toggles_control_prompt_tools():
    text = _render(skills=False, reset=True, end_episode=True, restricted_shell=True)

    assert "efe_submit" in text
    assert "move_to_pose" not in text
    assert "efe_reset" in text
    assert "efe_end_episode" in text
    assert text != _render(
        skills=False, reset=True, end_episode=True, restricted_shell=False
    )
