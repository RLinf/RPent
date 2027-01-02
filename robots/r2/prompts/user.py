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

"""User prompt templates for R2 Rubik's Cube tasks."""

from __future__ import annotations

TASK = (
    "Task: {{task}} (recipe_tag={{recipe_tag}}, seed={{seed}}, "
    "scramble_steps={{scramble_steps}}, pose_source={{pose_source}})\n"
    "Instruction: {{instruction}}"
)

BEGIN = (
    "Start by calling view_env_state to inspect R2 health, cube_state, and the "
    "unfolded 54-sticker cube net. Preview candidate solutions with "
    "compile_moves, execute verified moves with apply_moves, and call finish "
    "once the task objective is confirmed by the environment."
)
