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

"""Code-as-Policy operating guidance for R2 Rubik's Cube solving."""

from __future__ import annotations

from rpent.prompt.utils import Numbered, PromptNode


def system_prompt() -> PromptNode:
    """Return robot operating guidance for R2 Python cells."""
    return {
        "R2 CUBE OPERATING KNOWLEDGE": Numbered(
            (
                "Call `robo.view_env_state()` first and inspect "
                "`state['cube_state']` (`acquired`, `is_solved`, "
                "`facelet_string`, `solid_1x3_bars`, `one_step_outcomes`).",
                "If `acquired` is False, call `robo.pickup_cube()` for "
                "`pickup_and_solve` or `robo.handoff_cube(move_start_first=True)` "
                "for `handoff_and_solve`.",
                "Verify any candidate move string with "
                "`robo.compile_moves(moves=...)` (`preview_is_solved` and "
                "`estimated_handoffs`) before moving physical arms.",
                "Execute verified Singmaster turns via `robo.apply_moves(moves=...)` "
                "(supports single moves or full space-separated sequences, "
                "compiled through the 96-state wide-elbow `reorient_y` DP compiler).",
                "Call `robo.finish(status='success', summary=...)` only after an "
                "observation confirms `terminated == True`.",
            )
        )
    }
