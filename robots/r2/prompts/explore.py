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

"""Exploration prompt supplements for R2 Rubik's Cube solving."""

from __future__ import annotations

from robots.r2.prompts import system as system_parts
from rpent.prompt.utils import Numbered, PromptNode

BEGIN = (
    "Exploration session {{session_number}}/{{session_max}}. Inspect "
    "view_env_state first, check existing notes under {{memory_dir}} if "
    "present, test candidate Singmaster sequences with compile_moves before "
    "apply_moves, write verified lessons to {{memory_inbox}}, and call finish "
    "with the verified environment outcome."
)


def system_prompt() -> PromptNode:
    """Assemble the exploration-mode R2 system prompt."""
    return {
        "ROLE": system_parts.ROLE,
        "COORDINATES AND CUBE NOTATION": system_parts.COORDINATES_AND_CUBE,
        "OPERATING RULES": Numbered(
            (
                *system_parts.RULES,
                "In exploration mode, write concise reusable observations or "
                "heuristics to {{memory_inbox}} before finishing, and use "
                "reset(reason=...) only when starting a fresh symbolic attempt.",
            )
        ),
    }
