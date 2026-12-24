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

"""Franka planner tools for single- and dual-arm hardware evaluation."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robots.franka.rl.toolkit import RLToolkit, episode_tools, render_prompts

__all__ = ["RLToolkit", "episode_tools", "render_prompts"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from robots.franka.rl import toolkit

        return getattr(toolkit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
