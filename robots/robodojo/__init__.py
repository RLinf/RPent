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

"""RoboDojo (Isaac Sim) robot extension for RPent."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robots.robodojo.robot_spec import get_robot_spec, get_toolkit
    from robots.robodojo.tool_spec import get_tool_specs

__all__ = ["get_robot_spec", "get_tool_specs", "get_toolkit"]


def __getattr__(name: str) -> Any:
    """Load runtime factories only when requested, keeping control imports light."""
    if name == "get_tool_specs":
        from robots.robodojo.tool_spec import get_tool_specs

        return get_tool_specs
    if name in __all__:
        from robots.robodojo import robot_spec

        return getattr(robot_spec, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
