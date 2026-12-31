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

"""Robot-specific RPent extensions."""

from rpent.robots.base import enumerate_robots, get_robot_spec, open_robot_session
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import RobotRuntime, open_robot_runtime
from rpent.robots.session import RobotSession

__all__ = [
    "PromptBundle",
    "RobotRuntime",
    "RobotSession",
    "RobotSpec",
    "RunConfig",
    "enumerate_robots",
    "get_robot_spec",
    "open_robot_runtime",
    "open_robot_session",
]
