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


"""RoboUniverse integration through the shared R1 planner hooks."""

from components.tools.r1.robot import episode_spec, get_toolkit
from rpent.robots.robot_spec import RobotSpec

__all__ = ["get_robot_spec", "get_toolkit"]


def _open_episode(*args, **kwargs):
    from robots.robouniverse.r1 import open_episode

    return open_episode(*args, **kwargs)


def get_robot_spec() -> RobotSpec:
    """Return the RoboUniverse tool-only robot specification."""
    return episode_spec("robouniverse", _open_episode)
