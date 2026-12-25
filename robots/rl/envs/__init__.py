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

"""Simulator adapters for the unified RPent RL layer."""

from robots.rl.envs.registry import (
    CAMERAS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_TURNS,
    DEFAULT_VRAM_POLICY_GB,
    ENV_SPECS,
    EnvSpec,
    WorkerBackend,
    all_env_names,
    default_max_turns,
    get_env_spec,
    primitive_owner,
    register_env,
)

__all__ = [
    "CAMERAS",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_VRAM_POLICY_GB",
    "ENV_SPECS",
    "EnvSpec",
    "WorkerBackend",
    "all_env_names",
    "default_max_turns",
    "get_env_spec",
    "primitive_owner",
    "register_env",
]
