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

"""Camera and tool contracts for physical Franka robots."""

from dataclasses import dataclass
from typing import Any

from robots.franka.rl.protocol.validation import register_env_action_kind


@dataclass(frozen=True)
class EnvSpec:
    cameras: tuple[str, ...]
    action_kind: str
    resize_policy: str = "non_native"
    refresh_coords_before_action: bool = False
    merge_action_result_fields: bool = True
    finalize_on_exit: bool = False


_SPECS = {
    "real_franka": EnvSpec(("third_person", "wrist"), "single_arm"),
    "real_dual_franka": EnvSpec(("overview", "left_wrist", "right_wrist"), "dual_arm"),
}
CAMERAS = {key: spec.cameras for key, spec in _SPECS.items()}
DEFAULT_IMAGE_SIZE = dict.fromkeys(_SPECS, 512)
for _name, _spec in _SPECS.items():
    register_env_action_kind(_name, _spec.action_kind)


def get_env_spec(environment: str) -> EnvSpec:
    """Resolve the configured arm and camera layout."""
    try:
        return _SPECS[environment]
    except KeyError as exc:
        raise ValueError(f"Unsupported Franka environment: {environment!r}") from exc


def default_max_turns(environment: str) -> int:
    """Use the 100-turn evaluation budget for both Franka configurations."""
    get_env_spec(environment)
    return 100


def primitive_owner(environment: str) -> type[Any]:
    """Load only the configured arm adapter."""
    if environment == "real_franka":
        from .real_franka import RealFrankaRLPrimitives

        return RealFrankaRLPrimitives
    if environment == "real_dual_franka":
        from .real_dual_franka import RealDualFrankaRLPrimitives

        return RealDualFrankaRLPrimitives
    raise ValueError(f"Unsupported Franka environment: {environment!r}")
