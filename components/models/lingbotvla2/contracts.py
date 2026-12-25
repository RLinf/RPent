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

"""Named input and output fields for a single LingBot-VLA 2.0 deployment."""

from typing import Any, TypedDict

from typing_extensions import NotRequired

from rpent.components.models.contracts import AMControlSpec
from rpent.components.models.platforms import ROBOTWIN_EEF

ROBOTWIN_POLICY_NAME = "lingbotvla2_robotwin_eef"
ROBOTWIN_CONFIG_RELPATH = "configs/robot_configs/robotwin_eef.yaml"
ROBOTWIN_NORM_RELPATH = "norm_stats/robotwin_eef.json"
ROBOTWIN_USE_LENGTH = 50
ROBOTWIN_IMAGES = {
    "head": "observation.images.cam_high",
    "left_wrist": "observation.images.cam_left_wrist",
    "right_wrist": "observation.images.cam_right_wrist",
}


class LingBotVLA2Meta(TypedDict):
    """Native field names and unpadded widths exposed by FeatureTransform."""

    runtime: str
    image_keys: list[str]
    state_dims: dict[str, int]
    action_dims: dict[str, int]
    chunk_size: int
    control: NotRequired[AMControlSpec]


def robotwin_runtime_contract() -> LingBotVLA2Meta:
    """Require the absolute EE controller and the same three views as LingBot V1."""
    width = len(ROBOTWIN_EEF["action_schema"])
    return LingBotVLA2Meta(
        runtime="lingbotvla2",
        image_keys=sorted(ROBOTWIN_IMAGES.values()),
        state_dims={"observation.state": width},
        action_dims={"action": width},
        chunk_size=ROBOTWIN_USE_LENGTH,
        control=ROBOTWIN_EEF,
    )


def validate_robotwin_transform(transform: Any, metadata: LingBotVLA2Meta) -> None:
    """Verify the EE packing and statistics before advertising the controller."""
    expected = robotwin_runtime_contract()
    if {**metadata, "control": ROBOTWIN_EEF} != expected:
        raise ValueError(f"Expected RoboTwin EEF16 fields {expected}, got {metadata}")
    if any(transform.action_subtract_state.values()):
        raise ValueError(
            "Expected absolute RoboTwin EEF16 targets, got relative actions"
        )
    mapping = transform.key_reverse_mapping
    for key, camera in zip(
        ROBOTWIN_IMAGES.values(), ("top", "wrist_left", "wrist_right"), strict=True
    ):
        target = f"observation.images.camera_{camera}"
        if mapping.get(key) != {"target_key": target}:
            raise ValueError(
                f"Expected {key} mapped to {target}, got {mapping.get(key)}"
            )
    for key in ("observation.state", "action"):
        parts = mapping.get(key)
        if not isinstance(parts, list):
            raise ValueError(f"Expected pose and gripper slices for {key}, got {parts}")
        slices = {}
        for part in parts:
            slices.setdefault(part["target_key"], []).append(
                (part["start"], part["end"])
            )
        pose = (
            f"{key}.arm.position"
            if f"{key}.arm.position" in slices
            else f"{key}.end.position"
        )
        expected_slices = {
            pose: [(0, 7), (8, 15)],
            f"{key}.effector.position": [(7, 8), (15, 16)],
        }
        if slices != expected_slices:
            raise ValueError(f"Expected EEF16 slices {expected_slices}, got {slices}")
        for feature, ranges in slices.items():
            width = sum(end - start for start, end in ranges)
            stats = transform.normalizer.norm_stats.get(feature)
            actual = stats["mean"].shape[-1] if stats is not None else None
            if actual != width:
                raise ValueError(
                    f"Expected {width} normalization values for {feature}, got {actual}"
                )


def _field_width(transform: Any, key: str, *, action: bool) -> int:
    mapping = transform.key_reverse_mapping.get(key)
    if isinstance(mapping, list):
        # Inputs are indexed in place. The decoder concatenates only mapped slices.
        if action:
            return sum(part["end"] - part["start"] for part in mapping)
        return max(part["end"] for part in mapping)
    target = mapping["target_key"] if mapping else key
    return transform.normalizer.norm_stats[target]["mean"].shape[-1]


def vla_runtime_contract(transform: Any, chunk_size: int) -> LingBotVLA2Meta:
    """Describe the loaded transform in the original feature names used for inference."""
    fields = transform.org_features
    images = sorted(fields["images"])
    states = {
        key: _field_width(transform, key, action=False)
        for key in sorted(fields["states"])
    }
    actions = {
        key: _field_width(transform, key, action=True)
        for key in sorted(fields["actions"])
    }
    if not images or not states or not actions:
        raise ValueError(f"Expected image, state and action fields, got {fields}")
    if "server_timing" in actions:
        raise ValueError("LingBot WebSocket reserves the action field 'server_timing'")
    inputs = images + list(states)
    if len(set(inputs)) != len(inputs) or {"task", "reset", "batch"}.intersection(
        inputs
    ):
        raise ValueError(f"Expected distinct non-reserved input fields, got {inputs}")
    if min(chunk_size, *states.values(), *actions.values()) < 1:
        raise ValueError(
            f"Expected positive chunk size and field widths, got {chunk_size}, {states}, {actions}"
        )
    return LingBotVLA2Meta(
        runtime="lingbotvla2",
        image_keys=images,
        state_dims=states,
        action_dims=actions,
        chunk_size=chunk_size,
    )
