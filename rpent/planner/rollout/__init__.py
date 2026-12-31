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

"""Programmatic and online RL rollout planner with batch tool validation."""

from rpent.planner.rollout.compaction import (
    DEFAULT_PREFIX_COMPACTION,
    DEFAULT_VISION_TOKENS,
    RETRY_FEEDBACK_PREFIX,
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    RolloutCompaction,
    RolloutItem,
    RolloutRequest,
    VisionTokenConfig,
    file_id_for,
    next_prompt_tokens,
    placeholder_image_url,
)
from rpent.planner.rollout.planner import (
    DEFAULT_TOOL_IMAGE_ENVELOPE,
    TAGGED_TOOL_IMAGE_ENVELOPE,
    RolloutModelError,
    RolloutPlanner,
)
from rpent.planner.rollout.validation import (
    DEFAULT_MAX_PARALLEL_READ_CALLS,
    ToolGuard,
    validate_schema,
    validate_tool_calls_batch,
)

__all__ = [
    "DEFAULT_MAX_PARALLEL_READ_CALLS",
    "DEFAULT_PREFIX_COMPACTION",
    "DEFAULT_TOOL_IMAGE_ENVELOPE",
    "DEFAULT_VISION_TOKENS",
    "PrefixCompactionConfig",
    "PrefixCompactionStrategy",
    "RETRY_FEEDBACK_PREFIX",
    "RolloutCompaction",
    "RolloutItem",
    "RolloutModelError",
    "RolloutPlanner",
    "RolloutRequest",
    "TAGGED_TOOL_IMAGE_ENVELOPE",
    "ToolGuard",
    "VisionTokenConfig",
    "file_id_for",
    "next_prompt_tokens",
    "placeholder_image_url",
    "validate_schema",
    "validate_tool_calls_batch",
]
