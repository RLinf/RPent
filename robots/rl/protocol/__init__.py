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

"""Zero-simulator, zero-PyTorch shared protocol layer for RPent and RLinf."""

from robots.rl.protocol.conversation import (
    DEFAULT_IMAGE_TOKENS,
    IMAGE_PLACEHOLDER_PREFIX,
    MAX_IMAGE_PIXELS,
    MERGE_SIZE,
    MIN_IMAGE_PIXELS,
    PATCH_SIZE,
    READONLY_MEASUREMENT_TOOLS,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    CompactionConfig,
    EpisodeConversation,
    LogicalMessage,
    assistant_message,
    count_image_tokens,
    count_image_tokens_from_size,
    estimate_logical_tokens,
    file_id_for,
    find_safe_cutoff,
    opening_message,
    retry_message,
    smart_resize_dimensions,
    tool_return_message,
    validate_tool_calls,
    validate_tool_calls_batch,
)
from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError
from robots.rl.protocol.validation import (
    argument_hint,
    classify_empty_tool_calls,
    validate_relations,
)
from robots.rl.protocol.wire import (
    BINARY_EXECUTE_MEDIA_TYPE,
    pack_execute_batch_response,
    pack_execute_response,
    peek_execute_meta,
    unpack_execute_batch_response,
    unpack_execute_response,
)

__all__ = [
    "BINARY_EXECUTE_MEDIA_TYPE",
    "CompactionConfig",
    "DEFAULT_IMAGE_TOKENS",
    "EpisodeConversation",
    "IMAGE_PLACEHOLDER_PREFIX",
    "LogicalMessage",
    "MAX_IMAGE_PIXELS",
    "MERGE_SIZE",
    "MIN_IMAGE_PIXELS",
    "PATCH_SIZE",
    "READONLY_MEASUREMENT_TOOLS",
    "SimPoolClient",
    "SimPoolClientError",
    "TOOL_RESPONSE_CLOSE",
    "TOOL_RESPONSE_OPEN",
    "argument_hint",
    "assistant_message",
    "classify_empty_tool_calls",
    "count_image_tokens",
    "count_image_tokens_from_size",
    "estimate_logical_tokens",
    "file_id_for",
    "find_safe_cutoff",
    "opening_message",
    "pack_execute_batch_response",
    "pack_execute_response",
    "peek_execute_meta",
    "retry_message",
    "smart_resize_dimensions",
    "tool_return_message",
    "unpack_execute_batch_response",
    "unpack_execute_response",
    "validate_relations",
    "validate_tool_calls",
    "validate_tool_calls_batch",
]
