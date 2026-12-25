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

"""Standalone multi-environment evaluation rollout driver and shard scheduler."""

from __future__ import annotations

from robots.rl.eval.rollout.rollout import (
    InfraEpisodeError,
    _build_parser,
    _normalize_tool_calls_for_turn,
    main,
    run_episode,
)
from robots.rl.eval.rollout.schedule import (
    _atomic_write_json,
    _load_completed_episodes,
    _save_episode_atomic,
    _task_group_key,
    build_episode_schedule,
    parse_shard_spec,
    sanitize_episode_key,
)
from robots.rl.llm_client import (
    FAILOVER_LLM_STATUS,
    RETRYABLE_LLM_STATUS,
    CompactionTokenCounter,
    ContextLengthExceededError,
    EndpointPool,
    ProviderMode,
    _normalize_for_hf_template,
    _parse_context_length_error,
    _post_llm_with_retry,
    _retry_delay_s,
    detect_provider,
    parse_model_urls,
    split_inline_thinking,
)

__all__ = [
    "CompactionTokenCounter",
    "ContextLengthExceededError",
    "EndpointPool",
    "FAILOVER_LLM_STATUS",
    "InfraEpisodeError",
    "ProviderMode",
    "RETRYABLE_LLM_STATUS",
    "_atomic_write_json",
    "_build_parser",
    "_load_completed_episodes",
    "_normalize_for_hf_template",
    "_normalize_tool_calls_for_turn",
    "_parse_context_length_error",
    "_post_llm_with_retry",
    "_retry_delay_s",
    "_save_episode_atomic",
    "_task_group_key",
    "build_episode_schedule",
    "detect_provider",
    "main",
    "parse_model_urls",
    "parse_shard_spec",
    "run_episode",
    "sanitize_episode_key",
    "split_inline_thinking",
]
