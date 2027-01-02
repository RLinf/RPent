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

"""Stateless code-policy execution loop and backends."""

from rpent.stateless.async_observer import (
    DEFAULT_OBSERVER_ACTS,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
    ObserverVerdict,
)
from rpent.stateless.backends import (
    DEFAULT_CODEX_STATELESS_EFFORT,
    DEFAULT_CODEX_STATELESS_MODEL,
    ApiStatelessBackend,
    CodexStatelessBackend,
)
from rpent.stateless.contracts import (
    CAPACITY_FAST_RETRY_PATTERNS,
    DEFAULT_CAPACITY_FAST_RETRIES,
    DEFAULT_CODEX_REQUEST_MAX_RETRIES,
    DEFAULT_CODEX_STREAM_MAX_RETRIES,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_DATA_BYTES,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MAX_SUBMISSION_RETRIES,
    DEFAULT_MIN_ATTEMPT_BUDGET_S,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
    DEFAULT_TURN_RETRIES,
    DEFAULT_TURN_RETRY_BACKOFF_S,
    DEFAULT_TURN_RETRY_MAX_BACKOFF_S,
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    BackendTurnResult,
    CodeSubmission,
    StatelessBackend,
    StatelessLimits,
    TurnImage,
    check_input_budget,
    estimate_text_tokens,
    is_capacity_retry_error,
    is_transient_error_text,
    is_transient_turn_error,
    validate_program,
)
from rpent.stateless.feedback_layout import (
    FULL_FEEDBACK_LAYOUT,
    SUPPORTED_FULL_FEEDBACK_LAYOUTS,
    project_export_row,
    render_full_feedback,
    restore_full_feedback,
)
from rpent.stateless.history import (
    FEEDBACK_POLICY,
    HISTORY_FIRST_INPUT_GUIDANCE,
    HISTORY_INPUT_GUIDANCE,
    HISTORY_INPUT_POLICY,
    LEGACY_HISTORY_INPUT_GUIDANCE,
    build_turn_context,
    project_call_result,
    project_history,
    project_step_feedback,
)
from rpent.stateless.loop import StatelessCodeLoop
from rpent.stateless.map_input import (
    MAP_INPUT_GUIDANCE,
    MAP_INPUT_POLICY,
    MAP_TABLE_SCHEMA,
    OBJECT_COLUMNS,
    RELATION_COLUMNS,
    VIEW_COLUMNS,
    compact_map,
    project_state_map,
)
from rpent.stateless.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryManager,
    WorkingMemoryProfile,
    resolve_working_memory_config,
)

__all__ = [
    "ApiStatelessBackend",
    "AsyncEnvironmentObserver",
    "AsyncObserverConfig",
    "BackendTurnResult",
    "CAPACITY_FAST_RETRY_PATTERNS",
    "CodeSubmission",
    "CodexStatelessBackend",
    "DEFAULT_CAPACITY_FAST_RETRIES",
    "DEFAULT_CODEX_REQUEST_MAX_RETRIES",
    "DEFAULT_CODEX_STATELESS_EFFORT",
    "DEFAULT_CODEX_STATELESS_MODEL",
    "DEFAULT_CODEX_STREAM_MAX_RETRIES",
    "DEFAULT_MAX_CELLS",
    "DEFAULT_MAX_DATA_BYTES",
    "DEFAULT_MAX_INPUT_TOKENS",
    "DEFAULT_MAX_SUBMISSION_RETRIES",
    "DEFAULT_MIN_ATTEMPT_BUDGET_S",
    "DEFAULT_OBSERVER_ACTS",
    "DEFAULT_STATELESS_CODE_MAX_CALLS",
    "DEFAULT_STATELESS_CODE_TIMEOUT_S",
    "DEFAULT_TURN_RETRIES",
    "DEFAULT_TURN_RETRY_BACKOFF_S",
    "DEFAULT_TURN_RETRY_MAX_BACKOFF_S",
    "FEEDBACK_POLICY",
    "FULL_FEEDBACK_LAYOUT",
    "HISTORY_FIRST_INPUT_GUIDANCE",
    "HISTORY_INPUT_GUIDANCE",
    "HISTORY_INPUT_POLICY",
    "LEGACY_HISTORY_INPUT_GUIDANCE",
    "MAP_INPUT_GUIDANCE",
    "MAP_INPUT_POLICY",
    "MAP_TABLE_SCHEMA",
    "ObserverVerdict",
    "OBJECT_COLUMNS",
    "PYTHON_TOOL_DESCRIPTION",
    "PYTHON_TOOL_NAME",
    "PYTHON_TOOL_SCHEMA",
    "RELATION_COLUMNS",
    "SUPPORTED_FULL_FEEDBACK_LAYOUTS",
    "StatelessBackend",
    "StatelessCodeLoop",
    "StatelessLimits",
    "TurnImage",
    "VIEW_COLUMNS",
    "WorkingMemoryConfig",
    "WorkingMemoryManager",
    "WorkingMemoryProfile",
    "resolve_working_memory_config",
    "build_turn_context",
    "check_input_budget",
    "compact_map",
    "estimate_text_tokens",
    "is_capacity_retry_error",
    "is_transient_error_text",
    "is_transient_turn_error",
    "project_call_result",
    "project_export_row",
    "project_history",
    "project_state_map",
    "project_step_feedback",
    "render_full_feedback",
    "restore_full_feedback",
    "validate_program",
]
