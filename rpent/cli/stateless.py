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

"""CLI argument helpers and factory utilities for ``--planner stateless``."""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Sequence

# Duplicated as lightweight literals so importing rpent.cli.stateless (e.g.
# for `rpent --help` in core-only environments) never eagerly pulls planner
# dependencies such as pydantic_ai.
DEFAULT_CODEX_STATELESS_MODEL = "gpt-6-astra"
DEFAULT_MAX_CELLS = 120
DEFAULT_MAX_INPUT_TOKENS = 300_000
DEFAULT_STATELESS_CODE_MAX_CALLS = 32
DEFAULT_STATELESS_CODE_TIMEOUT_S = 600.0
DEFAULT_TURN_RETRIES = 3
DEFAULT_CAPACITY_FAST_RETRIES: int | None = None
DEFAULT_TURN_RETRY_BACKOFF_S = 30.0
DEFAULT_TURN_RETRY_MAX_BACKOFF_S = 240.0
DEFAULT_CODEX_STREAM_MAX_RETRIES = 0


STATELESS_BACKENDS = ("codex", "api")
STATELESS_TOOL_CHOICES = ("auto", "required", "python")
WORKING_MEMORY_MODES = ("off", "deterministic", "hybrid")


def _flag_was_passed(argv: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(token == flag or token.startswith(prefix) for token in argv)


def add_stateless_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags for ``--planner stateless`` and shared API settings."""
    parser.add_argument(
        "--stateless-backend",
        choices=STATELESS_BACKENDS,
        default="codex",
        help="Model transport for --planner stateless (codex or api). Defaults to codex.",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=DEFAULT_MAX_CELLS,
        help="Maximum Python cells per episode for --planner stateless (default: 120).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=DEFAULT_MAX_INPUT_TOKENS,
        help=(
            "Pre-request estimated text token budget (utf8 bytes // 3) for "
            "--planner stateless (default: 300000)."
        ),
    )
    parser.add_argument(
        "--code-explanation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Prompt the model to include an explanation keyword argument on robo.* calls. "
            "For --planner stateless, defaults to enabled for non-Qwen models (matching lento's "
            "teacher role for gpt-6-astra) and disabled for Qwen models; pass "
            "--no-code-explanation to disable explicitly."
        ),
    )
    parser.add_argument(
        "--stateless-tool-choice",
        choices=STATELESS_TOOL_CHOICES,
        default=None,
        help=(
            "Override tool_choice for --planner stateless --stateless-backend api "
            "(auto, required, or python). Defaults to auto for Qwen models and python otherwise."
        ),
    )
    parser.add_argument(
        "--planner-turn-retries",
        type=int,
        default=DEFAULT_TURN_RETRIES,
        help=(
            "Maximum timeout/transport transient-failure retries per turn for "
            f"--planner stateless (default: {DEFAULT_TURN_RETRIES})."
        ),
    )
    parser.add_argument(
        "--planner-capacity-retries",
        type=int,
        default=DEFAULT_CAPACITY_FAST_RETRIES,
        help=(
            "Optional hard cap on fast-abort retries per turn on upstream capacity "
            "events for --planner stateless (default: unlimited, bounded by "
            "--planner-wall-timeout-s)."
        ),
    )
    parser.add_argument(
        "--planner-turn-retry-backoff-s",
        type=float,
        default=DEFAULT_TURN_RETRY_BACKOFF_S,
        help=(
            "Base exponential backoff seconds between transient-failure turn retries "
            f"for --planner stateless (default: {DEFAULT_TURN_RETRY_BACKOFF_S:g})."
        ),
    )
    parser.add_argument(
        "--planner-turn-retry-max-backoff-s",
        type=float,
        default=DEFAULT_TURN_RETRY_MAX_BACKOFF_S,
        help=(
            "Maximum exponential backoff cap in seconds between transient-failure "
            "turn retries for --planner stateless "
            f"(default: {DEFAULT_TURN_RETRY_MAX_BACKOFF_S:g})."
        ),
    )
    parser.add_argument(
        "--planner-wall-timeout-s",
        type=float,
        default=None,
        help=(
            "Optional episode-level wall-clock budget in seconds for "
            "--planner stateless. Stops cleanly with wall_budget_exhausted "
            "before launching a turn or retry that would exceed the budget."
        ),
    )
    parser.add_argument(
        "--codex-stream-max-retries",
        type=int,
        default=DEFAULT_CODEX_STREAM_MAX_RETRIES,
        help=(
            "Codex internal stream/request max retries for --planner stateless "
            "--stateless-backend codex (default: 0, delegating retries to RPent's "
            "turn-level retry loop; pass -1 to keep Codex built-in provider defaults)."
        ),
    )
    parser.add_argument(
        "--model-settings",
        default=None,
        help=(
            "JSON object or @path/to/file.json with extra API model settings "
            "(temperature, top_p, presence_penalty, seed, parallel_tool_calls, "
            "extra_body, omit_reasoning_effort)."
        ),
    )
    parser.add_argument(
        "--async-observer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable asynchronous post-ACT environment observation using a separate VLM "
            "for --planner stateless."
        ),
    )
    parser.add_argument(
        "--observer-model",
        default=None,
        help="Model name for the asynchronous post-ACT observer VLM.",
    )
    parser.add_argument(
        "--observer-base-url",
        default=None,
        help=(
            "OpenAI-compatible /v1 base URL for the asynchronous observer VLM "
            "(defaults to --base-url when omitted)."
        ),
    )
    parser.add_argument(
        "--observer-api-key",
        default=None,
        help="Optional API key for the asynchronous observer endpoint.",
    )
    parser.add_argument(
        "--observer-mid-act",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable mid-ACT monitoring inside the asynchronous observer "
            "(defaults to enabled when --async-observer is set)."
        ),
    )
    parser.add_argument(
        "--observer-mid-act-poll-interval-s",
        type=float,
        default=None,
        help=(
            "Seconds between live-camera mid-ACT observer polls during blocking "
            "robot motions (e.g. 1.5 for a 1.5s real-robot camera stream; 0 disables "
            "polling and uses step callbacks only)."
        ),
    )
    parser.add_argument(
        "--observer-mid-act-min-steps",
        type=int,
        default=None,
        help=(
            "Minimum mid-ACT control steps or camera poll samples before the first "
            "mid-ACT observer check fires (e.g. 1 for a slow real-robot stream)."
        ),
    )
    parser.add_argument(
        "--observer-mid-act-confirm-count",
        type=int,
        default=None,
        help=(
            "Confirmed mid-ACT anomalies required before interrupting the active "
            "cell (e.g. 1 for slow real-robot camera streams, 2 for high-rate sim)."
        ),
    )
    parser.add_argument(
        "--observer-planning-poll-interval-s",
        type=float,
        default=None,
        help=(
            "Seconds between live-camera observer polls while planning (e.g. 1.5 "
            "to match a 1.5s real-robot camera stream; 0 disables planning polling)."
        ),
    )
    parser.add_argument(
        "--working-memory-mode",
        choices=WORKING_MEMORY_MODES,
        default=None,
        help=(
            "Working-memory compaction mode for --planner stateless "
            "(off, deterministic, or hybrid). Defaults to RPENT_WORKING_MEMORY_MODE "
            "when omitted, or off. Hybrid mode requires --stateless-backend api."
        ),
    )
    parser.add_argument(
        "--working-memory-soft-cells",
        type=int,
        default=None,
        help="Optional soft cell-count threshold for working-memory compaction.",
    )
    parser.add_argument(
        "--working-memory-hard-cells",
        type=int,
        default=None,
        help="Optional hard cell-count ceiling for working-memory compaction.",
    )


def resolve_code_explanation(
    flag: bool | None,
    *,
    planner: str | None,
    backend: str | None = "codex",
    model: str | None = None,
) -> bool:
    """Resolve whether teacher action explanations are enabled.

    Aligns with lento's code-explanation rule: explicit
    ``--code-explanation`` / ``--no-code-explanation`` always wins; otherwise
    ``--planner stateless`` defaults to enabled for non-Qwen models (such as
    ``gpt-6-astra``) and disabled for Qwen models. Non-stateless planners
    default to ``False``.
    """
    if flag is not None:
        return bool(flag)
    if planner != "stateless":
        return False
    effective_model = model
    if not effective_model and (backend or "codex") == "codex":
        effective_model = os.environ.get("CODEX_MODEL") or DEFAULT_CODEX_STATELESS_MODEL
    return "qwen" not in (effective_model or "").lower()


def apply_stateless_cli_defaults(
    parser: argparse.ArgumentParser,
    early: argparse.Namespace,
    argv: Sequence[str],
) -> None:
    """Apply stateless defaults when ``--planner stateless`` is active."""
    if getattr(early, "planner", None) != "stateless":
        return
    if not _flag_was_passed(argv, "--policy-mode"):
        parser.set_defaults(policy_mode="code")
    if not _flag_was_passed(argv, "--code-timeout-s"):
        parser.set_defaults(code_timeout_s=DEFAULT_STATELESS_CODE_TIMEOUT_S)
    if not _flag_was_passed(argv, "--code-max-calls"):
        parser.set_defaults(code_max_calls=DEFAULT_STATELESS_CODE_MAX_CALLS)
    if not _flag_was_passed(argv, "--reasoning-effort"):
        parser.set_defaults(reasoning_effort="high")


_STATELESS_ONLY_FLAGS = (
    "--stateless-backend",
    "--max-cells",
    "--max-input-tokens",
    "--stateless-tool-choice",
    "--planner-turn-retries",
    "--planner-capacity-retries",
    "--planner-turn-retry-backoff-s",
    "--planner-turn-retry-max-backoff-s",
    "--planner-wall-timeout-s",
    "--codex-stream-max-retries",
    "--async-observer",
    "--no-async-observer",
    "--observer-model",
    "--observer-url",
    "--observer-base-url",
    "--observer-api-key",
    "--observer-mid-act",
    "--no-observer-mid-act",
    "--observer-mid-act-poll-interval-s",
    "--observer-mid-act-min-steps",
    "--observer-mid-act-confirm-count",
    "--observer-planning-poll-interval-s",
    "--working-memory-mode",
    "--working-memory-soft-cells",
    "--working-memory-hard-cells",
)


def validate_stateless_args(
    args: argparse.Namespace,
    argv: Sequence[str] | None = None,
) -> None:
    """Validate stateless CLI options before starting robot services."""
    if getattr(args, "max_cells", DEFAULT_MAX_CELLS) <= 0:
        raise ValueError("--max-cells must be greater than 0")
    if getattr(args, "max_input_tokens", DEFAULT_MAX_INPUT_TOKENS) <= 0:
        raise ValueError("--max-input-tokens must be greater than 0")
    turn_retries = getattr(args, "planner_turn_retries", DEFAULT_TURN_RETRIES)
    if turn_retries < 0:
        raise ValueError("--planner-turn-retries must be >= 0")
    capacity_retries = getattr(
        args, "planner_capacity_retries", DEFAULT_CAPACITY_FAST_RETRIES
    )
    if capacity_retries is not None and capacity_retries < 0:
        raise ValueError("--planner-capacity-retries must be >= 0")
    turn_retry_backoff_s = getattr(
        args, "planner_turn_retry_backoff_s", DEFAULT_TURN_RETRY_BACKOFF_S
    )
    if not math.isfinite(turn_retry_backoff_s) or turn_retry_backoff_s < 0:
        raise ValueError("--planner-turn-retry-backoff-s must be a finite number >= 0")
    turn_retry_max_backoff_s = getattr(
        args, "planner_turn_retry_max_backoff_s", DEFAULT_TURN_RETRY_MAX_BACKOFF_S
    )
    if turn_retry_max_backoff_s is not None and (
        not math.isfinite(turn_retry_max_backoff_s) or turn_retry_max_backoff_s < 0
    ):
        raise ValueError(
            "--planner-turn-retry-max-backoff-s must be a finite number >= 0"
        )
    wall_timeout_s = getattr(args, "planner_wall_timeout_s", None)
    if wall_timeout_s is not None and (
        not math.isfinite(wall_timeout_s) or wall_timeout_s <= 0
    ):
        raise ValueError("--planner-wall-timeout-s must be a finite number > 0")
    codex_stream_max_retries = getattr(
        args, "codex_stream_max_retries", DEFAULT_CODEX_STREAM_MAX_RETRIES
    )
    if codex_stream_max_retries < -1:
        raise ValueError("--codex-stream-max-retries must be >= -1")
    mid_act_poll = getattr(args, "observer_mid_act_poll_interval_s", None)
    if mid_act_poll is not None and (
        not math.isfinite(mid_act_poll) or mid_act_poll < 0
    ):
        raise ValueError(
            "--observer-mid-act-poll-interval-s must be a finite number >= 0"
        )
    planning_poll = getattr(args, "observer_planning_poll_interval_s", None)
    if planning_poll is not None and (
        not math.isfinite(planning_poll) or planning_poll < 0
    ):
        raise ValueError(
            "--observer-planning-poll-interval-s must be a finite number >= 0"
        )
    wm_soft = getattr(args, "working_memory_soft_cells", None)
    if wm_soft is not None and wm_soft <= 0:
        raise ValueError("--working-memory-soft-cells must be greater than 0")
    wm_hard = getattr(args, "working_memory_hard_cells", None)
    if wm_hard is not None and wm_hard <= 0:
        raise ValueError("--working-memory-hard-cells must be greater than 0")
    mid_act_min_steps = getattr(args, "observer_mid_act_min_steps", None)
    if mid_act_min_steps is not None and mid_act_min_steps < 1:
        raise ValueError("--observer-mid-act-min-steps must be >= 1")
    mid_act_confirm = getattr(args, "observer_mid_act_confirm_count", None)
    if mid_act_confirm is not None and mid_act_confirm < 1:
        raise ValueError("--observer-mid-act-confirm-count must be >= 1")

    planner = getattr(args, "planner", "api")
    if planner != "stateless":
        if argv is not None:
            for flag in _STATELESS_ONLY_FLAGS:
                if _flag_was_passed(argv, flag):
                    raise ValueError(f"{flag} requires --planner stateless")
        else:
            if getattr(args, "stateless_tool_choice", None) is not None:
                raise ValueError("--stateless-tool-choice requires --planner stateless")
            if getattr(args, "async_observer", False):
                raise ValueError("--async-observer requires --planner stateless")
            if getattr(args, "working_memory_mode", None) is not None:
                raise ValueError("--working-memory-mode requires --planner stateless")
            if getattr(args, "working_memory_soft_cells", None) is not None:
                raise ValueError(
                    "--working-memory-soft-cells requires --planner stateless"
                )
            if getattr(args, "working_memory_hard_cells", None) is not None:
                raise ValueError(
                    "--working-memory-hard-cells requires --planner stateless"
                )

    if getattr(args, "model_settings", None) is not None:
        if planner not in {"api", "stateless"} or (
            planner == "stateless"
            and getattr(args, "stateless_backend", "codex") != "api"
        ):
            raise ValueError(
                "--model-settings applies to --planner api or "
                "--planner stateless --stateless-backend api only"
            )

    if planner != "stateless":
        return

    backend = getattr(args, "stateless_backend", "codex")
    if getattr(args, "policy_mode", "tools") != "code":
        raise ValueError("--planner stateless implies and requires --policy-mode code")
    if getattr(args, "explore", False):
        raise ValueError("--planner stateless cannot be used with --explore")
    if getattr(args, "base_url", None) and backend != "api":
        raise ValueError(
            "--base-url with --planner stateless requires --stateless-backend api"
        )
    if getattr(args, "stateless_tool_choice", None) is not None and backend != "api":
        raise ValueError("--stateless-tool-choice requires --stateless-backend api")
    if (
        argv is not None
        and _flag_was_passed(argv, "--codex-stream-max-retries")
        and backend != "codex"
    ):
        raise ValueError(
            "--codex-stream-max-retries requires --stateless-backend codex"
        )
    if backend == "api" and not getattr(args, "model", None):
        raise ValueError(
            "--model is required when --planner stateless --stateless-backend api"
        )
    raw_wm_mode = getattr(args, "working_memory_mode", None)
    if raw_wm_mode is None:
        raw_wm_mode = os.environ.get("RPENT_WORKING_MEMORY_MODE")
    if raw_wm_mode is not None:
        resolved_wm_mode = str(raw_wm_mode).strip().lower()
        if resolved_wm_mode not in WORKING_MEMORY_MODES:
            raise ValueError(
                f"Unknown working-memory mode {resolved_wm_mode!r}; "
                f"expected one of {sorted(WORKING_MEMORY_MODES)}"
            )
        if resolved_wm_mode == "hybrid" and backend != "api":
            raise ValueError(
                "--working-memory-mode hybrid requires --stateless-backend api"
            )
    for env_name in (
        "RPENT_WORKING_MEMORY_SOFT_CELLS",
        "RPENT_WORKING_MEMORY_HARD_CELLS",
        "RPENT_WORKING_MEMORY_SOFT_CHARS",
        "RPENT_WORKING_MEMORY_HARD_CHARS",
    ):
        raw_val = os.environ.get(env_name)
        if raw_val is not None:
            try:
                parsed = int(raw_val)
            except ValueError as exc:
                raise ValueError(f"{env_name} must be a positive integer") from exc
            if parsed <= 0:
                raise ValueError(f"{env_name} must be greater than 0")

    if getattr(args, "async_observer", False):
        if not getattr(args, "observer_model", None):
            raise ValueError(
                "--observer-model is required when --async-observer is set"
            )
        if not (
            getattr(args, "observer_url", None)
            or getattr(args, "observer_base_url", None)
            or getattr(args, "planner_url", None)
            or getattr(args, "base_url", None)
        ):
            raise ValueError(
                "--observer-url / --observer-base-url (or --planner-url / --base-url) "
                "is required when --async-observer is set"
            )
