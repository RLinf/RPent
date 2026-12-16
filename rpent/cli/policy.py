# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Policy setup shared by the CLI and Dashboard."""

from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.code_policy import POLICY_MODES as POLICY_MODES
from rpent.code_policy.sandbox import nono
from rpent.planner.base import resolve_codex_sandbox
from rpent.planner.context.strategy import (
    Capability,
    ContextStrategy,
    load_strategy,
    validate_capability,
)
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
)
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import Toolkit
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.planner.model_settings import ModelRequestOverrides

logger = get_logger("cli.policy")

CONTEXT_PLANNERS: tuple[str, ...] = ("api", "codex")

BACKEND_CAPABILITIES: dict[str, Capability] = {
    "api": Capability.FULL,
    "codex": Capability.FULL,
}


DEFAULT_NATIVE_MAX_TURNS = 100
DEFAULT_NATIVE_CODE_TIMEOUT_S = 120.0
DEFAULT_NATIVE_CODE_MAX_CALLS = 100
_UNSET = object()


@dataclass(frozen=True)
class ResolvedPolicyConfig:
    """Immutable validated policy configuration derived from CLI/dashboard args."""

    context_strategy: str
    strategy: ContextStrategy | None
    codex_sandbox: str | None
    model_overrides: ModelRequestOverrides | None
    max_turns: int = DEFAULT_NATIVE_MAX_TURNS
    code_timeout_s: float = DEFAULT_NATIVE_CODE_TIMEOUT_S
    code_max_calls: int = DEFAULT_NATIVE_CODE_MAX_CALLS
    reasoning_effort: str = "none"


def _require_positive(value: Any, flag: str, *, integer: bool = False) -> None:
    """Validate that an optional CLI numeric option is positive (and finite)."""
    if value is None:
        return
    if integer:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{flag} must be greater than 0")
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{flag} must be finite and greater than 0")


def validate_model_settings(
    args: Namespace,
    *,
    reasoning_effort: Any = _UNSET,
) -> ModelRequestOverrides | None:
    """Validate and parse ``--model-settings`` once for ``args``."""
    raw = getattr(args, "model_settings", None)
    if raw is None:
        return None
    if getattr(args, "planner", None) != "api":
        raise ValueError("--model-settings applies to --planner api only")
    from rpent.planner.model_settings import (
        parse_model_settings,
        validate_reasoning_overrides,
    )

    overrides = parse_model_settings(raw)
    effective_effort = (
        getattr(args, "reasoning_effort", None)
        if reasoning_effort is _UNSET
        else reasoning_effort
    )
    validate_reasoning_overrides(
        effective_effort,
        overrides,
    )
    return overrides


def validate_context_options(
    args: Namespace,
    *,
    model_overrides: ModelRequestOverrides | None = None,
    strategy: Any = _UNSET,
) -> ContextStrategy | None:
    """Validate ``--context-strategy``, ``--policy-mode``, and backend capability."""
    if strategy is _UNSET:
        raw_strategy = getattr(args, "context_strategy", "native")
        if isinstance(raw_strategy, str):
            raw_strategy = raw_strategy.strip()
        loaded_strategy = load_strategy(raw_strategy)
    else:
        loaded_strategy = strategy
    planner = getattr(args, "planner", None)
    if loaded_strategy is None:
        if model_overrides is not None and model_overrides.tool_choice is not None:
            raise ValueError(
                "--model-settings tool_choice applies to non-native "
                "--context-strategy only"
            )
        return None

    if getattr(args, "policy_mode", None) != "code":
        raise ValueError(
            f"--context-strategy {loaded_strategy.name} requires --policy-mode code, "
            f"got {getattr(args, 'policy_mode', None)!r}"
        )
    if planner not in CONTEXT_PLANNERS:
        raise ValueError(
            f"--context-strategy {loaded_strategy.name} is only supported for api and "
            f"codex planners, got {planner!r}"
        )
    if getattr(args, "explore", False):
        raise ValueError(
            f"--context-strategy {loaded_strategy.name} cannot be used with --explore"
        )
    validate_capability(loaded_strategy, BACKEND_CAPABILITIES[planner])
    return loaded_strategy


def resolve_policy_options(args: Namespace, robot: RobotSpec) -> ResolvedPolicyConfig:
    """Validate policy options and return an immutable ``ResolvedPolicyConfig``."""
    from rpent.planner.base import CODEX_SANDBOX_CHOICES, REASONING_EFFORTS

    raw_strategy = getattr(args, "context_strategy", None)
    if raw_strategy is None:
        context_strategy = "native"
    elif isinstance(raw_strategy, str):
        context_strategy = raw_strategy.strip()
    else:
        context_strategy = raw_strategy
    strategy = load_strategy(context_strategy)

    planner = getattr(args, "planner", None)
    policy_mode = getattr(args, "policy_mode", "tools")

    raw_max_turns = getattr(args, "max_turns", None)
    raw_code_timeout_s = getattr(args, "code_timeout_s", None)
    raw_code_max_calls = getattr(args, "code_max_calls", None)
    _require_positive(raw_max_turns, "--max-turns", integer=True)
    _require_positive(raw_code_timeout_s, "--code-timeout-s")
    _require_positive(raw_code_max_calls, "--code-max-calls", integer=True)
    _require_positive(getattr(args, "planner_timeout_s", None), "--planner-timeout-s")
    _require_positive(getattr(args, "max_tokens", None), "--max-tokens", integer=True)

    raw_reasoning_effort = getattr(args, "reasoning_effort", None)
    if raw_reasoning_effort is not None and (
        not isinstance(raw_reasoning_effort, str)
        or raw_reasoning_effort not in REASONING_EFFORTS
    ):
        raise ValueError(
            f"--reasoning-effort must be one of {', '.join(REASONING_EFFORTS)}, "
            f"got {raw_reasoning_effort!r}"
        )
    raw_codex_sandbox = getattr(args, "codex_sandbox", None)
    if raw_codex_sandbox is not None and raw_codex_sandbox not in CODEX_SANDBOX_CHOICES:
        raise ValueError(
            f"--codex-sandbox must be one of {', '.join(CODEX_SANDBOX_CHOICES)}, "
            f"got {raw_codex_sandbox!r}"
        )

    defaults = strategy.defaults if strategy is not None else None
    max_turns = (
        raw_max_turns
        if raw_max_turns is not None
        else (
            defaults.max_turns
            if defaults is not None and defaults.max_turns is not None
            else DEFAULT_NATIVE_MAX_TURNS
        )
    )
    code_timeout_s = (
        float(raw_code_timeout_s)
        if raw_code_timeout_s is not None
        else (
            float(defaults.code_timeout_s)
            if defaults is not None and defaults.code_timeout_s is not None
            else DEFAULT_NATIVE_CODE_TIMEOUT_S
        )
    )
    code_max_calls = (
        raw_code_max_calls
        if raw_code_max_calls is not None
        else (
            defaults.code_max_calls
            if defaults is not None and defaults.code_max_calls is not None
            else DEFAULT_NATIVE_CODE_MAX_CALLS
        )
    )
    default_effort = "high" if planner == "api" else "none"
    reasoning_effort = (
        raw_reasoning_effort
        if raw_reasoning_effort is not None
        else (
            defaults.reasoning_effort
            if defaults is not None and defaults.reasoning_effort is not None
            else default_effort
        )
    )
    codex_sandbox = resolve_codex_sandbox(planner, raw_codex_sandbox, strategy)

    overrides = validate_model_settings(args, reasoning_effort=reasoning_effort)
    validate_context_options(
        args,
        model_overrides=overrides,
        strategy=strategy,
    )

    if planner == "flash" and policy_mode == "code":
        raise ValueError(
            f"--policy-mode {policy_mode} cannot be used with --planner flash"
        )
    context_window = getattr(args, "context_window", None)
    if context_window is not None:
        if (
            isinstance(context_window, bool)
            or not isinstance(context_window, int)
            or context_window < 1
        ):
            raise ValueError("--context-window must be positive")
        if planner != "api" and not (planner == "codex" and strategy is not None):
            raise ValueError(
                "--context-window is only supported for the 'api' planner or for "
                "'codex' with a non-native --context-strategy; "
                f"{planner} uses its own context configuration instead"
            )
    if policy_mode == "code" and getattr(args, "explore", False):
        raise ValueError(f"--policy-mode {policy_mode} cannot be used with --explore")
    if getattr(args, "no_am", False):
        if policy_mode != "code":
            raise ValueError("--no-am requires --policy-mode code")
        if not robot.supports_no_am:
            raise ValueError(f"--no-am is not supported for robot {robot.name!r}")
    if policy_mode == "code":
        nono()
    return ResolvedPolicyConfig(
        context_strategy=context_strategy,
        strategy=strategy,
        codex_sandbox=codex_sandbox,
        model_overrides=overrides,
        max_turns=max_turns,
        code_timeout_s=code_timeout_s,
        code_max_calls=code_max_calls,
        reasoning_effort=reasoning_effort,
    )


def validate_policy_options(args: Namespace, robot: RobotSpec) -> ResolvedPolicyConfig:
    """Check policy capabilities before starting robot services."""
    return resolve_policy_options(args, robot)


def configure_policy(
    config: RunConfig,
    args: Namespace,
    *,
    policy: ResolvedPolicyConfig | None = None,
) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    if getattr(args, "policy_mode", "tools") != "code":
        return config
    if policy is not None:
        context_strategy = policy.context_strategy
        timeout_s = policy.code_timeout_s
        max_calls = policy.code_max_calls
        max_turns = policy.max_turns
    else:
        raw_strategy = getattr(args, "context_strategy", "native")
        context_strategy = (
            raw_strategy.strip() if isinstance(raw_strategy, str) else "native"
        )
        raw_timeout = getattr(args, "code_timeout_s", None)
        timeout_s = (
            float(raw_timeout)
            if raw_timeout is not None
            else DEFAULT_STATELESS_CODE_TIMEOUT_S
        )
        raw_max_calls = getattr(args, "code_max_calls", None)
        max_calls = (
            raw_max_calls
            if raw_max_calls is not None
            else DEFAULT_STATELESS_CODE_MAX_CALLS
        )
        raw_max_turns = getattr(args, "max_turns", None)
        max_turns = raw_max_turns if raw_max_turns is not None else DEFAULT_MAX_CELLS
    is_non_native = context_strategy != "native"
    prompt_vars: dict[str, Any] = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": getattr(args, "no_am", False),
    }
    if is_non_native:
        prompt_vars["context_strategy"] = context_strategy
        prompt_vars["execution_limits"] = {
            "timeout_s": timeout_s,
            "max_act_calls": max_calls,
            "max_cells": max_turns,
        }
    for name in ("memory_dir", "memory_inbox"):
        prompt_vars.pop(name, None)
    return replace(config, prompt_vars=prompt_vars, use_memory=False)


@contextmanager
def planner_policy(
    toolkit: Toolkit,
    args: Namespace,
    output_dir: Path,
    prompt_vars: dict[str, Any],
    *,
    policy: ResolvedPolicyConfig | None = None,
) -> Iterator[tuple[Toolkit, dict[str, Any]]]:
    """Lend a robot toolkit to a planner, wrapping it in Python mode if selected."""
    if getattr(args, "policy_mode", "tools") != "code":
        yield toolkit, prompt_vars
        return

    if policy is not None:
        context_strategy = policy.context_strategy
        timeout_s = policy.code_timeout_s
        max_calls = policy.code_max_calls
    else:
        raw_strategy = getattr(args, "context_strategy", "native")
        context_strategy = (
            raw_strategy.strip() if isinstance(raw_strategy, str) else "native"
        )
        is_non_native = context_strategy != "native"
        raw_timeout = getattr(args, "code_timeout_s", None)
        timeout_s = (
            float(raw_timeout)
            if raw_timeout is not None
            else (
                DEFAULT_STATELESS_CODE_TIMEOUT_S
                if is_non_native
                else DEFAULT_NATIVE_CODE_TIMEOUT_S
            )
        )
        raw_max_calls = getattr(args, "code_max_calls", None)
        max_calls = (
            raw_max_calls
            if raw_max_calls is not None
            else (
                DEFAULT_STATELESS_CODE_MAX_CALLS
                if is_non_native
                else DEFAULT_NATIVE_CODE_MAX_CALLS
            )
        )
    is_non_native = context_strategy != "native"
    if is_non_native:
        from rpent.planner.driver.policy_tools import StatelessCodePolicyTools

        policy_cls = StatelessCodePolicyTools
    else:
        from rpent.code_policy.toolkit import CodePolicyTools

        policy_cls = CodePolicyTools

    from rpent.utils.logging import scoped_output_dir

    # Toolkit.list_tools() substitutes {{output_dir}} via get_output_dir() when
    # CodePolicyTools.__init__ inspects the underlying robot toolkit. Scope
    # get_output_dir() via ContextVar so subdirectory runs stay aligned with
    # code_policy_api_reference(..., variables={"output_dir": ...}) without
    # mutating process-global logging state.
    with scoped_output_dir(output_dir):
        policy_tools = policy_cls(
            toolkit,
            output_dir=output_dir,
            timeout_s=timeout_s,
            max_calls=max_calls,
            include_images=not getattr(args, "no_images", False),
        )
    try:
        api_ref = code_policy_api_reference(
            policy_tools.robot_tools(),
            variables={"output_dir": str(output_dir)},
        )
        yield (
            policy_tools,
            {
                **prompt_vars,
                "code_policy_api": api_ref,
            },
        )
    finally:
        policy_tools.close()
