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


@dataclass(frozen=True)
class ResolvedPolicyConfig:
    """Immutable validated policy configuration derived from CLI/dashboard args."""

    context_strategy: str
    strategy: ContextStrategy | None
    codex_sandbox: str | None
    model_overrides: ModelRequestOverrides | None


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


def validate_model_settings(args: Namespace) -> ModelRequestOverrides | None:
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
    validate_reasoning_overrides(
        getattr(args, "reasoning_effort", None),
        overrides,
    )
    return overrides


def validate_context_options(
    args: Namespace,
    *,
    model_overrides: ModelRequestOverrides | None = None,
) -> ContextStrategy | None:
    """Validate ``--context-strategy``, ``--policy-mode``, and backend capability."""
    raw_strategy = getattr(args, "context_strategy", "native")
    if isinstance(raw_strategy, str):
        raw_strategy = raw_strategy.strip()
    strategy = load_strategy(raw_strategy)
    planner = getattr(args, "planner", None)
    if strategy is None:
        if model_overrides is not None and model_overrides.tool_choice is not None:
            raise ValueError(
                "--model-settings tool_choice applies to non-native "
                "--context-strategy only"
            )
        return None

    if getattr(args, "policy_mode", None) != "code":
        raise ValueError(
            f"--context-strategy {strategy.name} requires --policy-mode code, "
            f"got {getattr(args, 'policy_mode', None)!r}"
        )
    if planner not in CONTEXT_PLANNERS:
        raise ValueError(
            f"--context-strategy {strategy.name} is only supported for api and "
            f"codex planners, got {planner!r}"
        )
    if getattr(args, "explore", False):
        raise ValueError(
            f"--context-strategy {strategy.name} cannot be used with --explore"
        )
    validate_capability(strategy, BACKEND_CAPABILITIES[planner])
    return strategy


def resolve_codex_sandbox(
    planner: str | None,
    raw_codex_sandbox: str | None,
    strategy: ContextStrategy | None,
) -> str | None:
    """Resolve the effective Codex sandbox mode without mutating ``args``."""
    if raw_codex_sandbox is not None:
        return raw_codex_sandbox
    if planner != "codex":
        return None
    if strategy is None:
        return "full-access"
    if strategy.defaults.codex_sandbox is not None:
        return strategy.defaults.codex_sandbox
    return "read-only"


def resolve_policy_options(args: Namespace, robot: RobotSpec) -> ResolvedPolicyConfig:
    """Validate policy options and return an immutable ``ResolvedPolicyConfig``."""
    overrides = validate_model_settings(args)
    strategy = validate_context_options(args, model_overrides=overrides)
    raw_strategy = getattr(args, "context_strategy", "native")
    context_strategy = (
        raw_strategy.strip() if isinstance(raw_strategy, str) else "native"
    )
    planner = getattr(args, "planner", None)
    if planner == "flash" and args.policy_mode == "code":
        raise ValueError(
            f"--policy-mode {args.policy_mode} cannot be used with --planner flash"
        )
    _require_positive(getattr(args, "max_turns", None), "--max-turns", integer=True)
    _require_positive(getattr(args, "code_timeout_s", None), "--code-timeout-s")
    _require_positive(
        getattr(args, "code_max_calls", None), "--code-max-calls", integer=True
    )
    _require_positive(getattr(args, "planner_timeout_s", None), "--planner-timeout-s")
    _require_positive(getattr(args, "max_tokens", None), "--max-tokens", integer=True)
    from rpent.planner.base import CODEX_SANDBOX_CHOICES, REASONING_EFFORTS

    reasoning_effort = getattr(args, "reasoning_effort", None)
    if reasoning_effort is not None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(
                f"--reasoning-effort must be one of {', '.join(REASONING_EFFORTS)}, "
                f"got {reasoning_effort!r}"
            )
    raw_codex_sandbox = getattr(args, "codex_sandbox", None)
    if raw_codex_sandbox is not None and raw_codex_sandbox not in CODEX_SANDBOX_CHOICES:
        raise ValueError(
            f"--codex-sandbox must be one of {', '.join(CODEX_SANDBOX_CHOICES)}, "
            f"got {raw_codex_sandbox!r}"
        )
    codex_sandbox = resolve_codex_sandbox(planner, raw_codex_sandbox, strategy)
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
    if args.policy_mode == "code" and getattr(args, "explore", False):
        raise ValueError(
            f"--policy-mode {args.policy_mode} cannot be used with --explore"
        )
    if getattr(args, "no_am", False):
        if args.policy_mode != "code":
            raise ValueError("--no-am requires --policy-mode code")
        if not robot.supports_no_am:
            raise ValueError(f"--no-am is not supported for robot {robot.name!r}")
    if args.policy_mode == "code":
        nono()
    return ResolvedPolicyConfig(
        context_strategy=context_strategy,
        strategy=strategy,
        codex_sandbox=codex_sandbox,
        model_overrides=overrides,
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
    if args.policy_mode != "code":
        return config
    if policy is not None:
        context_strategy = policy.context_strategy
    else:
        raw_strategy = getattr(args, "context_strategy", "native")
        context_strategy = (
            raw_strategy.strip() if isinstance(raw_strategy, str) else "native"
        )
    is_non_native = context_strategy != "native"
    prompt_vars: dict[str, Any] = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": args.no_am,
    }
    if is_non_native:
        prompt_vars["context_strategy"] = context_strategy
        prompt_vars["execution_limits"] = {
            "timeout_s": getattr(
                args, "code_timeout_s", DEFAULT_STATELESS_CODE_TIMEOUT_S
            ),
            "max_act_calls": getattr(
                args, "code_max_calls", DEFAULT_STATELESS_CODE_MAX_CALLS
            ),
            "max_cells": getattr(args, "max_turns", DEFAULT_MAX_CELLS),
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
) -> Iterator[tuple[Toolkit, dict[str, Any]]]:
    """Lend a robot toolkit to a planner, wrapping it in Python mode if selected."""
    if args.policy_mode != "code":
        yield toolkit, prompt_vars
        return

    raw_strategy = getattr(args, "context_strategy", "native")
    context_strategy = (
        raw_strategy.strip() if isinstance(raw_strategy, str) else "native"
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
        policy = policy_cls(
            toolkit,
            output_dir=output_dir,
            timeout_s=args.code_timeout_s,
            max_calls=args.code_max_calls,
            include_images=not args.no_images,
        )
    try:
        api_ref = code_policy_api_reference(
            policy.robot_tools(),
            variables={"output_dir": str(output_dir)},
        )
        yield (
            policy,
            {
                **prompt_vars,
                "code_policy_api": api_ref,
            },
        )
    finally:
        policy.close()
