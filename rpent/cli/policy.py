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

"""Policy setup shared by the CLI and Dashboard."""

from __future__ import annotations

import importlib.util
import math
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from rpent.code_policy import POLICY_MODES as POLICY_MODES
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    CONTEXT_PLANNERS,
    REASONING_EFFORTS,
    SKIM_PLANNERS,
    resolve_codex_sandbox,
)
from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.strategy import (
    BaseContextStrategy,
    load_strategy,
)
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import Toolkit

DEFAULT_MAX_TURNS = 100
DEFAULT_CODE_TIMEOUT_S = 120.0
DEFAULT_CODE_MAX_CALLS = 100


@dataclass(frozen=True)
class ResolvedPolicyConfig:
    """Immutable validated policy configuration derived from CLI/dashboard args."""

    context_strategy: str
    strategy: BaseContextStrategy | None
    codex_sandbox: str | None
    max_turns: int = DEFAULT_MAX_TURNS
    code_timeout_s: float = DEFAULT_CODE_TIMEOUT_S
    code_max_calls: int = DEFAULT_CODE_MAX_CALLS
    reasoning_effort: str = "none"
    skim: SkimConfig | None = None

    @property
    def uses_stateless_loop(self) -> bool:
        """Return True when the run uses the host-managed single-cell planner loop."""
        return self.strategy is not None

    def snapshot_overrides(self) -> dict[str, Any]:
        """Return resolved policy fields for ``task_config_snapshot`` overrides."""
        return {
            "context_strategy": self.context_strategy,
            "codex_sandbox": self.codex_sandbox,
            "max_turns": self.max_turns,
            "code_timeout_s": self.code_timeout_s,
            "code_max_calls": self.code_max_calls,
            "reasoning_effort": self.reasoning_effort,
            **({"skim": asdict(self.skim)} if self.skim is not None else {}),
        }


def _require_positive(value: Any, flag: str, *, integer: bool = False) -> None:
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


def resolve_strategy_from_args(
    args: Namespace,
) -> tuple[str, BaseContextStrategy | None]:
    """Normalize and load ``--context-strategy`` from ``args``."""
    raw_strategy = getattr(args, "context_strategy", None)
    context_strategy = (
        "default"
        if raw_strategy is None
        else (raw_strategy.strip() if isinstance(raw_strategy, str) else raw_strategy)
    )
    return context_strategy, load_strategy(context_strategy)


def _resolve_limits(
    args: Namespace,
    strategy: BaseContextStrategy | None,
) -> tuple[float, int, int]:
    """Validate and resolve ``(code_timeout_s, code_max_calls, max_turns)``."""
    raw_max_turns = getattr(args, "max_turns", None)
    raw_code_timeout_s = getattr(args, "code_timeout_s", None)
    raw_code_max_calls = getattr(args, "code_max_calls", None)
    _require_positive(raw_max_turns, "--max-turns", integer=True)
    _require_positive(raw_code_timeout_s, "--code-timeout-s")
    _require_positive(raw_code_max_calls, "--code-max-calls", integer=True)

    defaults = strategy.defaults if strategy is not None else None
    code_timeout_s = float(
        raw_code_timeout_s
        if raw_code_timeout_s is not None
        else (
            defaults.code_timeout_s
            if defaults is not None and defaults.code_timeout_s is not None
            else DEFAULT_CODE_TIMEOUT_S
        )
    )
    code_max_calls = (
        raw_code_max_calls
        if raw_code_max_calls is not None
        else (
            defaults.code_max_calls
            if defaults is not None and defaults.code_max_calls is not None
            else DEFAULT_CODE_MAX_CALLS
        )
    )
    max_turns = (
        raw_max_turns
        if raw_max_turns is not None
        else (
            defaults.max_turns
            if defaults is not None and defaults.max_turns is not None
            else DEFAULT_MAX_TURNS
        )
    )
    return code_timeout_s, code_max_calls, max_turns


def _resolve_skim(args: Namespace) -> SkimConfig | None:
    path = getattr(args, "skim_config", None)
    required = ("rho_image", "rho_action", "rho_text")
    values = {
        key: value
        for key in (*required, "rho_memory")
        if (value := getattr(args, key, None)) is not None
    }
    if not values:
        if path is not None:
            return SkimConfig.from_file(path)
        if getattr(args, "compaction_strategy", None) == "skim":
            raise ValueError(
                "--compaction-strategy skim requires --skim-config or --rho-image, --rho-action and --rho-text"
            )
        return None
    if path is not None:
        raise ValueError("Choose either --skim-config or direct --rho-* thresholds")
    missing = ["--" + key.replace("_", "-") for key in required if key not in values]
    if missing:
        raise ValueError(f"Missing Skim thresholds: {', '.join(missing)}")
    return SkimConfig(**values)


def resolve_policy_options(args: Namespace, robot: RobotSpec) -> ResolvedPolicyConfig:
    """Validate policy options and return an immutable ``ResolvedPolicyConfig``."""
    context_strategy, strategy = resolve_strategy_from_args(args)
    planner = getattr(args, "planner", None)
    policy_mode = args.policy_mode
    skim = _resolve_skim(args)
    if skim is not None and not skim.selects_history:
        skim = None
    if skim is not None:
        if planner not in SKIM_PLANNERS:
            raise ValueError(
                "Skim (--skim-config or --rho-*) requires a Codex account planner"
            )
        if policy_mode != "tools" or strategy is not None:
            raise ValueError(
                "Skim (--skim-config or --rho-*) requires --policy-mode tools and --context-strategy default"
            )
        if getattr(args, "explore", False):
            raise ValueError(
                "Skim (--skim-config or --rho-*) does not support --explore"
            )
        if robot.skim_adapter is None:
            raise ValueError(f"Robot {robot.name!r} has no Skim observation adapter")

    code_timeout_s, code_max_calls, max_turns = _resolve_limits(args, strategy)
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

    if strategy is not None:
        if policy_mode != "code":
            raise ValueError(
                f"--context-strategy {strategy.name} requires --policy-mode code, "
                f"got {policy_mode!r}"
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
        if robot.supports_human_interactive_exploration:
            raise ValueError(
                f"--context-strategy {strategy.name} is not supported for "
                f"operator-gated robot {robot.name!r}"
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
                "'codex' with --context-strategy reconstructed_history; "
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
        if importlib.util.find_spec("pydantic_monty") is None:
            raise ValueError(
                "--policy-mode code requires pydantic-monty; "
                "reinstall the planner environment"
            )
        try:
            from importlib.metadata import PackageNotFoundError, version

            monty_version = version("pydantic-monty")
        except PackageNotFoundError:
            pass
        else:
            from packaging.specifiers import SpecifierSet
            from packaging.version import InvalidVersion, Version

            try:
                parsed_version = Version(monty_version)
            except InvalidVersion:
                parsed_version = None
            if parsed_version is None or not SpecifierSet(">=1.6.0,<2").contains(
                parsed_version, prereleases=True
            ):
                raise ValueError(
                    f"--policy-mode code requires pydantic-monty>=1.6.0,<2, "
                    f"found {monty_version}"
                )

    defaults = strategy.defaults if strategy is not None else None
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
    return ResolvedPolicyConfig(
        context_strategy=context_strategy,
        strategy=strategy,
        codex_sandbox=codex_sandbox,
        max_turns=max_turns,
        code_timeout_s=code_timeout_s,
        code_max_calls=code_max_calls,
        reasoning_effort=reasoning_effort,
        skim=skim,
    )


def _resolve_execution_limits(
    args: Namespace,
    policy: ResolvedPolicyConfig | None,
) -> tuple[str, float, int, int]:
    """Return ``(context_strategy, code_timeout_s, code_max_calls, max_turns)``."""
    if policy is not None:
        return (
            policy.context_strategy,
            policy.code_timeout_s,
            policy.code_max_calls,
            policy.max_turns,
        )
    context_strategy, strategy = resolve_strategy_from_args(args)
    timeout_s, max_calls, max_turns = _resolve_limits(args, strategy)
    return context_strategy, timeout_s, max_calls, max_turns


def configure_policy(
    config: RunConfig,
    args: Namespace,
    *,
    policy: ResolvedPolicyConfig | None = None,
) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    if getattr(args, "policy_mode", "tools") != "code":
        return config
    context_strategy, timeout_s, max_calls, max_turns = _resolve_execution_limits(
        args, policy
    )
    prompt_vars: dict[str, Any] = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": getattr(args, "no_am", False),
    }
    if context_strategy != "default":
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

    context_strategy, timeout_s, max_calls, _ = _resolve_execution_limits(args, policy)
    if context_strategy != "default":
        from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools

        policy_cls: Any = StatelessCodePolicyTools
    else:
        from rpent.code_policy.toolkit import CodePolicyTools

        policy_cls = CodePolicyTools

    from rpent.utils.logging import scoped_output_dir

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
