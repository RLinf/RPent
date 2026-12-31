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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rpent.code_policy import POLICY_MODES as POLICY_MODES
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    REASONING_EFFORTS,
    resolve_codex_sandbox,
    resolve_model,
)
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("agent")

DEFAULT_MAX_TURNS = 100
DEFAULT_CODE_TIMEOUT_S = 120.0
DEFAULT_CODE_MAX_CALLS = 100

CODEX_LENTO_DEFAULT_MAX_TURNS = 120
CODEX_LENTO_DEFAULT_CODE_TIMEOUT_S = 600.0
CODEX_LENTO_DEFAULT_CODE_MAX_CALLS = 32


def effective_policy_mode(args: Namespace) -> str:
    """Resolve the effective policy mode when ``--policy-mode`` is omitted."""
    raw_policy_mode = getattr(args, "policy_mode", None)
    if raw_policy_mode is not None:
        return raw_policy_mode
    return "code" if getattr(args, "planner", None) == "codex_lento" else "tools"


def apply_code_policy_mode_args(
    args: Namespace, *, log_unused_memory: bool = False
) -> None:
    """Normalize memory/model options for stateless ``--policy-mode code`` runs."""
    ns = vars(args)
    if log_unused_memory and (
        ns.get("memory_dir") or ns.get("memory_repo") or ns.get("memory_profile")
    ):
        policy_label = (
            "Stateless code policy"
            if ns.get("planner") == "codex_lento"
            else "Code policy"
        )
        logger.info(
            "%s runs without task memory; memory options are unused.",
            policy_label,
        )
    args.memory_profile = "local"
    args.memory_dir = None
    args.memory_repo = None
    args.auto_merge_memory = False
    args.model = resolve_model(args.planner, args.model)
    if "memory_version" in ns:
        args.memory_version = "auto"


@dataclass(frozen=True)
class ResolvedPolicyConfig:
    """Immutable validated policy configuration derived from CLI/dashboard args."""

    policy_mode: str
    codex_sandbox: str | None
    max_turns: int = DEFAULT_MAX_TURNS
    code_timeout_s: float = DEFAULT_CODE_TIMEOUT_S
    code_max_calls: int = DEFAULT_CODE_MAX_CALLS
    reasoning_effort: str = "none"

    def snapshot_overrides(self) -> dict[str, Any]:
        """Return resolved policy fields for ``task_config_snapshot`` overrides."""
        return {
            "policy_mode": self.policy_mode,
            "codex_sandbox": self.codex_sandbox,
            "max_turns": self.max_turns,
            "code_timeout_s": self.code_timeout_s,
            "code_max_calls": self.code_max_calls,
            "reasoning_effort": self.reasoning_effort,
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


def _resolve_limits(
    args: Namespace,
    *,
    is_codex_lento: bool,
) -> tuple[float, int, int]:
    """Validate and resolve ``(code_timeout_s, code_max_calls, max_turns)``."""
    raw_max_turns = getattr(args, "max_turns", None)
    raw_code_timeout_s = getattr(args, "code_timeout_s", None)
    raw_code_max_calls = getattr(args, "code_max_calls", None)
    _require_positive(raw_max_turns, "--max-turns", integer=True)
    _require_positive(raw_code_timeout_s, "--code-timeout-s")
    _require_positive(raw_code_max_calls, "--code-max-calls", integer=True)

    default_code_timeout_s = (
        CODEX_LENTO_DEFAULT_CODE_TIMEOUT_S if is_codex_lento else DEFAULT_CODE_TIMEOUT_S
    )
    default_code_max_calls = (
        CODEX_LENTO_DEFAULT_CODE_MAX_CALLS if is_codex_lento else DEFAULT_CODE_MAX_CALLS
    )
    default_max_turns = (
        CODEX_LENTO_DEFAULT_MAX_TURNS if is_codex_lento else DEFAULT_MAX_TURNS
    )

    code_timeout_s = float(
        raw_code_timeout_s if raw_code_timeout_s is not None else default_code_timeout_s
    )
    code_max_calls = (
        raw_code_max_calls if raw_code_max_calls is not None else default_code_max_calls
    )
    max_turns = raw_max_turns if raw_max_turns is not None else default_max_turns
    return code_timeout_s, code_max_calls, max_turns


def resolve_policy_options(args: Namespace, robot: RobotSpec) -> ResolvedPolicyConfig:
    """Validate policy options and return an immutable ``ResolvedPolicyConfig``."""
    planner = getattr(args, "planner", None)
    is_codex_lento = planner == "codex_lento"
    raw_policy_mode = getattr(args, "policy_mode", None)
    if raw_policy_mode is not None and raw_policy_mode not in POLICY_MODES:
        raise ValueError(
            f"--policy-mode must be one of {', '.join(POLICY_MODES)}, "
            f"got {raw_policy_mode!r}"
        )
    policy_mode = effective_policy_mode(args)
    if is_codex_lento and policy_mode != "code":
        raise ValueError(
            f"--planner codex_lento only supports --policy-mode code "
            f"(got {policy_mode!r})."
        )

    code_timeout_s, code_max_calls, max_turns = _resolve_limits(
        args, is_codex_lento=is_codex_lento
    )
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

    if is_codex_lento:
        if getattr(args, "explore", False):
            raise ValueError("--explore is not supported with --planner codex_lento.")
        if robot.supports_human_interactive_exploration:
            raise ValueError(
                f"--planner codex_lento is not supported for "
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
        if planner not in ("api", "codex_lento"):
            raise ValueError(
                "--context-window is only supported for the 'api' and "
                f"'codex_lento' planners; {planner} uses its own context "
                "configuration instead"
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

    default_effort = "high" if planner in ("api", "codex_lento") else "none"
    reasoning_effort = (
        raw_reasoning_effort if raw_reasoning_effort is not None else default_effort
    )
    codex_sandbox = resolve_codex_sandbox(planner, raw_codex_sandbox)
    return ResolvedPolicyConfig(
        policy_mode=policy_mode,
        codex_sandbox=codex_sandbox,
        max_turns=max_turns,
        code_timeout_s=code_timeout_s,
        code_max_calls=code_max_calls,
        reasoning_effort=reasoning_effort,
    )


def _resolve_execution_limits(
    args: Namespace,
    policy: ResolvedPolicyConfig | None,
) -> tuple[float, int, int]:
    """Return ``(code_timeout_s, code_max_calls, max_turns)``."""
    if policy is not None:
        return (
            policy.code_timeout_s,
            policy.code_max_calls,
            policy.max_turns,
        )
    return _resolve_limits(
        args,
        is_codex_lento=getattr(args, "planner", None) == "codex_lento",
    )


def configure_policy(
    config: RunConfig,
    args: Namespace,
    *,
    policy: ResolvedPolicyConfig | None = None,
) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    policy_mode = (
        policy.policy_mode if policy is not None else effective_policy_mode(args)
    )
    if policy_mode != "code":
        return config
    timeout_s, max_calls, max_turns = _resolve_execution_limits(args, policy)
    planner = getattr(args, "planner", None)
    prompt_vars: dict[str, Any] = {
        **config.prompt_vars,
        "policy_mode": "code",
        "planner": planner,
        "no_am": getattr(args, "no_am", False),
    }
    if planner == "codex_lento":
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
    policy_mode = (
        policy.policy_mode if policy is not None else effective_policy_mode(args)
    )
    if policy_mode != "code":
        yield toolkit, prompt_vars
        return

    timeout_s, max_calls, _ = _resolve_execution_limits(args, policy)
    if getattr(args, "planner", None) == "codex_lento":
        from rpent.planner.codex_lento import CodexLentoCodePolicyTools

        policy_cls: Any = CodexLentoCodePolicyTools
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
