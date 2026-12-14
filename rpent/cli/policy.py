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

import json
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpent.code_policy.sandbox import nono
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.tools import Toolkit

if TYPE_CHECKING:
    from rpent.planner.model_settings import ModelRequestOverrides

STATELESS_PLANNERS: tuple[str, ...] = ("api", "codex")

#: CLI defaults that ``--policy-mode stateless`` applies before parsing.
STATELESS_MODE_DEFAULTS: dict[str, object] = {
    "max_turns": 120,
    "code_timeout_s": 600.0,
    "code_max_calls": 32,
    "reasoning_effort": "high",
}


def normalize_policy_args(args: Namespace) -> None:
    """Run stateless mode as ``policy_mode='code'`` with ``args.stateless`` set.

    Robots read ``args.policy_mode``, and stateless mode uses the same Python
    cell toolkit as code mode, so they see ``'code'``.
    """
    args.stateless = args.policy_mode == "stateless"
    if args.stateless:
        args.policy_mode = "code"


def effective_policy_mode(args: Namespace) -> str:
    """Return the policy mode the user selected, given normalized ``args``."""
    return "stateless" if args.stateless else args.policy_mode


def policy_args_snapshot(args: Namespace) -> dict[str, Any]:
    """Return ``vars(args)`` as the user passed them, given normalized ``args``."""
    snapshot = dict(vars(args))
    snapshot["policy_mode"] = effective_policy_mode(args)
    del snapshot["stateless"]
    return snapshot


def validate_model_settings(args: Namespace) -> ModelRequestOverrides | None:
    """Validate and parse ``--model-settings`` once for ``args``."""
    raw = args.model_settings
    if raw is None:
        return None
    if args.planner != "api":
        raise ValueError("--model-settings applies to --planner api only")
    from rpent.planner.model_settings import parse_model_settings

    return parse_model_settings(raw)


def validate_stateless_args(
    args: Namespace,
    *,
    model_overrides: ModelRequestOverrides | None = None,
) -> None:
    """Check stateless-only options against normalized ``args``."""
    if not args.stateless:
        if model_overrides is not None and model_overrides.tool_choice is not None:
            raise ValueError(
                "--model-settings tool_choice applies to --policy-mode stateless only"
            )
        return
    if args.planner not in STATELESS_PLANNERS:
        raise ValueError(
            f"--policy-mode stateless requires --planner {{api,codex}}, "
            f"got {args.planner!r}"
        )
    if args.explore:
        raise ValueError("--policy-mode stateless cannot be used with --explore")

    if args.planner == "api":
        from rpent.planner.stateless.backends.api import resolve_stateless_api_request

        resolve_stateless_api_request(
            reasoning_effort=args.reasoning_effort,
            model_overrides=model_overrides,
        )


def validate_policy_options(
    args: Namespace, robot: RobotSpec
) -> ModelRequestOverrides | None:
    """Check policy capabilities before starting robot services."""
    overrides = validate_model_settings(args)
    validate_stateless_args(args, model_overrides=overrides)
    if args.policy_mode == "code":
        nono()
    if not args.no_am:
        return overrides
    if args.policy_mode != "code":
        raise ValueError("--no-am requires --policy-mode code or stateless")
    if not robot.supports_no_am:
        raise ValueError(f"--no-am is not supported for robot {robot.name!r}")
    return overrides


def configure_policy(config: RunConfig, args: Namespace) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    if args.policy_mode != "code":
        return config
    prompt_vars = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": args.no_am,
    }
    if args.stateless:
        prompt_vars["stateless"] = True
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

    from rpent.code_policy.toolkit import CodePolicyTools

    tools_cls, api_reference = CodePolicyTools, code_policy_api_reference
    stateless_vars: dict[str, Any] = {}
    if args.stateless:
        from rpent.planner.stateless.contracts import StatelessLimits
        from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
        from rpent.prompt.stateless_code import stateless_code_api_reference

        tools_cls, api_reference = (
            StatelessCodePolicyTools,
            stateless_code_api_reference,
        )
        limits = StatelessLimits(
            timeout_s=args.code_timeout_s,
            max_act_calls=args.code_max_calls,
            max_cells=args.max_turns,
        )
        stateless_vars["execution_limits"] = json.dumps(
            limits.to_dict(), ensure_ascii=False
        )
    policy = tools_cls(
        toolkit,
        output_dir=output_dir,
        timeout_s=args.code_timeout_s,
        max_calls=args.code_max_calls,
        include_images=not args.no_images,
    )
    try:
        yield (
            policy,
            {
                **prompt_vars,
                "code_policy_api": api_reference(policy.robot_tools()),
                **stateless_vars,
            },
        )
    finally:
        policy.close()
