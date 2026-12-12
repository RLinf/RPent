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

if TYPE_CHECKING:
    from rpent.planner.capabilities import ModelRequestOverrides
    from rpent.tools import Toolkit


def build_model_overrides(args: Namespace) -> ModelRequestOverrides | None:
    """Parse optional ``--model-settings`` overrides from CLI arguments."""
    raw = getattr(args, "model_settings", None)
    if raw is None:
        return None
    from rpent.planner.capabilities import parse_model_settings

    return parse_model_settings(raw)


def validate_policy_options(args: Namespace, robot: RobotSpec) -> None:
    """Check policy capabilities before starting robot services."""
    if args.policy_mode == "code":
        nono()
    if not args.no_am:
        return
    if args.policy_mode != "code":
        raise ValueError("--no-am requires --policy-mode code")
    if not robot.supports_no_am:
        raise ValueError(f"--no-am is not supported for robot {robot.name!r}")


def configure_policy(config: RunConfig, args: Namespace) -> RunConfig:
    """Select the policy prompts and memory configuration."""
    if getattr(args, "policy_mode", "tools") != "code":
        return config
    prompt_vars = {
        **config.prompt_vars,
        "policy_mode": "code",
        "no_am": getattr(args, "no_am", False),
    }
    from rpent.cli.stateless import resolve_code_explanation

    planner = getattr(args, "planner", None)
    code_explanation = resolve_code_explanation(
        getattr(args, "code_explanation", None),
        planner=planner,
        backend=getattr(args, "stateless_backend", "codex"),
        model=getattr(args, "model", None),
    )
    if planner == "stateless":
        prompt_vars["planner"] = "stateless"
        prompt_vars["code_explanation"] = code_explanation
    elif code_explanation:
        prompt_vars["code_explanation"] = True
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
    if getattr(args, "policy_mode", "tools") != "code":
        yield toolkit, prompt_vars
        return

    from rpent.code_policy.toolkit import CodePolicyTools

    is_stateless = getattr(args, "planner", None) == "stateless"
    policy = CodePolicyTools(
        toolkit,
        output_dir=output_dir,
        timeout_s=args.code_timeout_s,
        max_calls=args.code_max_calls,
        include_images=not args.no_images,
        exclude_tools=("observe",) if is_stateless else (),
        data_tool_prefix="data_" if is_stateless else None,
        finish_any_tool=is_stateless,
    )
    try:
        if is_stateless:
            from rpent.prompt.stateless_code import stateless_code_api_reference
            from rpent.stateless.contracts import DEFAULT_MAX_CELLS, StatelessLimits

            data_prefix = policy.data_tool_prefix or "data_"
            robot_tools = policy.robot_tools()
            data_tools = policy.data_tools()
            api_ref = stateless_code_api_reference(
                robot_tools,
                data_tools,
                data_prefix=data_prefix,
            )
            limits = StatelessLimits(
                timeout_s=args.code_timeout_s,
                max_act_calls=args.code_max_calls,
                max_cells=getattr(args, "max_cells", DEFAULT_MAX_CELLS),
                max_data_bytes=policy.max_data_bytes,
            )
            limits_dict = limits.to_dict()
            extra_vars: dict[str, Any] = {
                "code_policy_api": api_ref,
                "execution_limits": json.dumps(limits_dict, ensure_ascii=False),
                "_stateless_robot_tools": robot_tools,
                "_stateless_data_tools": data_tools,
                "_stateless_data_prefix": data_prefix,
                "_stateless_limits": limits_dict,
            }
        else:
            extra_vars = {
                "code_policy_api": code_policy_api_reference(policy.robot_tools()),
            }
        yield policy, {**prompt_vars, **extra_vars}
    finally:
        policy.close()
