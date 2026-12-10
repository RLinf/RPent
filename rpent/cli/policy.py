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


def validate_model_settings(args: Namespace) -> ModelRequestOverrides | None:
    """Validate and parse ``--model-settings`` once for ``args``."""
    raw = args.model_settings
    if raw is None:
        return None
    if args.planner != "api":
        raise ValueError("--model-settings applies to --planner api only")
    from rpent.planner.model_settings import parse_model_settings

    return parse_model_settings(raw)


def validate_policy_options(
    args: Namespace, robot: RobotSpec
) -> ModelRequestOverrides | None:
    """Check policy capabilities before starting robot services."""
    overrides = validate_model_settings(args)
    if args.policy_mode == "code":
        nono()
    if not args.no_am:
        return overrides
    if args.policy_mode != "code":
        raise ValueError("--no-am requires --policy-mode code")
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

    policy = CodePolicyTools(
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
                "code_policy_api": code_policy_api_reference(policy.robot_tools()),
            },
        )
    finally:
        policy.close()
