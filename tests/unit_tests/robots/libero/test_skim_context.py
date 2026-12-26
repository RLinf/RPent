# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO memory and Skim prompt contracts."""

import json
from argparse import Namespace

import pytest

from robots.libero.robot_spec import get_robot_spec
from rpent.cli.policy import configure_policy, resolve_policy_options
from rpent.robots.robot_spec import RunConfig


def test_skim_preserves_native_libero_prompts_and_memory(tmp_path):
    spec = get_robot_spec()
    path = tmp_path / "skim.json"
    settings = {"rho_image": 0.1, "rho_text": 0.1, "rho_action": 0.1}
    path.write_text(json.dumps(settings))
    config = RunConfig(
        "demo",
        tmp_path,
        {
            "suite": "libero_goal_task",
            "task": 1,
            "seed": 0,
            "memory_dir": str(tmp_path),
        },
        {},
    )
    args = Namespace(
        planner="codex",
        policy_mode="tools",
        memory_profile="local",
        memory_dir=tmp_path,
    )
    native = configure_policy(config, args, policy=resolve_policy_options(args, spec))
    args.skim_config = path
    policy = resolve_policy_options(args, spec)
    assert policy.skim is not None
    run = configure_policy(config, args, policy=policy)
    assert run.use_memory
    assert run.prompt_vars == native.prompt_vars
    for role in ("system", "user"):
        assert spec.prompts.render(
            role, variables=run.prompt_vars
        ) == spec.prompts.render(role, variables=native.prompt_vars)

    path.write_text(json.dumps({**settings, "experience_memory": "./demo.txt"}))
    with pytest.raises(ValueError, match="experience_memory"):
        resolve_policy_options(args, spec)
