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

"""Unit tests for ``rpent.cli.policy`` and ``build_context_planner``."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli.policy import (
    DEFAULT_CODE_MAX_CALLS,
    DEFAULT_CODE_TIMEOUT_S,
    DEFAULT_MAX_TURNS,
    configure_policy,
    planner_policy,
    resolve_policy_options,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.planner.base import build_context_planner
from rpent.planner.context.types import (
    DEFAULT_MAX_CELLS,
    DEFAULT_STATELESS_CODE_MAX_CALLS,
    DEFAULT_STATELESS_CODE_TIMEOUT_S,
)
from rpent.planner.stateless.model_backends.api import ApiBackend
from rpent.planner.stateless.model_backends.codex import CodexTextBackend
from rpent.planner.stateless.planner import StatelessPlanner
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.robots.robot_spec import RunConfig

from .conftest import DummyRobotToolkit


def _args(**overrides: object) -> Namespace:
    defaults: dict[str, object] = {
        "planner": "api",
        "policy_mode": "tools",
        "context_strategy": "default",
        "max_turns": None,
        "code_timeout_s": None,
        "code_max_calls": None,
        "planner_timeout_s": None,
        "max_tokens": 8192,
        "reasoning_effort": None,
        "codex_sandbox": None,
        "context_window": None,
        "explore": False,
        "no_am": False,
        "no_images": False,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _robot(
    *,
    supports_no_am: bool = True,
    supports_human_interactive_exploration: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        name="dummy",
        supports_no_am=supports_no_am,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
    )


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_resolve_policy_options_defaults_and_overrides() -> None:
    # Default strategy defaults.
    default_cfg = resolve_policy_options(
        _args(planner="api", policy_mode="tools"), _robot()
    )
    assert default_cfg.context_strategy == "default" and default_cfg.strategy is None
    assert default_cfg.max_turns == DEFAULT_MAX_TURNS
    assert default_cfg.code_timeout_s == DEFAULT_CODE_TIMEOUT_S
    assert default_cfg.code_max_calls == DEFAULT_CODE_MAX_CALLS
    assert default_cfg.reasoning_effort == "high"

    # reconstructed_history defaults on codex.
    rh = resolve_policy_options(
        _args(
            planner="codex",
            policy_mode="code",
            context_strategy="reconstructed_history",
        ),
        _robot(),
    )
    assert rh.context_strategy == "reconstructed_history" and rh.strategy is not None
    assert rh.max_turns == DEFAULT_MAX_CELLS
    assert rh.code_timeout_s == DEFAULT_STATELESS_CODE_TIMEOUT_S
    assert rh.code_max_calls == DEFAULT_STATELESS_CODE_MAX_CALLS
    assert rh.reasoning_effort == "high"
    assert rh.codex_sandbox == "read-only"

    # Explicit overrides win over strategy defaults.
    over = resolve_policy_options(
        _args(
            planner="codex",
            policy_mode="code",
            context_strategy="reconstructed_history",
            max_turns=25,
            code_timeout_s=90.0,
            code_max_calls=10,
            reasoning_effort="low",
            codex_sandbox="workspace-write",
            context_window=64_000,
        ),
        _robot(),
    )
    assert over.max_turns == 25
    assert over.code_timeout_s == 90.0
    assert over.code_max_calls == 10
    assert over.reasoning_effort == "low"
    assert over.codex_sandbox == "workspace-write"


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_resolve_policy_options_validation_errors() -> None:
    bad_cases = [
        (
            _args(policy_mode="tools", context_strategy="reconstructed_history"),
            "requires --policy-mode code",
        ),
        (
            _args(
                planner="claude_code",
                policy_mode="code",
                context_strategy="reconstructed_history",
            ),
            "only supported for api and codex",
        ),
        (
            _args(
                planner="api",
                policy_mode="code",
                context_strategy="reconstructed_history",
                explore=True,
            ),
            "cannot be used with --explore",
        ),
        (
            _args(planner="codex", policy_mode="tools", context_window=32000),
            "--context-window is only supported",
        ),
        (_args(max_turns=0), "--max-turns must be greater than 0"),
        (_args(code_timeout_s=-1.0), "--code-timeout-s must be finite"),
        (_args(code_max_calls=0), "--code-max-calls must be greater than 0"),
        (_args(context_strategy="unknown"), "Unsupported context strategy"),
    ]
    for ns, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            resolve_policy_options(ns, _robot())

    # Operator-gated robots reject stateless --context-strategy.
    with pytest.raises(ValueError, match="operator-gated robot"):
        resolve_policy_options(
            _args(
                planner="api",
                policy_mode="code",
                context_strategy="reconstructed_history",
            ),
            _robot(supports_human_interactive_exploration=True),
        )

    # configure_policy with policy=None still resolves reconstructed_history defaults.
    cfg = configure_policy(
        RunConfig(
            recipe_tag="test",
            output_dir=Path("/tmp/rpent-policy-test"),
            task_desc={},
            prompt_vars={},
            use_memory=False,
        ),
        _args(
            planner="api", policy_mode="code", context_strategy="reconstructed_history"
        ),
        policy=None,
    )
    assert cfg.prompt_vars["execution_limits"] == {
        "timeout_s": DEFAULT_STATELESS_CODE_TIMEOUT_S,
        "max_act_calls": DEFAULT_STATELESS_CODE_MAX_CALLS,
        "max_cells": DEFAULT_MAX_CELLS,
    }


def test_resolve_policy_options_rejects_missing_pydantic_monty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from rpent.cli import policy as cli_policy

    monkeypatch.setattr(cli_policy, "sys", SimpleNamespace(version_info=(3, 11, 0)))
    orig_find_spec = cli_policy.importlib.util.find_spec

    def _missing_monty(name: str, package: str | None = None):
        if name == "pydantic_monty":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(cli_policy.importlib.util, "find_spec", _missing_monty)
    with pytest.raises(ValueError, match="pydantic-monty"):
        resolve_policy_options(_args(policy_mode="code"), _robot())


@pytest.mark.parametrize(
    ("installed_version", "should_pass"),
    [
        ("1.6.9", False),
        ("1.7.0a1", False),
        ("2.0.0", False),
        ("invalid", False),
        ("1.7.0", True),
        ("1.7.1", True),
        (None, True),  # PackageNotFoundError pass-through when find_spec succeeds
    ],
)
def test_resolve_policy_options_validates_pydantic_monty_version_range(
    monkeypatch: pytest.MonkeyPatch,
    installed_version: str | None,
    should_pass: bool,
) -> None:
    import importlib.metadata
    from types import SimpleNamespace

    from rpent.cli import policy as cli_policy

    monkeypatch.setattr(cli_policy, "sys", SimpleNamespace(version_info=(3, 11, 0)))
    orig_find_spec = cli_policy.importlib.util.find_spec
    monkeypatch.setattr(
        cli_policy.importlib.util,
        "find_spec",
        lambda name, package=None: (
            object() if name == "pydantic_monty" else orig_find_spec(name, package)
        ),
    )

    def _fake_version(dist: str) -> str:
        assert dist == "pydantic-monty"
        if installed_version is None:
            raise importlib.metadata.PackageNotFoundError(dist)
        return installed_version

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    if should_pass:
        assert resolve_policy_options(_args(policy_mode="code"), _robot()) is not None
    else:
        with pytest.raises(ValueError, match="pydantic-monty>=1.7.0,<2"):
            resolve_policy_options(_args(policy_mode="code"), _robot())


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)
def test_configure_policy_and_planner_policy_select_stateless_tools(
    tmp_path: Path,
) -> None:
    args = _args(
        planner="api", policy_mode="code", context_strategy="reconstructed_history"
    )
    policy = resolve_policy_options(args, _robot())

    cfg = configure_policy(
        RunConfig(
            recipe_tag="test",
            output_dir=str(tmp_path),
            task_desc={},
            prompt_vars={"memory_dir": "/tmp/mem"},
            use_memory=True,
        ),
        args,
        policy=policy,
    )
    assert cfg.use_memory is False
    assert "memory_dir" not in cfg.prompt_vars
    assert cfg.prompt_vars["context_strategy"] == "reconstructed_history"
    assert cfg.prompt_vars["execution_limits"]["max_cells"] == DEFAULT_MAX_CELLS

    from rpent.utils.logging import get_output_dir, init_output_dir

    init_output_dir(tmp_path / "outer")
    robot = DummyRobotToolkit()
    with planner_policy(robot, args, tmp_path / "run", {}, policy=policy) as (
        wrapped,
        pvars,
    ):
        assert get_output_dir() == tmp_path / "run"
        assert isinstance(wrapped, StatelessCodePolicyTools)
        assert "code_policy_api" in pvars
        assert "robo.move" in pvars["code_policy_api"]
        assert "robo.observe" not in pvars["code_policy_api"]
    assert get_output_dir() == tmp_path / "outer"

    # Default code mode still yields plain CodePolicyTools.
    default_args = _args(planner="api", policy_mode="code", context_strategy="default")
    default_policy = resolve_policy_options(default_args, _robot())
    with planner_policy(
        robot, default_args, tmp_path / "default", {}, policy=default_policy
    ) as (wrapped_default, _):
        assert get_output_dir() == tmp_path / "default"
        assert type(wrapped_default) is CodePolicyTools
    assert get_output_dir() == tmp_path / "outer"


def test_build_context_planner_assembles_api_and_codex_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    api_driver = build_context_planner(
        "api",
        context_strategy="reconstructed_history",
        model="openai:gpt-4o-mini",
        context_window=64_000,
    )
    assert isinstance(api_driver, StatelessPlanner)
    assert isinstance(api_driver.backend, ApiBackend)
    assert api_driver.context_window == 64_000

    codex_driver = build_context_planner(
        "codex",
        context_strategy="reconstructed_history",
        model="gpt-5.3-codex",
    )
    assert isinstance(codex_driver, StatelessPlanner)
    assert isinstance(codex_driver.backend, CodexTextBackend)
    assert codex_driver.backend.sandbox == "read-only"
