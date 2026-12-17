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

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli.policy import (
    DEFAULT_NATIVE_CODE_MAX_CALLS,
    DEFAULT_NATIVE_CODE_TIMEOUT_S,
    DEFAULT_NATIVE_MAX_TURNS,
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
from rpent.planner.driver.backends.api import ApiBackend
from rpent.planner.driver.backends.codex import CodexTextBackend
from rpent.planner.driver.driver import ContextDriver
from rpent.planner.driver.policy_tools import StatelessCodePolicyTools
from rpent.robots.robot_spec import RunConfig

from .conftest import DummyRobotToolkit


def _args(**overrides: object) -> Namespace:
    defaults: dict[str, object] = {
        "planner": "api",
        "policy_mode": "tools",
        "context_strategy": "native",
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


def test_resolve_policy_options_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rpent.cli.policy.nono", lambda: "/usr/bin/nono")

    # Native defaults.
    native = resolve_policy_options(_args(planner="api", policy_mode="tools"), _robot())
    assert native.context_strategy == "native" and native.strategy is None
    assert native.max_turns == DEFAULT_NATIVE_MAX_TURNS
    assert native.code_timeout_s == DEFAULT_NATIVE_CODE_TIMEOUT_S
    assert native.code_max_calls == DEFAULT_NATIVE_CODE_MAX_CALLS
    assert native.reasoning_effort == "high"

    # history_first defaults on codex.
    hf = resolve_policy_options(
        _args(planner="codex", policy_mode="code", context_strategy="history_first"),
        _robot(),
    )
    assert hf.context_strategy == "history_first" and hf.strategy is not None
    assert hf.max_turns == DEFAULT_MAX_CELLS
    assert hf.code_timeout_s == DEFAULT_STATELESS_CODE_TIMEOUT_S
    assert hf.code_max_calls == DEFAULT_STATELESS_CODE_MAX_CALLS
    assert hf.reasoning_effort == "high"
    assert hf.codex_sandbox == "read-only"

    # Explicit overrides win over strategy defaults.
    over = resolve_policy_options(
        _args(
            planner="codex",
            policy_mode="code",
            context_strategy="history_first",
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


def test_resolve_policy_options_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rpent.cli.policy.nono", lambda: "/usr/bin/nono")

    bad_cases = [
        (
            _args(policy_mode="tools", context_strategy="history_first"),
            "requires --policy-mode code",
        ),
        (
            _args(
                planner="claude_code",
                policy_mode="code",
                context_strategy="history_first",
            ),
            "only supported for api and codex",
        ),
        (
            _args(
                planner="api",
                policy_mode="code",
                context_strategy="history_first",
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

    # Operator-gated robots reject non-native --context-strategy.
    with pytest.raises(ValueError, match="operator-gated robot"):
        resolve_policy_options(
            _args(planner="api", policy_mode="code", context_strategy="history_first"),
            _robot(supports_human_interactive_exploration=True),
        )

    # configure_policy with policy=None still resolves history_first strategy defaults.
    cfg = configure_policy(
        RunConfig(
            recipe_tag="test",
            output_dir=Path("/tmp/rpent-policy-test"),
            task_desc={},
            prompt_vars={},
            use_memory=False,
        ),
        _args(planner="api", policy_mode="code", context_strategy="history_first"),
        policy=None,
    )
    assert cfg.prompt_vars["execution_limits"] == {
        "timeout_s": DEFAULT_STATELESS_CODE_TIMEOUT_S,
        "max_act_calls": DEFAULT_STATELESS_CODE_MAX_CALLS,
        "max_cells": DEFAULT_MAX_CELLS,
    }


def test_configure_policy_and_planner_policy_select_stateless_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rpent.cli.policy.nono", lambda: "/usr/bin/nono")
    args = _args(planner="api", policy_mode="code", context_strategy="history_first")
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
    assert cfg.prompt_vars["context_strategy"] == "history_first"
    assert cfg.prompt_vars["execution_limits"]["max_cells"] == DEFAULT_MAX_CELLS

    robot = DummyRobotToolkit()
    with planner_policy(robot, args, tmp_path / "run", {}, policy=policy) as (
        wrapped,
        pvars,
    ):
        assert isinstance(wrapped, StatelessCodePolicyTools)
        assert "code_policy_api" in pvars
        assert "robo.move" in pvars["code_policy_api"]
        assert "robo.observe" not in pvars["code_policy_api"]

    # Native code mode still yields plain CodePolicyTools.
    native_args = _args(planner="api", policy_mode="code", context_strategy="native")
    native_policy = resolve_policy_options(native_args, _robot())
    with planner_policy(
        robot, native_args, tmp_path / "native", {}, policy=native_policy
    ) as (wrapped_native, _):
        assert type(wrapped_native) is CodePolicyTools


def test_build_context_planner_assembles_api_and_codex_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    api_driver = build_context_planner(
        "api",
        context_strategy="history_first",
        model="openai:gpt-4o-mini",
        context_window=64_000,
    )
    assert isinstance(api_driver, ContextDriver)
    assert isinstance(api_driver.backend, ApiBackend)
    assert api_driver.context_window == 64_000

    codex_driver = build_context_planner(
        "codex",
        context_strategy="history_first",
        model="gpt-5.3-codex",
    )
    assert isinstance(codex_driver, ContextDriver)
    assert isinstance(codex_driver.backend, CodexTextBackend)
    assert codex_driver.backend.sandbox == "read-only"
