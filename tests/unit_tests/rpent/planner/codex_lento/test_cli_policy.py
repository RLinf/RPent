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

"""Unit tests for ``rpent.cli.policy`` and ``build_planner('codex_lento', ...)``."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli.policy import (
    CODEX_LENTO_DEFAULT_CODE_MAX_CALLS,
    CODEX_LENTO_DEFAULT_CODE_TIMEOUT_S,
    CODEX_LENTO_DEFAULT_MAX_TURNS,
    DEFAULT_CODE_MAX_CALLS,
    DEFAULT_CODE_TIMEOUT_S,
    DEFAULT_MAX_TURNS,
    configure_policy,
    effective_policy_mode,
    planner_policy,
    resolve_policy_options,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import build_planner
from rpent.planner.codex_lento import (
    CodexLentoCodePolicyTools,
    CodexLentoPlanner,
    CodexLentoRuntime,
)
from rpent.robots.robot_spec import RunConfig

from .conftest import DummyRobotToolkit


def _args(**overrides: object) -> Namespace:
    defaults: dict[str, object] = {
        "planner": "api",
        "policy_mode": None,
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


def test_resolve_policy_options_defaults_and_overrides() -> None:
    # Default policy mode depends on planner when --policy-mode is omitted.
    assert effective_policy_mode(_args(planner="api")) == "tools"
    assert effective_policy_mode(_args(planner="codex_lento")) == "code"
    assert (
        effective_policy_mode(_args(planner="codex_lento", policy_mode="tools"))
        == "tools"
    )

    # API defaults.
    api_cfg = resolve_policy_options(_args(planner="api"), _robot())
    assert api_cfg.policy_mode == "tools"
    assert api_cfg.max_turns == DEFAULT_MAX_TURNS
    assert api_cfg.code_timeout_s == DEFAULT_CODE_TIMEOUT_S
    assert api_cfg.code_max_calls == DEFAULT_CODE_MAX_CALLS
    assert api_cfg.reasoning_effort == "high"
    assert api_cfg.codex_sandbox is None

    # codex_lento defaults: implicit code mode, read-only sandbox, high effort.
    lento = resolve_policy_options(_args(planner="codex_lento"), _robot())
    assert lento.policy_mode == "code"
    assert lento.max_turns == CODEX_LENTO_DEFAULT_MAX_TURNS
    assert lento.code_timeout_s == CODEX_LENTO_DEFAULT_CODE_TIMEOUT_S
    assert lento.code_max_calls == CODEX_LENTO_DEFAULT_CODE_MAX_CALLS
    assert lento.reasoning_effort == "high"
    assert lento.codex_sandbox == "read-only"

    # Explicit overrides win over codex_lento defaults.
    over = resolve_policy_options(
        _args(
            planner="codex_lento",
            policy_mode="code",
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


def test_resolve_policy_options_validation_errors() -> None:
    bad_cases = [
        (
            _args(planner="codex_lento", policy_mode="tools"),
            "only supports --policy-mode code",
        ),
        (
            _args(planner="codex_lento", explore=True),
            "--explore is not supported with --planner codex_lento",
        ),
        (
            _args(planner="codex", policy_mode="tools", context_window=32000),
            "--context-window is only supported",
        ),
        (_args(max_turns=0), "--max-turns must be greater than 0"),
        (_args(code_timeout_s=-1.0), "--code-timeout-s must be finite"),
        (_args(code_max_calls=0), "--code-max-calls must be greater than 0"),
    ]
    for ns, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            resolve_policy_options(ns, _robot())

    # Operator-gated robots reject codex_lento.
    with pytest.raises(ValueError, match="operator-gated robot"):
        resolve_policy_options(
            _args(planner="codex_lento"),
            _robot(supports_human_interactive_exploration=True),
        )

    # configure_policy with policy=None still resolves codex_lento defaults.
    cfg = configure_policy(
        RunConfig(
            recipe_tag="test",
            output_dir=Path("/tmp/rpent-policy-test"),
            task_desc={},
            prompt_vars={},
            use_memory=False,
        ),
        _args(planner="codex_lento"),
        policy=None,
    )
    assert cfg.prompt_vars["planner"] == "codex_lento"
    assert cfg.prompt_vars["execution_limits"] == {
        "timeout_s": CODEX_LENTO_DEFAULT_CODE_TIMEOUT_S,
        "max_act_calls": CODEX_LENTO_DEFAULT_CODE_MAX_CALLS,
        "max_cells": CODEX_LENTO_DEFAULT_MAX_TURNS,
    }


def test_resolve_policy_options_rejects_missing_pydantic_monty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.cli import policy as cli_policy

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
        ("1.5.9", False),
        ("1.6.0a1", False),
        ("1.8.0b.4", True),
        ("2.0.0.dev0", False),
        ("2.0.0a1", False),
        ("2.0.0", False),
        ("invalid", False),
        ("1.6.0", True),
        ("1.7.0", True),
        (None, True),  # PackageNotFoundError pass-through when find_spec succeeds
    ],
)
def test_resolve_policy_options_validates_pydantic_monty_version_range(
    monkeypatch: pytest.MonkeyPatch,
    installed_version: str | None,
    should_pass: bool,
) -> None:
    import importlib.metadata

    from rpent.cli import policy as cli_policy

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
        with pytest.raises(ValueError, match="pydantic-monty>=1.6.0,<2"):
            resolve_policy_options(_args(policy_mode="code"), _robot())


def test_configure_policy_and_planner_policy_select_codex_lento_tools(
    tmp_path: Path,
) -> None:
    args = _args(planner="codex_lento")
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
    assert cfg.prompt_vars["planner"] == "codex_lento"
    assert (
        cfg.prompt_vars["execution_limits"]["max_cells"]
        == CODEX_LENTO_DEFAULT_MAX_TURNS
    )

    from rpent.utils.logging import get_output_dir, init_output_dir

    init_output_dir(tmp_path / "outer")
    robot = DummyRobotToolkit()
    with planner_policy(robot, args, tmp_path / "run", {}, policy=policy) as (
        wrapped,
        pvars,
    ):
        assert get_output_dir() == tmp_path / "run"
        assert isinstance(wrapped, CodexLentoCodePolicyTools)
        assert "code_policy_api" in pvars
        assert "robo.move" in pvars["code_policy_api"]
        assert "robo.observe" not in pvars["code_policy_api"]
    assert get_output_dir() == tmp_path / "outer"

    # Standard code mode on api still yields plain CodePolicyTools.
    api_args = _args(planner="api", policy_mode="code")
    api_policy = resolve_policy_options(api_args, _robot())
    with planner_policy(
        robot, api_args, tmp_path / "api_code", {}, policy=api_policy
    ) as (wrapped_api, _):
        assert get_output_dir() == tmp_path / "api_code"
        assert type(wrapped_api) is CodePolicyTools
    assert get_output_dir() == tmp_path / "outer"


def test_build_planner_assembles_codex_lento(tmp_path: Path) -> None:
    planner = build_planner(
        "codex_lento",
        output_dir=tmp_path,
        recipe_tag="test",
        robot_name="dummy",
        model="gpt-5.3-codex",
        context_window=64_000,
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(planner, CodexLentoPlanner)
    assert isinstance(planner.runtime, CodexLentoRuntime)
    assert planner.sandbox == "read-only"
    assert planner.reasoning_effort == "high"
    assert planner.context_window == 64_000
