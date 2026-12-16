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

"""Unit tests for stateless CLI policy validation, defaults, prompts, and planner factory."""

from __future__ import annotations

import inspect
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.cli import main as cli_main
from rpent.cli import policy as cli_policy
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner import base as planner_base
from rpent.planner.codex import CodexPlanner
from rpent.planner.model_settings import ModelRequestOverrides
from rpent.prompt import code_policy as code_policy_prompt
from rpent.prompt import stateless_code as stateless_code_prompt
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RunConfig


def _stub_robot(*, supports_no_am: bool = True) -> Any:
    return SimpleNamespace(name="demo_robot", supports_no_am=supports_no_am)


def test_validate_policy_options_parses_and_validates_model_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")

    # --model-settings rejected for non-api planner.
    with pytest.raises(ValueError, match="--planner api only"):
        cli_policy.validate_policy_options(
            Namespace(
                policy_mode="code",
                context_strategy="history_first",
                planner="codex",
                model_settings='{"temperature": 0.2}',
                explore=False,
                tui=False,
                interactive=False,
                no_am=False,
            ),
            _stub_robot(),
        )

    # tool_choice in --model-settings rejected with native context strategy.
    with pytest.raises(ValueError, match="non-native --context-strategy only"):
        cli_policy.validate_policy_options(
            Namespace(
                policy_mode="code",
                context_strategy="native",
                planner="api",
                model_settings='{"tool_choice": "auto"}',
                explore=False,
                tui=False,
                interactive=False,
                no_am=False,
            ),
            _stub_robot(),
        )

    # extra_body.reasoning_effort conflicts with mismatched --reasoning-effort
    # or omit_reasoning_effort=true across tools and code modes.
    for policy_mode in ("tools", "code"):
        with pytest.raises(ValueError, match="extra_body.reasoning_effort conflicts"):
            cli_policy.validate_policy_options(
                Namespace(
                    policy_mode=policy_mode,
                    planner="api",
                    reasoning_effort="high",
                    model_settings='{"extra_body": {"reasoning_effort": "low"}}',
                    explore=False,
                    tui=False,
                    interactive=False,
                    no_am=False,
                ),
                _stub_robot(),
            )
        with pytest.raises(ValueError, match="conflicts with omitted reasoning_effort"):
            cli_policy.validate_policy_options(
                Namespace(
                    policy_mode=policy_mode,
                    planner="api",
                    reasoning_effort="high",
                    model_settings=(
                        '{"omit_reasoning_effort": true, '
                        '"extra_body": {"reasoning_effort": "high"}}'
                    ),
                    explore=False,
                    tui=False,
                    interactive=False,
                    no_am=False,
                ),
                _stub_robot(),
            )

    # Valid @file.json with tool_choice="auto" and matching extra_body.reasoning_effort succeeds.
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "temperature": 0.1,
                "tool_choice": "auto",
                "extra_body": {"reasoning_effort": "high"},
            }
        ),
        encoding="utf-8",
    )
    policy = cli_policy.validate_policy_options(
        Namespace(
            policy_mode="code",
            context_strategy="history_first",
            planner="api",
            reasoning_effort="high",
            model_settings=f"@{cfg_path}",
            explore=False,
            tui=False,
            interactive=False,
            no_am=False,
        ),
        _stub_robot(),
    )
    assert isinstance(policy, cli_policy.ResolvedPolicyConfig)
    assert policy.model_overrides == ModelRequestOverrides(
        temperature=0.1,
        tool_choice="auto",
        extra_body={"reasoning_effort": "high"},
    )


@pytest.mark.parametrize(
    "planner", ["claude_code", "claude", "acp", "gemini_cli", "opencode", "flash", None]
)
def test_validate_policy_options_rejects_unsupported_planners(
    planner: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    args = Namespace(
        policy_mode="code",
        context_strategy="history_first",
        planner=planner,
        explore=False,
        tui=False,
        interactive=False,
        no_am=False,
    )

    with pytest.raises(ValueError, match="only supported for api and codex planners"):
        cli_policy.validate_policy_options(args, _stub_robot())


def test_validate_policy_options_rejects_explore_and_allows_dashboard_and_tui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    explore_args = Namespace(
        policy_mode="code",
        context_strategy="history_first",
        planner="api",
        explore=True,
        dashboard=False,
        tui=False,
        interactive=False,
        no_am=False,
    )
    with pytest.raises(
        ValueError,
        match="^--context-strategy history_first cannot be used with --explore$",
    ):
        cli_policy.validate_policy_options(explore_args, _stub_robot())

    for allowed_overrides in (
        {"dashboard": True},
        {"tui": True},
        {"interactive": True},
    ):
        kwargs: dict[str, Any] = {
            "policy_mode": "code",
            "context_strategy": "history_first",
            "planner": "api",
            "explore": False,
            "dashboard": False,
            "tui": False,
            "interactive": False,
            "no_am": False,
            **allowed_overrides,
        }
        resolved = cli_policy.validate_policy_options(
            Namespace(**kwargs), _stub_robot()
        )
        assert isinstance(resolved, cli_policy.ResolvedPolicyConfig)
        assert resolved.model_overrides is None


def test_configure_policy_injects_execution_limits_and_handles_modes(
    tmp_path: Path,
) -> None:
    base_config = RunConfig(
        recipe_tag="demo",
        output_dir=tmp_path,
        prompt_vars={
            "task": "stack",
            "memory_dir": "/tmp/mem",
            "memory_inbox": "/tmp/inbox",
        },
        task_desc={"name": "stack"},
        use_memory=True,
    )

    # History-first without explicit limit attrs falls back to defaults.
    stateless_default_cfg = cli_policy.configure_policy(
        base_config,
        Namespace(policy_mode="code", context_strategy="history_first", no_am=False),
    )
    assert stateless_default_cfg.prompt_vars["policy_mode"] == "code"
    assert stateless_default_cfg.prompt_vars["context_strategy"] == "history_first"
    assert stateless_default_cfg.prompt_vars["execution_limits"] == {
        "timeout_s": 600.0,
        "max_act_calls": 32,
        "max_cells": 120,
    }
    assert stateless_default_cfg.use_memory is False
    assert "memory_dir" not in stateless_default_cfg.prompt_vars
    assert "memory_inbox" not in stateless_default_cfg.prompt_vars

    # History-first with explicit limit attrs propagates them into prompt_vars.
    stateless_custom_cfg = cli_policy.configure_policy(
        base_config,
        Namespace(
            policy_mode="code",
            context_strategy="history_first",
            no_am=False,
            code_timeout_s=90.0,
            code_max_calls=15,
            max_turns=40,
        ),
    )
    assert stateless_custom_cfg.prompt_vars["execution_limits"] == {
        "timeout_s": 90.0,
        "max_act_calls": 15,
        "max_cells": 40,
    }

    code_cfg = cli_policy.configure_policy(
        base_config, Namespace(policy_mode="code", no_am=True)
    )
    assert code_cfg.prompt_vars["policy_mode"] == "code"
    assert "context_strategy" not in code_cfg.prompt_vars
    assert code_cfg.prompt_vars["no_am"] is True
    assert "execution_limits" not in code_cfg.prompt_vars
    assert code_cfg.use_memory is False

    tools_cfg = cli_policy.configure_policy(
        base_config, Namespace(policy_mode="tools", no_am=False)
    )
    assert tools_cfg is base_config


def test_prompt_bundle_render_selects_stateless_prompt_and_renders_execution_limits() -> (
    None
):
    bundle = PromptBundle(
        system=lambda _: "Direct tool system prompt",
        user=lambda _: "User prompt",
        code_system=lambda _: "Robot-specific guidance",
    )

    stateless_rendered = bundle.render(
        "system",
        variables={
            "policy_mode": "code",
            "context_strategy": "history_first",
            "code_policy_api": "API",
            "execution_limits": {
                "timeout_s": 300.0,
                "max_act_calls": 24,
                "max_cells": 80,
            },
        },
    )
    code_rendered = bundle.render(
        "system",
        variables={
            "policy_mode": "code",
            "code_policy_api": "API",
        },
    )

    stateless_headings = set(stateless_code_prompt.system_prompt())
    code_headings = set(code_policy_prompt.system_prompt())
    for heading in stateless_headings:
        assert heading in stateless_rendered
    for heading in stateless_headings - code_headings:
        assert heading not in code_rendered
    for heading in code_headings:
        assert heading in code_rendered
    for heading in code_headings - stateless_headings:
        assert heading not in stateless_rendered

    assert "Robot-specific guidance" in stateless_rendered
    assert "API" in stateless_rendered
    assert "API" in code_rendered

    prompt_with_limits = stateless_code_prompt.system_prompt(
        execution_limits={"timeout_s": 300.0, "max_act_calls": 24, "max_cells": 80}
    )
    limits_section = str(prompt_with_limits["Workspace and execution limits"])
    assert "300s" in limits_section
    assert "24" in limits_section
    assert "80" in limits_section


def test_build_planner_stateless_defaults_codex_sandbox_and_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.planner.driver.backends.api import ApiBackend
    from rpent.planner.driver.backends.codex import CodexTextBackend
    from rpent.planner.driver.driver import ContextDriver

    monkeypatch.setattr(
        planner_base,
        "build_api_model",
        lambda model, base_url: SimpleNamespace(model_name="demo-model"),
    )

    api_planner = planner_base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(api_planner, ContextDriver)
    assert isinstance(api_planner.backend, ApiBackend)

    # Codex stateless defaults: sandbox="read-only" and cwd=None (_explicit_cwd=None).
    codex_stateless = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(codex_stateless, ContextDriver)
    assert isinstance(codex_stateless.backend, CodexTextBackend)
    assert codex_stateless.backend.sandbox == "read-only"
    assert codex_stateless.backend._explicit_cwd is None

    # Explicit overrides for Codex stateless still work.
    codex_override = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
        codex_sandbox="workspace-write",
    )
    assert isinstance(codex_override, ContextDriver)
    assert isinstance(codex_override.backend, CodexTextBackend)
    assert codex_override.backend.sandbox == "workspace-write"

    # Non-stateless Codex still defaults to full-access and repo_root.
    codex_stateful = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="native",
    )
    assert isinstance(codex_stateful, CodexPlanner)
    assert codex_stateful._sandbox == "full-access"
    assert codex_stateful._repo_root is not None

    for unsupported in ("claude_code", "gemini_cli", "opencode", "flash"):
        with pytest.raises(
            ValueError, match="only supported for api and codex planners"
        ):
            planner_base.build_planner(
                unsupported,
                output_dir=tmp_path,
                recipe_tag="demo",
                robot_name="demo_robot",
                dashboard_events=NullDashboardEventSink(),
                context_strategy="history_first",
            )

    sig_params = inspect.signature(planner_base.build_planner).parameters
    for dead_param in ("cwd", "code_timeout_s", "code_max_calls", "max_turns"):
        assert dead_param not in sig_params


def test_planner_cancellation_bind_invokes_callbacks_and_handles_precancelled() -> None:
    # Synchronous callback triggered while bound, and unregistered on exit.
    cancellation = planner_base.PlannerCancellation()
    events: list[str] = []

    with cancellation.bind(lambda: events.append("exited")):
        pass
    assert events == []

    with (
        cancellation.bind(lambda: events.append("first")),
        cancellation.bind(lambda: events.append("second")),
    ):
        cancellation.cancel()
        # Repeated cancel() is a no-op.
        cancellation.cancel()
    assert events == ["first", "second"]

    # Already-cancelled instance invokes callback immediately upon entering bind().
    immediate: list[str] = []
    with cancellation.bind(lambda: immediate.append("now")):
        assert immediate == ["now"]
    assert immediate == ["now"]


def test_cli_help_documents_stateless_defaults_and_constraints() -> None:
    parser = cli_main._build_argparser()
    help_by_opt = {
        opt: action.help or ""
        for action in parser._actions
        for opt in action.option_strings
    }
    assert "--context-strategy" in help_by_opt
    assert "history_first" in help_by_opt["--context-strategy"]
    assert "module:Class" in help_by_opt["--context-strategy"]
    assert "codex-items" not in help_by_opt["--planner"]
    assert "Planner backend." in help_by_opt["--planner"]
    assert (
        "600 with --context-strategy history_first" in help_by_opt["--code-timeout-s"]
    )
    assert "32 with --context-strategy history_first" in help_by_opt["--code-max-calls"]
    assert "120 with --context-strategy history_first" in help_by_opt["--max-turns"]
    assert (
        "read-only with non-native --context-strategy" in help_by_opt["--codex-sandbox"]
    )
    assert "UTF-8 bytes // 3" in help_by_opt["--context-window"]
    assert "300000" in help_by_opt["--context-window"]
    assert (
        "high for --context-strategy history_first" in help_by_opt["--reasoning-effort"]
    )
    assert "only accepts 'auto'" in help_by_opt["--model-settings"]


def test_planner_policy_renders_api_reference_without_init_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.session import EnvState
    from rpent.tools import Toolkit, ToolResult, tool
    from rpent.utils import logging as logging_module

    class _TinyToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )
            self.add_tool(self.ping)

        @tool(readonly=True)
        def ping(self, path: str = "ping.txt") -> ToolResult:
            """Write to {{output_dir}}/ping.txt."""
            return ToolResult(data={"path": path})

    monkeypatch.setattr(logging_module, "_output_dir", None)
    toolkit = _TinyToolkit(tmp_path / "env")
    args = Namespace(
        policy_mode="code",
        context_strategy="history_first",
        code_timeout_s=30.0,
        code_max_calls=8,
        no_images=False,
    )
    with cli_policy.planner_policy(toolkit, args, tmp_path, {}) as (
        policy,
        prompt_vars,
    ):
        assert "robo.ping" in prompt_vars["code_policy_api"]
        assert str(tmp_path) in prompt_vars["code_policy_api"]
        assert policy is not toolkit


def test_cli_main_uses_native_cli_for_api_stateless_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from rpent.cli import tui as cli_tui

    class _StopAfterTuiWire(RuntimeError):
        pass

    robot_spec = SimpleNamespace(
        name="demo_robot",
        supports_no_am=True,
        is_real_robot=False,
        supports_human_interactive_exploration=False,
        supports_exploration=False,
        resolve_dashboard=None,
        validate_args=None,
        run_flash=None,
        add_cli_args=lambda parser, use_dashboard=False: None,
        parse_config=lambda args: RunConfig(
            recipe_tag="demo",
            output_dir=tmp_path,
            prompt_vars={},
            task_desc="demo task",
            use_memory=False,
        ),
        prompts=SimpleNamespace(render=lambda name, variables=None: "run demo task"),
        init_runtime=lambda *a, **kw: (_ for _ in ()).throw(_StopAfterTuiWire()),
    )

    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    monkeypatch.setattr(cli_main, "enumerate_robots", lambda: ["demo_robot"])
    monkeypatch.setattr(cli_main, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli_main, "init_output_dir", lambda path, verbose=False: path)

    planner_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        cli_main,
        "build_planner",
        lambda planner_name, **kwargs: (
            planner_calls.append((planner_name, kwargs)) or object()
        ),
    )

    reader_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli_tui,
        "start_interactive_reader",
        lambda *args, **kwargs: reader_calls.append(kwargs),
    )
    monkeypatch.setattr(
        cli_tui,
        "start_first_prompt_resolver",
        lambda q: lambda: "run demo task",
    )

    # API + history_first + --tui uses ContextDriver (no native_cli; starts interactive reader).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "demo_robot",
            "--planner",
            "api",
            "--policy-mode",
            "code",
            "--context-strategy",
            "history_first",
            "--tui",
        ],
    )
    with pytest.raises(_StopAfterTuiWire):
        cli_main.main()
    assert planner_calls[-1][0] == "api"
    assert planner_calls[-1][1]["interactive"] is True
    assert planner_calls[-1][1]["context_strategy"] == "history_first"
    assert len(reader_calls) == 1

    # Codex + history_first + --tui also starts interactive reader.
    reader_calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "demo_robot",
            "--planner",
            "codex",
            "--policy-mode",
            "code",
            "--context-strategy",
            "history_first",
            "--tui",
        ],
    )
    with pytest.raises(_StopAfterTuiWire):
        cli_main.main()
    assert planner_calls[-1][0] == "codex"
    assert planner_calls[-1][1]["interactive"] is True
    assert planner_calls[-1][1]["context_strategy"] == "history_first"
    assert len(reader_calls) == 1


def test_build_planner_stateless_timeout_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import math

    from rpent.planner import api_loop as api_loop_mod

    monkeypatch.setattr(
        planner_base, "build_api_model", lambda model, base_url: object()
    )
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CODEX_TIMEOUT_S", raising=False)

    captured_api_kwargs: list[dict[str, Any]] = []

    class _StubApiLoop:
        def __init__(self, **kwargs: Any) -> None:
            captured_api_kwargs.append(kwargs)

    monkeypatch.setattr(api_loop_mod, "ApiAgentLoop", _StubApiLoop)

    from rpent.planner.driver.driver import ContextDriver

    monkeypatch.setattr(
        planner_base,
        "build_api_model",
        lambda model, base_url: SimpleNamespace(model_name="demo-model"),
    )

    # History-first api/codex resolve planner_timeout_s identically to build_planner
    # (1200s default, CELL_TIMEOUT_S for api, CODEX_TIMEOUT_S -> CELL_TIMEOUT_S for codex),
    # while per-turn timeouts default to 600s (CELL_TIMEOUT_S) for api and 1800s
    # (CODEX_TIMEOUT_S) for codex.
    api_stateless = planner_base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(api_stateless, ContextDriver)
    assert api_stateless.planner_timeout_s == 1200
    assert api_stateless.turn_timeout_s == 600.0
    assert api_stateless.backend.timeout_s == 600.0

    codex_stateless = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(codex_stateless, ContextDriver)
    assert codex_stateless.planner_timeout_s == 1200
    assert codex_stateless.turn_timeout_s == 1800.0
    assert codex_stateless.backend.timeout_s == 1800.0

    # API reads CELL_TIMEOUT_S; Codex turn timeout reads CODEX_TIMEOUT_S and ignores CELL_TIMEOUT_S,
    # while Codex planner_timeout_s falls back to CELL_TIMEOUT_S when CODEX_TIMEOUT_S is unset.
    monkeypatch.setenv("CELL_TIMEOUT_S", "240")
    api_env_timed = planner_base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(api_env_timed, ContextDriver)
    assert api_env_timed.planner_timeout_s == 240
    assert api_env_timed.turn_timeout_s == 240.0
    assert api_env_timed.backend.timeout_s == 240.0

    codex_ignores_cell = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(codex_ignores_cell, ContextDriver)
    assert codex_ignores_cell.planner_timeout_s == 240
    assert codex_ignores_cell.turn_timeout_s == 1800.0
    assert codex_ignores_cell.backend.timeout_s == 1800.0

    monkeypatch.setenv("CODEX_TIMEOUT_S", "900")
    codex_env_timed = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(codex_env_timed, ContextDriver)
    assert codex_env_timed.planner_timeout_s == 900
    assert codex_env_timed.turn_timeout_s == 900.0
    assert codex_env_timed.backend.timeout_s == 900.0

    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CODEX_TIMEOUT_S", raising=False)

    # Explicit planner_timeout_s is forwarded in history_first mode.
    api_stateless_timed = planner_base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
        planner_timeout_s=300,
    )
    assert isinstance(api_stateless_timed, ContextDriver)
    assert api_stateless_timed.planner_timeout_s == 300

    # Native strategy preserves 1200 default for both api and codex.
    planner_base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="native",
    )
    assert captured_api_kwargs[-1]["timeout_s"] == 1200

    codex_stateful = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="native",
    )
    assert codex_stateful._timeout_s == 1200

    # Validation rejects non-positive / non-finite timeout_s and invalid max_tokens.
    for bad_timeout in (0, -5, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="planner_timeout_s"):
            planner_base.build_planner(
                "codex",
                output_dir=tmp_path,
                recipe_tag="demo",
                robot_name="demo_robot",
                dashboard_events=NullDashboardEventSink(),
                planner_timeout_s=bad_timeout,  # type: ignore[arg-type]
            )
    for bad_tokens in (0, -10, True):
        with pytest.raises(ValueError, match="max_tokens"):
            planner_base.build_planner(
                "codex",
                output_dir=tmp_path,
                recipe_tag="demo",
                robot_name="demo_robot",
                dashboard_events=NullDashboardEventSink(),
                max_tokens=bad_tokens,  # type: ignore[arg-type]
            )


def test_dashboard_stateless_switch_propagates_task_args_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from rpent.cli import dashboard as cli_dashboard
    from rpent.cli import main as cli_main
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit, ToolResult, tool

    # Argparse default for --codex-sandbox is None (resolved after parse_args).
    parser = cli_main._build_argparser()
    parsed = parser.parse_args([])
    assert parsed.codex_sandbox is None

    class _StubToolkit(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )
            self.add_tool(self.noop)

        @tool(readonly=True)
        def noop(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    captured_build: list[dict[str, Any]] = []
    captured_solve: list[dict[str, Any]] = []
    captured_policy_args: list[dict[str, Any]] = []

    class _StubPlanner:
        def solve(self, **kwargs: Any) -> Any:
            captured_solve.append(dict(kwargs))
            return SimpleNamespace(
                finish_result={"_finish": True, "status": "success", "summary": "ok"},
                messages=[],
                stats={},
                stop_info=None,
                stop_reason="finish",
                error=None,
            )

    def _fake_build_planner(planner_type: str, **kwargs: Any) -> _StubPlanner:
        captured_build.append({"planner_type": planner_type, **kwargs})
        return _StubPlanner()

    real_planner_policy = cli_dashboard.planner_policy

    @contextmanager
    def _spy_planner_policy(
        toolkit: Any, args: Any, out_dir: Path, pvars: Any, *, policy: Any = None
    ):
        captured_policy_args.append(
            {
                "code_timeout_s": args.code_timeout_s,
                "code_max_calls": args.code_max_calls,
                "no_images": args.no_images,
            }
        )
        with real_planner_policy(
            toolkit, args, out_dir, pvars, policy=policy
        ) as yielded:
            yield yielded

    monkeypatch.setattr(cli_dashboard, "build_planner", _fake_build_planner)
    monkeypatch.setattr(cli_dashboard, "planner_policy", _spy_planner_policy)
    monkeypatch.setattr(
        cli_dashboard,
        "get_toolkit",
        lambda *args, **kwargs: _StubToolkit(tmp_path / "env"),
    )
    monkeypatch.setattr(cli_dashboard, "init_output_dir", lambda path, **kwargs: path)
    monkeypatch.setattr(cli_policy, "nono", lambda: None)

    robot_spec = SimpleNamespace(
        name="demo_robot",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=True,
        finalize_run=None,
        prepare_memory=None,
        prepare_prompt_vars=None,
        parse_config=lambda task_args: RunConfig(
            recipe_tag="tag",
            output_dir=Path(task_args.output_dir),
            task_desc={"task": "demo"},
            prompt_vars={},
        ),
        init_runtime=lambda task_args, out_dir, state, comps: ([], {}),
        prompts=SimpleNamespace(render=lambda name, variables=None: f"prompt:{name}"),
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        messages=[],
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )
    base_args = Namespace(
        robot_name="demo_robot",
        planner="codex",
        policy_mode="tools",
        explore=False,
        no_am=False,
        no_images=False,
        code_timeout_s=120.0,
        code_max_calls=100,
        max_turns=100,
        max_tokens=1024,
        context_window=8000,
        planner_timeout_s=300,
        reasoning_effort="none",
        codex_sandbox="full-access",
        claude_code_max_budget_usd=None,
        base_url=None,
        model=None,
        verbose=False,
        record_trajectory=False,
        shared_mcp_servers=(),
    )
    claimed = SimpleNamespace(
        number=1,
        request={
            "policy_mode": "code",
            "context_strategy": "history_first",
            "max_tokens": 4096,
            "context_window": 128000,
            "planner_timeout_s": 900,
            "no_images": True,
        },
        output_dir=tmp_path / "stateless_switch",
    )

    cli_dashboard._run_dashboard_task(
        args=base_args,
        robot_spec=robot_spec,  # type: ignore[arg-type]
        state=state,  # type: ignore[arg-type]
        claimed=claimed,  # type: ignore[arg-type]
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert len(captured_build) == 1
    build_kw = captured_build[0]
    assert build_kw["context_strategy"] == "history_first"
    assert build_kw["max_tokens"] == 4096
    assert build_kw["context_window"] == 128000
    assert build_kw["planner_timeout_s"] == 900
    assert build_kw["no_images"] is True
    assert build_kw["reasoning_effort"] == "none"
    assert build_kw["codex_sandbox"] == "full-access"

    assert captured_solve[0]["max_turns"] == 100
    assert captured_policy_args[0] == {
        "code_timeout_s": 120.0,
        "code_max_calls": 100,
        "no_images": True,
    }


def test_adapt_stateless_system_prompt_codex_replaces_bare_python_and_guidance_includes_compound_rule() -> (
    None
):
    raw = (
        "Call `python` or `python(code)` once per turn. "
        "Already prefixed `tools.mcp__rpent__python` stays intact.\n"
        "```python\nx = 1\n```\n"
        "════════════════════════════════════════\n"
        "API reference\n"
        "════════════════════════════════════════\n"
        "Keep `python` untouched in protected API reference.\n"
    )
    adapted = stateless_code_prompt.adapt_stateless_system_prompt(
        raw, transport="codex", python_tool_format=True
    )
    head, tail = adapted.split("API reference", 1)
    assert "Call `tools.mcp__rpent__python` or `tools.mcp__rpent__python(code)`" in head
    assert "tools.mcp__rpent__tools.mcp__rpent__" not in adapted
    assert "```python\nx = 1\n```" in head
    assert "Keep `python` untouched in protected API reference." in tail
    assert (
        "Compound statements such as if/for/def must start on their own lines; "
        "do not put them after semicolons."
        in stateless_code_prompt.PYTHON_TOOL_FORMAT_GUIDANCE
    )
    assert (
        "Compound statements such as if/for/def must start on their own lines"
        in adapted
    )


def test_cli_help_documents_stateless_context_window_and_planner_timeout_details() -> (
    None
):
    parser = cli_main._build_argparser()
    help_by_opt = {
        opt: action.help or ""
        for action in parser._actions
        for opt in action.option_strings
    }
    ctx_help = help_by_opt["--context-window"]
    assert "model's context length" in ctx_help
    assert "300000" in ctx_help
    assert "codex defaults to 300000" in ctx_help

    timeout_help = help_by_opt["--planner-timeout-s"]
    assert "Defaults to CODEX_TIMEOUT_S" in timeout_help
    assert "CELL_TIMEOUT_S" in timeout_help
    assert "600s" in timeout_help
    assert "CODEX_TIMEOUT_S" in timeout_help
    assert "1800s" in timeout_help


def test_scoped_output_dir_isolates_threads_without_mutating_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scoped_output_dir overrides get_output_dir per thread without touching _output_dir."""
    import threading

    from rpent.utils import logging as rpent_logging

    base_dir = tmp_path / "base"
    scoped_dir = tmp_path / "scoped"
    base_dir.mkdir()
    scoped_dir.mkdir()
    monkeypatch.setattr(rpent_logging, "_output_dir", base_dir)

    entered = threading.Event()
    release = threading.Event()
    observed_in_scoped: list[Path] = []
    observed_in_other: list[Path] = []

    def _scoped_worker() -> None:
        with rpent_logging.scoped_output_dir(scoped_dir):
            observed_in_scoped.append(rpent_logging.get_output_dir())
            entered.set()
            release.wait(timeout=5.0)

    worker = threading.Thread(target=_scoped_worker, daemon=True)
    worker.start()
    assert entered.wait(timeout=5.0)
    try:
        # Global _output_dir and other threads are unaffected by the scoped override.
        assert rpent_logging._output_dir == base_dir
        observed_in_other.append(rpent_logging.get_output_dir())
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert observed_in_scoped == [scoped_dir]
    assert observed_in_other == [base_dir]
    assert rpent_logging.get_output_dir() == base_dir


def test_build_planner_stateless_codex_timeout_env_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CODEX_TIMEOUT_S validates finite positive floats, defaults to 1800s, and ignores CELL_TIMEOUT_S."""
    from rpent.planner.driver.driver import ContextDriver

    monkeypatch.delenv("CODEX_TIMEOUT_S", raising=False)
    monkeypatch.setenv("CELL_TIMEOUT_S", "111")

    default_codex = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(default_codex, ContextDriver)
    assert default_codex.turn_timeout_s == 1800.0
    assert default_codex.backend.timeout_s == 1800.0

    monkeypatch.setenv("CODEX_TIMEOUT_S", "450.25")
    custom_codex = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(custom_codex, ContextDriver)
    assert custom_codex.turn_timeout_s == 450.25
    assert custom_codex.backend.timeout_s == 450.25

    for bad in ("not-a-number", "0", "-5", "nan", "inf", "-inf"):
        monkeypatch.setenv("CODEX_TIMEOUT_S", bad)
        with pytest.raises(ValueError, match="CODEX_TIMEOUT_S"):
            planner_base.build_planner(
                "codex",
                output_dir=tmp_path,
                recipe_tag="demo",
                robot_name="demo_robot",
                dashboard_events=NullDashboardEventSink(),
                context_strategy="history_first",
            )


def test_build_context_planner_api_resolves_context_window_with_300k_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_context_planner('api', context_window=None) uses resolve_context_window or falls back to 300_000."""
    from pydantic_ai_harness import compaction

    from rpent.planner.base import build_context_planner

    fake_model = SimpleNamespace(model_name="demo-known-model")
    monkeypatch.setattr(
        planner_base, "build_api_model", lambda model, base_url: fake_model
    )

    # Known model context window is used directly.
    monkeypatch.setattr(
        compaction,
        "resolve_context_window",
        lambda m: 128_000 if m is fake_model else None,
    )
    known = build_context_planner(
        "api",
        context_strategy="history_first",
        output_dir=tmp_path,
        context_window=None,
        dashboard_events=NullDashboardEventSink(),
    )
    assert known.context_window == 128_000
    assert known.backend.max_input_tokens == 128_000

    # Unknown model (resolve_context_window returns None) falls back to 300_000.
    monkeypatch.setattr(compaction, "resolve_context_window", lambda m: None)
    unknown = build_context_planner(
        "api",
        context_strategy="history_first",
        output_dir=tmp_path,
        context_window=None,
        dashboard_events=NullDashboardEventSink(),
    )
    assert unknown.context_window == 300_000
    assert unknown.backend.max_input_tokens == 300_000

    # Explicit context_window overrides auto-resolution.
    explicit = build_context_planner(
        "api",
        context_strategy="history_first",
        output_dir=tmp_path,
        context_window=64_000,
        dashboard_events=NullDashboardEventSink(),
    )
    assert explicit.context_window == 64_000
    assert explicit.backend.max_input_tokens == 64_000


@pytest.mark.parametrize("planner_name", ["api", "codex"])
def test_cli_main_tui_stateless_banner_and_help_warn_followups_disabled(
    planner_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """--tui startup banner and help text warn that follow-up messages are disabled in both stateless api and codex."""
    import logging
    import sys

    from rpent.cli import tui as cli_tui

    class _StopAfterTuiWire(RuntimeError):
        pass

    robot_spec = SimpleNamespace(
        name="demo_robot",
        supports_no_am=True,
        is_real_robot=False,
        supports_human_interactive_exploration=False,
        supports_exploration=False,
        resolve_dashboard=None,
        validate_args=None,
        run_flash=None,
        add_cli_args=lambda parser, use_dashboard=False: None,
        parse_config=lambda args: RunConfig(
            recipe_tag="demo",
            output_dir=tmp_path,
            prompt_vars={},
            task_desc="demo task",
            use_memory=False,
        ),
        prompts=SimpleNamespace(render=lambda name, variables=None: "run demo task"),
        init_runtime=lambda *a, **kw: (_ for _ in ()).throw(_StopAfterTuiWire()),
    )

    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    monkeypatch.setattr(cli_main, "enumerate_robots", lambda: ["demo_robot"])
    monkeypatch.setattr(cli_main, "get_robot_spec", lambda name: robot_spec)
    monkeypatch.setattr(cli_main, "init_output_dir", lambda path, verbose=False: path)
    monkeypatch.setattr(cli_main, "build_planner", lambda *a, **kw: object())

    reader_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cli_tui,
        "start_interactive_reader",
        lambda *args, **kwargs: reader_calls.append(kwargs),
    )
    monkeypatch.setattr(
        cli_tui,
        "start_first_prompt_resolver",
        lambda q: lambda: "run demo task",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "demo_robot",
            "--planner",
            planner_name,
            "--policy-mode",
            "code",
            "--context-strategy",
            "history_first",
            "--tui",
        ],
    )
    with caplog.at_level(logging.INFO, logger="rpent"):
        with pytest.raises(_StopAfterTuiWire):
            cli_main.main()

    assert len(reader_calls) == 1
    extra_help = reader_calls[0]["extra_help"]
    assert "follow-up" in extra_help.lower()
    assert "not supported" in extra_help.lower()
    assert any(
        f"stateless {planner_name}" in rec.getMessage()
        and "Follow-up messages are not supported" in rec.getMessage()
        for rec in caplog.records
    )


def test_codex_capability_routing_selects_items_or_text_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.planner.driver.backends.codex import (
        CodexItemsBackend,
        CodexTextBackend,
    )
    from rpent.planner.driver.driver import ContextDriver

    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")

    # Legacy codex-items planner name is no longer accepted.
    with pytest.raises(ValueError, match="only supported for api and codex planners"):
        cli_policy.validate_policy_options(
            Namespace(
                policy_mode="code",
                context_strategy="history_first",
                planner="codex-items",
                explore=False,
                tui=False,
                interactive=False,
                no_am=False,
            ),
            _stub_robot(),
        )
    with pytest.raises(ValueError, match="only supported for api and codex planners"):
        planner_base.build_context_planner(
            "codex-items",
            context_strategy="history_first",
            output_dir=tmp_path,
            dashboard_events=NullDashboardEventSink(),
        )

    # PROMPT_ONLY strategy (history_first) routes to CodexTextBackend by default.
    hf_args = Namespace(
        policy_mode="code",
        context_strategy="history_first",
        planner="codex",
        context_window=128000,
        explore=False,
        tui=False,
        interactive=False,
        no_am=False,
    )
    resolved = cli_policy.validate_policy_options(hf_args, _stub_robot())
    assert resolved.codex_sandbox == "read-only"

    text_driver = planner_base.build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo_robot",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert isinstance(text_driver, ContextDriver)
    assert isinstance(text_driver.backend, CodexTextBackend)
    assert text_driver.backend.sandbox == "read-only"

    # Explicit codex_transport="items" selects CodexItemsBackend.
    items_driver = planner_base.build_context_planner(
        "codex",
        context_strategy="history_first",
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
        codex_transport="items",
    )
    assert isinstance(items_driver, ContextDriver)
    assert isinstance(items_driver.backend, CodexItemsBackend)
    assert items_driver.backend.sandbox == "read-only"


def test_capability_check_routes_full_strategy_with_codex_to_items_and_rejects_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from rpent.planner.context.strategy import (
        BaseContextStrategy,
        Capability,
        Request,
        StrategyDefaults,
    )
    from rpent.planner.context.types import ContextCapabilityError
    from rpent.planner.driver.backends.codex import CodexItemsBackend

    class _FullTestStrategy(BaseContextStrategy):
        name = "full_test"
        required_capability = Capability.FULL
        defaults = StrategyDefaults(
            max_turns=77,
            code_timeout_s=333.0,
            code_max_calls=19,
            reasoning_effort="medium",
            codex_sandbox="workspace-write",
        )

        def build_request(self, ctx: Any) -> Request:
            raise NotImplementedError

    mod = ModuleType("_test_full_strategy_mod")
    mod.FullTestStrategy = _FullTestStrategy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_test_full_strategy_mod", mod)
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    monkeypatch.setattr(
        planner_base,
        "build_api_model",
        lambda model, base_url: SimpleNamespace(model_name="demo-model"),
    )

    spec = "_test_full_strategy_mod:FullTestStrategy"

    # Explicit text transport (PROMPT_ONLY) fails capability check for FULL strategy.
    with pytest.raises(ContextCapabilityError, match="requires capability FULL"):
        planner_base.build_context_planner(
            "codex",
            context_strategy=spec,
            output_dir=tmp_path,
            dashboard_events=NullDashboardEventSink(),
            codex_transport="text",
        )

    # codex (auto-routed to CodexItemsBackend for FULL) and api (FULL) succeed.
    for ok_planner in ("codex", "api"):
        resolved = cli_policy.validate_policy_options(
            Namespace(
                policy_mode="code",
                context_strategy=spec,
                planner=ok_planner,
                explore=False,
                tui=False,
                interactive=False,
                no_am=False,
            ),
            _stub_robot(),
        )
        assert resolved.context_strategy == spec
        driver = planner_base.build_context_planner(
            ok_planner,
            context_strategy=spec,
            output_dir=tmp_path,
            dashboard_events=NullDashboardEventSink(),
        )
        assert driver.strategy.name == "full_test"
        if ok_planner == "codex":
            assert isinstance(driver.backend, CodexItemsBackend)


def test_invalid_module_class_context_strategy_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    for bad_spec, exc_type in (
        ("not_a_known_strategy", ValueError),
        ("nonexistent_pkg_xyz_123:NoSuchClass", ModuleNotFoundError),
        ("rpent.planner.context.strategy:NoSuchAttr", AttributeError),
    ):
        args = Namespace(
            policy_mode="code",
            context_strategy=bad_spec,
            planner="api",
            explore=False,
            tui=False,
            interactive=False,
            no_am=False,
        )
        with pytest.raises(exc_type):
            cli_policy.validate_policy_options(args, _stub_robot())


def test_validate_policy_options_validates_max_turns_reasoning_and_returns_immutable_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")

    with pytest.raises(ValueError, match="--max-turns must be greater than 0"):
        cli_policy.validate_policy_options(
            Namespace(
                policy_mode="tools",
                context_strategy="native",
                planner="api",
                max_turns=0,
                explore=False,
                no_am=False,
            ),
            _stub_robot(),
        )

    with pytest.raises(ValueError, match="--reasoning-effort must be one of"):
        cli_policy.validate_policy_options(
            Namespace(
                policy_mode="tools",
                context_strategy="native",
                planner="api",
                reasoning_effort="ultra",
                explore=False,
                no_am=False,
            ),
            _stub_robot(),
        )

    native_args = Namespace(
        policy_mode="tools",
        context_strategy="  native  ",
        planner="codex",
        codex_sandbox=None,
        explore=False,
        no_am=False,
    )
    native_resolved = cli_policy.validate_policy_options(native_args, _stub_robot())
    assert native_resolved.context_strategy == "native"
    assert native_resolved.codex_sandbox == "full-access"
    assert native_args.context_strategy == "  native  "
    assert native_args.codex_sandbox is None

    stateless_args = Namespace(
        policy_mode="code",
        context_strategy=" history_first ",
        planner="codex",
        codex_sandbox=None,
        explore=False,
        no_am=False,
    )
    stateless_resolved = cli_policy.validate_policy_options(
        stateless_args, _stub_robot()
    )
    assert stateless_resolved.context_strategy == "history_first"
    assert stateless_resolved.codex_sandbox == "read-only"
    assert stateless_args.context_strategy == " history_first "
    assert stateless_args.codex_sandbox is None


def test_dashboard_task_recomputes_codex_sandbox_when_switching_context_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from rpent.cli import dashboard as cli_dashboard
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    built_sandboxes: list[str | None] = []

    class _StubToolkit(Toolkit):
        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    bundle = PromptBundle(
        system=lambda _: "sys",
        user=lambda _: "user",
        code_system=lambda _: "code_sys",
    )
    robot_spec = SimpleNamespace(
        name="demo",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=False,
        prompts=bundle,
        prepare_prompt_vars=None,
        finalize_run=None,
        prepare_memory=None,
        parse_config=lambda a: RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={},
            use_memory=False,
        ),
        init_runtime=lambda *a, **kw: ([], {}),
    )
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    monkeypatch.setattr(
        cli_dashboard,
        "init_output_dir",
        lambda path, verbose=False: (
            Path(path).mkdir(parents=True, exist_ok=True) or Path(path)
        ),
    )
    monkeypatch.setattr(
        cli_dashboard,
        "get_toolkit",
        lambda *a, **kw: _StubToolkit(tmp_path / "env"),
    )
    monkeypatch.setattr(
        cli_dashboard,
        "configure_policy",
        lambda cfg, _args, policy=None: cfg,
    )

    @contextmanager
    def _fake_policy(*_args: Any, **_kwargs: Any) -> Any:
        yield object(), {}

    from rpent.planner.base import PlannerResult

    monkeypatch.setattr(cli_dashboard, "planner_policy", _fake_policy)
    monkeypatch.setattr(
        cli_dashboard,
        "build_planner",
        lambda *_a, **kw: (
            built_sandboxes.append(kw.get("codex_sandbox"))
            or SimpleNamespace(solve=lambda **_sk: PlannerResult())
        ),
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        messages=[],
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )

    for initial_strategy, target_strategy, target_policy, expected_sandbox in (
        ("native", "history_first", "code", "read-only"),
        ("history_first", "native", "tools", "full-access"),
    ):
        args = Namespace(
            policy_mode="tools" if initial_strategy == "native" else "code",
            context_strategy=initial_strategy,
            planner="codex",
            codex_sandbox=None,
            explore=False,
            no_am=False,
            verbose=False,
            output_dir=str(tmp_path),
            code_timeout_s=30,
            code_max_calls=None,
            no_images=False,
            model=None,
            base_url=None,
            reasoning_effort=None,
            temperature=None,
            top_p=None,
            max_tokens=None,
            context_window=None,
            claude_code_max_budget_usd=None,
            record_trajectory=False,
            shared_mcp_servers=(),
            max_turns=5,
            planner_timeout_s=None,
            auto_save_recipe=False,
            max_steps=None,
            recipe_tag="demo",
            robot="demo",
            robot_name="demo",
            memory_profile="local",
            memory_dir=None,
            memory_repo=None,
            user_prompt_mode="task",
        )
        resolved = cli_policy.validate_policy_options(args, robot_spec)  # type: ignore[arg-type]
        assert args.codex_sandbox is None
        assert resolved.codex_sandbox == (
            "full-access" if initial_strategy == "native" else "read-only"
        )
        claimed = SimpleNamespace(
            number=1,
            request={
                "policy_mode": target_policy,
                "context_strategy": target_strategy,
            },
            output_dir=tmp_path / f"{initial_strategy}_to_{target_strategy}",
        )
        error = cli_dashboard._run_dashboard_task(
            args=args,
            robot_spec=robot_spec,  # type: ignore[arg-type]
            state=state,  # type: ignore[arg-type]
            claimed=claimed,  # type: ignore[arg-type]
            shared_runtime_kwargs={},
            unique_components=set(),
            session_root=tmp_path,
        )
        assert error is None
        assert built_sandboxes[-1] == expected_sandbox


def test_check_llm_codex_resolved_timeout_is_90(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.planner import check as planner_check

    seen_timeouts: list[int] = []

    def _fake_check_codex(
        req: planner_check.LlmCheckRequest,
    ) -> planner_check.LlmCheckResult:
        seen_timeouts.append(req.resolved_timeout_s())
        return planner_check.LlmCheckResult(
            ok=True,
            status="ok",
            planner=req.planner,
            model=req.model,
            detail="ok",
        )

    monkeypatch.setattr(planner_check, "_check_codex", _fake_check_codex)
    req = planner_check.LlmCheckRequest(planner="codex")
    assert req.resolved_timeout_s() == 90
    res = planner_check.check_llm(req)
    assert res.ok is True
    assert seen_timeouts == [90]


def test_dashboard_task_resolves_per_task_strategy_defaults_via_resolve_policy_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dashboard tasks with unset args resolve per-task StrategyDefaults via resolve_policy_options."""
    from contextlib import contextmanager

    from rpent.cli import dashboard as cli_dashboard
    from rpent.planner.base import PlannerResult
    from rpent.planner.context.strategy import (
        BaseContextStrategy,
        Capability,
        Request,
        StrategyDefaults,
        TurnContext,
    )
    from rpent.planner.context.types import Item, TextPart
    from rpent.robots.robot_spec import RunConfig
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    class _CustomDefaultsStrategy(BaseContextStrategy):
        name = "custom_defaults"
        required_capability = Capability.PROMPT_ONLY
        defaults = StrategyDefaults(
            max_turns=17,
            code_timeout_s=45.0,
            code_max_calls=9,
            reasoning_effort="medium",
            codex_sandbox="workspace-write",
        )

        def build_request(self, ctx: TurnContext) -> Request:
            return Request(
                system=ctx.system_prompt,
                items=(Item(role="user", parts=(TextPart(ctx.task_prompt),)),),
            )

    class _StubToolkit(Toolkit):
        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )

    built_kwargs: list[dict[str, Any]] = []
    solve_kwargs: list[dict[str, Any]] = []
    policy_configs: list[Any] = []

    robot_spec = SimpleNamespace(
        name="demo",
        is_real_robot=False,
        supports_exploration=False,
        supports_human_interactive_exploration=False,
        supports_no_am=False,
        prompts=PromptBundle(
            system=lambda _: "sys",
            user=lambda _: "user",
            code_system=lambda _: "code_sys",
        ),
        prepare_prompt_vars=None,
        finalize_run=None,
        prepare_memory=None,
        parse_config=lambda a: RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={},
            use_memory=False,
        ),
        init_runtime=lambda *a, **kw: ([], {}),
    )
    monkeypatch.setattr(cli_policy, "nono", lambda: "/usr/bin/nono")
    monkeypatch.setattr(
        cli_dashboard,
        "init_output_dir",
        lambda path, verbose=False: (
            Path(path).mkdir(parents=True, exist_ok=True) or Path(path)
        ),
    )
    monkeypatch.setattr(
        cli_dashboard,
        "get_toolkit",
        lambda *a, **kw: _StubToolkit(tmp_path / "env"),
    )
    monkeypatch.setattr(
        cli_dashboard,
        "configure_policy",
        lambda cfg, _args, policy=None: cfg,
    )

    real_planner_policy = cli_dashboard.planner_policy

    @contextmanager
    def _spy_policy(
        tk: Any, args: Any, out_dir: Path, pvars: Any, *, policy: Any = None
    ) -> Any:
        policy_configs.append(policy)
        with real_planner_policy(tk, args, out_dir, pvars, policy=policy) as yielded:
            yield yielded

    monkeypatch.setattr(cli_dashboard, "planner_policy", _spy_policy)
    monkeypatch.setattr(
        cli_dashboard,
        "build_planner",
        lambda *_a, **kw: (
            built_kwargs.append(dict(kw))
            or SimpleNamespace(
                solve=lambda **sk: solve_kwargs.append(dict(sk)) or PlannerResult()
            )
        ),
    )
    monkeypatch.setattr(
        "rpent.cli.policy.load_strategy",
        lambda spec: _CustomDefaultsStrategy() if spec == "custom:strat" else None,
    )
    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="running",
        operator_verdict=None,
        operator=None,
        messages=[],
        emit=lambda event: None,
        bind_toolkit=lambda tk: None,
        unbind_toolkit=lambda tk: None,
    )
    args = Namespace(
        policy_mode="tools",
        context_strategy="native",
        planner="codex",
        codex_sandbox=None,
        explore=False,
        no_am=False,
        verbose=False,
        output_dir=str(tmp_path),
        code_timeout_s=None,
        code_max_calls=None,
        max_turns=None,
        reasoning_effort=None,
        no_images=False,
        model=None,
        base_url=None,
        temperature=None,
        top_p=None,
        max_tokens=None,
        context_window=None,
        claude_code_max_budget_usd=None,
        record_trajectory=False,
        shared_mcp_servers=(),
        planner_timeout_s=None,
        auto_save_recipe=False,
        max_steps=None,
        recipe_tag="demo",
        robot="demo",
        robot_name="demo",
        memory_profile="local",
        memory_dir=None,
        memory_repo=None,
        user_prompt_mode="task",
    )
    claimed = SimpleNamespace(
        number=1,
        request={"policy_mode": "code", "context_strategy": "custom:strat"},
        output_dir=tmp_path / "task_custom",
    )
    error = cli_dashboard._run_dashboard_task(
        args=args,
        robot_spec=robot_spec,  # type: ignore[arg-type]
        state=state,  # type: ignore[arg-type]
        claimed=claimed,  # type: ignore[arg-type]
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error is None
    assert policy_configs[0].max_turns == 17
    assert policy_configs[0].code_timeout_s == 45.0
    assert policy_configs[0].code_max_calls == 9
    assert policy_configs[0].reasoning_effort == "medium"
    assert policy_configs[0].codex_sandbox == "workspace-write"
    assert built_kwargs[-1]["reasoning_effort"] == "medium"
    assert built_kwargs[-1]["codex_sandbox"] == "workspace-write"
    assert built_kwargs[-1]["strategy"].name == "custom_defaults"
    assert solve_kwargs[-1]["max_turns"] == 17
