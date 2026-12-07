# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for stateless CLI wiring, policy setup, and prompt assembly."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli import main as cli_main
from rpent.cli.policy import build_model_overrides, configure_policy, planner_policy
from rpent.cli.stateless import apply_stateless_cli_defaults, validate_stateless_args
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import build_planner, resolve_model
from rpent.planner.capabilities import (
    ModelRequestOverrides,
    should_omit_reasoning_effort,
)
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RunConfig
from rpent.session import EnvState
from rpent.stateless import (
    ApiStatelessBackend,
    CodexStatelessBackend,
    StatelessCodeLoop,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


def test_stateless_cli_defaults_and_overrides():
    parser = cli_main._build_argparser()
    argv = ["--planner", "stateless"]
    early, _ = parser.parse_known_args(argv)
    apply_stateless_cli_defaults(parser, early, argv)
    args = parser.parse_args(argv)

    assert args.planner == "stateless"
    assert args.policy_mode == "code"
    assert args.stateless_backend == "codex"
    assert args.max_cells == 120
    assert args.code_timeout_s == 600.0
    assert args.code_max_calls == 32
    assert args.max_input_tokens == 300_000
    assert args.reasoning_effort == "high"
    assert args.code_explanation is None
    assert args.planner_turn_retries == 3
    assert args.planner_capacity_retries is None
    assert args.planner_turn_retry_backoff_s == 30.0
    assert args.planner_turn_retry_max_backoff_s == 240.0
    assert args.planner_wall_timeout_s is None
    assert args.codex_stream_max_retries == 0
    validate_stateless_args(args)

    # Explicit overrides win over stateless defaults.
    parser2 = cli_main._build_argparser()
    argv2 = [
        "--planner",
        "stateless",
        "--stateless-backend",
        "api",
        "--model",
        "openai-chat:Qwen3.5-27B-student",
        "--max-cells",
        "25",
        "--code-timeout-s",
        "180",
        "--code-max-calls",
        "16",
        "--max-input-tokens",
        "120000",
        "--reasoning-effort",
        "low",
        "--code-explanation",
        "--stateless-tool-choice",
        "auto",
        "--planner-turn-retries",
        "5",
        "--planner-capacity-retries",
        "7",
        "--planner-turn-retry-backoff-s",
        "12.5",
        "--planner-turn-retry-max-backoff-s",
        "180",
        "--planner-wall-timeout-s",
        "3500",
        "--model-settings",
        '{"temperature": 0.7, "omit_reasoning_effort": true}',
    ]
    early2, _ = parser2.parse_known_args(argv2)
    apply_stateless_cli_defaults(parser2, early2, argv2)
    args2 = parser2.parse_args(argv2)

    assert args2.policy_mode == "code"
    assert args2.stateless_backend == "api"
    assert args2.max_cells == 25
    assert args2.code_timeout_s == 180.0
    assert args2.code_max_calls == 16
    assert args2.max_input_tokens == 120_000
    assert args2.reasoning_effort == "low"
    assert args2.code_explanation is True
    assert args2.stateless_tool_choice == "auto"
    assert args2.planner_turn_retries == 5
    assert args2.planner_capacity_retries == 7
    assert args2.planner_turn_retry_backoff_s == 12.5
    assert args2.planner_turn_retry_max_backoff_s == 180.0
    assert args2.planner_wall_timeout_s == 3500.0
    validate_stateless_args(args2, argv=argv2)
    overrides = build_model_overrides(args2)
    assert overrides is not None
    assert overrides.temperature == 0.7
    assert overrides.omit_reasoning_effort is True

    # Explicit --no-code-explanation overrides the non-Qwen stateless default.
    parser3 = cli_main._build_argparser()
    argv3 = ["--planner", "stateless", "--no-code-explanation"]
    early3, _ = parser3.parse_known_args(argv3)
    apply_stateless_cli_defaults(parser3, early3, argv3)
    args3 = parser3.parse_args(argv3)
    assert args3.code_explanation is False


def test_resolve_code_explanation_matches_lento_model_defaults(tmp_path: Path):
    from rpent.cli.stateless import resolve_code_explanation

    # Non-Qwen stateless models (including default gpt-6-astra) default to True.
    assert resolve_code_explanation(None, planner="stateless") is True
    assert (
        resolve_code_explanation(
            None, planner="stateless", backend="codex", model="gpt-6-astra"
        )
        is True
    )
    # Qwen models default to False (student role in lento).
    assert (
        resolve_code_explanation(
            None,
            planner="stateless",
            backend="api",
            model="openai-chat:Qwen3.5-27B-student",
        )
        is False
    )
    # Explicit CLI overrides win for both model families.
    assert (
        resolve_code_explanation(
            False, planner="stateless", backend="codex", model="gpt-6-astra"
        )
        is False
    )
    assert (
        resolve_code_explanation(
            True,
            planner="stateless",
            backend="api",
            model="openai-chat:Qwen3.5-27B-student",
        )
        is True
    )
    # Non-stateless planners keep False by default.
    assert resolve_code_explanation(None, planner="api", model="gpt-6-astra") is False

    base_cfg = RunConfig(
        recipe_tag="demo",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={"task": "demo"},
    )
    default_codex_cfg = configure_policy(
        base_cfg,
        Namespace(
            planner="stateless",
            policy_mode="code",
            no_am=True,
            stateless_backend="codex",
            model=None,
            code_explanation=None,
        ),
    )
    assert default_codex_cfg.prompt_vars["code_explanation"] is True

    disabled_codex_cfg = configure_policy(
        base_cfg,
        Namespace(
            planner="stateless",
            policy_mode="code",
            no_am=True,
            stateless_backend="codex",
            model="gpt-6-astra",
            code_explanation=False,
        ),
    )
    assert disabled_codex_cfg.prompt_vars["code_explanation"] is False

    default_qwen_cfg = configure_policy(
        base_cfg,
        Namespace(
            planner="stateless",
            policy_mode="code",
            no_am=True,
            stateless_backend="api",
            model="openai-chat:Qwen3-VL-32B",
            code_explanation=None,
        ),
    )
    assert default_qwen_cfg.prompt_vars["code_explanation"] is False


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (
            ["--planner", "stateless", "--policy-mode", "tools"],
            "implies and requires --policy-mode code",
        ),
        (
            ["--planner", "stateless", "--explore"],
            "cannot be used with --explore",
        ),
        (
            ["--planner", "stateless", "--base-url", "http://127.0.0.1:8000/v1"],
            "requires --stateless-backend api",
        ),
        (
            ["--planner", "codex", "--model-settings", '{"temperature": 0.5}'],
            "--model-settings applies to",
        ),
        (
            ["--planner", "stateless", "--max-cells", "0"],
            "--max-cells must be greater than 0",
        ),
        (
            ["--planner", "stateless", "--stateless-backend", "api"],
            "--model is required",
        ),
        (
            ["--planner", "stateless", "--stateless-tool-choice", "auto"],
            "--stateless-tool-choice requires --stateless-backend api",
        ),
        (
            ["--planner", "codex", "--max-cells", "10"],
            "--max-cells requires --planner stateless",
        ),
        (
            ["--planner", "api", "--stateless-backend", "api"],
            "--stateless-backend requires --planner stateless",
        ),
        (
            ["--planner", "stateless", "--planner-turn-retries", "-1"],
            "--planner-turn-retries must be >= 0",
        ),
        (
            ["--planner", "stateless", "--planner-capacity-retries", "-1"],
            "--planner-capacity-retries must be >= 0",
        ),
        (
            ["--planner", "codex", "--planner-capacity-retries", "2"],
            "--planner-capacity-retries requires --planner stateless",
        ),
        (
            ["--planner", "stateless", "--planner-turn-retry-backoff-s", "-1"],
            "--planner-turn-retry-backoff-s must be a finite number >= 0",
        ),
        (
            ["--planner", "stateless", "--planner-turn-retry-backoff-s", "nan"],
            "--planner-turn-retry-backoff-s must be a finite number >= 0",
        ),
        (
            ["--planner", "codex", "--planner-turn-retries", "2"],
            "--planner-turn-retries requires --planner stateless",
        ),
        (
            ["--planner", "api", "--planner-turn-retry-backoff-s", "5"],
            "--planner-turn-retry-backoff-s requires --planner stateless",
        ),
        (
            ["--planner", "stateless", "--planner-turn-retry-max-backoff-s", "-1"],
            "--planner-turn-retry-max-backoff-s must be a finite number >= 0",
        ),
        (
            ["--planner", "codex", "--planner-turn-retry-max-backoff-s", "120"],
            "--planner-turn-retry-max-backoff-s requires --planner stateless",
        ),
        (
            ["--planner", "stateless", "--planner-wall-timeout-s", "0"],
            "--planner-wall-timeout-s must be a finite number > 0",
        ),
        (
            ["--planner", "stateless", "--planner-wall-timeout-s", "nan"],
            "--planner-wall-timeout-s must be a finite number > 0",
        ),
        (
            ["--planner", "codex", "--planner-wall-timeout-s", "3600"],
            "--planner-wall-timeout-s requires --planner stateless",
        ),
        (
            ["--planner", "stateless", "--codex-stream-max-retries", "-2"],
            "--codex-stream-max-retries must be >= -1",
        ),
        (
            [
                "--planner",
                "stateless",
                "--stateless-backend",
                "api",
                "--model",
                "openai-chat:demo",
                "--codex-stream-max-retries",
                "1",
            ],
            "--codex-stream-max-retries requires --stateless-backend codex",
        ),
        (
            ["--planner", "codex", "--codex-stream-max-retries", "0"],
            "--codex-stream-max-retries requires --planner stateless",
        ),
    ],
)
def test_stateless_cli_validation_rejects_invalid_combinations(
    argv: list[str], match: str
):
    parser = cli_main._build_argparser()
    early, _ = parser.parse_known_args(argv)
    apply_stateless_cli_defaults(parser, early, argv)
    args = parser.parse_args(argv)
    with pytest.raises(ValueError, match=match):
        validate_stateless_args(args, argv=argv)


def test_stateless_cli_help_works_with_and_without_planner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    for argv in (["rpent", "--help"], ["rpent", "--planner", "stateless", "--help"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            cli_main.main()
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--stateless-backend" in out
        assert "--max-cells" in out
        assert "--max-input-tokens" in out
        assert "--code-explanation" in out
        assert "--planner-turn-retries" in out
        assert "--planner-capacity-retries" in out
        assert "--planner-turn-retry-backoff-s" in out
        assert "--planner-turn-retry-max-backoff-s" in out
        assert "--planner-wall-timeout-s" in out
        assert "--codex-stream-max-retries" in out


def test_configure_policy_planner_policy_and_prompt_bundle_for_stateless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _DemoToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(tmp_path / "state"),
                memory=None,
            )
            self.add_tools(
                (self.observe, self.move_pose, self.data_state, self.data_read)
            )

        @tool(readonly=True)
        def observe(self) -> ToolResult:
            """Host-only observe."""
            return ToolResult(data={"state": {}})

        @tool
        def move_pose(self, xyz: list[float]) -> ToolResult:
            """Move to xyz."""
            return ToolResult(data={})

        @tool(readonly=True)
        def data_state(self) -> ToolResult:
            """Read cached state."""
            return ToolResult(data={})

        @tool(readonly=True)
        def data_read(self, ref: str) -> ToolResult:
            """Read array by ref."""
            return ToolResult(data={})

    args = Namespace(
        planner="stateless",
        policy_mode="code",
        no_am=True,
        code_timeout_s=600.0,
        code_max_calls=32,
        max_cells=120,
        no_images=False,
        code_explanation=True,
    )
    run_cfg = RunConfig(
        recipe_tag="demo",
        output_dir=tmp_path,
        prompt_vars={"code_api": "lento"},
        task_desc={"task": "demo"},
        use_memory=True,
    )
    configured = configure_policy(run_cfg, args)
    assert configured.use_memory is False
    assert configured.prompt_vars["policy_mode"] == "code"
    assert configured.prompt_vars["planner"] == "stateless"
    assert configured.prompt_vars["code_explanation"] is True
    assert configured.prompt_vars["code_api"] == "lento"

    seen_vars: dict[str, object] = {}

    def fake_code_system(variables):
        seen_vars.update(variables or {})
        return "ROBOT_SPECIFIC_LENTO_GUIDANCE"

    bundle = PromptBundle(
        system=lambda _: "Direct tools.",
        user=lambda _: "Run.",
        code_system=fake_code_system,
    )

    tk = _DemoToolkit()
    with planner_policy(tk, args, tmp_path, configured.prompt_vars) as (
        policy,
        policy_vars,
    ):
        assert {t.name for t in policy.robot_tools()} == {"finish", "move_pose"}
        assert {t.name for t in policy.data_tools()} == {"data_state", "data_read"}
        rendered = bundle.render("system", variables=policy_vars)
        assert "accepted=true" in rendered
        assert "ROBOT_SPECIFIC_LENTO_GUIDANCE" in rendered
        assert "### robo.move_pose(**arguments)" in rendered
        assert "### data.state()" in rendered
        assert "### data.read(ref)" in rendered
        assert "robo.observe" not in rendered
        assert "Action explanation" in rendered
        assert '"max_cells": 120' in rendered
        assert seen_vars["code_api"] == "lento"
        assert seen_vars["code_explanation"] is True

    # Non-stateless code policy keeps data_* tools in robot_tools (Minor 1).
    non_stateless_args = Namespace(
        planner="api",
        policy_mode="code",
        no_am=True,
        code_timeout_s=120.0,
        code_max_calls=100,
        no_images=False,
    )
    with planner_policy(tk, non_stateless_args, tmp_path / "std", {}) as (
        std_policy,
        _,
    ):
        assert std_policy.data_tools() == ()
        assert {"data_state", "data_read"}.issubset(
            {t.name for t in std_policy.robot_tools()}
        )

    # resolve_model resolves stateless+codex default model (Minor 2).
    monkeypatch.delenv("CODEX_MODEL", raising=False)
    assert resolve_model("stateless", None, stateless_backend="codex") == "gpt-6-astra"
    assert resolve_model("stateless", None, stateless_backend="api") is None
    assert (
        should_omit_reasoning_effort(
            "high",
            ModelRequestOverrides(
                extra_body={"chat_template_kwargs": {"enable_thinking": False}}
            ),
        )
        is True
    )


def test_build_planner_constructs_stateless_codex_and_api_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)
    codex_planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo",
        model="gpt-6-astra",
        reasoning_effort="high",
        stateless_backend="codex",
        max_cells=50,
        max_input_tokens=200_000,
        turn_retries=5,
        capacity_fast_retries=7,
        turn_retry_backoff_s=12.5,
        turn_retry_max_backoff_s=180.0,
        wall_timeout_s=3500.0,
        codex_stream_max_retries=2,
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(codex_planner, StatelessCodeLoop)
    assert isinstance(codex_planner.backend, CodexStatelessBackend)
    assert codex_planner.max_cells == 50
    assert codex_planner.max_input_tokens == 200_000
    assert codex_planner.turn_retries == 5
    assert codex_planner.capacity_fast_retries == 7
    assert codex_planner.turn_retry_backoff_s == 12.5
    assert codex_planner.turn_retry_max_backoff_s == 180.0
    assert codex_planner.wall_timeout_s == 3500.0
    assert codex_planner.backend.stream_max_retries == 2
    assert codex_planner.backend.request_max_retries == 2
    assert codex_planner.backend.model == "gpt-6-astra"
    assert codex_planner.backend.reasoning_effort == "high"
    codex_planner.backend.close()

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    api_planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo",
        model="openai-chat:Qwen3.5-27B-student",
        base_url="http://127.0.0.1:33680/v1",
        reasoning_effort="none",
        stateless_backend="api",
        max_cells=40,
        max_input_tokens=150_000,
        stateless_tool_choice="auto",
        turn_retries=0,
        turn_retry_backoff_s=0.0,
        model_overrides=build_model_overrides(
            SimpleNamespace(model_settings=json.dumps({"temperature": 0.7}))
        ),
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(api_planner, StatelessCodeLoop)
    assert isinstance(api_planner.backend, ApiStatelessBackend)
    assert api_planner.max_cells == 40
    assert api_planner.turn_retries == 0
    assert api_planner.turn_retry_backoff_s == 0.0
    assert api_planner.backend.tool_choice == "auto"
    assert api_planner.backend.model_overrides is not None
    assert api_planner.backend.model_overrides.temperature == 0.7
    assert api_planner.full_feedback_layout is None
    api_planner.backend.close()

    from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT

    layout_planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="demo",
        model="gpt-6-astra",
        stateless_backend="codex",
        dashboard_events=NullDashboardEventSink(),
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
    )
    assert isinstance(layout_planner, StatelessCodeLoop)
    assert layout_planner.full_feedback_layout == FULL_FEEDBACK_LAYOUT
    layout_planner.backend.close()


def test_stateless_cli_observer_tuning_flags_and_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    parser = cli_main._build_argparser()
    argv = [
        "--planner",
        "stateless",
        "--stateless-backend",
        "api",
        "--model",
        "openai-chat:Qwen3.8-27B-coder",
        "--base-url",
        "http://127.0.0.1:18000/v1",
        "--async-observer",
        "--observer-model",
        "Qwen3.8-27B-observer",
        "--observer-mid-act",
        "--observer-mid-act-poll-interval-s",
        "1.5",
        "--observer-mid-act-min-steps",
        "1",
        "--observer-mid-act-confirm-count",
        "1",
        "--observer-planning-poll-interval-s",
        "1.5",
    ]
    early, _ = parser.parse_known_args(argv)
    apply_stateless_cli_defaults(parser, early, argv)
    args = parser.parse_args(argv)
    validate_stateless_args(args, argv=argv)

    planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="franka",
        model=args.model,
        base_url=args.base_url,
        stateless_backend="api",
        dashboard_events=NullDashboardEventSink(),
        async_observer=args.async_observer,
        observer_model=args.observer_model,
        observer_mid_act=args.observer_mid_act,
        observer_mid_act_poll_interval_s=args.observer_mid_act_poll_interval_s,
        observer_mid_act_min_steps=args.observer_mid_act_min_steps,
        observer_mid_act_confirm_count=args.observer_mid_act_confirm_count,
        observer_planning_poll_interval_s=args.observer_planning_poll_interval_s,
    )
    try:
        obs_cfg = planner.async_observer.config
        assert obs_cfg.enable_mid_act_observer is True
        assert obs_cfg.mid_act_poll_interval_s == 1.5
        assert obs_cfg.mid_act_min_steps == 1
        assert obs_cfg.mid_act_confirm_count == 1
        assert obs_cfg.planning_poll_interval_s == 1.5
    finally:
        if planner.async_observer is not None:
            planner.async_observer.close()
        planner.backend.close()

    # Invalid bounds raise clear ValueError.
    for bad_argv in (
        ["--planner", "stateless", "--observer-mid-act-poll-interval-s", "-0.1"],
        ["--planner", "stateless", "--observer-planning-poll-interval-s", "-1"],
        ["--planner", "stateless", "--observer-mid-act-min-steps", "0"],
        ["--planner", "stateless", "--observer-mid-act-confirm-count", "0"],
        ["--planner", "api", "--observer-mid-act-poll-interval-s", "1.5"],
    ):
        p2 = cli_main._build_argparser()
        e2, _ = p2.parse_known_args(bad_argv)
        apply_stateless_cli_defaults(p2, e2, bad_argv)
        a2 = p2.parse_args(bad_argv)
        with pytest.raises(ValueError):
            validate_stateless_args(a2, argv=bad_argv)
