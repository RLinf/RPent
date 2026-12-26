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

"""Cross-planner registry, CLI, policy matrix, and stop-reason contract tests."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import pytest

from rpent.cli.check_llm import _parser as build_check_llm_parser
from rpent.code_policy import POLICY_MODES
from rpent.planner.base import (
    CODEX_SANDBOX_CHOICES,
    CONTEXT_PLANNERS,
    REASONING_EFFORTS,
    build_planner,
)
from rpent.planner.check import (
    ACP_PLANNERS,
    CHECK_PLANNERS,
    DEFAULT_TIMEOUT_S,
    EXTERNALLY_CONFIGURED_PLANNERS,
)
from rpent.planner.context.strategy import (
    BUILTIN_CONTEXT_STRATEGIES,
    BaseContextStrategy,
    load_strategy,
)
from rpent.planner.stop import (
    _INCOMPLETE_DELIVERY_REASONS,
    CLEAR_ERROR_REASONS,
    ERROR_DETAIL_REASONS,
    NO_NEW_SESSION_REASONS,
    STOP_CATEGORIES,
    STOP_REASON_CATEGORIES,
    build_stop_info,
    normalize_stop_info,
)

ALL_CLI_PLANNERS = (*CHECK_PLANNERS, "flash")


def _option_choices(parser, option_string: str) -> tuple[str, ...]:
    action = next(act for act in parser._actions if option_string in act.option_strings)
    assert action.choices is not None
    return tuple(action.choices)


def _policy_args(**overrides: object) -> Namespace:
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


def _dummy_robot(
    *,
    supports_no_am: bool = True,
    supports_human_interactive_exploration: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        name="dummy",
        supports_no_am=supports_no_am,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
    )


def test_planner_registry_check_defaults_and_strategies_stay_aligned() -> None:
    """Shared planner tuples, check timeouts, check-llm CLI, and strategies agree."""
    assert len(CHECK_PLANNERS) == len(set(CHECK_PLANNERS))
    assert CHECK_PLANNERS == ("api", *EXTERNALLY_CONFIGURED_PLANNERS)
    assert set(ACP_PLANNERS) <= set(EXTERNALLY_CONFIGURED_PLANNERS)
    assert set(CONTEXT_PLANNERS) <= set(CHECK_PLANNERS)

    assert set(DEFAULT_TIMEOUT_S) == set(CHECK_PLANNERS)
    assert all(timeout > 0 for timeout in DEFAULT_TIMEOUT_S.values())

    check_parser = build_check_llm_parser()
    assert _option_choices(check_parser, "--planner") == CHECK_PLANNERS

    assert "default" in BUILTIN_CONTEXT_STRATEGIES
    for strategy_name in BUILTIN_CONTEXT_STRATEGIES:
        loaded = load_strategy(strategy_name)
        if strategy_name == "default":
            assert loaded is None
        else:
            assert isinstance(loaded, BaseContextStrategy)
            assert loaded.name == strategy_name

    assert set(POLICY_MODES) == {"tools", "code"}
    assert "none" in REASONING_EFFORTS and "high" in REASONING_EFFORTS
    assert {"read-only", "full-access"} <= set(CODEX_SANDBOX_CHOICES)


def test_stop_reason_tables_map_to_known_categories_and_build_valid_info() -> None:
    """Every registered stop reason belongs to STOP_CATEGORIES with consistent helpers."""
    assert STOP_REASON_CATEGORIES
    for reason, category in STOP_REASON_CATEGORIES.items():
        assert category in STOP_CATEGORIES, (
            f"stop reason {reason!r} maps to unknown category {category!r}"
        )
        info = build_stop_info(reason=reason)
        assert info["reason"] == reason
        assert info["category"] == category
        if reason == "execution_state_unknown":
            assert info["execution_certain"] is False

    for reason_set in (
        ERROR_DETAIL_REASONS,
        NO_NEW_SESSION_REASONS,
        CLEAR_ERROR_REASONS,
        _INCOMPLETE_DELIVERY_REASONS,
    ):
        missing = set(reason_set) - set(STOP_REASON_CATEGORIES)
        assert not missing, f"unregistered stop reasons in stop.py: {sorted(missing)}"

    unknown = normalize_stop_info(None, reason="brand_new_unmapped_reason")
    assert unknown["reason"] == "brand_new_unmapped_reason"
    assert unknown["category"] == "unknown"


def test_main_cli_choices_and_build_planner_rejection_match_registries(
    tmp_path,
) -> None:
    """Main CLI parser choices stay aligned with planner, strategy, and policy registries."""
    from rpent.cli.main import _build_argparser
    from rpent.dashboard.events import NullDashboardEventSink

    parser = _build_argparser()
    assert _option_choices(parser, "--planner") == ALL_CLI_PLANNERS
    assert _option_choices(parser, "--context-strategy") == BUILTIN_CONTEXT_STRATEGIES
    assert _option_choices(parser, "--policy-mode") == POLICY_MODES
    assert _option_choices(parser, "--reasoning-effort") == REASONING_EFFORTS
    assert _option_choices(parser, "--codex-sandbox") == CODEX_SANDBOX_CHOICES

    with pytest.raises(ValueError, match="unknown planner_type"):
        build_planner(
            "nonexistent_planner",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            dashboard_events=NullDashboardEventSink(),
        )


@pytest.mark.parametrize("planner", ALL_CLI_PLANNERS)
@pytest.mark.parametrize("policy_mode", POLICY_MODES)
@pytest.mark.parametrize("context_strategy", BUILTIN_CONTEXT_STRATEGIES)
def test_policy_resolution_matrix_across_all_planners_modes_and_strategies(
    planner: str,
    policy_mode: str,
    context_strategy: str,
) -> None:
    """Every (planner, policy_mode, context_strategy) cell matches RPent's contract."""
    from rpent.cli.policy import resolve_policy_options

    args = _policy_args(
        planner=planner,
        policy_mode=policy_mode,
        context_strategy=context_strategy,
    )
    robot = _dummy_robot()

    is_stateless = context_strategy != "default"
    should_reject = (
        (planner == "flash" and policy_mode == "code")
        or (is_stateless and policy_mode != "code")
        or (is_stateless and planner not in CONTEXT_PLANNERS)
    )
    if should_reject:
        with pytest.raises(ValueError):
            resolve_policy_options(args, robot)
        return

    resolved = resolve_policy_options(args, robot)
    assert resolved.context_strategy == context_strategy
    assert resolved.uses_stateless_loop is is_stateless
    if planner == "codex":
        assert resolved.codex_sandbox == (
            "read-only" if is_stateless else "full-access"
        )
    else:
        assert resolved.codex_sandbox is None
    expected_reasoning_effort = {
        ("default", "api"): "high",
        ("default", "codex"): "none",
        ("default", "claude_code"): "none",
        ("default", "gemini_cli"): "none",
        ("default", "opencode"): "none",
        ("default", "flash"): "none",
        ("reconstructed_history", "api"): "high",
        ("reconstructed_history", "codex"): "high",
        ("prefix_compaction", "api"): "high",
        ("prefix_compaction", "codex"): "none",
    }
    assert (
        resolved.reasoning_effort
        == expected_reasoning_effort[(context_strategy, planner)]
    )


@pytest.mark.parametrize("planner", ALL_CLI_PLANNERS)
def test_context_window_override_gating_across_all_planners(planner: str) -> None:
    """--context-window is allowed for api and stateless codex, and rejected elsewhere."""
    from rpent.cli.policy import resolve_policy_options

    robot = _dummy_robot()
    default_args = _policy_args(
        planner=planner,
        policy_mode="tools",
        context_strategy="default",
        context_window=128000,
    )
    if planner == "api":
        assert resolve_policy_options(default_args, robot).context_strategy == "default"
    else:
        with pytest.raises(ValueError, match="--context-window"):
            resolve_policy_options(default_args, robot)

    if planner in CONTEXT_PLANNERS:
        stateless_args = _policy_args(
            planner=planner,
            policy_mode="code",
            context_strategy="reconstructed_history",
            context_window=128000,
        )
        assert resolve_policy_options(stateless_args, robot).uses_stateless_loop is True


@pytest.mark.parametrize(
    "strategy_name",
    ("prefix_compaction", "reconstructed_history"),
)
def test_builtin_strategies_load_and_bind_to_stateless_and_rollout_planners(
    strategy_name: str,
    tmp_path,
) -> None:
    """Both built-in non-default strategies execute turns on both StatelessPlanner and RolloutPlanner."""
    import asyncio

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.rollout.planner import RolloutPlanner
    from rpent.planner.stateless._types import BackendTurnResult
    from rpent.planner.stateless.planner import StatelessPlanner
    from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
    from rpent.tools.base import ToolResult, tool
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path)
    strategy = load_strategy(strategy_name)
    assert isinstance(strategy, BaseContextStrategy)
    assert strategy.name == strategy_name

    class _RobotKit(Toolkit):
        _capture_observations = False

        def __init__(self) -> None:
            super().__init__(dashboard_events=NullDashboardEventSink(), memory=None)
            self.add_tool(self.finish)

        def _register_common_tools(self) -> None:
            return

        @tool
        def finish(self, status: str = "done", summary: str = "ok") -> ToolResult:
            """Finish the task."""
            return ToolResult(
                data={"_finish": True, "status": status, "summary": summary}
            )

    class _SingleTurnStatelessBackend:
        transport_name = "dummy"
        submission_tool_name = "python"
        model_name = "dummy-model"

        def __init__(self) -> None:
            self.requests_seen: list[object] = []

        def extra_stats(self) -> dict[str, object]:
            return {}

        def adapt_system_prompt(self, system_prompt: str) -> str:
            return system_prompt

        def attach_capture(self, env_state: object, conversation_id: str) -> None:
            return None

        async def submit_turn(
            self, *, request: object, tools: object, timeout_s: float | None = None
        ) -> BackendTurnResult:
            self.requests_seen.append(request)
            code = "robo.finish(status='done', summary='stateless ok')"
            tools._submit_python({"code": code})  # type: ignore[attr-defined]
            return BackendTurnResult(code=code, requests=1)

        def cancel(self) -> None:
            return None

        async def aclose(self) -> None:
            return None

    class _FakeStream:
        def __init__(self, chunks: list[object]) -> None:
            self._chunks = chunks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        def __aiter__(self):
            return self._iterate()

        async def _iterate(self):
            for chunk in self._chunks:
                yield chunk

    class _SingleTurnOpenAIClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def with_options(self, *, max_retries: int = 0):
            return self

        async def _create(self, **kwargs: object) -> _FakeStream:
            self.calls.append(dict(kwargs))
            chunk = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="Done.", reasoning_content=None, tool_calls=None
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )
            return _FakeStream([chunk])

    backend = _SingleTurnStatelessBackend()
    stateless = StatelessPlanner(backend, strategy=strategy)
    assert stateless.strategy is strategy
    policy_tools = StatelessCodePolicyTools(
        _RobotKit(),
        output_dir=tmp_path / strategy_name,
        timeout_s=10.0,
        max_calls=4,
        include_images=False,
    )
    try:
        s_res = stateless.solve(
            system_prompt="Rules.",
            user_message="Finish task.",
            toolkit=policy_tools,
            max_turns=2,
        )
    finally:
        policy_tools.close()
    assert s_res.stop_reason == "finish"
    assert len(backend.requests_seen) == 1

    rollout_client = _SingleTurnOpenAIClient()
    rollout = RolloutPlanner(
        client=rollout_client,
        model="dummy-model",
        context_strategy=strategy,
    )
    assert rollout.strategy is strategy
    r_res = asyncio.run(
        rollout.asolve(
            system_prompt="Rules.",
            user_message="Finish task.",
            toolkit=_RobotKit(),
            max_turns=2,
        )
    )
    assert r_res.stop_reason == "planner_completed"
    assert len(rollout_client.calls) == 1


def test_build_context_planner_and_policy_agree_on_codex_prefix_compaction_reasoning_effort(
    tmp_path,
) -> None:
    """build_context_planner and resolve_policy_options agree on codex+prefix_compaction effort."""
    from rpent.cli.policy import resolve_policy_options
    from rpent.planner.base import build_context_planner

    resolved = resolve_policy_options(
        _policy_args(
            planner="codex",
            policy_mode="code",
            context_strategy="prefix_compaction",
        ),
        _dummy_robot(),
    )
    planner = build_context_planner(
        "codex",
        context_strategy="prefix_compaction",
        output_dir=tmp_path,
    )
    assert resolved.reasoning_effort == "none"
    assert planner.backend.reasoning_effort == "none"  # type: ignore[attr-defined]
