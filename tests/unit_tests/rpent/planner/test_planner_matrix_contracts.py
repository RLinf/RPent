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

import rpent.planner.context as context_mod
import rpent.planner.context.strategy as strategy_mod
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
from rpent.planner.context.prefix_compaction import PrefixCompactionStrategy
from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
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
    if is_stateless:
        assert resolved.reasoning_effort == "high"
    else:
        assert resolved.reasoning_effort == ("high" if planner == "api" else "none")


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


def test_unified_context_strategy_hierarchy_contract() -> None:
    """All built-in context strategies inherit BaseContextStrategy without legacy aliases."""
    from rpent.planner.base import build_context_planner
    from rpent.planner.context import MessageContext, TurnContext
    from rpent.planner.rollout import RolloutPlanner
    from rpent.planner.stateless.planner import StatelessPlanner

    assert not hasattr(context_mod, "BaseCompactionStrategy")
    assert not hasattr(strategy_mod, "BaseCompactionStrategy")
    assert not hasattr(context_mod, "ContextSource")
    assert not hasattr(strategy_mod, "ContextSource")
    assert not hasattr(BaseContextStrategy, "compact_request")
    assert "prefix_compaction" not in BUILTIN_CONTEXT_STRATEGIES

    prefix = PrefixCompactionStrategy()
    assert isinstance(prefix, BaseContextStrategy)
    assert prefix.context_type is MessageContext
    assert not hasattr(prefix, "compact_request")

    reconstructed = ReconstructedHistoryStrategy()
    assert isinstance(reconstructed, BaseContextStrategy)
    assert reconstructed.context_type is TurnContext
    assert not hasattr(reconstructed, "compact_request")

    # Bidirectional context-type rejection across planners and builders.
    class _DummyBackend:
        pass

    class _DummyClient:
        pass

    with pytest.raises(ValueError, match="TurnContext"):
        StatelessPlanner(_DummyBackend(), strategy=prefix)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="TurnContext"):
        build_context_planner("codex", strategy=prefix, output_dir=".")
    with pytest.raises(ValueError, match="MessageContext"):
        RolloutPlanner(client=_DummyClient(), model="m", context_strategy=reconstructed)
