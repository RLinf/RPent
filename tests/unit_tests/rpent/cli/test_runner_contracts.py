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

"""Contract tests for the shared CLI and Dashboard task runner."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.cli import dashboard, runner
from rpent.cli import main as cli
from rpent.cli.policy import ResolvedPolicyConfig
from rpent.dashboard.state import DashboardState
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_dashboard_module_has_no_import_cycle_with_main() -> None:
    """``rpent/cli/dashboard.py`` does not import ``rpent.cli.main``."""
    source = (REPO_ROOT / "rpent" / "cli" / "dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "rpent.cli.main":
            pytest.fail("rpent/cli/dashboard.py must not import rpent.cli.main")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "rpent.cli.main":
                    pytest.fail("rpent/cli/dashboard.py must not import rpent.cli.main")


def test_write_transcript_overwrites_atomically_and_includes_error(
    tmp_path: Path,
) -> None:
    """Reusing an output directory overwrites valid JSON instead of appending."""
    args = argparse.Namespace(model="openai:gpt-5.4", policy_mode="tools")
    policy = ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )

    first = runner.write_transcript(
        output_dir=tmp_path,
        recipe_tag="cell",
        task_desc={"suite": "demo"},
        args=args,
        resolved_policy=policy,
        elapsed_s=1.2,
        finish_result=None,
        agent_error="RuntimeError: first failure",
        environment_success=False,
        stats={"tool_calls": 1},
        messages=[{"role": "assistant", "content": "first"}],
    )
    second = runner.write_transcript(
        output_dir=tmp_path,
        recipe_tag="cell",
        task_desc={"suite": "demo"},
        args=args,
        resolved_policy=policy,
        elapsed_s=2.4,
        finish_result={"status": "success"},
        agent_error="RuntimeError: second failure",
        environment_success=True,
        stats={"tool_calls": 2},
        messages=[{"role": "assistant", "content": "second"}],
    )

    assert first == second
    payload = json.loads(second.read_text(encoding="utf-8"))
    assert payload["error"] == "RuntimeError: second failure"
    assert payload["environment_success"] is True
    assert payload["stats"] == {"tool_calls": 2}
    assert payload["messages"] == [{"role": "assistant", "content": "second"}]


def test_stop_daemons_reverses_order_and_continues_after_error() -> None:
    """Owned daemons always stop in reverse startup order even when one raises."""
    stopped: list[str] = []
    errors: list[str] = []

    class _Daemon:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def stop(self) -> None:
            stopped.append(self.name)
            if self.fail:
                raise RuntimeError(f"{self.name} failed")

    runner.stop_daemons(
        [_Daemon("first"), _Daemon("second", fail=True), _Daemon("third")],
        on_error=lambda exc: errors.append(str(exc)),
    )

    assert stopped == ["third", "second", "first"]
    assert errors == ["second failed"]

    # Without on_error, stop_daemons still stops every earlier daemon before re-raising.
    stopped.clear()
    with pytest.raises(RuntimeError, match="third failed"):
        runner.stop_daemons(
            [
                _Daemon("first"),
                _Daemon("second", fail=True),
                _Daemon("third", fail=True),
            ]
        )
    assert stopped == ["third", "second", "first"]


@pytest.mark.parametrize("fail_on_prepare", [True, False])
def test_cli_stops_daemons_in_reverse_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on_prepare: bool
) -> None:
    """CLI tears down owned daemons in reverse startup order on hook or run exit."""
    stopped: list[str] = []

    class _Daemon:
        def __init__(self, name: str, *, fail_stop: bool = False) -> None:
            self.name = name
            self.fail_stop = fail_stop

        def stop(self) -> None:
            stopped.append(self.name)
            if self.fail_stop:
                raise OSError(f"{self.name} stop failed")

    class _Toolkit:
        memory = None
        direct_verdict_requested = False

        def close(self) -> None:
            pass

    spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=lambda parser, use_dashboard: None,
        parse_config=lambda args: RunConfig(
            recipe_tag="cell",
            output_dir=tmp_path / "run",
            prompt_vars={},
            task_desc={},
            use_memory=False,
        ),
        init_runtime=lambda *args: (
            [_Daemon("env"), _Daemon("vla", fail_stop=fail_on_prepare)],
            {},
        ),
        prepare_prompt_vars=(
            (lambda *args: (_ for _ in ()).throw(RuntimeError("hook failed")))
            if fail_on_prepare
            else None
        ),
    )

    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
    monkeypatch.setattr(
        runner,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=lambda **skw: PlannerResult(finish_result={"status": "success"})
        ),
    )
    monkeypatch.setattr(runner, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "api",
            "--model",
            "test",
            "--memory-profile",
            "local",
            "--output-dir",
            str(tmp_path / "run"),
        ],
    )

    if fail_on_prepare:
        with pytest.raises(RuntimeError, match="hook failed"):
            cli.main()
    else:
        assert cli.main() == 0
    assert stopped == ["vla", "env"]


@pytest.mark.parametrize("entrypoint", ["cli", "dashboard"])
@pytest.mark.parametrize("fail_finalize", [False, True])
def test_cli_and_dashboard_share_finalization_order_and_transcript_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    fail_finalize: bool,
) -> None:
    """Both CLI and Dashboard run ``finalize_run`` before ``merge_memory`` and write ``error``."""
    events: list[str] = []
    seen_session_vars: list[tuple[int, int]] = []

    class _Memory:
        def merge_memory(self, **kwargs: Any) -> dict[str, int]:
            del kwargs
            events.append("merge_memory")
            return {"merged": 1}

    class _Toolkit:
        memory = _Memory()
        direct_verdict_requested = False

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return True

        def write_recipe(self, recipe_tag: str) -> str | None:
            del recipe_tag
            return None

        def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
            del success
            return {}

        def close(self) -> None:
            pass

    def _finalize(ctx: Any) -> Path:
        del ctx
        events.append("finalize_run")
        if fail_finalize:
            raise OSError("disk full")
        return tmp_path / "run" / "result.json"

    def _system_prompt(variables: dict[str, Any]) -> str:
        seen_session_vars.append(
            (variables["session_number"], variables["session_max"])
        )
        return "system"

    spec = RobotSpec(
        name="libero",
        prompts=PromptBundle(system=_system_prompt, user=lambda variables: "task"),
        add_cli_args=lambda parser, use_dashboard: (
            parser.add_argument("--explore-sessions", type=int, default=2),
            parser.add_argument("--auto-merge-memory", action="store_true"),
        )[0],
        parse_config=lambda args: RunConfig(
            recipe_tag="cell",
            output_dir=Path(args.output_dir),
            prompt_vars={},
            task_desc={"suite": "demo"},
            use_memory=False,
        ),
        init_runtime=lambda *args: ([], {}),
        finalize_run=_finalize,
        supports_exploration=True,
    )

    def _solve(**kwargs: Any) -> PlannerResult:
        del kwargs
        return PlannerResult(
            finish_result={"status": "success"},
            stop_reason="finish",
            error=None,
        )

    monkeypatch.setattr(
        runner,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=_solve,
            effective_system_prompt=lambda p, toolkit=None: p,
        ),
    )
    monkeypatch.setattr(runner, "get_toolkit", lambda *a, **kw: _Toolkit())

    argv = [
        "--robot",
        "libero",
        "--planner",
        "api",
        "--model",
        "test",
        "--memory-profile",
        "local",
        "--memory-dir",
        str(tmp_path / "memory"),
        "--explore",
        "--auto-merge-memory",
        "--output-dir",
        str(tmp_path / "run"),
    ]
    if entrypoint == "cli":
        monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
        monkeypatch.setattr(cli, "enumerate_robots", lambda: ("libero",))
        monkeypatch.setattr(sys, "argv", ["rpent", *argv])
        exit_code = cli.main()
        assert exit_code == (1 if fail_finalize else 0)
    else:
        args = cli._build_argparser().parse_args(
            [
                "--robot",
                "libero",
                "--planner",
                "api",
                "--model",
                "test",
                "--memory-profile",
                "local",
                "--memory-dir",
                str(tmp_path / "memory"),
                "--explore",
                "--output-dir",
                str(tmp_path / "run"),
            ]
        )
        args.explore_sessions = 2
        args.auto_merge_memory = True
        state = DashboardState(
            output_dir=tmp_path,
            dashboard_spec={
                "task": {
                    "command": "/task",
                    "usage": "/task",
                    "fields": (),
                    "display": "task",
                    "output_slug": "task",
                },
                "runtime_components": (),
                "primitives": (),
            },
        )
        state.shared_services_ready()
        claimed = SimpleNamespace(
            number=1,
            request={},
            output_dir=tmp_path / "run",
        )
        task_error = dashboard._run_dashboard_task(
            args=args,
            robot_spec=spec,
            state=state,
            claimed=claimed,
            shared_runtime_kwargs={},
            unique_components=set(),
            session_root=tmp_path,
        )
        if fail_finalize:
            assert task_error and "result finalization failed" in task_error
        else:
            assert task_error is None

    assert seen_session_vars == [(1, 2)]
    assert events == (
        ["finalize_run"] if fail_finalize else ["finalize_run", "merge_memory"]
    )
    transcript = json.loads(
        (tmp_path / "run" / "transcript_cell.json").read_text(encoding="utf-8")
    )
    assert "error" in transcript
    assert transcript["error"] is None


def test_dashboard_continuation_preserves_initial_user_message_and_toolkit_verdict_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dashboard exploration handoffs include the original operator instruction."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.session import EnvState
    from rpent.tools import Toolkit

    base_toolkit = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path / "base_toolkit"),
        memory=None,
    )
    assert base_toolkit.direct_verdict_requested is False
    with pytest.raises(NotImplementedError, match="finalize_direct_verdict"):
        base_toolkit.finalize_direct_verdict()

    seen_user_messages: list[str] = []
    call_count = 0

    class _Toolkit:
        memory = None
        direct_verdict_requested = False

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return call_count >= 2

        def write_recipe(self, recipe_tag: str) -> str | None:
            del recipe_tag
            return None

        def close(self) -> None:
            pass

    def _solve(*, user_message: str, **kwargs: Any) -> PlannerResult:
        nonlocal call_count
        del kwargs
        call_count += 1
        seen_user_messages.append(user_message)
        return PlannerResult(
            finish_result={"status": "success" if call_count >= 2 else "failure"},
            stop_reason="finish",
        )

    spec = RobotSpec(
        name="dual_franka",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "Pick up the blue cup and place it on the tray.",
        ),
        add_cli_args=lambda parser, use_dashboard: None,
        parse_config=lambda args: RunConfig(
            recipe_tag="cell",
            output_dir=Path(args.output_dir),
            prompt_vars={},
            task_desc={"task": "cup"},
            use_memory=False,
        ),
        init_runtime=lambda *args: ([], {}),
        is_real_robot=True,
        supports_exploration=True,
        supports_human_interactive_exploration=True,
    )

    monkeypatch.setattr(
        runner,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=_solve,
            effective_system_prompt=lambda p, toolkit=None: p,
        ),
    )
    monkeypatch.setattr(runner, "get_toolkit", lambda *a, **kw: _Toolkit())

    args = cli._build_argparser().parse_args(
        [
            "--robot",
            "dual_franka",
            "--planner",
            "api",
            "--model",
            "test",
            "--memory-profile",
            "local",
            "--memory-dir",
            str(tmp_path / "memory"),
            "--explore",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    args.explore_sessions = 2
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec={
            "task": {
                "command": "/task",
                "usage": "/task",
                "fields": (),
                "display": "task",
                "output_slug": "task",
            },
            "runtime_components": (),
            "primitives": (),
        },
    )
    state.shared_services_ready()
    claimed = SimpleNamespace(
        number=1,
        request={},
        output_dir=tmp_path / "run",
    )

    task_error = dashboard._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert task_error is None
    assert len(seen_user_messages) == 2
    assert seen_user_messages[0].strip() == (
        "Pick up the blue cup and place it on the tray."
    )
    assert (
        "Original operator task instruction:\n"
        "Pick up the blue cup and place it on the tray."
    ) in seen_user_messages[1]
