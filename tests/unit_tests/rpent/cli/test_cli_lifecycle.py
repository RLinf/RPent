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

"""CLI lifecycle invariants: LIFO teardown, error propagation, and SIGTERM."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import TYPE_CHECKING, Literal, NoReturn, Protocol

import pytest

import rpent.cli.main as cli
import rpent.cli.policy as cli_policy
import rpent.cli.runner as cli_runner
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig
from rpent.utils.teardown import CleanupError, GracefulTermination

if TYPE_CHECKING:
    from rpent.evaluation import RunFinalizationContext
    from rpent.robots.robot_spec import RunFinalizer
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.daemon import ProcessDaemon


class _RecordingToolkitProtocol(Protocol):
    """Minimal toolkit surface consumed by CLI lifecycle tests."""

    memory: object | None
    direct_verdict_requested: bool

    def cancel_active_and_wait(self) -> None: ...

    def solved(self) -> bool: ...

    def evaluation_metrics(self, *, success: bool) -> dict[str, object]: ...


class _RecordingSession:
    """Minimal session double wrapping a recording toolkit."""

    def __init__(
        self,
        toolkit: _RecordingToolkitProtocol,
        events: list[str],
        *,
        fail_close: bool = False,
        errors: tuple[CleanupError, ...] = (),
        close_exc: BaseException | None = None,
    ) -> None:
        self.toolkit = toolkit
        self._events = events
        self._fail_close = fail_close
        self._errors = errors
        self._close_exc = close_exc
        self.closed = False

    @property
    def errors(self) -> tuple[CleanupError, ...]:
        return self._errors

    def on_close(self, name: str, fn: Callable[[], None]) -> None:
        del name, fn

    def close(self) -> list[CleanupError]:
        if self.closed:
            return list(self._errors)
        self.closed = True
        self._events.append("session.close")
        if self._close_exc is not None:
            raise self._close_exc
        if self._fail_close:
            err = RuntimeError("close boom")
            self._errors = (*self._errors, CleanupError("toolkit", err))
        return list(self._errors)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        del exc_type, exc, tb
        self.close()
        return False


class _RecordingToolkit:
    """In-memory toolkit double that records lifecycle call order."""

    memory: object | None = None
    direct_verdict_requested: bool = False

    def __init__(
        self,
        events: list[str],
        *,
        fail_drain: bool = False,
        on_metrics: Callable[..., dict[str, object]] | None = None,
    ) -> None:
        self._events = events
        self._fail_drain = fail_drain
        self._on_metrics = on_metrics

    def cancel_active_and_wait(self) -> None:
        self._events.append("toolkit.cancel")
        if self._fail_drain:
            raise RuntimeError("drain boom")

    def solved(self) -> bool:
        self._events.append("toolkit.solved")
        return False

    def evaluation_metrics(self, *, success: bool) -> dict[str, object]:
        self._events.append("toolkit.metrics")
        if self._on_metrics is not None:
            return self._on_metrics(success=success)
        return {}


def _solve_sigterm(**kwargs: object) -> PlannerResult:
    raise GracefulTermination(signal.SIGTERM)


def _solve_boom(**kwargs: object) -> PlannerResult:
    raise ValueError("planner boom")


def _make_robot_spec(
    tmp_path: Path,
    *,
    init_runtime: Callable[..., tuple[list[ProcessDaemon], dict[str, object]]]
    | None = None,
    finalize_run: RunFinalizer | None = None,
    is_real_robot: bool = False,
    supports_exploration: bool = True,
    supports_human_interactive_exploration: bool = False,
) -> RobotSpec:
    def add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
        parser.set_defaults(use_dashboard=use_dashboard)
        parser.add_argument("--explore-sessions", type=int, default=1)
        parser.add_argument("--explore-attempts-per-session", type=int, default=0)
        parser.add_argument("--auto-merge-memory", action="store_true", default=False)

    return RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: "system",
            user=lambda variables: "task",
        ),
        add_cli_args=add_cli_args,
        parse_config=lambda args: RunConfig(
            recipe_tag="task",
            output_dir=tmp_path / "run",
            prompt_vars={},
            task_desc={"task": "demo"},
        ),
        init_runtime=init_runtime or (lambda *a: ([], {})),
        finalize_run=finalize_run,
        is_real_robot=is_real_robot,
        supports_exploration=supports_exploration,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
    )


def _base_argv(tmp_path: Path, *, explore: bool = False) -> list[str]:
    argv = [
        "rpent",
        "--robot",
        "testrobot",
        "--planner",
        "api",
        "--model",
        "test",
        "--memory-profile",
        "local",
        "--memory-dir",
        str(tmp_path / "memory"),
        "--output-dir",
        str(tmp_path / "run"),
    ]
    if explore:
        argv.append("--explore")
    return argv


def _install_cli(
    monkeypatch: pytest.MonkeyPatch,
    spec: RobotSpec,
    *,
    toolkit: _RecordingToolkitProtocol,
    events: list[str] | None = None,
    fail_close: bool = False,
    solve: Callable[..., PlannerResult],
    argv: list[str],
) -> None:
    event_log = events if events is not None else getattr(toolkit, "_events", [])
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(
        cli,
        "open_robot_session",
        lambda *a, **kw: _RecordingSession(toolkit, event_log, fail_close=fail_close),
    )
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=solve,
            effective_system_prompt=lambda p, toolkit=None: p,
        ),
    )
    monkeypatch.setattr(sys, "argv", argv)


def test_planner_policy_stops_tools_and_raises_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify policy cleanup errors propagate after stopping tool calls."""
    closed: list[str] = []

    class _PolicyTools:
        def __init__(self, toolkit: Toolkit, **kwargs: object) -> None:
            self.toolkit = toolkit
            self.kwargs = kwargs

        def stop_calls(self) -> None:
            closed.append("policy.stop_calls")
            raise RuntimeError("policy cleanup failed")

    import rpent.code_policy.toolkit as code_policy_toolkit

    monkeypatch.setattr(code_policy_toolkit, "CodePolicyTools", _PolicyTools)
    monkeypatch.setattr(cli_policy, "code_policy_api_reference", lambda *a, **kw: "api")
    args = argparse.Namespace(
        policy_mode="code",
        context_strategy="default",
        code_timeout_s=10.0,
        code_max_calls=5,
        no_images=False,
    )
    with pytest.raises(RuntimeError, match="policy cleanup failed"):
        with cli_policy.planner_policy(SimpleNamespace(), args, tmp_path, {}):
            pass
    assert closed == ["policy.stop_calls"]


def test_operator_input_closed_when_runtime_init_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify operator input closes when runtime initialization fails."""
    import rpent.tools.human_in_the_loop as hil

    events: list[str] = []

    class _FakeOperator:
        help_text = ""

        def __init__(self, *, interactive: bool) -> None:
            self.interactive = interactive
            events.append("operator.init")

        def __enter__(self) -> _FakeOperator:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> Literal[False]:
            self.close()
            return False

        def close(self) -> None:
            events.append("operator.close")

    def failing_init(*args: object) -> NoReturn:
        events.append("init_runtime")
        raise RuntimeError("runtime startup failed")

    monkeypatch.setattr(hil, "HumanInTheLoopInput", _FakeOperator)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    spec = _make_robot_spec(
        tmp_path,
        init_runtime=failing_init,
        is_real_robot=True,
        supports_human_interactive_exploration=True,
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        solve=lambda **kw: PlannerResult(),
        argv=_base_argv(tmp_path, explore=True),
    )

    with pytest.raises(RuntimeError, match="runtime startup failed"):
        cli.main()
    assert events == ["operator.init", "init_runtime", "operator.close"]


def test_cli_lifo_teardown_order_and_cleanup_error_in_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI tears down resources in LIFO order and records cleanup errors."""
    import rpent.tools.human_in_the_loop as hil

    events: list[str] = []
    finalized: list[RunFinalizationContext] = []

    class _FakeOperator:
        help_text = ""

        def __init__(self, *, interactive: bool) -> None:
            self.interactive = interactive
            events.append("operator.init")

        def __enter__(self) -> _FakeOperator:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> Literal[False]:
            self.close()
            return False

        def bind_verdict(self, handler: Callable[[str], bool] | None) -> None:
            events.append(f"operator.bind:{handler is not None}")

        def close(self) -> None:
            events.append("operator.close")

    class _Daemon:
        name = "env"

        def stop(self) -> None:
            events.append("daemon.stop")
            raise RuntimeError("daemon boom")

    class _Client:
        def close(self) -> None:
            events.append("client.close")

    @contextmanager
    def fake_policy(
        toolkit: Toolkit, *args: object, **kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")

    monkeypatch.setattr(hil, "HumanInTheLoopInput", _FakeOperator)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(cli, "planner_policy", fake_policy)

    spec = _make_robot_spec(
        tmp_path,
        init_runtime=lambda *a: ([_Daemon()], {"sim": _Client()}),
        finalize_run=lambda ctx: finalized.append(ctx) or events.append("finalize"),
        is_real_robot=True,
        supports_human_interactive_exploration=True,
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        solve=lambda **kw: PlannerResult(stop_reason="completed"),
        argv=_base_argv(tmp_path, explore=True),
    )

    assert cli.main() == 1
    assert events == [
        "operator.init",
        "policy.close",
        "toolkit.cancel",
        "toolkit.solved",
        "toolkit.metrics",
        "session.close",
        "client.close",
        "daemon.stop",
        "operator.close",
        "finalize",
    ]
    assert len(finalized) == 1
    assert finalized[0].stop_info["cleanup_complete"] is False
    assert "daemon boom" in finalized[0].agent_error


def test_cli_skips_metrics_when_drain_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify metrics collection is skipped when toolkit drain raises."""
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []
    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events, fail_drain=True),
        solve=lambda **kw: PlannerResult(stop_reason="completed"),
        argv=_base_argv(tmp_path),
    )

    assert cli.main() == 1
    assert "toolkit.cancel" in events
    assert "toolkit.solved" not in events
    assert "toolkit.metrics" not in events
    assert "session.close" in events
    assert finalized[0].stop_info["cleanup_complete"] is False
    assert "drain boom" in finalized[0].agent_error


def test_cli_policy_cleanup_error_marks_cleanup_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify policy exit failures do not hide primary planner errors."""
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []

    @contextmanager
    def failing_policy(
        toolkit: Toolkit, *args: object, **kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")
            raise RuntimeError("policy close boom")

    monkeypatch.setattr(cli, "planner_policy", failing_policy)
    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        solve=_solve_boom,
        argv=_base_argv(tmp_path),
    )

    assert cli.main() == 1
    assert finalized[0].stop_info["cleanup_complete"] is False
    assert "ValueError: planner boom" in finalized[0].agent_error
    assert "RuntimeError: policy close boom" in finalized[0].agent_error


def test_cli_sigterm_unwinds_writes_outputs_and_returns_143(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SIGTERM unwinds resources, writes transcript, and returns 143."""
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []

    class _Daemon:
        name = "sim"

        def stop(self) -> None:
            events.append("daemon.stop")

    @contextmanager
    def fake_policy(
        toolkit: Toolkit, *args: object, **kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")

    monkeypatch.setattr(cli, "planner_policy", fake_policy)
    spec = _make_robot_spec(
        tmp_path,
        init_runtime=lambda *a: ([_Daemon()], {}),
        finalize_run=lambda ctx: finalized.append(ctx) or events.append("finalize"),
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        solve=_solve_sigterm,
        argv=_base_argv(tmp_path),
    )

    rc = cli.main()
    assert rc == 128 + signal.SIGTERM
    assert events == [
        "policy.close",
        "toolkit.cancel",
        "session.close",
        "daemon.stop",
        "finalize",
    ]
    assert len(finalized) == 1
    assert finalized[0].stop_reason == "SIGTERM"
    assert finalized[0].cancelled_reason == "SIGTERM"
    transcript = json.loads((tmp_path / "run" / "transcript_task.json").read_text())
    assert transcript["policy_mode"] == "tools"


@pytest.mark.parametrize("fail_target", ["policy", "close"])
def test_cli_sigterm_not_masked_by_cleanup_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_target: str
) -> None:
    """Verify cleanup exceptions never mask an active SIGTERM outcome."""
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []

    @contextmanager
    def maybe_failing_policy(
        toolkit: Toolkit, *args: object, **kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")
            if fail_target == "policy":
                raise RuntimeError("policy cleanup boom")

    monkeypatch.setattr(cli, "planner_policy", maybe_failing_policy)
    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx) or events.append("finalize"),
    )
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        fail_close=(fail_target == "close"),
        solve=_solve_sigterm,
        argv=_base_argv(tmp_path),
    )

    rc = cli.main()
    assert rc == 128 + signal.SIGTERM
    assert events == ["policy.close", "toolkit.cancel", "session.close", "finalize"]
    assert len(finalized) == 1
    assert finalized[0].stop_reason == "SIGTERM"
    assert finalized[0].cancelled_reason == "SIGTERM"
    assert finalized[0].stop_info["cleanup_complete"] is False
    expected_msg = "policy cleanup boom" if fail_target == "policy" else "close boom"
    assert expected_msg in finalized[0].agent_error


def test_exploration_options_from_args_preserves_raw_attempts() -> None:
    """Verify ExplorationOptions normalizes sessions while keeping raw attempts."""
    non_explore = argparse.Namespace(
        explore=False,
        explore_sessions=4,
        explore_attempts_per_session=-1,
        auto_merge_memory=True,
    )
    opts = cli_runner.ExplorationOptions.from_args(non_explore)
    assert opts == cli_runner.ExplorationOptions(
        explore=False,
        sessions=1,
        attempts_per_session=-1,
        auto_merge_memory=True,
    )

    explore = argparse.Namespace(explore=True, explore_sessions=3)
    explore_opts = cli_runner.ExplorationOptions.from_args(explore)
    assert explore_opts == cli_runner.ExplorationOptions(
        explore=True,
        sessions=3,
        attempts_per_session=0,
        auto_merge_memory=False,
    )


def test_task_run_outcome_record_signal_keeps_first_reason() -> None:
    """Verify TaskRunOutcome.record_signal preserves the earliest stop reason."""
    outcome = cli_runner.TaskRunOutcome()
    outcome.record_signal(signal.SIGTERM)
    outcome.record_signal(signal.SIGINT)
    assert outcome.received_signal == signal.SIGTERM
    assert outcome.cancelled_reason == "SIGTERM"
    assert outcome.stop_reason == "SIGTERM"


def test_merge_exploration_memory_returns_error_text(tmp_path: Path) -> None:
    """Verify merge_exploration_memory returns a diagnostic string on failure."""

    class _FailingMemory:
        def merge_memory(
            self, *, cell_tag: str, run_state_dir: Path, solved: bool
        ) -> str:
            raise RuntimeError(f"merge failed for {cell_tag} ({solved})")

    outcome = cli_runner.TaskRunOutcome(
        memory_manager=_FailingMemory(),
        solved=True,
    )
    run_config = RunConfig(
        recipe_tag="task",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={},
    )
    warning = cli_runner.merge_exploration_memory(
        explore=True,
        auto_merge_memory=True,
        run_config=run_config,
        outcome=outcome,
        stop_outcome={"category": "completed"},
        logger=getLogger(__name__),
    )
    assert warning is not None
    assert "RuntimeError: merge failed for task (True)" in warning


def test_run_bound_session_records_multiple_errors_and_preserves_graceful_termination(
    tmp_path: Path,
) -> None:
    """Verify all session.errors are recorded and GracefulTermination wins."""
    events: list[str] = []
    err1 = CleanupError("provider_a", RuntimeError("boom a"))
    err2 = CleanupError("provider_b", ValueError("boom b"))
    graceful = GracefulTermination(signal.SIGTERM)
    toolkit = _RecordingToolkit(events)
    session = _RecordingSession(
        toolkit,
        events,
        errors=(err1, err2),
        close_exc=graceful,
    )
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )
    outcome = cli_runner.TaskRunOutcome()

    @contextmanager
    def _bind() -> Iterator[None]:
        yield

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        yield toolkit, {}

    def _solve_kb(**kwargs: object) -> PlannerResult:
        raise KeyboardInterrupt("plain ctrl-c")

    interrupt = cli_runner.run_bound_session(
        args=args,
        robot_spec=spec,
        run_config=run_config,
        resolved_policy=resolved_policy,
        session=session,
        planner=SimpleNamespace(solve=_solve_kb),
        session_message="hi",
        outcome=outcome,
        bind_cm=_bind(),
        policy_cm_factory=_policy,
    )

    assert interrupt is graceful
    assert outcome.cleanup_errors == [err1, err2]
    assert outcome.agent_error is not None
    assert "RuntimeError: boom a" in outcome.agent_error
    assert "ValueError: boom b" in outcome.agent_error
    assert outcome.stop_info is not None
    assert outcome.stop_info["cleanup_complete"] is False


def test_run_bound_session_fallback_records_untracked_close_exception(
    tmp_path: Path,
) -> None:
    """Verify an Exception raised directly by session.close() is never lost."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)
    untracked = RuntimeError("direct close failure")
    session = _RecordingSession(toolkit, events, close_exc=untracked)
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )
    outcome = cli_runner.TaskRunOutcome()

    @contextmanager
    def _bind() -> Iterator[None]:
        yield

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        yield toolkit, {}

    interrupt = cli_runner.run_bound_session(
        args=args,
        robot_spec=spec,
        run_config=run_config,
        resolved_policy=resolved_policy,
        session=session,
        planner=SimpleNamespace(solve=lambda **kw: PlannerResult(stop_reason="done")),
        session_message="hi",
        outcome=outcome,
        bind_cm=_bind(),
        policy_cm_factory=_policy,
    )

    assert interrupt is None
    assert outcome.agent_error is not None
    assert "RuntimeError: direct close failure" in outcome.agent_error
    assert outcome.stop_info is not None
    assert outcome.stop_info["cleanup_complete"] is False


def test_collect_toolkit_outcome_calls_solved_once_and_guards_on_task_exception(
    tmp_path: Path,
) -> None:
    """Verify solved() is queried once and crashed tasks skip verdict/recipe."""
    calls: list[str] = []

    class _CountingToolkit:
        direct_verdict_requested = True

        def solved(self) -> bool:
            calls.append("solved")
            return True

        def finalize_direct_verdict(self) -> dict[str, object]:
            calls.append("finalize_direct_verdict")
            return {"operator_finished": True}

        def write_recipe(self, recipe_tag: str) -> str:
            calls.append(f"write_recipe:{recipe_tag}")
            return str(tmp_path / f"{recipe_tag}.jsonl")

        def evaluation_metrics(self, *, success: bool) -> dict[str, object]:
            calls.append(f"metrics:{success}")
            return {"ok": success}

    spec = _make_robot_spec(
        tmp_path,
        supports_exploration=True,
        supports_human_interactive_exploration=True,
        finalize_run=lambda ctx: None,
    )

    ok_outcome = cli_runner.TaskRunOutcome()
    cli_runner.collect_toolkit_outcome(
        _CountingToolkit(),
        ok_outcome,
        robot_spec=spec,
        policy_mode="tools",
        recipe_tag="cell",
    )
    assert calls == [
        "finalize_direct_verdict",
        "solved",
        "write_recipe:cell",
        "metrics:True",
    ]
    assert ok_outcome.solved is True
    assert ok_outcome.environment_success is True
    assert ok_outcome.recipe_path == str(tmp_path / "cell.jsonl")
    assert ok_outcome.environment_metrics == {"ok": True}

    calls.clear()
    crashed_outcome = cli_runner.TaskRunOutcome(task_exception=ValueError("boom"))
    cli_runner.collect_toolkit_outcome(
        _CountingToolkit(),
        crashed_outcome,
        robot_spec=spec,
        policy_mode="tools",
        recipe_tag="cell",
    )
    assert calls == ["solved", "metrics:True"]
    assert crashed_outcome.finish_result is None
    assert crashed_outcome.recipe_path == ""


def test_bind_cli_session_always_drains() -> None:
    """Verify _bind_cli_session unconditionally drains in-flight calls on exit."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)

    with cli._bind_cli_session(toolkit, operator=None, input_queue=None):
        pass
    assert events == ["toolkit.cancel"]

    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with cli._bind_cli_session(toolkit, operator=None, input_queue=None):
            raise RuntimeError("boom")
    assert events == ["toolkit.cancel"]


def test_run_bound_session_policy_system_exit_still_exits_bind_cm(
    tmp_path: Path,
) -> None:
    """Verify SystemExit in policy_cm.__exit__ never skips active_bind.__exit__."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)
    session = _RecordingSession(toolkit, events)
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )
    outcome = cli_runner.TaskRunOutcome()

    @contextmanager
    def _bind() -> Iterator[None]:
        try:
            yield
        finally:
            events.append("bind.exit")

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.exit")
            raise SystemExit(42)

    with pytest.raises(SystemExit) as exc_info:
        cli_runner.run_bound_session(
            args=args,
            robot_spec=spec,
            run_config=run_config,
            resolved_policy=resolved_policy,
            session=session,
            planner=SimpleNamespace(
                solve=lambda **kw: PlannerResult(stop_reason="done")
            ),
            session_message="hi",
            outcome=outcome,
            bind_cm=_bind(),
            policy_cm_factory=_policy,
        )

    assert exc_info.value.code == 42
    assert events == ["policy.exit", "bind.exit", "session.close"]


def test_run_bound_session_graceful_termination_not_overwritten_by_system_exit(
    tmp_path: Path,
) -> None:
    """Verify body GracefulTermination is preserved when session.close raises SystemExit."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)
    session = _RecordingSession(toolkit, events, close_exc=SystemExit(9))
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )
    outcome = cli_runner.TaskRunOutcome()
    graceful = GracefulTermination(signal.SIGTERM)

    @contextmanager
    def _bind() -> Iterator[None]:
        yield

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        yield toolkit, {}

    def _solve(**kwargs: object) -> PlannerResult:
        raise graceful

    interrupt = cli_runner.run_bound_session(
        args=args,
        robot_spec=spec,
        run_config=run_config,
        resolved_policy=resolved_policy,
        session=session,
        planner=SimpleNamespace(solve=_solve),
        session_message="hi",
        outcome=outcome,
        bind_cm=_bind(),
        policy_cm_factory=_policy,
    )

    assert interrupt is graceful
    assert events == ["session.close"]


def test_run_bound_session_system_exit_upgraded_to_graceful_termination(
    tmp_path: Path,
) -> None:
    """Verify unwinding SystemExit upgrades to GracefulTermination raised on close."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)
    graceful = GracefulTermination(signal.SIGTERM)
    session = _RecordingSession(toolkit, events, close_exc=graceful)
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )
    outcome = cli_runner.TaskRunOutcome()

    @contextmanager
    def _bind() -> Iterator[None]:
        yield

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        yield toolkit, {}

    def _solve(**kwargs: object) -> PlannerResult:
        raise SystemExit(7)

    with pytest.raises(GracefulTermination) as exc_info:
        cli_runner.run_bound_session(
            args=args,
            robot_spec=spec,
            run_config=run_config,
            resolved_policy=resolved_policy,
            session=session,
            planner=SimpleNamespace(solve=_solve),
            session_message="hi",
            outcome=outcome,
            bind_cm=_bind(),
            policy_cm_factory=_policy,
        )

    assert exc_info.value is graceful
    assert events == ["session.close"]


def test_run_bound_session_preserves_original_system_exit_and_raises_close_system_exit(
    tmp_path: Path,
) -> None:
    """Verify original SystemExit wins ties and clean body raises close SystemExit."""
    events: list[str] = []
    toolkit = _RecordingToolkit(events)
    spec = _make_robot_spec(tmp_path)
    run_config = RunConfig(
        recipe_tag="task", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    args = argparse.Namespace(
        policy_mode="tools", record_trajectory=False, planner="api"
    )
    resolved_policy = cli_policy.ResolvedPolicyConfig(
        context_strategy="default",
        strategy=None,
        codex_sandbox=None,
    )

    @contextmanager
    def _bind() -> Iterator[None]:
        yield

    @contextmanager
    def _policy() -> Iterator[tuple[object, dict[str, object]]]:
        yield toolkit, {}

    # Body unwinding SystemExit(1) + close SystemExit(2) keeps original SystemExit(1).
    session1 = _RecordingSession(toolkit, events, close_exc=SystemExit(2))

    def _solve_exit1(**kwargs: object) -> PlannerResult:
        raise SystemExit(1)

    with pytest.raises(SystemExit) as exc1:
        cli_runner.run_bound_session(
            args=args,
            robot_spec=spec,
            run_config=run_config,
            resolved_policy=resolved_policy,
            session=session1,
            planner=SimpleNamespace(solve=_solve_exit1),
            session_message="hi",
            outcome=cli_runner.TaskRunOutcome(),
            bind_cm=_bind(),
            policy_cm_factory=_policy,
        )
    assert exc1.value.code == 1

    # Body OK + close SystemExit(3) raises SystemExit(3).
    session2 = _RecordingSession(toolkit, events, close_exc=SystemExit(3))
    with pytest.raises(SystemExit) as exc2:
        cli_runner.run_bound_session(
            args=args,
            robot_spec=spec,
            run_config=run_config,
            resolved_policy=resolved_policy,
            session=session2,
            planner=SimpleNamespace(
                solve=lambda **kw: PlannerResult(stop_reason="done")
            ),
            session_message="hi",
            outcome=cli_runner.TaskRunOutcome(),
            bind_cm=_bind(),
            policy_cm_factory=_policy,
        )
    assert exc2.value.code == 3


def test_cli_keyboard_interrupt_during_prepare_prompt_vars_finalizes_and_returns_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify KeyboardInterrupt before _run_cli_sessions still finalizes and returns 130."""
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []

    def _interrupt_prepare(*args: object) -> dict[str, object]:
        events.append("prepare_prompt_vars")
        raise KeyboardInterrupt("ctrl-c")

    base_spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx) or events.append("finalize"),
    )
    from dataclasses import replace

    spec = replace(base_spec, prepare_prompt_vars=_interrupt_prepare)
    _install_cli(
        monkeypatch,
        spec,
        toolkit=_RecordingToolkit(events),
        solve=lambda **kw: PlannerResult(stop_reason="completed"),
        argv=_base_argv(tmp_path),
    )

    rc = cli.main()
    assert rc == 128 + signal.SIGINT
    assert events == ["prepare_prompt_vars", "finalize"]
    assert len(finalized) == 1
    assert finalized[0].stop_reason == "SIGINT"
    assert finalized[0].cancelled_reason == "SIGINT"
    assert (tmp_path / "run" / "transcript_task.json").exists()


def test_cli_closes_session_when_handoff_to_run_bound_session_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify session.__exit__ runs if accessing session.toolkit raises before handoff."""
    events: list[str] = []

    class _BadToolkitSession:
        closed = False

        @property
        def toolkit(self) -> NoReturn:
            raise RuntimeError("toolkit attr boom")

        def close(self) -> list[CleanupError]:
            self.closed = True
            events.append("session.close")
            return []

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> Literal[False]:
            del exc_type, exc, tb
            self.close()
            return False

    spec = _make_robot_spec(tmp_path)
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(
        cli, "open_robot_session", lambda *a, **kw: _BadToolkitSession()
    )
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=lambda **sk: PlannerResult(),
            effective_system_prompt=lambda p, toolkit=None: p,
        ),
    )
    monkeypatch.setattr(sys, "argv", _base_argv(tmp_path))

    rc = cli.main()
    assert rc == 1
    assert events == ["session.close"]
