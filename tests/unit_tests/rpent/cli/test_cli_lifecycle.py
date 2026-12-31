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
from rpent.utils.teardown import GracefulTermination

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

    def close(self) -> None: ...


class _RecordingToolkit:
    """In-memory toolkit double that records lifecycle call order."""

    memory: object | None = None
    direct_verdict_requested: bool = False

    def __init__(
        self,
        events: list[str],
        *,
        fail_drain: bool = False,
        fail_close: bool = False,
        on_metrics: Callable[..., dict[str, object]] | None = None,
    ) -> None:
        self._events = events
        self._fail_drain = fail_drain
        self._fail_close = fail_close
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

    def close(self) -> None:
        self._events.append("toolkit.close")
        if self._fail_close:
            raise RuntimeError("close boom")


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
    solve: Callable[..., PlannerResult],
    argv: list[str],
) -> None:
    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    monkeypatch.setattr(cli, "get_toolkit", lambda *a, **kw: toolkit)
    monkeypatch.setattr(
        cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            solve=solve,
            effective_system_prompt=lambda p, toolkit=None: p,
        ),
    )
    monkeypatch.setattr(sys, "argv", argv)


def test_planner_policy_closes_tools_and_raises_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify policy cleanup errors propagate after tool closure."""
    closed: list[str] = []

    class _PolicyTools:
        def __init__(self, toolkit: Toolkit, **kwargs: object) -> None:
            self.toolkit = toolkit
            self.kwargs = kwargs

        def close(self) -> None:
            closed.append("policy.close")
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
    assert closed == ["policy.close"]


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
        "toolkit.solved",
        "toolkit.metrics",
        "toolkit.close",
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
    assert "toolkit.close" in events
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
        "toolkit.close",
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
        toolkit=_RecordingToolkit(events, fail_close=(fail_target == "close")),
        solve=_solve_sigterm,
        argv=_base_argv(tmp_path),
    )

    rc = cli.main()
    assert rc == 128 + signal.SIGTERM
    assert events == ["policy.close", "toolkit.cancel", "toolkit.close", "finalize"]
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
