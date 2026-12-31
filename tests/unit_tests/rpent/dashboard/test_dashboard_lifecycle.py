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

"""Dashboard lifecycle invariants: bind_session, teardown, no cycle, and SIGTERM."""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

import rpent.cli.dashboard as dashboard_cli
from rpent.cli.main import _build_argparser
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.session import DashboardSessionController
from rpent.dashboard.state import ClaimedTask, DashboardState
from rpent.evaluation.result import RunFinalizationContext
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig
from rpent.robots.robot_spec import RunFinalizer
from rpent.robots.runtime import Owned, RobotRuntime, ServiceSpec, start_services
from rpent.tools import Toolkit
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.teardown import CleanupError, GracefulTermination

_DASHBOARD_SPEC = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id>",
        "fields": ({"name": "task_id", "kind": "integer", "minimum": 0},),
        "display": "task {task_id}",
        "output_slug": "t{task_id}",
    },
    "runtime_components": ({"name": "env", "scope": "unique"},),
    "primitives": (),
}


def _make_state(tmp_path: Path) -> DashboardState:
    return DashboardState(output_dir=tmp_path, dashboard_spec=_DASHBOARD_SPEC)


def _raise_planner_boom(**_kwargs: object) -> NoReturn:
    raise ValueError("planner boom")


def _raise_toolkit_boom(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError("toolkit boom")


def _raise_sigterm(**_kwargs: object) -> NoReturn:
    raise GracefulTermination(signal.SIGTERM)


def _make_robot_spec(
    tmp_path: Path,
    *,
    init_runtime: (
        Callable[
            [argparse.Namespace, Path, DashboardState, set[str] | None],
            tuple[list[ProcessDaemon], dict[str, object]],
        ]
        | None
    ) = None,
    finalize_run: RunFinalizer | None = None,
    is_real_robot: bool = False,
    supports_exploration: bool = True,
    supports_human_interactive_exploration: bool = False,
) -> RobotSpec:
    def add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
        del use_dashboard
        parser.add_argument("--task-id", type=int, default=0)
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
            output_dir=Path(args.output_dir or tmp_path / "run"),
            prompt_vars={},
            task_desc={"task_id": args.task_id},
        ),
        init_runtime=init_runtime or (lambda *a: ([], {})),
        finalize_run=finalize_run,
        resolve_dashboard=lambda args: _DASHBOARD_SPEC,
        is_real_robot=is_real_robot,
        supports_exploration=supports_exploration,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
    )


def _make_args(
    tmp_path: Path, spec: RobotSpec, *, explore: bool = False
) -> argparse.Namespace:
    parser = _build_argparser()
    spec.add_cli_args(parser, use_dashboard=True)
    argv = [
        "--dashboard",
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
    args = parser.parse_args(argv)
    args.robot_name = spec.name
    return args


class _FakeSession:
    def __init__(
        self,
        toolkit: _FakeToolkit,
        events: list[str],
        *,
        fail_close: bool = False,
    ) -> None:
        self.toolkit = toolkit
        self._events = events
        self._fail_close = fail_close
        self._errors: tuple[CleanupError, ...] = ()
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
        if self._fail_close:
            self._errors = (CleanupError("toolkit", RuntimeError("close boom")),)
        return list(self._errors)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> bool:
        del exc_type, exc, tb
        self.close()
        return False


class _FakeToolkit:
    memory = None
    direct_verdict_requested = False

    def __init__(
        self,
        events: list[str],
        *,
        fail_drain: bool = False,
    ) -> None:
        self._events = events
        self._fail_drain = fail_drain
        self.drain_calls = 0

    def cancel_active_and_wait(self) -> None:
        self.drain_calls += 1
        self._events.append("toolkit.cancel")
        if self._fail_drain:
            raise RuntimeError("drain boom")

    def solved(self) -> bool:
        self._events.append("toolkit.solved")
        return False

    def evaluation_metrics(self, *, success: bool) -> dict[str, object]:
        del success
        self._events.append("toolkit.metrics")
        return {}


class _FakeOperator:
    def __init__(
        self,
        events: list[str],
        *,
        fail_close: bool = False,
    ) -> None:
        self._events = events
        self._fail_close = fail_close

    def snapshot(self) -> None:
        return None

    def close(self) -> None:
        self._events.append("operator.close")
        if self._fail_close:
            raise RuntimeError("operator close boom")


def test_dashboard_does_not_import_cli_main() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rpent.cli.dashboard; assert 'rpent.cli.main' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_state_operator_is_readonly(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    with pytest.raises(AttributeError):
        state.operator = None  # type: ignore[misc]


@pytest.mark.parametrize(
    "fail_op,fail_drain,expected_match",
    [
        (False, False, None),
        (True, False, "operator close boom"),
        (False, True, "drain boom"),
        (True, True, "operator close boom"),
    ],
)
def test_bind_session_detaches_and_drains_once(
    tmp_path: Path,
    fail_op: bool,
    fail_drain: bool,
    expected_match: str | None,
) -> None:
    events: list[str] = []
    state = _make_state(tmp_path)
    toolkit = _FakeToolkit(events, fail_drain=fail_drain)
    operator = _FakeOperator(events, fail_close=fail_op)

    ctx = state.bind_session(toolkit, operator=operator)  # type: ignore[arg-type]
    if expected_match is not None:
        with pytest.raises(RuntimeError, match=expected_match):
            with ctx as bound:
                assert bound is operator
                assert state.operator is operator
    else:
        with ctx as bound:
            assert bound is operator
            assert state.operator is operator

    assert state.operator is None
    assert not state.operator_snapshot()["active"]
    assert toolkit.drain_calls == 1
    assert events == ["operator.close", "toolkit.cancel"]


def test_dashboard_skips_solved_and_metrics_when_bind_exit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    args = _make_args(tmp_path, spec)
    toolkit = _FakeToolkit(events, fail_drain=True)

    def _fake_open_session(*_args: object, **_kwargs: object) -> _FakeSession:
        return _FakeSession(toolkit, events)

    def _fake_build_planner(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            solve=lambda **sk: PlannerResult(stop_reason="completed"),
            effective_system_prompt=lambda p, toolkit=None: p,
        )

    monkeypatch.setattr(dashboard_cli, "open_robot_session", _fake_open_session)
    monkeypatch.setattr(dashboard_cli, "build_planner", _fake_build_planner)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error is not None and "drain boom" in error
    assert toolkit.drain_calls == 1
    assert "toolkit.solved" not in events
    assert "toolkit.metrics" not in events
    assert "session.close" in events
    assert finalized[0].stop_info["cleanup_complete"] is False


def test_dashboard_policy_cleanup_error_preserves_primary_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    @contextmanager
    def failing_policy(
        toolkit: Toolkit, *_args: object, **_kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")
            raise RuntimeError("policy close boom")

    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    args = _make_args(tmp_path, spec)

    def _fake_open_session(*_args: object, **_kwargs: object) -> _FakeSession:
        return _FakeSession(_FakeToolkit(events), events)

    def _fake_build_planner(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            solve=_raise_planner_boom,
            effective_system_prompt=lambda p, toolkit=None: p,
        )

    monkeypatch.setattr(dashboard_cli, "planner_policy", failing_policy)
    monkeypatch.setattr(dashboard_cli, "open_robot_session", _fake_open_session)
    monkeypatch.setattr(dashboard_cli, "build_planner", _fake_build_planner)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error is not None
    assert "ValueError: planner boom" in error
    assert "RuntimeError: policy close boom" in error
    assert finalized[0].stop_info["cleanup_complete"] is False


def test_dashboard_discards_operator_when_toolkit_creation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rpent.tools.human_in_the_loop as hil

    events: list[str] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    def _fake_hil(
        *,
        interactive: bool,
        on_change: Callable[[], None] | None = None,
    ) -> _FakeOperator:
        del interactive, on_change
        return _FakeOperator(events)

    monkeypatch.setattr(hil, "HumanInTheLoopInput", _fake_hil)
    spec = _make_robot_spec(
        tmp_path,
        is_real_robot=True,
        supports_human_interactive_exploration=True,
    )
    args = _make_args(tmp_path, spec, explore=True)
    monkeypatch.setattr(dashboard_cli, "open_robot_session", _raise_toolkit_boom)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error == "RuntimeError: toolkit boom"
    assert events == ["operator.close"]
    assert state.operator is None


def test_dashboard_controller_closes_shared_runtime_lifo(tmp_path: Path) -> None:
    events: list[str] = []
    state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec={
            **_DASHBOARD_SPEC,
            "runtime_components": (
                {"name": "svc1", "scope": "shared"},
                {"name": "svc2", "scope": "shared"},
            ),
        },
    )

    def start_shared() -> RobotRuntime:
        return start_services(
            [
                ServiceSpec(
                    name="svc1",
                    attach=lambda: {
                        "c1": Owned(
                            object(),
                            close=lambda _: events.append("svc1.close"),
                        )
                    },
                ),
                ServiceSpec(
                    name="svc2",
                    attach=lambda: {
                        "c2": Owned(
                            object(),
                            close=lambda _: events.append("svc2.close"),
                        )
                    },
                ),
            ],
            dashboard_events=state,
        )

    def run_task(_claimed: ClaimedTask, _shared: dict[str, object]) -> None:
        events.append("run_task")
        state.request_shutdown()

    state.shared_services_ready()
    state.request_task({"task_id": 1})
    DashboardSessionController(
        state=state,
        start_shared=start_shared,
        run_task=run_task,
    ).run()
    assert events == ["run_task", "svc2.close", "svc1.close"]


def test_dashboard_server_cm_stops_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[str] = []
    server = DashboardServer(state=_make_state(tmp_path))
    monkeypatch.setattr(server, "stop", lambda: stopped.append("stop"))
    with pytest.raises(RuntimeError, match="boom"):
        with server:
            raise RuntimeError("boom")
    assert stopped == ["stop"]


def test_dashboard_session_sigterm_returns_143(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[str] = []
    spec = _make_robot_spec(tmp_path)
    args = _make_args(tmp_path, spec)

    monkeypatch.setattr(DashboardServer, "start", lambda self: "http://127.0.0.1:12345")
    monkeypatch.setattr(
        DashboardServer, "stop", lambda self, timeout=5.0: stopped.append("stop")
    )

    def raise_sigterm(self: DashboardSessionController) -> None:
        raise GracefulTermination(signal.SIGTERM)

    monkeypatch.setattr(DashboardSessionController, "run", raise_sigterm)

    rc = dashboard_cli.run_dashboard_session(
        args, spec, parser=argparse.ArgumentParser()
    )
    assert rc == 128 + signal.SIGTERM
    assert stopped == ["stop"]


def test_dashboard_task_sigterm_not_mislabeled_as_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finalized: list[RunFinalizationContext] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    args = _make_args(tmp_path, spec)
    events: list[str] = []

    def _fake_open_session(*_args: object, **_kwargs: object) -> _FakeSession:
        return _FakeSession(_FakeToolkit(events), events)

    def _fake_build_planner(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            solve=_raise_sigterm,
            effective_system_prompt=lambda p, toolkit=None: p,
        )

    monkeypatch.setattr(dashboard_cli, "open_robot_session", _fake_open_session)
    monkeypatch.setattr(dashboard_cli, "build_planner", _fake_build_planner)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error is None
    assert finalized[0].stop_reason == "SIGTERM"
    assert finalized[0].cancelled_reason == "SIGTERM"
    assert finalized[0].cancelled_reason != "operator"


@pytest.mark.parametrize("fail_target", ["policy", "close"])
def test_dashboard_task_sigterm_not_masked_by_cleanup_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_target: str
) -> None:
    events: list[str] = []
    finalized: list[RunFinalizationContext] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    @contextmanager
    def maybe_failing_policy(
        toolkit: Toolkit, *_args: object, **_kwargs: object
    ) -> Iterator[tuple[Toolkit, dict[str, object]]]:
        try:
            yield toolkit, {}
        finally:
            events.append("policy.close")
            if fail_target == "policy":
                raise RuntimeError("policy cleanup boom")

    spec = _make_robot_spec(
        tmp_path,
        finalize_run=lambda ctx: finalized.append(ctx),
    )
    args = _make_args(tmp_path, spec)

    def _fake_open_session(*_args: object, **_kwargs: object) -> _FakeSession:
        return _FakeSession(
            _FakeToolkit(events), events, fail_close=(fail_target == "close")
        )

    def _fake_build_planner(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            solve=_raise_sigterm,
            effective_system_prompt=lambda p, toolkit=None: p,
        )

    monkeypatch.setattr(dashboard_cli, "planner_policy", maybe_failing_policy)
    monkeypatch.setattr(dashboard_cli, "open_robot_session", _fake_open_session)
    monkeypatch.setattr(dashboard_cli, "build_planner", _fake_build_planner)

    shutdown_calls: list[bool] = []
    orig_request_shutdown = state.request_shutdown
    monkeypatch.setattr(
        state,
        "request_shutdown",
        lambda: shutdown_calls.append(True) or orig_request_shutdown(),
    )

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert shutdown_calls == [True]
    assert state.wait_for_task(0) is None
    assert len(finalized) == 1
    assert finalized[0].stop_reason == "SIGTERM"
    assert finalized[0].cancelled_reason == "SIGTERM"
    assert finalized[0].stop_info["cleanup_complete"] is False
    expected_msg = "policy cleanup boom" if fail_target == "policy" else "close boom"
    assert error is not None
    assert expected_msg in error


def test_dashboard_session_sigterm_during_server_stop_returns_143(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[str] = []
    spec = _make_robot_spec(tmp_path)
    args = _make_args(tmp_path, spec)

    monkeypatch.setattr(DashboardServer, "start", lambda self: "http://127.0.0.1:12345")

    def stop_raises_sigterm(self: DashboardServer, timeout: float = 5.0) -> None:
        del self, timeout
        stopped.append("stop")
        raise GracefulTermination(signal.SIGTERM)

    monkeypatch.setattr(DashboardServer, "stop", stop_raises_sigterm)
    monkeypatch.setattr(DashboardSessionController, "run", lambda self: None)

    rc = dashboard_cli.run_dashboard_session(
        args, spec, parser=argparse.ArgumentParser()
    )
    assert rc == 128 + signal.SIGTERM
    assert stopped == ["stop"]


def test_dashboard_server_stop_normal_and_idempotent(tmp_path: Path) -> None:
    """Verify real DashboardServer.stop() signals shutdown, exits server, and joins."""
    import threading

    state = _make_state(tmp_path)
    shutdown_calls: list[str] = []
    orig_shutdown = state.request_shutdown

    def track_shutdown() -> None:
        shutdown_calls.append("shutdown")
        orig_shutdown()

    state.request_shutdown = track_shutdown  # type: ignore[method-assign]
    server = DashboardServer(state=state)
    fake_uvicorn = SimpleNamespace(should_exit=False)
    entered = threading.Event()
    released = threading.Event()

    def _run() -> None:
        entered.set()
        while not fake_uvicorn.should_exit:
            released.wait(timeout=0.05)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert entered.wait(timeout=2.0)
    server._server = fake_uvicorn  # type: ignore[assignment]
    server._thread = thread

    server.stop(timeout=2.0)
    assert server._stopping.is_set()
    assert fake_uvicorn.should_exit is True
    assert not thread.is_alive()
    assert shutdown_calls == ["shutdown"]

    # Second stop() is a safe no-op even after thread exit.
    server.stop(timeout=2.0)
    assert server._stopping.is_set()
    assert not thread.is_alive()


def test_dashboard_server_stop_shuts_down_server_when_request_shutdown_raises(
    tmp_path: Path,
) -> None:
    """Verify finally block still signals uvicorn exit and joins on shutdown error."""
    import threading

    state = _make_state(tmp_path)

    def _boom() -> None:
        raise RuntimeError("shutdown boom")

    state.request_shutdown = _boom  # type: ignore[method-assign]
    server = DashboardServer(state=state)
    fake_uvicorn = SimpleNamespace(should_exit=False)
    entered = threading.Event()

    def _run() -> None:
        entered.set()
        while not fake_uvicorn.should_exit:
            threading.Event().wait(timeout=0.02)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert entered.wait(timeout=2.0)
    server._server = fake_uvicorn  # type: ignore[assignment]
    server._thread = thread

    with pytest.raises(RuntimeError, match="shutdown boom"):
        server.stop(timeout=2.0)

    assert server._stopping.is_set()
    assert fake_uvicorn.should_exit is True
    assert not thread.is_alive()


def test_dashboard_server_ensure_not_stopping_and_abort_start(tmp_path: Path) -> None:
    """Verify _ensure_not_stopping() and _abort_start() enforce stopped state directly."""
    import threading

    server = DashboardServer(state=_make_state(tmp_path))
    server._ensure_not_stopping()

    fake_uvicorn = SimpleNamespace(should_exit=False)
    entered = threading.Event()

    def _run() -> None:
        entered.set()
        while not fake_uvicorn.should_exit:
            threading.Event().wait(timeout=0.02)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert entered.wait(timeout=2.0)

    server._abort_start(fake_uvicorn, thread)  # type: ignore[arg-type]
    assert server._stopping.is_set()
    assert fake_uvicorn.should_exit is True
    assert not thread.is_alive()

    with pytest.raises(RuntimeError, match="stopped before start"):
        server._ensure_not_stopping()


def test_dashboard_closes_session_and_operator_when_handoff_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pre-run_bound_session failure closes both session and operator."""
    import rpent.tools.human_in_the_loop as hil

    events: list[str] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    class _BadToolkitSession:
        @property
        def toolkit(self) -> NoReturn:
            raise RuntimeError("toolkit attr boom")

        def close(self) -> list[CleanupError]:
            events.append("session.close")
            return []

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: object,
        ) -> bool:
            del exc_type, exc, tb
            self.close()
            return False

    def _fake_hil(
        *,
        interactive: bool,
        on_change: Callable[[], None] | None = None,
    ) -> _FakeOperator:
        del interactive, on_change
        return _FakeOperator(events)

    monkeypatch.setattr(hil, "HumanInTheLoopInput", _fake_hil)
    monkeypatch.setattr(
        dashboard_cli, "open_robot_session", lambda *a, **kw: _BadToolkitSession()
    )
    spec = _make_robot_spec(
        tmp_path,
        is_real_robot=True,
        supports_human_interactive_exploration=True,
    )
    args = _make_args(tmp_path, spec, explore=True)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error == "RuntimeError: toolkit attr boom"
    assert events == ["session.close", "operator.close"]
    assert state.operator is None


def test_bind_dashboard_session_defers_operator_exploration_until_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_bind_dashboard_session must not mutate operator_exploration before bind_session enters."""
    events: list[str] = []
    state = _make_state(tmp_path)
    toolkit = _FakeToolkit(events)
    observed: dict[str, bool] = {}

    @contextmanager
    def _failing_bind_session(
        _toolkit: object, *, operator: object = None
    ) -> Iterator[None]:
        del operator
        observed["during_enter"] = state.operator_exploration
        raise RuntimeError("bind enter boom")
        yield  # pragma: no cover

    monkeypatch.setattr(state, "bind_session", _failing_bind_session)
    with pytest.raises(RuntimeError, match="bind enter boom"):
        with dashboard_cli._bind_dashboard_session(
            state,
            toolkit,  # type: ignore[arg-type]
            operator=None,
            operator_exploration=True,
        ):
            raise AssertionError("should not enter body")

    assert observed["during_enter"] is False
    assert state.operator_exploration is False


def test_dashboard_pre_handoff_operator_close_failure_does_not_mask_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """operator.close() raising Exception during pre-handoff cleanup must not mask primary error."""
    import rpent.tools.human_in_the_loop as hil

    events: list[str] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"task_id": 1})
    claimed = state.wait_for_task(0)
    assert claimed is not None

    class _BadToolkitSession:
        @property
        def toolkit(self) -> NoReturn:
            raise RuntimeError("toolkit attr boom")

        def close(self) -> list[CleanupError]:
            events.append("session.close")
            return []

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: object,
        ) -> bool:
            del exc_type, exc, tb
            self.close()
            return False

    def _fake_hil(
        *,
        interactive: bool,
        on_change: Callable[[], None] | None = None,
    ) -> _FakeOperator:
        del interactive, on_change
        return _FakeOperator(events, fail_close=True)

    monkeypatch.setattr(hil, "HumanInTheLoopInput", _fake_hil)
    monkeypatch.setattr(
        dashboard_cli, "open_robot_session", lambda *a, **kw: _BadToolkitSession()
    )
    spec = _make_robot_spec(
        tmp_path,
        is_real_robot=True,
        supports_human_interactive_exploration=True,
    )
    args = _make_args(tmp_path, spec, explore=True)

    error = dashboard_cli._run_dashboard_task(
        args=args,
        robot_spec=spec,
        state=state,
        claimed=claimed,
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert error == "RuntimeError: toolkit attr boom"
    assert events == ["session.close", "operator.close"]
    assert state.operator is None
