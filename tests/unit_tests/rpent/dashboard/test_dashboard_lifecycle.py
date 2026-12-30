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

"""LifecycleScope, signal guard, and fast SSE shutdown tests for Dashboard."""

from __future__ import annotations

import argparse
import http.client
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.cli import dashboard as dashboard_cli
from rpent.cli.main import _build_argparser
from rpent.components.env.client import BaseEnvClient
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.session import DashboardSessionController, DashboardTaskCancelled
from rpent.dashboard.spec import DashboardSpec
from rpent.dashboard.state import ClaimedTask, DashboardState
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RunConfig
from rpent.session import EnvState
from rpent.utils.lifecycle import CleanupError

DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <seed>",
        "fields": ({"name": "seed", "kind": "integer", "minimum": 0},),
        "display": "seed {seed}",
        "output_slug": "s{seed}",
    },
    "runtime_components": (),
    "primitives": (),
}


class _RecordingDaemon:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self._events = events
        self._error = error

    def stop(self) -> None:
        self._events.append(f"daemon:{self.name}.stop")
        if self._error is not None:
            raise self._error


class _RecordingClient:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        error: Exception | None = None,
    ) -> None:
        self._name = name
        self._events = events
        self._error = error

    def close(self) -> None:
        self._events.append(f"client:{self._name}.close")
        if self._error is not None:
            raise self._error


class _RecordingEnvClient(BaseEnvClient):
    def __init__(self, name: str, events: list[str]) -> None:
        self._name = name
        self._events = events

    def close_transport(self) -> None:
        self._events.append(f"env:{self._name}.close_transport")

    def close(self) -> None:
        self._events.append(f"env:{self._name}.close_FORBIDDEN")
        raise AssertionError("BaseEnvClient.close() must never be called on teardown")


def _make_state(tmp_path: Path) -> DashboardState:
    return DashboardState(output_dir=tmp_path, dashboard_spec=DASHBOARD_SPEC)


def _make_claimed(tmp_path: Path, number: int = 1) -> ClaimedTask:
    return ClaimedTask(
        number=number,
        request={"seed": 1},
        output_dir=tmp_path / f"task_{number}",
    )


def _make_args(
    *,
    robot_name: str = "demo_robot",
    explore: bool = False,
    output_dir: Path | None = None,
) -> argparse.Namespace:
    argv = ["--dashboard", "--planner", "api", "--model", "test"]
    if explore:
        argv.append("--explore")
    if output_dir is not None:
        argv.extend(["--output-dir", str(output_dir)])
    args = _build_argparser().parse_args(argv)
    args.robot_name = robot_name
    args.memory_profile = "local"
    args.auto_merge_memory = False
    args.explore_sessions = 1
    args.explore_attempts_per_session = 1
    return args


def _make_robot_spec(
    tmp_path: Path,
    *,
    init_runtime: Any = None,
    finalize_run: Any = None,
    supports_exploration: bool = True,
    is_real_robot: bool = False,
    supports_human_interactive_exploration: bool = False,
    resolve_dashboard: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        name="demo_robot",
        is_real_robot=is_real_robot,
        supports_exploration=supports_exploration,
        supports_human_interactive_exploration=supports_human_interactive_exploration,
        supports_no_am=False,
        memory_repo_id=None,
        prepare_memory=None,
        prepare_prompt_vars=None,
        resolve_dashboard=resolve_dashboard or (lambda _args: DASHBOARD_SPEC),
        finalize_run=finalize_run,
        parse_config=lambda a: RunConfig(
            recipe_tag="demo",
            output_dir=Path(a.output_dir),
            prompt_vars={},
            task_desc={"robot": "demo_robot"},
            use_memory=False,
        ),
        init_runtime=init_runtime or (lambda *args, **kwargs: ([], {})),
        prompts=PromptBundle(
            system=lambda _v: "system",
            user=lambda _v: "user",
        ),
    )


def test_dashboard_server_stop_unblocks_active_sse_and_is_idempotent(
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path)
    server = DashboardServer(host="127.0.0.1", port=0, state=state)
    url = server.start()
    host_port = url.removeprefix("http://")
    host, port_str = host_port.split(":")
    port = int(port_str)

    connected = threading.Event()
    sse_done = threading.Event()
    first_chunk: list[bytes] = []
    errors: list[BaseException] = []

    def consume_sse() -> None:
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        try:
            conn.request("GET", "/api/session/stream")
            resp = conn.getresponse()
            assert resp.status == 200
            line = resp.readline()
            first_chunk.append(line)
            connected.set()
            # Drain until server closes the SSE stream on stop().
            while resp.readline():
                pass
        except BaseException as exc:
            errors.append(exc)
        finally:
            conn.close()
            sse_done.set()

    client_thread = threading.Thread(target=consume_sse, daemon=True)
    client_thread.start()
    assert connected.wait(timeout=5.0), "SSE client did not receive initial snapshot"
    assert first_chunk and first_chunk[0].startswith(b"data: ")

    t0 = time.monotonic()
    server.stop(timeout=2.0)
    elapsed = time.monotonic() - t0

    assert elapsed < 2.0, f"stop() took too long ({elapsed:.2f}s); SSE likely hung"
    assert server._thread is not None and not server._thread.is_alive()
    assert sse_done.wait(timeout=2.0)
    assert not errors
    # Calling stop() again must be a safe no-op.
    server.stop(timeout=1.0)


@pytest.mark.parametrize("interrupt", [False, True])
def test_dashboard_session_teardown_order_on_normal_exit_and_keyboard_interrupt(
    tmp_path: Path,
    interrupt: bool,
) -> None:
    events: list[str] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"seed": 1})

    def start_shared() -> tuple[list[Any], dict[str, Any]]:
        daemons = [
            _RecordingDaemon("first", events),
            _RecordingDaemon("second", events),
        ]
        runtime_kwargs = {
            "env": _RecordingEnvClient("shared_env", events),
            "helper": _RecordingClient("helper", events),
        }
        return daemons, runtime_kwargs

    def run_task(_claimed: ClaimedTask, _shared: dict[str, Any]) -> None:
        if interrupt:
            raise KeyboardInterrupt
        state.request_shutdown()
        return None

    controller = DashboardSessionController(
        state=state,
        start_shared=start_shared,
        run_task=run_task,
    )

    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            controller.run()
    else:
        controller.run()

    assert events == [
        "client:helper.close",
        "env:shared_env.close_transport",
        "daemon:second.stop",
        "daemon:first.stop",
    ]


def test_dashboard_task_bind_toolkit_failure_still_closes_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    finalized: list[Any] = []

    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def solved(self) -> bool:
            return False

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            return {"success": success}

        def close(self) -> None:
            events.append("toolkit.close")

    class _BindFailingState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator = None

        def emit(self, _event: Any) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            raise RuntimeError("bind boom")

        def unbind_toolkit(self, _toolkit: Any) -> None:
            events.append("unbind_toolkit")

    robot_spec = _make_robot_spec(
        tmp_path,
        finalize_run=finalized.append,
        supports_exploration=False,
    )
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())

    error = dashboard_cli._run_dashboard_task(
        args=_make_args(),
        robot_spec=robot_spec,
        state=_BindFailingState(),  # type: ignore[arg-type]
        claimed=_make_claimed(tmp_path),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert "bind boom" in (error or "")
    assert "toolkit.close" in events
    assert len(finalized) == 1
    assert "bind boom" in (finalized[0].agent_error or "")


def test_dashboard_task_unbind_failure_still_collects_metrics_and_closes_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    finalized: list[Any] = []

    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def solved(self) -> bool:
            events.append("toolkit.solved")
            return True

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            events.append(f"toolkit.evaluation_metrics:{success}")
            return {"score": 7}

        def close(self) -> None:
            events.append("toolkit.close")

    class _UnbindFailingState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator = None

        def emit(self, _event: Any) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            events.append("bind_toolkit")

        def unbind_toolkit(self, _toolkit: Any) -> None:
            events.append("unbind_toolkit")
            raise RuntimeError("unbind boom")

    robot_spec = _make_robot_spec(
        tmp_path,
        finalize_run=finalized.append,
        supports_exploration=False,
    )
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=lambda **kwargs: PlannerResult(finish_result={"status": "success"}),
        ),
    )

    error = dashboard_cli._run_dashboard_task(
        args=_make_args(),
        robot_spec=robot_spec,
        state=_UnbindFailingState(),  # type: ignore[arg-type]
        claimed=_make_claimed(tmp_path),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert "unbind boom" in (error or "")
    assert events == [
        "bind_toolkit",
        "unbind_toolkit",
        "toolkit.solved",
        "toolkit.evaluation_metrics:True",
        "toolkit.close",
    ]
    assert len(finalized) == 1
    assert finalized[0].environment_success is True
    assert finalized[0].environment_metrics == {"score": 7}
    assert finalized[0].stop_info["cleanup_complete"] is False


def test_dashboard_task_keyboard_interrupt_cancels_task_in_controller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finalized: list[Any] = []
    state = _make_state(tmp_path)
    state.shared_services_ready()
    state.request_task({"seed": 1})

    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return False

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            pass

    def _interrupt_solve(**_kwargs: Any) -> PlannerResult:
        raise KeyboardInterrupt

    robot_spec = _make_robot_spec(
        tmp_path,
        finalize_run=finalized.append,
        supports_exploration=False,
    )
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=_interrupt_solve,
        ),
    )

    controller = DashboardSessionController(
        state=state,
        start_shared=lambda: ([], {}),
        run_task=lambda claimed, shared: dashboard_cli._run_dashboard_task(
            args=_make_args(),
            robot_spec=robot_spec,
            state=state,
            claimed=claimed,
            shared_runtime_kwargs=shared,
            unique_components=set(),
            session_root=tmp_path,
        ),
    )
    controller.run()

    assert len(finalized) == 1
    assert finalized[0].cancelled_reason == "operator"
    assert state.snapshot()["state"] == "cancelled"


def test_dashboard_task_keyboard_interrupt_raises_cancelled_for_fake_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def solved(self) -> bool:
            return False

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            pass

    class _NoFlagState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator = None

        def emit(self, _event: Any) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            pass

        def unbind_toolkit(self, _toolkit: Any) -> None:
            pass

        def request_shutdown(self) -> None:
            # Deliberately leave task_finalization_cancelled=False.
            pass

    robot_spec = _make_robot_spec(tmp_path)
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
        ),
    )

    with pytest.raises(DashboardTaskCancelled, match="operator"):
        dashboard_cli._run_dashboard_task(
            args=_make_args(),
            robot_spec=robot_spec,
            state=_NoFlagState(),  # type: ignore[arg-type]
            claimed=_make_claimed(tmp_path),
            shared_runtime_kwargs={},
            unique_components=set(),
            session_root=tmp_path,
        )


def test_dashboard_task_operator_close_failure_still_tears_down_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    finalized: list[Any] = []

    class _Toolkit:
        memory = None
        direct_verdict_requested = False

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def solved(self) -> bool:
            return False

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            events.append("toolkit.close")

    class _FailingOperator:
        def close(self) -> None:
            events.append("operator.close")
            raise RuntimeError("operator close boom")

    class _State:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator: Any = None
        operator_exploration = False

        def emit(self, _event: Any) -> None:
            pass

        def operator_changed(self) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            pass

        def unbind_toolkit(self, _toolkit: Any) -> None:
            # Leave self.operator attached so task_scope runs operator.close.
            pass

    state = _State()
    robot_spec = _make_robot_spec(
        tmp_path,
        is_real_robot=True,
        supports_exploration=True,
        supports_human_interactive_exploration=True,
        init_runtime=lambda *a, **kw: (
            [_RecordingDaemon("env", events)],
            {"helper": _RecordingClient("helper", events)},
        ),
        finalize_run=finalized.append,
    )
    from rpent.tools import human_in_the_loop as hitl

    monkeypatch.setattr(hitl, "HumanInTheLoopInput", lambda **_kw: _FailingOperator())
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=lambda **kwargs: PlannerResult(finish_result={"status": "success"}),
        ),
    )

    error = dashboard_cli._run_dashboard_task(
        args=_make_args(),
        robot_spec=robot_spec,
        state=state,  # type: ignore[arg-type]
        claimed=_make_claimed(tmp_path),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert state.operator is None
    assert "operator close boom" in (error or "")
    assert events == [
        "toolkit.close",
        "operator.close",
        "client:helper.close",
        "daemon:env.stop",
    ]
    assert len(finalized) == 1
    assert finalized[0].stop_info["cleanup_complete"] is False


def test_dashboard_session_sigterm_wakes_fatal_wait_and_stops_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
        dashboard_cli._raise_sigterm(signal.SIGTERM)

    stopped = threading.Event()
    stop_calls = 0

    def fake_start(self: DashboardServer) -> str:
        return "http://127.0.0.1:12345"

    def fake_stop(self: DashboardServer, timeout: float = 5.0) -> None:
        nonlocal stop_calls
        stop_calls += 1
        stopped.set()

    def failing_shared(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("shared startup failed")

    waiting_started = threading.Event()
    original_error = dashboard_cli.logger.error

    def signaling_error(msg: str, *args: Any, **kwargs: Any) -> None:
        original_error(msg, *args, **kwargs)
        if "Dashboard Session is fatal" in msg:
            waiting_started.set()

    def send_sigterm() -> None:
        if waiting_started.wait(timeout=5.0):
            # Give the main thread a moment to enter Event().wait().
            time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

    previous_handler = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(DashboardServer, "start", fake_start)
    monkeypatch.setattr(DashboardServer, "stop", fake_stop)
    monkeypatch.setattr(dashboard_cli.logger, "error", signaling_error)

    killer = threading.Thread(target=send_sigterm, daemon=True)
    killer.start()
    rc = dashboard_cli.run_dashboard_session(
        _make_args(output_dir=tmp_path / "run"),
        _make_robot_spec(tmp_path, init_runtime=failing_shared),  # type: ignore[arg-type]
        parser=argparse.ArgumentParser(),
    )
    killer.join(timeout=2.0)

    assert rc == 1
    assert stopped.is_set()
    assert stop_calls == 1
    assert signal.getsignal(signal.SIGTERM) is previous_handler


def test_dashboard_server_start_fails_fast_on_early_exit_and_after_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    state = _make_state(tmp_path)
    stopped_server = DashboardServer(host="127.0.0.1", port=0, state=state)
    stopped_server.stop(timeout=1.0)
    with pytest.raises(RuntimeError, match="stopped before start"):
        stopped_server.start()
    assert stopped_server._thread is None

    def immediate_exit(self: uvicorn.Server) -> None:
        return None

    monkeypatch.setattr(uvicorn.Server, "run", immediate_exit)
    crashing_server = DashboardServer(host="127.0.0.1", port=0, state=state)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="did not start"):
        crashing_server.start()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"start() slept too long ({elapsed:.2f}s) on early exit"


def test_dashboard_server_stop_always_joins_when_request_shutdown_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _make_state(tmp_path)
    server = DashboardServer(host="127.0.0.1", port=0, state=state)
    exit_seen = threading.Event()

    class _FakeUvicornServer:
        def __init__(self) -> None:
            self.should_exit = False

        def run(self) -> None:
            while not self.should_exit:
                time.sleep(0.01)
            exit_seen.set()

    fake_uvicorn = _FakeUvicornServer()
    fake_thread = threading.Thread(target=fake_uvicorn.run, daemon=True)
    server._server = fake_uvicorn  # type: ignore[assignment]
    server._thread = fake_thread
    fake_thread.start()

    def failing_shutdown() -> None:
        raise RuntimeError("shutdown boom")

    monkeypatch.setattr(state, "request_shutdown", failing_shutdown)
    with pytest.raises(RuntimeError, match="shutdown boom"):
        server.stop(timeout=2.0)

    assert fake_uvicorn.should_exit is True
    assert exit_seen.wait(timeout=1.0)
    assert not fake_thread.is_alive()


def test_dashboard_state_unbind_toolkit_drains_when_operator_close_raises(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    state = _make_state(tmp_path)

    class _Toolkit:
        def cancel_active_and_wait(self) -> None:
            events.append("cancel_active_and_wait")

    class _FailingOperator:
        def close(self) -> None:
            events.append("operator.close")
            raise RuntimeError("operator close boom")

    toolkit = _Toolkit()
    state.bind_toolkit(toolkit)  # type: ignore[arg-type]
    state.operator = _FailingOperator()  # type: ignore[assignment]
    state.operator_exploration = True

    with pytest.raises(RuntimeError, match="operator close boom"):
        state.unbind_toolkit(toolkit)  # type: ignore[arg-type]

    assert state.operator is None
    assert state.operator_exploration is False
    assert state._toolkit is None
    assert events == ["operator.close", "cancel_active_and_wait"]


def test_dashboard_task_unbind_failure_drains_before_metrics_and_policy_cleanup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    finalized: list[Any] = []

    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def cancel_active_and_wait(self) -> None:
            events.append("toolkit.cancel_active_and_wait")

        def solved(self) -> bool:
            events.append("toolkit.solved")
            return True

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            events.append(f"toolkit.evaluation_metrics:{success}")
            return {"score": 3}

        def close(self) -> None:
            events.append("toolkit.close")

    class _UnbindFailingState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator = None

        def emit(self, _event: Any) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            events.append("bind_toolkit")

        def unbind_toolkit(self, _toolkit: Any) -> None:
            events.append("unbind_toolkit")
            raise RuntimeError("unbind boom")

    @contextmanager
    def fake_planner_policy(
        toolkit: Any,
        _args: Any,
        _output_dir: Path,
        prompt_vars: dict[str, Any],
        *,
        policy: Any = None,
        on_cleanup_error: Any = None,
    ) -> Any:
        try:
            yield toolkit, prompt_vars
        finally:
            assert on_cleanup_error is not None
            on_cleanup_error(
                CleanupError(
                    "policy_tools.close",
                    RuntimeError("policy close boom"),
                    critical=True,
                )
            )

    robot_spec = _make_robot_spec(
        tmp_path,
        finalize_run=finalized.append,
        supports_exploration=False,
    )
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(dashboard_cli, "planner_policy", fake_planner_policy)
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=lambda **kwargs: PlannerResult(finish_result={"status": "success"}),
        ),
    )

    error = dashboard_cli._run_dashboard_task(
        args=_make_args(),
        robot_spec=robot_spec,
        state=_UnbindFailingState(),  # type: ignore[arg-type]
        claimed=_make_claimed(tmp_path),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert "policy close boom" in (error or "")
    assert "unbind boom" in (error or "")
    assert events == [
        "bind_toolkit",
        "unbind_toolkit",
        "toolkit.cancel_active_and_wait",
        "toolkit.solved",
        "toolkit.evaluation_metrics:True",
        "toolkit.close",
    ]
    assert len(finalized) == 1
    assert finalized[0].stop_info["cleanup_complete"] is False


def test_dashboard_task_policy_cleanup_error_marks_cleanup_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finalized: list[Any] = []

    class _Toolkit:
        memory = None

        def __init__(self) -> None:
            self.state = EnvState(tmp_path / "env")

        def list_tools(self) -> tuple[Any, ...]:
            return ()

        def cancel_active_and_wait(self) -> None:
            pass

        def solved(self) -> bool:
            return True

        def evaluation_metrics(self, *, success: bool) -> dict[str, Any]:
            return {"success": success}

        def close(self) -> None:
            pass

    class _OkState:
        task_replacement_requested = False
        task_finalization_cancelled = False
        session_state = "running"
        operator_verdict = None
        operator = None

        def emit(self, _event: Any) -> None:
            pass

        def bind_toolkit(self, _toolkit: Any) -> None:
            pass

        def unbind_toolkit(self, _toolkit: Any) -> None:
            pass

    @contextmanager
    def fake_planner_policy(
        toolkit: Any,
        _args: Any,
        _output_dir: Path,
        prompt_vars: dict[str, Any],
        *,
        policy: Any = None,
        on_cleanup_error: Any = None,
    ) -> Any:
        try:
            yield toolkit, prompt_vars
        finally:
            assert on_cleanup_error is not None
            on_cleanup_error(
                CleanupError(
                    "policy_tools.close",
                    RuntimeError("policy close boom"),
                    critical=True,
                )
            )

    robot_spec = _make_robot_spec(
        tmp_path,
        finalize_run=finalized.append,
        supports_exploration=False,
    )
    monkeypatch.setattr(dashboard_cli, "get_toolkit", lambda *a, **kw: _Toolkit())
    monkeypatch.setattr(dashboard_cli, "planner_policy", fake_planner_policy)
    monkeypatch.setattr(
        dashboard_cli,
        "build_planner",
        lambda *a, **kw: SimpleNamespace(
            effective_system_prompt=lambda p, toolkit=None: p,
            solve=lambda **kwargs: PlannerResult(finish_result={"status": "success"}),
        ),
    )

    error = dashboard_cli._run_dashboard_task(
        args=_make_args(),
        robot_spec=robot_spec,
        state=_OkState(),  # type: ignore[arg-type]
        claimed=_make_claimed(tmp_path),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )

    assert "policy close boom" in (error or "")
    assert len(finalized) == 1
    assert finalized[0].stop_info["cleanup_complete"] is False
