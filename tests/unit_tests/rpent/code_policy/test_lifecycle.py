# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Persistent Python execution and cancellation across a real child process."""

import json
import socket
import sys
import sysconfig
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli.policy import planner_policy
from rpent.code_policy import runtime, sandbox
from rpent.code_policy.runtime import CodeSession
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.prompt_bundle import PromptBundle
from rpent.session import EnvState, Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


class _BlockingToolkit(Toolkit):
    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=MemoryManager(root / "memory"),
        )
        self.entered = threading.Event()
        self.release = threading.Event()
        self.stopping = threading.Event()
        self.cancel_count = 0
        self.observations = []
        self.add_tools((self.block, self.move))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def block(self) -> ToolResult:
        """Wait for a simulated blocking RPC to return before checking cancellation."""
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("Test did not release the blocking call")
        self.raise_if_cancelled()
        return ToolResult(data={"ok": True})

    @tool
    def move(self, distance: int) -> ToolResult:
        return ToolResult(data={"distance": distance})

    @tool
    def finish(self) -> ToolResult:
        return ToolResult(data={"_finish": True})

    def get_env_state(self, *, command, result, elapsed_s):
        self.observations.append(command)
        return ToolResult(data=result, images=[b"observation"])

    def cancel_active_and_wait(self, timeout_s: float | None = None) -> bool:
        self.cancel_count += 1
        self.stopping.set()
        return super().cancel_active_and_wait(timeout_s=timeout_s)

    def resume_calls(self, timeout_s: float | None = None) -> bool:
        return super().resume_calls(timeout_s=timeout_s)


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        yield provider, robot
    finally:
        robot.release.set()
        provider.close()


def _run(provider, code):
    return provider.execute_tool("python", {"code": code}).data


def test_default_code_prompt_and_dispatch_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path / "state"),
        memory=None,
        action_model_available=False,
    )

    @tool(readonly=True)
    def native_status() -> ToolResult:
        return ToolResult(data={"ready": True})

    @tool(name="3d-dock__read-status", readonly=True)
    def dock_status() -> ToolResult:
        return ToolResult(data={"ready": True})

    @tool(readonly=True, requires_action_model=True)
    def use_model() -> ToolResult:
        pytest.fail("A disabled model tool was executed")

    robot.add_tools((native_status, dock_status, use_model))
    args = Namespace(
        policy_mode="code", code_timeout_s=10, code_max_calls=4, no_images=False
    )
    bundle = PromptBundle(
        system=lambda _: "Use direct tools.", user=lambda _: "Observe."
    )
    with planner_policy(robot, args, tmp_path, {"policy_mode": "code"}) as (
        policy,
        variables,
    ):
        prompt = bundle.render("system", variables=variables)
        assert "persistent Python session" in prompt
        assert "robo.native_status" in prompt
        assert "Use direct tools." not in prompt and "robo.use_model" not in prompt
        external_call = "getattr(robo, '3d-dock__read-status')"
        assert f"{external_call}(**arguments)" in prompt
        assert (
            _run(
                policy,
                f'print(robo.native_status()["ready"], {external_call}()["ready"])',
            )["stdout"]
            == "True True\n"
        )
        assert _run(policy, "robo.use_model()")["exception"]["type"] == "AttributeError"
        assert robot.execute_tool("use_model", {}).is_error


def test_variables_survive_python_exceptions(policy):
    provider, robot = policy
    failed = _run(provider, "x = 41\nraise ValueError('retry')")
    assert failed["exception"]["type"] == "ValueError"
    assert not failed["namespace_reset"]
    silent = _run(provider, "x + 1")
    assert silent["exception"] is None
    assert silent["stdout"] == ""
    assert "value" not in silent
    assert _run(provider, "print(x + 1)")["stdout"] == "42\n"
    assert robot.cancel_count == 0


def test_worker_isolates_files_environment_and_network(policy, tmp_path, monkeypatch):
    provider, _ = policy
    marker = tmp_path / "host-only"
    marker.write_text("test", encoding="utf-8")
    marker.chmod(0o600)
    monkeypatch.setenv("RPENT_TEST_HOST_ONLY", "test")
    with socket.create_server(("127.0.0.1", 0)) as listener:
        result = _run(
            provider,
            "import os, socket\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "Path('cell-data').write_text('scratch')\n"
            "try:\n"
            f"    Path({str(marker)!r}).read_text()\n"
            "except OSError:\n"
            "    print('files isolated')\n"
            "try:\n"
            f"    Path({str(marker)!r}).chmod(0o644)\n"
            "except OSError:\n"
            "    print('host file permissions isolated')\n"
            "print('RPENT_TEST_HOST_ONLY' in os.environ)\n"
            "try:\n"
            f"    socket.create_connection({listener.getsockname()!r}, timeout=1).close()\n"
            "except OSError:\n"
            "    print('network isolated')\n"
            "try:\n"
            "    socket.socket(socket.AF_UNIX).close()\n"
            "except OSError:\n"
            "    print('unix sockets isolated')\n"
            "try:\n"
            "    child = os.fork()\n"
            "except OSError:\n"
            "    print('process creation blocked')\n"
            "else:\n"
            "    if child == 0:\n"
            "        os._exit(0)\n"
            "    os.waitpid(child, 0)\n"
            "try:\n"
            "    os.kill(os.getppid(), 0)\n"
            "except OSError:\n"
            "    print('host signals blocked')\n"
            "print(robo.move(distance=np.int64(2))['distance'])",
        )
    assert result["exception"] is None
    assert result["stdout"] == (
        "files isolated\nhost file permissions isolated\nFalse\n"
        "network isolated\nunix sockets isolated\n"
        "process creation blocked\nhost signals blocked\n2\n"
    )
    assert marker.stat().st_mode & 0o777 == 0o600
    assert (
        _run(provider, "print(Path('cell-data').read_text())")["stdout"] == "scratch\n"
    )


def test_cell_captures_each_primitive_once_and_returns_latest_feedback(policy):
    provider, robot = policy
    state = robot.state
    state.start_task(instruction="Move twice.", config=Payload("test", {}))
    cell_id = state.register_tool_call(
        planner_id=None, name="python", arguments=Payload("test", {})
    )
    with ToolCallCapture(state, cell_id).bind():
        result = provider.execute_tool(
            "python", {"code": "robo.move(distance=1)\nprint(robo.move(distance=2))"}
        )
    assert result.data["exception"] is None
    assert result.data["primitive_call_count"] == 2
    assert result.data["last_tool_result"] == {"distance": 2}
    assert "'distance': 2" in result.data["stdout"]
    assert result.images == [b"observation"]
    assert robot.observations == [
        {"action": "move", "distance": 1},
        {"action": "move", "distance": 2},
    ]
    assert provider.state is robot.state
    assert {item.name for item in provider.list_tools()} == {"python"}
    assert provider.execute_tool("move", {"distance": 3}).is_error
    cell, first, second = state.tool_call_records()
    assert (
        cell.name == "python"
        and cell.raw_result.data["data"]["primitive_call_count"] == 2
    )
    assert [call.feedback.data for call in (first, second)] == [
        {"distance": 1},
        {"distance": 2},
    ]
    for call in (first, second):
        assert call.origin == "program" and call.status == "completed"
        assert call.source_ids["rpent.parent_tool_call_id"] == cell_id


def test_nested_call_cancelled_before_admission_has_no_execution_times(policy):
    provider, robot = policy
    state = robot.state
    state.start_task(instruction="Move.", config=Payload("test", {}))
    cell_id = state.register_tool_call(
        planner_id=None, name="python", arguments=Payload("test", {})
    )
    robot.cancel_active_and_wait()
    with ToolCallCapture(state, cell_id).bind():
        _run(provider, "robo.move(distance=1)")
    _, child = state.tool_call_records()
    assert child.status == "not_executed"
    assert child.started_at is None and child.ended_at is None
    assert child.feedback.data["code"] == "tool_cancelled"
    assert robot.observations == []


@pytest.mark.parametrize("code", ["while True: pass", "import os; os._exit(2)"])
def test_worker_failure_or_timeout_allows_a_fresh_cell(policy, code):
    provider, robot = policy
    provider._timeout_s = 0.5
    result = _run(provider, "x = 41\n" + code)
    assert result["interrupted"] and result["namespace_reset"]
    assert result["timed_out"] is code.startswith("while")
    assert robot.cancel_count == 1
    assert _run(provider, "print('x' in globals())")["stdout"] == "False\n"
    assert _run(provider, "print(6 * 7)")["stdout"] == "42\n"


@pytest.mark.parametrize("external", [False, True])
def test_cancellation_drains_robot_and_external_stop_requires_resume(policy, external):
    provider, robot = policy
    provider._timeout_s = 5 if external else 0.5
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(_run, provider, "x = 41\nrobo.block()")
        stop = None
        try:
            assert robot.entered.wait(3)
            if external:
                stop = pool.submit(provider.cancel_active_and_wait)
            assert robot.stopping.wait(3)
            assert not running.done()
            if stop is not None:
                assert not stop.done()
        finally:
            robot.release.set()
        result = running.result(timeout=3)
        if stop is not None:
            stop.result(timeout=3)
    assert result["namespace_reset"]
    assert result["timed_out"] is not external
    if external:
        provider.cancel_active_and_wait()
        assert _run(provider, "42")["code"] == "tool_cancelled"
        provider.resume_calls()
    assert robot.cancel_count == 1
    assert _run(provider, "print('x' in globals())")["stdout"] == "False\n"
    if external:
        provider.cancel_active_and_wait()
        assert robot.cancel_count == 2


def test_worker_starts_with_symlinked_library_paths(tmp_path, monkeypatch):
    paths = {
        "stdlib": Path(sysconfig.get_path("stdlib")),
        "platstdlib": Path(
            sysconfig.get_path("platstdlib", vars={"platbase": sys.base_exec_prefix})
        ),
    }
    aliases = {}
    for name, root in paths.items():
        alias = tmp_path / name
        alias.symlink_to(root.parent, target_is_directory=True)
        aliases[name] = str(alias / root.name)
    monkeypatch.setattr(
        sandbox,
        "sysconfig",
        SimpleNamespace(
            get_path=lambda name, **kwargs: aliases[name],
            get_config_var=sysconfig.get_config_var,
        ),
    )
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    try:
        result = session.execute("print(42)", timeout_s=5)
    finally:
        session.close()

    assert result["exception"] is None
    assert result["stdout"] == "42\n"


def test_startup_failure_reports_current_worker_stderr(tmp_path, monkeypatch):
    log_path = tmp_path / "worker.stderr.log"
    log_path.write_text("Previous worker diagnostic\n", encoding="utf-8")
    monkeypatch.setattr(
        runtime,
        "worker_command",
        lambda scratch: (
            [sys.executable, "-c", "import sys; sys.exit('Current worker diagnostic')"],
            {},
        ),
    )
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    try:
        result = session.execute("print(42)", timeout_s=3)
    finally:
        session.close()

    message = result["exception"]["message"]
    assert "worker.stderr.log" in message
    assert "Current worker diagnostic" in message
    assert "Previous worker diagnostic" not in message
    assert result["namespace_reset"] is True


def test_cancel_at_cell_completion_keeps_session_stopped(tmp_path, monkeypatch):
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    reached = threading.Event()
    release = threading.Event()
    calls = 0

    def pause_at_elapsed_time():
        nonlocal calls
        calls += 1
        if calls == 2:
            reached.set()
            assert release.wait(3)
        return time.monotonic()

    monkeypatch.setattr(
        runtime, "time", SimpleNamespace(monotonic=pause_at_elapsed_time)
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(session.execute, "x = 41", timeout_s=5)
            try:
                assert reached.wait(3)
                session.cancel()
            finally:
                release.set()
            running.result(timeout=3)
        with pytest.raises(RuntimeError, match="resume it first"):
            session.execute("print(1)", timeout_s=3)
        session.resume()
        assert (
            session.execute("print('x' in globals())", timeout_s=3)["stdout"]
            == "False\n"
        )
    finally:
        session.close()


def test_timeout_discards_already_queued_cells(policy):
    provider, robot = policy
    provider._timeout_s = 0.5
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(_run, provider, "robo.block()")
        try:
            assert robot.entered.wait(3)
            waiting = pool.submit(_run, provider, "stale = True")
            with provider._scheduler.condition:
                assert provider._scheduler.condition.wait_for(
                    lambda: len(provider._scheduler.pending) == 1, timeout=3
                )
            assert robot.stopping.wait(3)
        finally:
            robot.release.set()
        assert running.result(timeout=3)["timed_out"]
        assert waiting.result(timeout=3)["code"] == "tool_cancelled"
    assert _run(provider, "print('stale' in globals())")["stdout"] == "False\n"


@pytest.mark.parametrize("include_images", [False, True])
def test_python_returns_finish_without_closing_borrowed_robot(
    policy, include_images, tmp_path
):
    provider, robot = policy
    provider._include_images = include_images
    assert _run(provider, "x = 1")["exception"] is None
    provider._timeout_s = 1
    code = (
        "print('before finish')\n"
        "try:\n"
        "    robo.finish()\n"
        "finally:\n"
        "    while True:\n"
        "        pass\n"
    )
    result = provider.execute_tool("python", {"code": code})
    assert result.data == {"_finish": True}
    assert result.images == ([b"observation"] if include_images else [])
    assert robot.observations == [{"action": "finish"}]
    cell_path = tmp_path / "code_policy" / "cell_000002.json"
    cell = json.loads(cell_path.read_text(encoding="utf-8"))
    assert cell["finished"] and not cell["timed_out"]
    assert cell["stdout"] == "before finish\n"
    assert _run(provider, "x = 2")["code"] == "tool_cancelled"
    provider.close()
    assert not robot.execute_tool("move", {"distance": 1}).is_error


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_are_only_available_as_top_level_tools(
    tmp_path, monkeypatch, name
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    requests = []

    @tool(name=name, readonly=True)
    def request(message: str) -> ToolResult:
        requests.append(message)
        return ToolResult(data={"status": "confirmed"})

    robot.add_tool(request)
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert {item.name for item in provider.list_tools()} == {"python", name}
        assert f"robo.{name}" not in code_policy_api_reference(provider.robot_tools())
        result = _run(provider, f"robo.{name}(message='inside Python')")
        assert result["exception"]["type"] == "AttributeError"
        top_level = provider.execute_tool(name, {"message": "top level"})
        assert top_level.data == {"status": "confirmed"}
        assert requests == ["top level"]
    finally:
        provider.close()
        robot.close()


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_do_not_double_capture_with_trajectory_recording(
    tmp_path, monkeypatch, name
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")

    @tool(name=name, readonly=True)
    def request(message: str) -> ToolResult:
        return ToolResult(data={"status": "confirmed"}, images=[b"img"])

    robot.add_tool(request)
    provider = CodePolicyTools(robot, output_dir=tmp_path, include_images=False)
    try:
        state = robot.state
        state.start_task(
            instruction="Verify operator capture.", config=Payload("test", {})
        )
        call_id = state.register_tool_call(
            planner_id=None,
            name=name,
            arguments=Payload("test", {"message": "top level"}),
        )
        provider.set_tool_budget(1)
        with ToolCallCapture(state, call_id).bind():
            result = provider.execute_tool(name, {"message": "top level"})
        assert result.data == {"status": "confirmed"}
        assert result.images == []
        records = state.tool_call_records()
        assert len(records) == 1
        assert records[0].status == "completed"
        assert records[0].raw_result.data == {
            "data": {"status": "confirmed"},
            "images": [b"img"],
        }
        assert provider.tool_calls_used == 1

        bad_args = provider.execute_tool(name, {})
        assert bad_args.is_error
        assert provider.tool_calls_used == 1

        limited = provider.execute_tool(name, {"message": "over budget"})
        assert limited.data["code"] == "tool_limit"

        provider.set_tool_budget(None)
        provider.cancel_active_and_wait()
        cancelled = provider.execute_tool(name, {"message": "while paused"})
        assert cancelled.data["code"] == "tool_cancelled"
        assert cancelled.data["interrupted"] is True
    finally:
        provider.close()
        robot.close()


@pytest.mark.parametrize("fail_drain", [False, True])
def test_concurrent_cancels_wait_on_same_drain_and_report_error(
    tmp_path, monkeypatch, fail_drain
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    if fail_drain:
        orig_cancel = robot.cancel_active_and_wait

        def failing_cancel(timeout_s: float | None = None):
            orig_cancel(timeout_s=timeout_s)
            raise RuntimeError("robot stop failed")

        robot.cancel_active_and_wait = failing_cancel
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            op = pool.submit(robot.execute_tool, "block", {})
            try:
                assert robot.entered.wait(3)
                cancel1 = pool.submit(provider.cancel_active_and_wait)
                assert robot.stopping.wait(3)
                cancel2 = pool.submit(provider.cancel_active_and_wait)
                time.sleep(0.05)
                assert not cancel1.done()
                assert not cancel2.done()
                assert robot.cancel_count == 1
            finally:
                robot.release.set()
            op.result(timeout=3)
            if fail_drain:
                with pytest.raises(
                    RuntimeError, match="Code-policy robot cancellation failed"
                ) as exc1:
                    cancel1.result(timeout=3)
                with pytest.raises(
                    RuntimeError, match="Code-policy robot cancellation failed"
                ) as exc2:
                    cancel2.result(timeout=3)
                assert isinstance(exc1.value.__cause__, RuntimeError)
                assert "robot stop failed" in str(exc1.value.__cause__)
                assert isinstance(exc2.value.__cause__, RuntimeError)
                assert "robot stop failed" in str(exc2.value.__cause__)
            else:
                cancel1.result(timeout=3)
                cancel2.result(timeout=3)
            assert robot.cancel_count == 1
    finally:
        try:
            if fail_drain:
                with pytest.raises(
                    RuntimeError, match="Code-policy robot cancellation failed"
                ):
                    provider.close()
            else:
                provider.close()
        finally:
            if fail_drain:
                robot.cancel_active_and_wait = orig_cancel
            robot.close()


def test_code_session_concurrent_cancels_wait_and_propagate_drain_error(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def on_interrupt() -> None:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(3)
        raise RuntimeError("drain boom")

    session = CodeSession(
        tools=[], dispatch=lambda *_: {}, workspace=tmp_path, on_interrupt=on_interrupt
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            c1 = pool.submit(session.cancel)
            assert entered.wait(3)
            c2 = pool.submit(session.cancel)
            time.sleep(0.05)
            assert not c1.done()
            assert not c2.done()
            release.set()
            with pytest.raises(RuntimeError, match="drain boom"):
                c1.result(timeout=3)
            with pytest.raises(RuntimeError, match="drain boom"):
                c2.result(timeout=3)
        assert calls == 1
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="drain boom"):
            session.close()
        assert session._state.value == "closed"


def test_timeout_during_finish_keeps_cell_record_and_planner_result_consistent(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    finish_entered = threading.Event()
    finish_release = threading.Event()

    @tool(name="finish")
    def slow_finish() -> ToolResult:
        finish_entered.set()
        if not finish_release.wait(5):
            raise RuntimeError("Test did not release finish")
        return ToolResult(data={"_finish": True})

    robot.add_tool(slow_finish, replace=True)
    provider = CodePolicyTools(robot, output_dir=tmp_path, timeout_s=0.2)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                provider.execute_tool, "python", {"code": "robo.finish()"}
            )
            try:
                assert finish_entered.wait(3)
                assert robot.stopping.wait(3)
            finally:
                finish_release.set()
            result = running.result(timeout=3)

        assert "_finish" not in result.data
        assert result.data["interrupted"] is True
        assert result.data["timed_out"] is True
        assert result.data["namespace_reset"] is True
        assert result.data["finished"] is False
        assert result.data["exception"]["type"] == "TimeoutError"

        cell = json.loads(
            (tmp_path / "code_policy" / "cell_000001.json").read_text(encoding="utf-8")
        )
        assert cell["finished"] is False
        assert cell["interrupted"] is True
        assert cell["timed_out"] is True
        assert cell["exception"]["type"] == "TimeoutError"

        follow_up = provider.execute_tool("python", {"code": "print(42)"})
        assert follow_up.data["stdout"] == "42\n"
        assert follow_up.data["finished"] is False
        assert "_finish" not in follow_up.data
    finally:
        finish_release.set()
        provider.close()
        robot.close()


def test_resume_during_active_drain_keeps_inner_toolkit_paused(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            op = pool.submit(robot.execute_tool, "block", {})
            try:
                assert robot.entered.wait(3)
                cancel = pool.submit(provider.cancel_active_and_wait)
                assert robot.stopping.wait(3)
                with pytest.raises(RuntimeError, match="Cannot resume"):
                    provider.resume_calls()
                assert (
                    robot.execute_tool("move", {"distance": 1}).data["code"]
                    == "tool_cancelled"
                )
            finally:
                robot.release.set()
            cancel.result(timeout=3)
            op.result(timeout=3)
        provider.resume_calls()
        assert robot.execute_tool("move", {"distance": 1}).data == {"distance": 1}
    finally:
        provider.close()
        robot.close()


def test_close_unreaped_and_close_error_still_restore_underlying_toolkit(
    tmp_path, monkeypatch
):
    from rpent.code_policy.runtime import _CLOSE_WAIT_TIMEOUT_S

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot_unreaped = _BlockingToolkit(tmp_path / "robot_unreaped")
    unreaped_resume_timeouts = []
    orig_unreaped_resume = robot_unreaped.resume_calls

    def _track_unreaped_resume(timeout_s=None):
        unreaped_resume_timeouts.append(timeout_s)
        return orig_unreaped_resume(timeout_s=timeout_s)

    robot_unreaped.resume_calls = _track_unreaped_resume
    provider_unreaped = CodePolicyTools(robot_unreaped, output_dir=tmp_path / "u")
    try:
        provider_unreaped.mark_worker_unreaped()
        provider_unreaped.close()
        assert len(unreaped_resume_timeouts) == 1
        assert unreaped_resume_timeouts[0] == pytest.approx(0.5)
        assert not robot_unreaped._scheduler.paused
    finally:
        provider_unreaped.close()
        robot_unreaped.close()

    robot_timeout = _BlockingToolkit(tmp_path / "robot_timeout")
    seen_timeouts: list[float | None] = []
    timeout_resume_waits: list[float | None] = []
    orig_timeout_resume = robot_timeout.resume_calls

    def _track_resume(timeout_s=None):
        timeout_resume_waits.append(timeout_s)
        return orig_timeout_resume(timeout_s=timeout_s)

    robot_timeout.resume_calls = _track_resume
    provider_timeout = CodePolicyTools(robot_timeout, output_dir=tmp_path / "t")
    try:

        def _timeout_cancel(timeout_s=None):
            seen_timeouts.append(timeout_s)
            return False

        provider_timeout.cancel_active_and_wait = _timeout_cancel
        provider_timeout.close()
        assert seen_timeouts == [_CLOSE_WAIT_TIMEOUT_S]
        assert len(timeout_resume_waits) == 1
        assert not robot_timeout._scheduler.paused
    finally:
        provider_timeout.close()
        robot_timeout.close()

    robot_err = _BlockingToolkit(tmp_path / "robot_err")
    err_resume_waits: list[float | None] = []
    orig_err_resume = robot_err.resume_calls

    def _track_err_resume(timeout_s=None):
        err_resume_waits.append(timeout_s)
        return orig_err_resume(timeout_s=timeout_s)

    robot_err.resume_calls = _track_err_resume
    provider_err = CodePolicyTools(robot_err, output_dir=tmp_path / "e")
    try:
        provider_err.cancel_active_and_wait = lambda timeout_s=None: (
            _ for _ in ()
        ).throw(RuntimeError("cancel boom"))
        provider_err._session.close = lambda timeout_s=None: (_ for _ in ()).throw(
            RuntimeError("session boom")
        )
        with pytest.raises(RuntimeError, match="cancel boom"):
            provider_err.close()
        assert len(err_resume_waits) == 1
        assert not robot_err._scheduler.paused
    finally:
        robot_err.close()


def test_session_worker_unreaped_links_close_and_blocks_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    cancel_wait_called = False
    session_close_timeouts: list[float] = []
    resume_timeouts: list[float | None] = []

    orig_robot_resume = robot.resume_calls

    def _track_robot_resume(timeout_s=None):
        resume_timeouts.append(timeout_s)
        return orig_robot_resume(timeout_s=timeout_s)

    robot.resume_calls = _track_robot_resume
    provider = CodePolicyTools(robot, output_dir=tmp_path / "cp")
    try:
        provider.cancel_active_and_wait(timeout_s=1.0)

        with provider._session._condition:
            provider._session._worker_unreaped = True

        assert provider.worker_unreaped is True
        assert provider._resume(external=True) is False
        assert provider.resume_calls(timeout_s=0.1) is False
        assert resume_timeouts == []

        def _fail_cancel(*_args, **_kwargs):
            nonlocal cancel_wait_called
            cancel_wait_called = True
            return True

        orig_session_close = provider._session.close

        def _track_session_close(*, timeout_s=5.0):
            session_close_timeouts.append(timeout_s)
            return orig_session_close(timeout_s=timeout_s)

        monkeypatch.setattr(provider, "cancel_active_and_wait", _fail_cancel)
        monkeypatch.setattr(provider._session, "close", _track_session_close)
        provider.close()

        assert cancel_wait_called is False
        assert len(session_close_timeouts) == 1
        assert session_close_timeouts[0] == pytest.approx(0.5)
        assert len(resume_timeouts) == 1
        assert resume_timeouts[0] == pytest.approx(0.5)
        assert not robot._scheduler.paused
    finally:
        robot.close()


def test_code_policy_api_reference_substitutes_description_and_schema(tmp_path):
    from typing import Annotated

    from pydantic import Field

    @tool
    def save_artifact(
        relpath: Annotated[
            str,
            Field(description="Path under {{output_dir}}."),
        ],
    ) -> ToolResult:
        """Write an artifact inside {{output_dir}}."""
        return ToolResult(data={"path": relpath})

    out_dir = str(tmp_path / "run")
    rendered = code_policy_api_reference(
        [save_artifact], variables={"output_dir": out_dir}
    )
    assert f"Write an artifact inside {out_dir}." in rendered
    assert f"Path under {out_dir}." in rendered
    assert "{{output_dir}}" not in rendered
    assert "{{output_dir}}" in save_artifact.description
    assert (
        "{{output_dir}}"
        in save_artifact.input_schema["properties"]["relpath"]["description"]
    )


def test_resume_ordering_and_repause_on_cancel_epoch_change(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        provider.cancel_active_and_wait(timeout_s=1.0)
        lock_free = threading.Event()
        repause_timeouts: list[float | None] = []
        orig_robot_cancel = robot.cancel_active_and_wait

        def _track_robot_cancel(timeout_s=None):
            repause_timeouts.append(timeout_s)
            return orig_robot_cancel()

        robot.cancel_active_and_wait = _track_robot_cancel

        def _epoch_bumping_resume(timeout_s=None):
            def _probe():
                with provider._scheduler.condition:
                    lock_free.set()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.0)
            with provider._scheduler.condition:
                provider._cancel_epoch += 1
            return Toolkit.resume_calls(robot, timeout_s=timeout_s)

        robot.resume_calls = _epoch_bumping_resume
        assert provider.resume_calls(timeout_s=1.0) is False
        assert lock_free.is_set()
        assert repause_timeouts == [0.0]
        assert provider._stop == "external"
    finally:
        provider.close()
        robot.close()


def test_code_session_resume_closed_timeout_and_drain_error(tmp_path):
    from rpent.code_policy.runtime import _State

    entered = threading.Event()
    release = threading.Event()
    should_fail = [True]

    def _slow_failing_interrupt():
        entered.set()
        release.wait(5.0)
        if should_fail[0]:
            should_fail[0] = False
            raise RuntimeError("drain boom")

    session = CodeSession(
        tools=[],
        dispatch=lambda *_: {},
        workspace=tmp_path,
        on_interrupt=_slow_failing_interrupt,
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            cancel_fut = pool.submit(session.cancel, drain_timeout_s=0.05)
            assert entered.wait(2.0)
            assert session.resume(timeout_s=0.05) is False
            release.set()
            with pytest.raises(RuntimeError, match="drain boom"):
                cancel_fut.result(timeout=2.0)
            with pytest.raises(RuntimeError, match="drain boom"):
                session.resume(timeout_s=1.0)
            # Drain error is preserved and session does not transition to IDLE.
            assert session._state is _State.STOPPED
            assert isinstance(session._drain_error, RuntimeError)
            with pytest.raises(RuntimeError, match="drain boom"):
                session.resume(timeout_s=1.0)
            assert session._state is _State.STOPPED
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="drain boom"):
            session.close()
        assert session._state is _State.CLOSED

    assert session.resume(timeout_s=0.1) is False
    with pytest.raises(RuntimeError, match="closed or active"):
        session.resume()


def test_code_session_close_shares_single_deadline_and_joins_drain_thread(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    seen_timeouts: list[float | None] = []

    def _slow_interrupt(timeout_s: float | None = None):
        seen_timeouts.append(timeout_s)
        entered.set()
        release.wait(5.0 if timeout_s is None else timeout_s)

    session = CodeSession(
        tools=[],
        dispatch=lambda *_: {},
        workspace=tmp_path,
        on_interrupt=_slow_interrupt,
    )
    try:
        started = time.monotonic()
        session.close(timeout_s=0.15)
        elapsed = time.monotonic() - started
        assert entered.is_set()
        assert seen_timeouts == [0.15]
        assert elapsed < 2.0
    finally:
        release.set()
        session.close()


def test_cancel_active_and_wait_redrains_toolkit_after_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(robot.execute_tool, "block", {})
            assert robot.entered.wait(timeout=2.0)
            assert provider.cancel_active_and_wait(timeout_s=0.05) is False
            assert provider._toolkit_drained is False
            robot.release.set()
            assert provider.cancel_active_and_wait(timeout_s=1.0) is True
            assert provider._toolkit_drained is True
            fut.result(timeout=2.0)
    finally:
        robot.release.set()
        provider.close()


def test_resume_checks_base_scheduler_before_clearing_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert provider.cancel_active_and_wait(timeout_s=1.0) is True
        assert provider._stop == "external"

        monkeypatch.setattr(Toolkit, "resume_calls", lambda self, timeout_s=None: False)
        cancel_calls_before = robot.cancel_count
        assert provider._resume(external=True, timeout_s=0.5) is False
        assert provider._stop == "external"
        assert robot.cancel_count == cancel_calls_before + 1
    finally:
        robot.release.set()
        provider.close()


def test_worker_channel_thread_safety_and_stale_cell_rejection():
    import io

    from rpent.code_policy.worker import _Channel, _Output, encode_message, read_message

    class _SyncBytesIO:
        def __init__(self) -> None:
            self._buf = io.BytesIO()
            self._lock = threading.Lock()

        def write(self, data: bytes) -> int:
            with self._lock:
                return self._buf.write(data)

        def flush(self) -> None:
            return None

        def getvalue(self) -> bytes:
            with self._lock:
                return self._buf.getvalue()

    class _ResponderStream:
        def __init__(self, responses: list[bytes]) -> None:
            self._responses = iter(responses)
            self._lock = threading.Lock()

        def readline(self, size: int = -1) -> bytes:
            del size
            with self._lock:
                return next(self._responses, b"")

    channel = _Channel.__new__(_Channel)
    channel.stdout = _Output()
    channel.stderr = _Output()
    channel._write_lock = threading.Lock()
    channel._call_lock = threading.Lock()
    channel._active_cell = None
    channel._call_in_flight = False
    out_stream = _SyncBytesIO()
    channel.output = out_stream
    channel.input = _ResponderStream(
        [encode_message({"kind": "return", "data": {"idx": idx}}) for idx in range(8)]
    )

    # Inactive or mismatched cell tokens are rejected before touching the wire.
    with pytest.raises(RuntimeError, match="inactive cell"):
        channel.call("move", {"dx": 1}, cell=None)
    channel.activate_cell(1)
    with pytest.raises(RuntimeError, match="inactive cell"):
        channel.call("move", {"dx": 1}, cell=2)
    assert out_stream.getvalue() == b""

    # Concurrent calls and stdout writes stay framed and uncorrupted.
    with ThreadPoolExecutor(max_workers=4) as pool:
        call_futs = [
            pool.submit(channel.call, "move", {"idx": idx}, cell=1) for idx in range(8)
        ]
        log_futs = [
            pool.submit(channel.stdout.write, f"line-{idx}\n") for idx in range(20)
        ]
        results = [fut.result(timeout=3.0) for fut in call_futs]
        for fut in log_futs:
            fut.result(timeout=3.0)

    assert sorted(r["idx"] for r in results) == list(range(8))
    lines = out_stream.getvalue().splitlines(keepends=True)
    assert len(lines) == 8
    decoded = [read_message(io.BytesIO(line)) for line in lines]
    assert {msg["arguments"]["idx"] for msg in decoded} == set(range(8))
    stdout_lines = channel.stdout.getvalue().splitlines()
    assert len(stdout_lines) == 20
    assert set(stdout_lines) == {f"line-{idx}" for idx in range(20)}

    assert channel.deactivate_cell(1) is False
    with pytest.raises(RuntimeError, match="inactive cell"):
        channel.call("move", {"dx": 1}, cell=1)


def test_worker_channel_deactivate_cell_reports_in_flight_without_blocking():
    import io

    from rpent.code_policy.worker import _Channel, _Output, encode_message

    read_entered = threading.Event()
    read_release = threading.Event()

    class _BlockingInput:
        def __init__(self, responses: list[bytes]) -> None:
            self._responses = iter(responses)

        def readline(self, size: int = -1) -> bytes:
            del size
            read_entered.set()
            assert read_release.wait(timeout=3.0)
            return next(self._responses, b"")

    channel = _Channel.__new__(_Channel)
    channel.stdout = _Output()
    channel.stderr = _Output()
    channel._write_lock = threading.Lock()
    channel._call_lock = threading.Lock()
    channel._active_cell = None
    channel._call_in_flight = False
    channel.output = io.BytesIO()
    channel.input = _BlockingInput(
        [encode_message({"kind": "return", "data": {"ok": True}})]
    )

    assert channel.deactivate_cell(1) is False
    channel.activate_cell(1)
    assert channel.deactivate_cell(999) is False
    assert channel._active_cell == 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(channel.call, "move", {"dx": 1}, cell=1)
        assert read_entered.wait(timeout=2.0)
        assert channel._call_lock.locked()
        assert channel.deactivate_cell(1) is True
        assert channel._active_cell is None
        read_release.set()
        assert fut.result(timeout=2.0) == {"ok": True}

    assert channel.deactivate_cell(1) is False

    # If read_message raises (e.g. EOFError), _call_in_flight is still cleared.
    channel.activate_cell(2)
    with pytest.raises(EOFError):
        channel.call("move", {"dx": 1}, cell=2)
    assert channel.deactivate_cell(2) is False


def test_code_session_cancel_returns_false_when_worker_unreaped_after_drain(
    tmp_path: Path,
) -> None:
    session = CodeSession(
        tools=[],
        dispatch=lambda *_: {},
        workspace=tmp_path,
        on_interrupt=lambda: False,
    )
    try:
        assert session.cancel() is False
        assert session.worker_unreaped is True
        assert session._draining is False
        assert session.cancel() is False
    finally:
        session.close()
