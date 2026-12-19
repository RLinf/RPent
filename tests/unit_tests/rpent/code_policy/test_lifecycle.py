# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""One-shot sandboxed Python cell execution via ``pydantic-monty`` and cancellation."""

import json
import sys
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rpent.cli.policy import planner_policy
from rpent.code_policy.runtime import (
    CLOSE_WAIT_TIMEOUT_S,
    CellCancelHandle,
    _BoundedOutput,
    _cell_timer,
)
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.prompt_bundle import PromptBundle
from rpent.session import EnvState, Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="Code as Policy requires Python 3.11+"
)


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

    def cancel_active_and_wait(self) -> None:
        self.cancel_count += 1
        self.stopping.set()
        super().cancel_active_and_wait()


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
        assert "python(code)" in prompt
        assert "sandboxed Python namespace" in prompt
        assert "memo" in prompt
        assert "persistent Python session" not in prompt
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


def test_one_shot_isolation_does_not_persist_locals_or_functions(
    policy,
):
    provider, robot = policy
    failed = _run(
        provider,
        "x = 41\ndef helper():\n    return x\nraise ValueError('retry')",
    )
    assert failed["exception"]["type"] == "ValueError"

    clean = _run(
        provider,
        "import math\n"
        "y = 99\n"
        "def clean_helper():\n"
        "    return math.sqrt(9)\n"
        "print(clean_helper())\n",
    )
    assert clean["exception"] is None
    assert clean["stdout"] == "3.0\n"

    silent = _run(provider, "41 + 1")
    assert silent["exception"] is None
    assert silent["stdout"] == ""
    assert "value" not in silent

    for name in ("x", "y", "helper", "clean_helper"):
        probe = _run(provider, f"print({name})")
        assert probe["exception"]["type"] == "NameError"
    assert robot.cancel_count == 0


def test_sandbox_blocks_files_environment_network_and_private_attrs(
    policy, monkeypatch
):
    provider, _ = policy
    monkeypatch.setenv("RPENT_TEST_SECRET_ENV", "top_secret_value")
    for bad, allowed_types in (
        ("import socket", ("ModuleNotFoundError",)),
        ("open('/etc/passwd')", ("PermissionError", "RuntimeError")),
        ("getattr(robo, '_tools')", ("AttributeError",)),
    ):
        res = _run(provider, bad)
        assert res["exception"] is not None
        assert res["exception"]["type"] in allowed_types
    env_probe = _run(
        provider, "import os; print(os.environ.get('RPENT_TEST_SECRET_ENV'))"
    )
    assert env_probe["exception"] is not None
    assert env_probe["exception"]["type"] == "PermissionError"
    ok = _run(provider, "print(robo.move(distance=2)['distance'])")
    assert ok["exception"] is None
    assert ok["stdout"] == "2\n"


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


@pytest.mark.parametrize("code", ["while True: pass", "open('/etc/passwd')"])
def test_failure_or_timeout_allows_a_fresh_cell(policy, code):
    provider, robot = policy
    provider._timeout_s = 0.2
    result = _run(provider, "x = 41\n" + code)
    if code.startswith("while"):
        assert result["interrupted"]
        assert result["timed_out"] is True
    else:
        assert result["exception"]["type"] in ("PermissionError", "RuntimeError")
    assert robot.cancel_count == 0
    assert _run(provider, "print(x)")["exception"]["type"] == "NameError"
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
    assert result["interrupted"]
    assert result["timed_out"] is not external
    if external:
        provider.cancel_active_and_wait()
        assert _run(provider, "42")["code"] == "tool_cancelled"
        provider.resume_calls()
    assert robot.cancel_count == (2 if external else 1)
    assert _run(provider, "print(x)")["exception"]["type"] == "NameError"
    if external:
        provider.cancel_active_and_wait()
        assert robot.cancel_count == 3


def test_cell_cancel_handle_lifecycle():
    handle = CellCancelHandle()
    assert not handle.cancelled
    assert handle.message is None
    assert not handle.timed_out

    assert handle.cancel("timed out", timed_out=True) is True
    assert handle.cancel("second cancel", timed_out=False) is False
    assert handle.cancelled is True
    assert handle.message == "timed out"
    assert handle.timed_out is True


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
    assert _run(provider, "print(stale)")["exception"]["type"] == "NameError"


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
        "except Exception:\n"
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
            del timeout_s
            orig_cancel()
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
                assert robot.cancel_count == 2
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
            assert robot.cancel_count == 2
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
                with pytest.raises(
                    RuntimeError, match="Wait for tool cleanup before resuming"
                ):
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
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot_unreaped = _BlockingToolkit(tmp_path / "robot_unreaped")
    unreaped_resume_timeouts: list[float | None] = []
    cancel_wait_called = False
    orig_unreaped_resume = robot_unreaped.resume_calls

    def _track_unreaped_resume(timeout_s=None):
        unreaped_resume_timeouts.append(timeout_s)
        return orig_unreaped_resume()

    robot_unreaped.resume_calls = _track_unreaped_resume
    provider_unreaped = CodePolicyTools(robot_unreaped, output_dir=tmp_path / "u")
    try:
        assert provider_unreaped.cancel_active_and_wait(timeout_s=1.0) is True
        provider_unreaped.mark_drain_incomplete()
        assert provider_unreaped.drain_incomplete is True
        with pytest.raises(RuntimeError):
            provider_unreaped.resume_calls(timeout_s=0.1)
        assert unreaped_resume_timeouts == []

        def _fail_cancel(*_args, **_kwargs):
            nonlocal cancel_wait_called
            cancel_wait_called = True
            return True

        monkeypatch.setattr(provider_unreaped, "cancel_active_and_wait", _fail_cancel)
        provider_unreaped.close()
        assert cancel_wait_called is False
        assert len(unreaped_resume_timeouts) == 1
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
        return orig_timeout_resume()

    robot_timeout.resume_calls = _track_resume
    provider_timeout = CodePolicyTools(robot_timeout, output_dir=tmp_path / "t")
    try:
        robot_timeout.cancel_active_and_wait()
        assert robot_timeout._scheduler.paused

        def _timeout_cancel(timeout_s=None):
            seen_timeouts.append(timeout_s)
            return False

        provider_timeout.cancel_active_and_wait = _timeout_cancel
        provider_timeout.close()
        assert seen_timeouts == [CLOSE_WAIT_TIMEOUT_S]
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
        return orig_err_resume()

    robot_err.resume_calls = _track_err_resume
    provider_err = CodePolicyTools(robot_err, output_dir=tmp_path / "e")
    try:
        robot_err.cancel_active_and_wait()
        assert robot_err._scheduler.paused
        provider_err.cancel_active_and_wait = lambda timeout_s=None: (
            _ for _ in ()
        ).throw(RuntimeError("cancel boom"))
        with pytest.raises(RuntimeError, match="cancel boom"):
            provider_err.close()
        assert len(err_resume_waits) == 1
        assert not robot_err._scheduler.paused
    finally:
        robot_err.close()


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
            del timeout_s

            def _probe():
                with provider._scheduler.condition:
                    lock_free.set()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.0)
            with provider._scheduler.condition:
                provider._cancel_epoch += 1
            return Toolkit.resume_calls(robot)

        robot.resume_calls = _epoch_bumping_resume
        with pytest.raises(RuntimeError):
            provider.resume_calls(timeout_s=1.0)
        assert lock_free.is_set()
        assert len(repause_timeouts) == 1
        assert provider._scheduler.paused
        assert robot._scheduler.paused
    finally:
        provider.close()
        robot.close()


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
            robot.release.set()
            assert provider.cancel_active_and_wait(timeout_s=1.0) is True
            fut.result(timeout=2.0)
    finally:
        robot.release.set()
        provider.close()
        robot.close()


def test_bounded_output_is_thread_safe() -> None:
    output = _BoundedOutput()
    with ThreadPoolExecutor(max_workers=4) as pool:
        log_futs = [pool.submit(output.write, f"line-{idx}\n") for idx in range(20)]
        for fut in log_futs:
            fut.result(timeout=3.0)

    stdout_lines = output.getvalue().splitlines()
    assert len(stdout_lines) == 20
    assert set(stdout_lines) == {f"line-{idx}" for idx in range(20)}


def test_stale_handle_on_cell_timeout_does_not_cancel_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot")
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        stale_handle = CellCancelHandle()
        active_handle = CellCancelHandle()
        with provider._scheduler.condition:
            provider._active_handle = active_handle
            provider._in_flight_epoch = 1
        provider._on_cell_timeout(stale_handle)
        assert robot.cancel_count == 0
        assert not robot._scheduler.paused
        provider._on_cell_timeout(active_handle)
        assert robot.cancel_count == 1
        assert robot._scheduler.paused
    finally:
        provider.close()
        robot.close()


def test_cell_timer_cancels_under_done_lock_and_skips_pre_cancelled_handle() -> None:
    # 1. Pre-cancelled handle skips on_timeout callback.
    pre_cancelled = CellCancelHandle()
    assert pre_cancelled.cancel("already stopped") is True
    callbacks: list[CellCancelHandle] = []
    with _cell_timer(0.01, pre_cancelled, callbacks.append):
        time.sleep(0.05)
    assert callbacks == []

    # 2. Normal exit before deadline leaves handle uncancelled.
    quick = CellCancelHandle()
    with _cell_timer(5.0, quick, callbacks.append):
        pass
    assert quick.cancelled is False
    assert callbacks == []

    # 3. Handle cancel runs strictly before __exit__ completes (under done_lock).
    cancel_entered = threading.Event()
    release_cancel = threading.Event()
    exited = threading.Event()
    timeout_seen: list[CellCancelHandle] = []

    class _SyncHandle(CellCancelHandle):
        def cancel(
            self,
            message: str = "Python execution cancelled",
            *,
            timed_out: bool = False,
        ) -> bool:
            cancel_entered.set()
            release_cancel.wait(timeout=2.0)
            return super().cancel(message, timed_out=timed_out)

    racy = _SyncHandle()

    def _run_body() -> None:
        with _cell_timer(0.01, racy, timeout_seen.append):
            assert cancel_entered.wait(timeout=2.0)
        exited.set()

    t = threading.Thread(target=_run_body)
    t.start()
    try:
        assert cancel_entered.wait(timeout=2.0)
        time.sleep(0.05)
        assert not exited.is_set()
    finally:
        release_cancel.set()
        t.join(timeout=2.0)
    assert exited.is_set()
    assert racy.cancelled is True
    assert racy.timed_out is True
    assert timeout_seen == [racy]


def test_cell_cancel_handle_detach_pid_and_attach_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.code_policy import runtime as runtime_mod

    killed: list[int | None] = []
    monkeypatch.setattr(runtime_mod, "_kill_pid", killed.append)

    handle = CellCancelHandle()
    handle.attach_pid(None)
    handle.attach_pid(424242)
    handle.detach_pid()
    assert handle.cancel("late cancel") is True
    assert [pid for pid in killed if pid is not None] == []

    # attach_pid(None) on an already-cancelled handle is a safe no-op.
    handle.attach_pid(None)
    assert [pid for pid in killed if pid is not None] == []

    # attach_pid(int) on an already-cancelled handle kills immediately.
    handle.attach_pid(12345)
    assert killed[-1] == 12345


def test_resume_calls_when_unpaused_repauses_on_epoch_change_and_ignores_active_without_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. was_paused=False + _cancel_epoch change during toolkit.resume_calls() -> repause.
    robot1 = _BlockingToolkit(tmp_path / "robot1")
    provider1 = CodePolicyTools(robot1, output_dir=tmp_path / "p1")
    try:
        assert provider1._scheduler.paused is False
        orig_cancel = robot1.cancel_active_and_wait
        repause_calls = 0

        def _track_cancel(timeout_s=None):
            nonlocal repause_calls
            del timeout_s
            repause_calls += 1
            return orig_cancel()

        robot1.cancel_active_and_wait = _track_cancel

        def _bump_epoch_resume(timeout_s=None):
            del timeout_s
            with provider1._scheduler.condition:
                provider1._cancel_epoch += 1
            return Toolkit.resume_calls(robot1)

        robot1.resume_calls = _bump_epoch_resume
        with pytest.raises(RuntimeError):
            provider1.resume_calls(timeout_s=1.0)
        assert repause_calls == 1
        assert robot1._scheduler.paused is True
    finally:
        provider1.close()
        robot1.close()

    # 2. was_paused=False + active call appears with no cancel -> does NOT repause.
    robot2 = _BlockingToolkit(tmp_path / "robot2")
    provider2 = CodePolicyTools(robot2, output_dir=tmp_path / "p2")
    sentinel = object()
    try:
        assert provider2._scheduler.paused is False
        orig_cancel2 = robot2.cancel_active_and_wait
        cancel2_calls = 0

        def _track_cancel2(timeout_s=None):
            nonlocal cancel2_calls
            del timeout_s
            cancel2_calls += 1
            return orig_cancel2()

        robot2.cancel_active_and_wait = _track_cancel2

        def _add_active_resume(timeout_s=None):
            del timeout_s
            with provider2._scheduler.condition:
                provider2._scheduler.active.add(sentinel)  # type: ignore[arg-type]
            return Toolkit.resume_calls(robot2)

        robot2.resume_calls = _add_active_resume
        try:
            provider2.resume_calls(timeout_s=1.0)
            assert cancel2_calls == 0
        finally:
            with provider2._scheduler.condition:
                provider2._scheduler.active.discard(sentinel)  # type: ignore[arg-type]
    finally:
        provider2.close()
        robot2.close()


def test_resume_and_auto_resume_timeouts_mark_drain_incomplete_and_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import toolkit as toolkit_mod

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    # 1. Explicit resume_calls() timeout sets drain_incomplete and execution_uncertain.
    robot1 = _BlockingToolkit(tmp_path / "robot_r1")
    release1 = threading.Event()

    def _hanging_resume1(timeout_s=None):
        del timeout_s
        release1.wait(timeout=5.0)
        return True

    robot1.resume_calls = _hanging_resume1
    provider1 = CodePolicyTools(robot1, output_dir=tmp_path / "r1")
    try:
        assert provider1.cancel_active_and_wait(timeout_s=1.0) is True
        with pytest.raises(RuntimeError):
            provider1.resume_calls(timeout_s=0.05)
        assert provider1.drain_incomplete is True
        assert provider1.execution_uncertain is True
    finally:
        release1.set()
        provider1.close()
        robot1.close()

    # 2. Auto-resume timeout after internal cell timeout sets execution_uncertain.
    monkeypatch.setattr(toolkit_mod, "CLOSE_WAIT_TIMEOUT_S", 0.3)
    robot2 = _BlockingToolkit(tmp_path / "robot_r2")
    resume_entered2 = threading.Event()
    release2 = threading.Event()

    def _hanging_resume2(timeout_s=None):
        del timeout_s
        resume_entered2.set()
        release2.wait(timeout=5.0)
        return True

    robot2.resume_calls = _hanging_resume2
    provider2 = CodePolicyTools(robot2, output_dir=tmp_path / "r2", timeout_s=0.15)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_run, provider2, "robo.block()")
            try:
                assert robot2.entered.wait(timeout=3.0)
                assert robot2.stopping.wait(timeout=3.0)
            finally:
                robot2.release.set()
            res = fut.result(timeout=3.0)
        assert res["timed_out"] is True
        assert resume_entered2.is_set()
        assert provider2.drain_incomplete is True
        assert provider2.execution_uncertain is True
    finally:
        release2.set()
        provider2.close(timeout_s=0.3)
        robot2.close()


def test_python_timeout_draining_wait_timeout_marks_incomplete_and_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy import toolkit as toolkit_mod

    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    monkeypatch.setattr(toolkit_mod, "CLOSE_WAIT_TIMEOUT_S", 0.05)
    robot = _BlockingToolkit(tmp_path / "robot_td")
    provider = CodePolicyTools(robot, output_dir=tmp_path / "td")
    try:
        with provider._scheduler.condition:
            provider._timeout_draining = True
        _run(provider, "x = 1")
        assert provider._timeout_draining is True
        assert provider.drain_incomplete is True
        assert provider.execution_uncertain is True
    finally:
        with provider._scheduler.condition:
            provider._timeout_draining = False
            provider._scheduler.condition.notify_all()
        provider.close(timeout_s=0.3)
        robot.close()


def test_resume_calls_wait_timeout_marks_incomplete_and_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot_rw")
    provider = CodePolicyTools(robot, output_dir=tmp_path / "rw")
    sentinel = object()
    cancel_wait_called = False
    try:
        with provider._scheduler.condition:
            provider._scheduler.active.add(sentinel)
        try:
            with pytest.raises(RuntimeError):
                provider.resume_calls(timeout_s=0.05)
            assert provider.drain_incomplete is True
            assert provider.execution_uncertain is True
        finally:
            with provider._scheduler.condition:
                provider._scheduler.active.discard(sentinel)
                provider._scheduler.condition.notify_all()

        def _spy_cancel(*_args, **_kwargs):
            nonlocal cancel_wait_called
            cancel_wait_called = True
            return True

        monkeypatch.setattr(provider, "cancel_active_and_wait", _spy_cancel)
        provider.close()
        assert cancel_wait_called is False
    finally:
        provider.close()
        robot.close()


def test_code_policy_finish_description_replaces_tools_mode_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    class _RealFinishToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(dashboard_events=NullDashboardEventSink(), memory=None)

    robot = _RealFinishToolkit()
    provider = None
    try:
        underlying_finish = robot.get_tool("finish")
        assert underlying_finish is not None
        assert "recipe" in underlying_finish.description
        assert "audit" in underlying_finish.description

        provider = CodePolicyTools(robot, output_dir=tmp_path / "finish")
        rendered = code_policy_api_reference(provider.robot_tools())
        assert "recipe" not in rendered
        assert "audit" not in rendered
        assert "except/finally" in rendered

        code_finish = next(t for t in provider.robot_tools() if t.name == "finish")
        assert code_finish.input_schema == underlying_finish.input_schema
    finally:
        if provider is not None:
            provider.close()
        robot.close()


def test_auto_resume_exception_marks_incomplete_and_writes_cell_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot_auto_exc")

    def _raising_resume(timeout_s=None):
        del timeout_s
        raise RuntimeError("auto resume boom")

    robot.resume_calls = _raising_resume
    provider = CodePolicyTools(robot, output_dir=tmp_path / "auto_exc", timeout_s=0.15)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_run, provider, "robo.block()")
            try:
                assert robot.entered.wait(timeout=3.0)
                assert robot.stopping.wait(timeout=3.0)
            finally:
                robot.release.set()
            res = fut.result(timeout=3.0)
        assert res["timed_out"] is True
        assert provider.drain_incomplete is True
        assert provider.execution_uncertain is True
        artifact_path = tmp_path / "auto_exc" / "code_policy" / "cell_000001.json"
        assert artifact_path.is_file()
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        assert artifact["timed_out"] is True
    finally:
        provider.close(timeout_s=0.3)
        robot.close()


def test_resume_calls_exception_marks_incomplete_and_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _BlockingToolkit(tmp_path / "robot_res_exc")

    def _raising_resume(timeout_s=None):
        del timeout_s
        raise RuntimeError("resume boom")

    robot.resume_calls = _raising_resume
    provider = CodePolicyTools(robot, output_dir=tmp_path / "res_exc")
    try:
        assert provider.cancel_active_and_wait(timeout_s=1.0) is True
        with pytest.raises(RuntimeError, match="Robot toolkit resume failed"):
            provider.resume_calls(timeout_s=1.0)
        assert provider.drain_incomplete is True
        assert provider.execution_uncertain is True
    finally:
        provider.close(timeout_s=0.3)
        robot.close()

    # AM F1: _cancel_error takes precedence over _drain_incomplete in resume_calls().
    robot_ce = _BlockingToolkit(tmp_path / "robot_cancel_err")
    provider_ce = CodePolicyTools(robot_ce, output_dir=tmp_path / "cancel_err")
    try:
        cause = RuntimeError("underlying cancel exploded")
        with provider_ce._scheduler.condition:
            provider_ce._cancel_error = cause
            provider_ce._drain_incomplete = True
        with pytest.raises(RuntimeError, match="Robot cancellation failed") as exc_info:
            provider_ce.resume_calls(timeout_s=1.0)
        assert exc_info.value.__cause__ is cause
    finally:
        with provider_ce._scheduler.condition:
            provider_ce._cancel_error = None
        provider_ce.close(timeout_s=0.3)
        robot_ce.close()


def test_cancel_drain_failure_and_operator_tool_mark_execution_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    release = threading.Event()
    robot = _BlockingToolkit(tmp_path / "robot_uncertain")
    robot.cancel_active_and_wait = lambda: release.wait(timeout=2.0)
    provider = CodePolicyTools(robot, output_dir=tmp_path / "uncertain")
    try:
        assert provider.cancel_active_and_wait(timeout_s=0.05) is False
        assert provider.drain_incomplete is True
        assert provider.execution_uncertain is True
    finally:
        release.set()
        provider.close(timeout_s=0.3)
        robot.close()

    op_robot = _BlockingToolkit(tmp_path / "robot_op_uncertain")

    @tool
    def request_scene_reset(reason: str) -> ToolResult:
        """Reset scene."""
        return ToolResult(data={"reason": reason}, execution_uncertain=True)

    op_robot.add_tool(request_scene_reset)
    op_provider = CodePolicyTools(op_robot, output_dir=tmp_path / "op_uncertain")
    try:
        op_provider.execute_tool("request_scene_reset", {"reason": "stuck"})
        assert op_provider.execution_uncertain is True
    finally:
        op_provider.close(timeout_s=0.3)
        op_robot.close()
