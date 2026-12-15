# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""CodePolicyTools dispatch, capture, finish, operator gates, and drain behavior."""

from __future__ import annotations

import json
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import pytest

from rpent.cli.policy import planner_policy
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.prompt.code_policy import code_policy_api_reference
from rpent.robots.prompt_bundle import PromptBundle
from rpent.session import EnvState, Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils.logging import init_output_dir

from .conftest import BlockingToolkit, run_cell


def test_default_code_prompt_and_dispatch_without_model(tmp_path):
    init_output_dir(tmp_path)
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
        assert "robo.native_status" in prompt
        assert "Use direct tools." not in prompt and "robo.use_model" not in prompt
        external_call = "getattr(robo, '3d-dock__read-status')"
        assert f"{external_call}(**arguments)" in prompt
        assert (
            run_cell(
                policy,
                f'print(robo.native_status()["ready"], {external_call}()["ready"])',
            )["stdout"]
            == "True True\n"
        )
        assert (
            run_cell(policy, "robo.use_model()")["exception"]["type"]
            == "AttributeError"
        )
        assert robot.execute_tool("use_model", {}).is_error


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
        run_cell(provider, "robo.move(distance=1)")
    _, child = state.tool_call_records()
    assert child.status == "not_executed"
    assert child.started_at is None and child.ended_at is None
    assert child.feedback.data["code"] == "tool_cancelled"
    assert robot.observations == []


@pytest.mark.parametrize("include_images", [False, True])
def test_python_returns_finish_without_closing_borrowed_robot(
    make_policy, include_images, tmp_path
):
    provider, robot = make_policy(timeout_s=1.0, include_images=include_images)
    assert run_cell(provider, "x = 1")["exception"] is None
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
    assert run_cell(provider, "x = 2")["code"] == "tool_cancelled"
    provider.close()
    assert not robot.execute_tool("move", {"distance": 1}).is_error


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_are_only_available_as_top_level_tools(tmp_path, name):
    init_output_dir(tmp_path)
    robot = BlockingToolkit(tmp_path / "robot")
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
        result = run_cell(provider, f"robo.{name}(message='inside Python')")
        assert result["exception"]["type"] == "AttributeError"
        top_level = provider.execute_tool(name, {"message": "top level"})
        assert top_level.data == {"status": "confirmed"}
        assert requests == ["top level"]
    finally:
        provider.close()
        robot.close()


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_do_not_double_capture_with_trajectory_recording(
    tmp_path, name
):
    init_output_dir(tmp_path)
    robot = BlockingToolkit(tmp_path / "robot")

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
def test_concurrent_cancels_wait_on_same_drain_and_report_error(tmp_path, fail_drain):
    init_output_dir(tmp_path)
    robot = BlockingToolkit(tmp_path / "robot")
    if fail_drain:
        orig_cancel = robot.cancel_active_and_wait

        def failing_cancel():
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


def test_timeout_during_finish_keeps_cell_record_and_planner_result_consistent(
    tmp_path,
):
    init_output_dir(tmp_path)
    robot = BlockingToolkit(tmp_path / "robot")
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


def test_resume_during_active_drain_keeps_inner_toolkit_paused(tmp_path):
    init_output_dir(tmp_path)
    robot = BlockingToolkit(tmp_path / "robot")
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
