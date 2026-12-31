# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""One-shot sandboxed Python cell execution via ``pydantic-monty`` and lifecycle."""

import json
import logging
import threading
import time
from argparse import Namespace
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli.policy import planner_policy
from rpent.code_policy import toolkit as cp_toolkit
from rpent.code_policy.runtime import CellOutcome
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
        self.resume_count = 0
        self.observations: list[dict] = []
        self.moves: list[int] = []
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
        self.moves.append(distance)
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

    def resume_calls(self) -> None:
        self.resume_count += 1
        super().resume_calls()


@contextmanager
def _policy_ctx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    subdir: str = "",
    timeout_s: float | None = None,
    max_calls: int | None = None,
    include_images: bool | None = None,
    extra_tools: tuple = (),
    replace_tools: tuple = (),
    provider_cls: type[CodePolicyTools] = CodePolicyTools,
) -> Iterator[tuple[CodePolicyTools, _BlockingToolkit]]:
    root = tmp_path / subdir if subdir else tmp_path
    monkeypatch.setattr(logging_module, "_output_dir", root)
    robot = _BlockingToolkit(root / "robot")
    if extra_tools:
        robot.add_tools(extra_tools)
    for t in replace_tools:
        robot.add_tool(t, replace=True)
    kwargs: dict = {"output_dir": root}
    if timeout_s is not None:
        kwargs["timeout_s"] = timeout_s
    if max_calls is not None:
        kwargs["max_calls"] = max_calls
    if include_images is not None:
        kwargs["include_images"] = include_images
    provider = provider_cls(robot, **kwargs)
    try:
        yield provider, robot
    finally:
        robot.release.set()
        provider.stop_calls()
        robot.stop_calls()


@pytest.fixture
def policy(tmp_path, monkeypatch):
    with _policy_ctx(tmp_path, monkeypatch) as pair:
        yield pair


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
        provider,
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
                provider,
                f'print(robo.native_status()["ready"], {external_call}()["ready"])',
            )["stdout"]
            == "True True\n"
        )
        assert (
            _run(provider, "robo.use_model()")["exception"]["type"] == "AttributeError"
        )
        assert robot.execute_tool("use_model", {}).is_error


def test_one_shot_isolation_does_not_persist_locals_or_functions(policy):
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


def test_pre_cancelled_cell_does_not_overwrite_prior_artifact_or_duplicate_id(
    tmp_path, monkeypatch
):
    from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools

    with _policy_ctx(tmp_path, monkeypatch, provider_cls=StatelessCodePolicyTools) as (
        provider,
        _,
    ):
        assert isinstance(provider, StatelessCodePolicyTools)
        provider.begin_turn(1)
        assert _run(provider, "memo['k'] = 'first'")["outcome"] == "completed"
        cp_dir = tmp_path / "code_policy"
        cell1_path = cp_dir / "cell_000001.json"
        cell1_before = cell1_path.read_text(encoding="utf-8")

        provider.begin_turn(2)
        cancel_ev = threading.Event()
        cancel_ev.set()
        op = SimpleNamespace(on_cancel=lambda _cb: lambda: None, cancel_event=cancel_ev)
        monkeypatch.setattr(cp_toolkit, "current_tool_operation", lambda: op)
        res = _run(provider, "robo.move(distance=99)")
        assert res["outcome"] == CellOutcome.CANCELLED.value
        assert res["cell"] == 0
        assert cell1_path.read_text(encoding="utf-8") == cell1_before
        assert not (cp_dir / "cell_000000.json").exists()
        assert not (cp_dir / "cell_000000.py").exists()
        assert not (cp_dir / "cell_000002.py").exists()
        assert provider.last_cell_record is not None
        assert provider.last_cell_record.cell_id == 2
        assert provider.last_cell_record.stop_reason == "interrupted"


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


@pytest.mark.parametrize(
    "readonly, override, expected",
    [(True, None, False), (True, True, True), (False, False, False)],
)
def test_interrupted_cell_call_respects_robot_side_effect_policy(
    tmp_path, monkeypatch, readonly, override, expected
):
    @tool(readonly=readonly, uncertain_on_error=override)
    def probe() -> ToolResult:
        return ToolResult(data={"interrupted": True})

    with _policy_ctx(tmp_path, monkeypatch, extra_tools=(probe,)) as (provider, _):
        result = _run(provider, "robo.probe()")
        assert result["outcome"] == CellOutcome.CANCELLED.value
        assert provider.execution_uncertain is expected


def test_nested_call_cancelled_before_admission_has_no_execution_times(policy):
    provider, robot = policy
    state = robot.state
    state.start_task(instruction="Move.", config=Payload("test", {}))
    cell_id = state.register_tool_call(
        planner_id=None, name="python", arguments=Payload("test", {})
    )
    robot.cancel_active_and_wait()
    with ToolCallCapture(state, cell_id).bind():
        res = _run(provider, "robo.move(distance=1)")
    assert res["outcome"] == CellOutcome.CANCELLED.value
    assert res["interrupted"] is True
    assert res["timed_out"] is False
    _, child = state.tool_call_records()
    assert child.status == "not_executed"
    assert child.started_at is None and child.ended_at is None
    assert child.feedback.data["code"] == "tool_cancelled"
    assert robot.observations == []
    assert provider.execution_uncertain is True


def test_slow_robot_call_crossing_deadline_finishes_naturally_without_cancelling_robot(
    policy,
):
    provider, robot = policy
    assert _run(provider, "memo['kept'] = 123")["outcome"] == "completed"
    provider._timeout_s = 0.5
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            _run,
            provider,
            "memo['kept'] = 999\nrobo.block()\nrobo.move(distance=99)\nprint('unreachable')\n",
        )
        try:
            assert robot.entered.wait(timeout=3.0)
            time.sleep(0.6)
            assert robot.cancel_count == 0
        finally:
            robot.release.set()
        result = fut.result(timeout=5.0)

    assert result["outcome"] == CellOutcome.TIMED_OUT.value
    assert result["timed_out"] is True
    assert result["interrupted"] is True
    assert result["stdout"] == ""
    assert result["memo"] == {"kept": 123}
    assert provider.memo == {"kept": 123}
    assert robot.cancel_count == 0
    assert robot.resume_count == 0
    assert robot.moves == []

    # Scheduler stays unpaused: next cell runs directly without resume_calls().
    follow_up = _run(provider, "print(robo.move(distance=7)['distance'])")
    assert follow_up["outcome"] == CellOutcome.COMPLETED.value
    assert follow_up["stdout"] == "7\n"
    assert robot.moves == [7]


def test_external_cancel_during_python_loop_pauses_and_requires_resume(
    tmp_path, monkeypatch
):
    in_cell = threading.Event()

    @tool(readonly=True)
    def mark_started() -> ToolResult:
        in_cell.set()
        return ToolResult(data={"ok": True})

    with _policy_ctx(
        tmp_path, monkeypatch, timeout_s=5.0, extra_tools=(mark_started,)
    ) as (provider, robot):
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(
                _run,
                provider,
                "x = 41\nrobo.mark_started()\nwhile True:\n    pass\n",
            )
            assert in_cell.wait(timeout=3.0)
            provider.cancel_active_and_wait()
            result = running.result(timeout=5.0)

        assert result["cell"] == 1
        assert result["outcome"] == CellOutcome.CANCELLED.value
        assert result["interrupted"] is True
        assert result["timed_out"] is False
        assert robot.cancel_count == 1
        assert _run(provider, "42")["code"] == "tool_cancelled"

        provider.resume_calls()
        assert robot.resume_count == 1
        assert _run(provider, "print(x)")["exception"]["type"] == "NameError"
        assert _run(provider, "print(6 * 7)")["stdout"] == "42\n"


def test_external_cancel_during_robot_call_drains_and_requires_resume(policy):
    provider, robot = policy
    provider._timeout_s = 5.0
    assert _run(provider, "memo['kept'] = 123")["outcome"] == "completed"
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(
            _run, provider, "x = 41\nmemo['kept'] = 777\nrobo.block()"
        )
        try:
            assert robot.entered.wait(3)
            stop = pool.submit(provider.cancel_active_and_wait)
            assert robot.stopping.wait(3)
            assert not running.done()
            assert not stop.done()
        finally:
            robot.release.set()
        result = running.result(timeout=3)
        stop.result(timeout=3)

    assert result["outcome"] == CellOutcome.CANCELLED.value
    assert result["interrupted"] is True
    assert result["timed_out"] is False
    assert result["memo"] == {"kept": 123}
    assert provider.memo == {"kept": 123}
    assert robot.cancel_count == 1
    assert _run(provider, "42")["code"] == "tool_cancelled"

    provider.resume_calls()
    assert robot.resume_count == 1
    assert _run(provider, "print(x)")["exception"]["type"] == "NameError"
    assert _run(provider, "print(memo['kept'])")["stdout"] == "123\n"


def test_external_cancel_when_idle_pauses_both_and_stop_calls_resumes(policy):
    provider, robot = policy
    provider.cancel_active_and_wait()
    assert robot.cancel_count == 1
    assert provider._scheduler.paused is True
    assert robot._scheduler.paused is True
    assert _run(provider, "42")["code"] == "tool_cancelled"
    assert robot.execute_tool("move", {"distance": 1}).data["code"] == "tool_cancelled"

    provider.stop_calls()
    assert robot.resume_count == 1
    assert robot._scheduler.paused is False
    assert robot.execute_tool("move", {"distance": 2}).data == {"distance": 2}


def test_direct_underlying_interrupt_stops_cell_without_claiming_underlying_pause(
    tmp_path, monkeypatch
):
    @tool
    def flaky_move(distance: int) -> ToolResult:
        """Return a direct tool_cancelled payload simulating external interrupt."""
        del distance
        return ToolResult(
            data={
                "error": "stopped externally",
                "code": "tool_cancelled",
                "interrupted": True,
            }
        )

    with _policy_ctx(tmp_path, monkeypatch, extra_tools=(flaky_move,)) as (
        provider,
        robot,
    ):
        res = _run(
            provider,
            "robo.flaky_move(distance=1)\nrobo.move(distance=5)\nprint('unreachable')\n",
        )
        assert res["outcome"] == CellOutcome.CANCELLED.value
        assert res["interrupted"] is True
        assert res["timed_out"] is False
        assert res["stdout"] == ""
        assert robot.moves == []
        assert provider.execution_uncertain is True
        assert provider._paused_underlying is False

        # Provider scheduler is paused, but resume_calls() does NOT unpause underlying.
        assert _run(provider, "42")["code"] == "tool_cancelled"
        robot.cancel_active_and_wait()
        assert robot._scheduler.paused is True
        provider.resume_calls()
        assert robot.resume_count == 0
        assert robot._scheduler.paused is True
        assert provider._scheduler.paused is False


@pytest.mark.parametrize("include_images", [False, True])
def test_python_returns_finish_without_closing_borrowed_robot(
    policy, include_images, tmp_path
):
    provider, robot = policy
    provider._image_delivery = "all" if include_images else "none"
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

    # finish -> cancel_active_and_wait() -> stop_calls() performs zero redundant
    # pause/resume calls on the underlying toolkit.
    provider.cancel_active_and_wait()
    provider.stop_calls()
    assert robot.cancel_count == 0
    assert robot.resume_count == 0
    assert not robot.execute_tool("move", {"distance": 1}).is_error


def test_finish_accepted_before_cancel_latches_verdict_and_skips_underlying_pause_resume(
    tmp_path, monkeypatch
):
    finish_entered = threading.Event()
    finish_release = threading.Event()

    @tool(name="finish")
    def slow_finish() -> ToolResult:
        finish_entered.set()
        if not finish_release.wait(5):
            raise RuntimeError("Test did not release finish")
        return ToolResult(data={"_finish": True})

    try:
        with _policy_ctx(
            tmp_path, monkeypatch, timeout_s=5.0, replace_tools=(slow_finish,)
        ) as (provider, robot):
            with ThreadPoolExecutor(max_workers=2) as pool:
                running = pool.submit(
                    provider.execute_tool, "python", {"code": "robo.finish()"}
                )
                try:
                    assert finish_entered.wait(3)
                    stop = pool.submit(provider.cancel_active_and_wait)
                    assert robot.stopping.wait(3)
                finally:
                    finish_release.set()
                result = running.result(timeout=3)
                stop.result(timeout=3)

            assert result.data == {"_finish": True}
            assert provider.finish_result == {"_finish": True}
            cell = json.loads(
                (tmp_path / "code_policy" / "cell_000001.json").read_text(
                    encoding="utf-8"
                )
            )
            assert cell["finished"] is True

            # Subsequent idle cancel_active_and_wait() does NOT pause underlying again.
            cancel_count_after_race = robot.cancel_count
            provider.cancel_active_and_wait()
            assert robot.cancel_count == cancel_count_after_race
    finally:
        finish_release.set()


def test_stop_calls_catches_and_logs_resume_error_without_masking_primary_exception(
    tmp_path, monkeypatch, caplog
):
    # Case 1: unresumed external cancel where resume_calls() fails during stop_calls().
    with _policy_ctx(tmp_path, monkeypatch, subdir="p1") as (provider1, robot1):

        def _failing_resume1() -> None:
            raise RuntimeError("resume boom 1")

        robot1.resume_calls = _failing_resume1
        provider1.cancel_active_and_wait()
        with caplog.at_level(logging.WARNING):
            provider1.stop_calls()
        assert (
            "resume_calls() raised during CodePolicyTools.stop_calls()" in caplog.text
        )

    # Case 2: active call during stop_calls() where cancel fails AND resume fails ->
    # primary cancel exception is NOT masked.
    with _policy_ctx(tmp_path, monkeypatch, subdir="p2") as (provider2, robot2):

        def _failing_cancel2() -> None:
            robot2.stopping.set()
            Toolkit.cancel_active_and_wait(robot2)
            raise RuntimeError("cancel boom")

        def _failing_resume2() -> None:
            raise RuntimeError("resume boom 2")

        robot2.cancel_active_and_wait = _failing_cancel2
        robot2.resume_calls = _failing_resume2
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                running = pool.submit(_run, provider2, "robo.block()")
                try:
                    assert robot2.entered.wait(3)
                    closing = pool.submit(provider2.stop_calls)
                    assert robot2.stopping.wait(3)
                finally:
                    robot2.release.set()
                running.result(timeout=3)
                with caplog.at_level(logging.WARNING):
                    with pytest.raises(RuntimeError, match="cancel boom"):
                        closing.result(timeout=3)
            assert provider2.execution_uncertain is True
            assert (
                "resume_calls() raised during CodePolicyTools.stop_calls()"
                in caplog.text
            )
        finally:
            del robot2.cancel_active_and_wait
            del robot2.resume_calls


def test_resume_calls_waits_for_active_calls_and_only_resumes_when_paused_by_us(
    tmp_path, monkeypatch
):
    with _policy_ctx(tmp_path, monkeypatch) as (provider, robot):
        # 1. resume_calls() waits for active drain before resuming.
        with ThreadPoolExecutor(max_workers=3) as pool:
            running = pool.submit(_run, provider, "robo.block()")
            try:
                assert robot.entered.wait(3)
                cancel = pool.submit(provider.cancel_active_and_wait)
                assert robot.stopping.wait(3)
                resume = pool.submit(provider.resume_calls)
                time.sleep(0.05)
                assert not resume.done()
            finally:
                robot.release.set()
            running.result(timeout=3)
            cancel.result(timeout=3)
            resume.result(timeout=3)
        assert robot.resume_count == 1
        assert robot.execute_tool("move", {"distance": 1}).data == {"distance": 1}

        # 2. External pause on robot is NOT undone by provider.resume_calls().
        robot.cancel_active_and_wait()
        assert robot._scheduler.paused is True
        assert provider._paused_underlying is False
        provider.resume_calls()
        assert robot.resume_count == 1
        assert robot._scheduler.paused is True

        # 3. resume_calls() after stop_calls() is an idempotent no-op.
        provider.stop_calls()
        provider.resume_calls()
        assert robot.resume_count == 1
        assert _run(provider, "42")["code"] == "tool_cancelled"


def test_concurrent_cancels_propagate_error_and_mark_uncertain(tmp_path, monkeypatch):
    with _policy_ctx(tmp_path, monkeypatch) as (provider, robot):
        orig_cancel = robot.cancel_active_and_wait

        def failing_cancel() -> None:
            orig_cancel()
            raise RuntimeError("robot stop failed")

        robot.cancel_active_and_wait = failing_cancel
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                running = pool.submit(_run, provider, "robo.block()")
                try:
                    assert robot.entered.wait(3)
                    cancel1 = pool.submit(provider.cancel_active_and_wait)
                    assert robot.stopping.wait(3)
                    cancel2 = pool.submit(provider.cancel_active_and_wait)
                    time.sleep(0.05)
                    assert not cancel1.done()
                    assert not cancel2.done()
                finally:
                    robot.release.set()
                running.result(timeout=3)
                with pytest.raises(RuntimeError, match="robot stop failed"):
                    cancel1.result(timeout=3)
                with pytest.raises(RuntimeError, match="robot stop failed"):
                    cancel2.result(timeout=3)
            assert provider.execution_uncertain is True
        finally:
            robot.cancel_active_and_wait = orig_cancel
            provider.stop_calls()
            assert robot.resume_count == 1


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_are_only_available_as_top_level_tools(
    tmp_path, monkeypatch, name
):
    requests = []

    @tool(name=name, readonly=True)
    def request(message: str) -> ToolResult:
        requests.append(message)
        return ToolResult(data={"status": "confirmed"})

    with _policy_ctx(tmp_path, monkeypatch, extra_tools=(request,)) as (provider, _):
        assert {item.name for item in provider.list_tools()} == {"python", name}
        assert f"robo.{name}" not in code_policy_api_reference(provider.robot_tools())
        result = _run(provider, f"robo.{name}(message='inside Python')")
        assert result["exception"]["type"] == "AttributeError"
        top_level = provider.execute_tool(name, {"message": "top level"})
        assert top_level.data == {"status": "confirmed"}
        assert requests == ["top level"]


@pytest.mark.parametrize("name", ["request_scene_reset", "request_operator_verdict"])
def test_operator_requests_do_not_double_capture_with_trajectory_recording(
    tmp_path, monkeypatch, name
):
    uncertain = {"flag": False}

    @tool(name=name, readonly=True)
    def request(message: str) -> ToolResult:
        return ToolResult(
            data={"status": "confirmed"},
            images=[b"img"],
            execution_uncertain=uncertain["flag"],
        )

    with _policy_ctx(
        tmp_path, monkeypatch, include_images=False, extra_tools=(request,)
    ) as (provider, robot):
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
        uncertain["flag"] = True
        provider.execute_tool(name, {"message": "uncertain"})
        assert provider.execution_uncertain is True

        provider.cancel_active_and_wait()
        cancelled = provider.execute_tool(name, {"message": "while paused"})
        assert cancelled.data["code"] == "tool_cancelled"
        assert cancelled.data["interrupted"] is True


def test_execute_host_tool_and_has_readonly_underlying_tool(tmp_path, monkeypatch):
    @tool(readonly=True)
    def read_sensor(channel: str) -> ToolResult:
        return ToolResult(data={"channel": channel, "value": 42})

    with _policy_ctx(
        tmp_path, monkeypatch, subdir="host", extra_tools=(read_sensor,)
    ) as (provider, _):
        assert provider.has_readonly_underlying_tool("read_sensor") is True
        assert provider.has_readonly_underlying_tool("move") is False
        assert provider.has_readonly_underlying_tool("missing") is False

        provider.set_tool_budget(1)
        res = provider.execute_host_tool("read_sensor", {"channel": "temp"})
        assert res.data == {"channel": "temp", "value": 42}
        assert provider.tool_calls_used == 0

        unknown = provider.execute_host_tool("missing", {})
        assert "unknown tool" in unknown.data["error"]

        with pytest.raises(ValueError, match="readonly"):
            provider.execute_host_tool("move", {"distance": 1})


def test_calls_jsonl_records_cell_calls_and_errors(tmp_path, monkeypatch):
    @tool(readonly=True)
    def boom() -> ToolResult:
        raise RuntimeError("kaboom")

    with _policy_ctx(
        tmp_path, monkeypatch, subdir="log", max_calls=3, extra_tools=(boom,)
    ) as (provider, _):
        res = _run(
            provider,
            "robo.move(distance=3)\nrobo.move(distance=4)\nrobo.boom()\n",
        )
        assert res["exception"] is None
        lines = (
            (tmp_path / "log" / "code_policy" / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        entries = [json.loads(line) for line in lines]
        assert len(entries) == 3
        assert [e["call"] for e in entries] == [1, 2, 3]
        assert [e["tool"] for e in entries] == ["move", "move", "boom"]
        assert [e["arguments"] for e in entries] == [
            {"distance": 3},
            {"distance": 4},
            {},
        ]
        assert all(isinstance(e["elapsed_s"], float) for e in entries)
        assert entries[0]["result"] == {"distance": 3}
        assert entries[2]["result"]["error"] == "kaboom"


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


def test_code_policy_preserves_robot_finish_description(tmp_path, monkeypatch):
    @tool(name="finish")
    def custom_finish(status: str, summary: str) -> ToolResult:
        """Stop the run. A fresh native status query is authoritative."""
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})

    with _policy_ctx(
        tmp_path, monkeypatch, subdir="custom-finish", replace_tools=(custom_finish,)
    ) as (provider, _):
        rendered = code_policy_api_reference(provider.robot_tools())
        assert "fresh native status query is authoritative" in rendered

    with _policy_ctx(tmp_path, monkeypatch, subdir="default-finish") as (provider, _):
        rendered = code_policy_api_reference(provider.robot_tools())
        assert "### robo.finish(" in rendered


def test_code_policy_cancel_interrupts_time_sleep(tmp_path, monkeypatch):
    from rpent.code_policy import runtime as runtime_mod

    orig_sleep = runtime_mod._sleep_interruptible
    entered = threading.Event()

    def _wrapped_sleep(seconds, **kwargs):
        entered.set()
        return orig_sleep(seconds, **kwargs)

    monkeypatch.setattr(runtime_mod, "_sleep_interruptible", _wrapped_sleep)
    with _policy_ctx(
        tmp_path,
        monkeypatch,
        subdir="cancel-sleep",
        timeout_s=10.0,
    ) as (provider, _):
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                _run,
                provider,
                "import time\nmemo['k'] = 1\ntime.sleep(5.0)\n",
            )
            assert entered.wait(timeout=5.0)
            time.sleep(0.02)
            cancel_at = time.monotonic()
            provider.cancel_active_and_wait()
            result = running.result(timeout=5.0)
            wake_elapsed = time.monotonic() - cancel_at
        assert result["outcome"] == CellOutcome.CANCELLED.value
        assert provider.memo == {}
        assert wake_elapsed < 1.5


def test_stop_calls_waits_for_concurrent_idle_cancel_drain_before_resuming(
    tmp_path, monkeypatch
):
    drain_entered = threading.Event()
    drain_release = threading.Event()
    events: list[str] = []

    with _policy_ctx(tmp_path, monkeypatch, subdir="drain-race") as (provider, robot):
        orig_cancel = robot.cancel_active_and_wait
        orig_resume = robot.resume_calls

        def _slow_cancel() -> None:
            events.append("cancel_enter")
            drain_entered.set()
            try:
                assert drain_release.wait(3.0)
                orig_cancel()
            finally:
                events.append("cancel_exit")

        def _tracked_resume() -> None:
            events.append("resume")
            orig_resume()

        robot.cancel_active_and_wait = _slow_cancel
        robot.resume_calls = _tracked_resume
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                cancelling = pool.submit(provider.cancel_active_and_wait)
                assert drain_entered.wait(3.0)
                stopping = pool.submit(provider.stop_calls)
                time.sleep(0.05)
                assert not stopping.done()
                assert "resume" not in events
                drain_release.set()
                cancelling.result(timeout=3.0)
                stopping.result(timeout=3.0)
        finally:
            drain_release.set()
            del robot.cancel_active_and_wait
            del robot.resume_calls

        assert events == ["cancel_enter", "cancel_exit", "resume"]
        assert robot.resume_count == 1
        assert robot._scheduler.paused is False


def test_stop_calls_preserves_graceful_termination_over_resume_keyboard_interrupt(
    tmp_path, monkeypatch
):
    from rpent.utils.teardown import GracefulTermination

    with _policy_ctx(tmp_path, monkeypatch, subdir="signal-preserve") as (
        provider,
        robot,
    ):

        def _sigterm_cancel() -> None:
            robot.stopping.set()
            Toolkit.cancel_active_and_wait(robot)
            raise GracefulTermination(15)

        def _ki_resume() -> None:
            raise KeyboardInterrupt("ctrl-c during resume")

        robot.cancel_active_and_wait = _sigterm_cancel
        robot.resume_calls = _ki_resume
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                running = pool.submit(_run, provider, "robo.block()")
                try:
                    assert robot.entered.wait(3.0)
                    closing = pool.submit(provider.stop_calls)
                    assert robot.stopping.wait(3.0)
                finally:
                    robot.release.set()
                running.result(timeout=3.0)
                with pytest.raises(GracefulTermination) as exc_info:
                    closing.result(timeout=3.0)
            assert exc_info.value.signum == 15
            assert provider.execution_uncertain is True
            assert provider._paused_underlying is True
        finally:
            del robot.cancel_active_and_wait
            del robot.resume_calls
