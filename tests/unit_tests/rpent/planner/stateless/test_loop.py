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

"""Offline unit tests for StatelessCodeLoop orchestration, retries, cancellation, and artifacts."""

from __future__ import annotations

import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import PlannerCancellation
from rpent.planner.stateless import loop as loop_mod
from rpent.planner.stateless import retry as retry_mod
from rpent.planner.stateless.backends.api import ApiStatelessBackend
from rpent.planner.stateless.contracts import (
    BackendTurnResult,
    InputTokenBudgetExceeded,
)
from rpent.planner.stateless.history import FEEDBACK_POLICY, HISTORY_INPUT_POLICY
from rpent.planner.stateless.loop import StatelessCodeLoop
from rpent.planner.stateless.observation import (
    extract_observation as _extract_observation,
)
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.session import EnvState, Payload
from rpent.session.base import StepRecord
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, current_tool_operation

from .conftest import (
    FakeBackend,
    RecordingSink,
    bind_inprocess_executor,
    finalize_libero,
    make_fake_policy,
)


def _solve(
    backend: Any,
    policy: StatelessCodePolicyTools,
    out: Path,
    *,
    max_turns: int = 5,
    loop_kw: dict[str, Any] | None = None,
    solve_kw: dict[str, Any] | None = None,
) -> Any:
    return StatelessCodeLoop(backend=backend, output_dir=out, **(loop_kw or {})).solve(
        system_prompt="SYS",
        user_message="task",
        toolkit=policy,
        max_turns=max_turns,
        **(solve_kw or {}),
    )


def _err(error: str, *, retryable: bool = True, **meta: Any) -> BackendTurnResult:
    return BackendTurnResult(
        code=None, status="error", error=error, retryable=retryable, metadata=meta
    )


class _BlockingBackend:
    transport_name, model_name = "api", "fake-v1"

    def __init__(self, *, raise_exc: Exception | None = None) -> None:
        self.entered, self.cancelled, self._raise_exc = (
            threading.Event(),
            threading.Event(),
            raise_exc,
        )

    def submit_turn(self, **_kw: Any) -> BackendTurnResult:
        self.entered.set()
        assert self.cancelled.wait(30.0)
        if self._raise_exc is not None:
            raise self._raise_exc
        return BackendTurnResult(code=None, status="cancelled", error="cancelled")

    def cancel(self) -> None:
        self.cancelled.set()

    def close(self) -> None:
        return None


def test_loop_multi_turn_history_artifacts_and_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot, policy = make_fake_policy(tmp_path, timeout_s=600.0, max_calls=32)

    def _run(_code: str, n: int) -> dict[str, Any]:
        if n == 1:
            policy._dispatch("ground", {"pixel_xy": [100, 200]})
            policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3]})
        else:
            policy._dispatch("finish", {"status": "success", "summary": "done"})
        return {}

    bind_inprocess_executor(policy, monkeypatch, _run)
    meta1 = {
        "usage_observed": True,
        "usage_detail": {"total": {"input_tokens": 1000}},
    }
    turns = [
        BackendTurnResult(
            code="robo.ground(pixel_xy=[100, 200])\nrobo.move_pose(xyz=[0.1, 0.2, 0.3])",
            accepted_cell={"accepted": True, "cell_id": "cell_000001"},
            tool_call_id="tc_1",
            input_tokens=1000,
            cached_input_tokens=400,
            output_tokens=50,
            requests=1,
            metadata=meta1,
        ),
        BackendTurnResult(
            code="robo.finish(status='success', summary='done')",
            accepted_cell={"accepted": True, "cell_id": "cell_000002"},
            tool_call_id="tc_2",
            input_tokens=1200,
            cached_input_tokens=500,
            output_tokens=60,
            requests=1,
        ),
    ]
    backend, sink = FakeBackend(turns), RecordingSink()
    with closing(policy):
        res = _solve(
            backend, policy, tmp_path, max_turns=10, loop_kw={"dashboard_events": sink}
        )
    s = res.stats
    assert (
        backend.closed
        and res.error is None
        and res.stop_reason == "native_task_success"
    )
    assert (
        s["turns_used"],
        s["cells_executed"],
        s["tool_calls"],
        s["total_input_tokens"],
        s["total_cached_input_tokens"],
        s["total_output_tokens"],
    ) == (2, 2, 3, 2200, 900, 110)
    assert robot.observe_calls == 2 and len(sink.events) >= 4
    t1, t2 = backend.calls
    assert t2["user_text"].startswith(t1["user_text"].split("CURRENT_CONTEXT", 1)[0])
    assert (t1["context"]["history_policy"], t1["context"]["feedback_policy"]) == (
        HISTORY_INPUT_POLICY,
        FEEDBACK_POLICY,
    )
    assert "PRIVATE_STDOUT" not in t2["user_text"] and t2["context"]["session_history"][
        0
    ]["act_range"] == [0, 2]
    report = json.loads((tmp_path / "stateless/report.json").read_text("utf-8"))
    assert (
        report["stop_reason"],
        report["cells"],
        report["calls"],
        report["tokens"]["input"],
    ) == ("native_task_success", 2, 3, 2200)
    turn1 = json.loads((tmp_path / "stateless/turn_0001.json").read_text("utf-8"))
    assert turn1["usage"]["detail"] == meta1["usage_detail"]


@pytest.mark.parametrize(
    ("case", "exp_reason", "exp_cat", "exp_valid", "exp_err"),
    [
        ("observe_error", "host_error", "error", False, True),
        ("cell_budget", "cell_budget", "budget", True, False),
        ("environment_terminal", "environment_terminal", "budget", True, False),
        ("execution_state_unknown", "execution_state_unknown", "error", False, True),
    ],
)
def test_loop_execution_stop_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    exp_reason: str,
    exp_cat: str,
    exp_valid: bool,
    exp_err: bool,
) -> None:
    _, policy = make_fake_policy(
        tmp_path, observe_error="camera dead" if case == "observe_error" else None
    )

    def _cell(_code: str, _n: int) -> dict[str, Any]:
        if case in {"environment_terminal", "execution_state_unknown"}:
            policy._finish_result = {
                "_finish": True,
                "status": "failure",
                "stop_reason": case,
            }
        else:
            policy._dispatch("move_pose", {"xyz": [0.0, 0.0, 0.0]})
        return {}

    bind_inprocess_executor(policy, monkeypatch, _cell)
    turns = (
        [BackendTurnResult(code="c1()"), BackendTurnResult(code="c2()")]
        if case == "cell_budget"
        else [BackendTurnResult(code="c()")]
    )
    with closing(policy):
        res = _solve(
            FakeBackend(turns),
            policy,
            tmp_path,
            max_turns=2 if case == "cell_budget" else 5,
        )
    fin = finalize_libero(tmp_path, res)
    assert (
        res.stop_reason,
        fin["termination_category"],
        fin["valid"],
        fin["planner_error"],
    ) == (
        exp_reason,
        exp_cat,
        exp_valid,
        exp_err,
    )
    assert res.stop_info is not None and res.stop_info["cleanup_complete"] is True


def test_loop_close_failure_marks_cleanup_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = make_fake_policy(tmp_path)
    bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda _c, _n: (policy._dispatch("finish", {"status": "success"}) and {}) or {},
    )
    backend = FakeBackend(
        [BackendTurnResult(code="c()")], close_error=RuntimeError("close boom")
    )
    with closing(policy):
        res = _solve(backend, policy, tmp_path)
    fin = finalize_libero(tmp_path, res, env_success=True)
    assert (res.stop_reason, fin["termination_category"], fin["valid"]) == (
        "native_task_success",
        "finish",
        False,
    )
    assert res.stop_info is not None and res.stop_info["cleanup_complete"] is False


@pytest.mark.parametrize(
    ("case", "exp_reason", "exp_cat", "exp_valid", "exp_err"),
    [
        ("token_pre_submit", "token_window_exceeded", "budget", True, False),
        ("token_backend_raise", "token_window_exceeded", "budget", True, False),
        ("response_truncated", "response_truncated", "budget", True, False),
        ("no_code_clean", "model_returned_without_code", "completed", True, False),
        ("no_code_error", "model_returned_without_code", "error", False, True),
    ],
)
def test_loop_backend_budget_and_no_code_outcomes(
    tmp_path: Path,
    case: str,
    exp_reason: str,
    exp_cat: str,
    exp_valid: bool,
    exp_err: bool,
) -> None:
    _, policy = make_fake_policy(tmp_path)

    class _Backend(FakeBackend):
        def submit_turn(self, **kw: Any) -> BackendTurnResult:
            if case == "token_backend_raise":
                raise InputTokenBudgetExceeded(estimated_tokens=500, limit=100)
            return super().submit_turn(**kw)

    turns_map = {
        "response_truncated": [
            BackendTurnResult(
                code=None,
                status="no_code",
                error="truncated",
                metadata={"no_code_reason": "response_truncated"},
            )
        ],
        "no_code_clean": [
            BackendTurnResult(code=None, status="no_code", assistant_text="done")
        ],
        "no_code_error": [
            BackendTurnResult(code=None, status="no_code", error="expected 1 tool call")
        ],
    }
    with closing(policy):
        res = _solve(
            _Backend(turns_map.get(case, [BackendTurnResult(code="c()")])),
            policy,
            tmp_path,
            loop_kw={"max_input_tokens": 10 if case == "token_pre_submit" else 300_000},
        )
    fin = finalize_libero(tmp_path, res)
    assert (
        res.stop_reason,
        fin["termination_category"],
        fin["valid"],
        fin["planner_error"],
    ) == (exp_reason, exp_cat, exp_valid, exp_err)


def test_loop_exception_timeout_and_act_call_limit_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = make_fake_policy(tmp_path, max_calls=2)

    def _run(_code: str, n: int) -> dict[str, Any]:
        if n == 1:
            return {
                "exception": {"type": "ValueError", "message": "bad", "traceback": ""}
            }
        if n == 2:
            policy._session._namespace_epoch += 1
            return {
                "interrupted": True,
                "timed_out": True,
                "namespace_reset": True,
                "exception": {
                    "type": "TimeoutError",
                    "message": "limit",
                    "traceback": "",
                },
            }
        if n == 3:
            policy._dispatch("ground", {"pixel_xy": [1, 2]})
            policy._dispatch("ground", {"pixel_xy": [3, 4]})
            with pytest.raises(RuntimeError):
                policy._dispatch("ground", {"pixel_xy": [5, 6]})
            return {"exception": {"type": "RuntimeError", "message": "limit"}}
        policy._dispatch("finish", {"status": "success"})
        return {}

    bind_inprocess_executor(policy, monkeypatch, _run)
    backend = FakeBackend([BackendTurnResult(code="c()") for _ in range(4)])
    with closing(policy):
        res = _solve(backend, policy, tmp_path, max_turns=6)
    assert (res.stop_reason, res.stats["cells_executed"]) == ("native_task_success", 4)
    assert [
        h["stop_reason"] for h in backend.calls[3]["context"]["session_history"]
    ] == ["python_exception", "python_timeout", "act_call_limit"]
    assert backend.calls[2]["context"]["namespace_epoch"] == 1


@pytest.mark.parametrize(
    ("case", "exp_reason"),
    [
        ("observe_latch", "native_task_success"),
        ("action_latch", "native_task_success"),
        ("stop_after_uncertain_observe", "cancelled"),
    ],
)
def test_loop_latches_observation_and_action_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, exp_reason: str
) -> None:
    robot, policy = make_fake_policy(tmp_path)
    q_in: queue.Queue[str | None] | None = (
        queue.Queue() if case == "stop_after_uncertain_observe" else None
    )
    orig_obs = robot.execute_tool

    def _exec_obs(name: str, args: dict[str, Any]) -> ToolResult:
        res = orig_obs(name, args)
        if name == "observe" and "observe" in case and robot.observe_calls == 1:
            res.execution_uncertain = True
        return res

    monkeypatch.setattr(robot, "execute_tool", _exec_obs)

    def _run(_code: str, n: int) -> dict[str, Any]:
        if case == "action_latch" and n == 1:
            policy._cell_execution_uncertain = True
        policy._dispatch(
            "finish" if n >= 2 else "move_pose",
            {"status": "success"} if n >= 2 else {"xyz": [0.1, 0.2, 0.3]},
        )
        return {}

    bind_inprocess_executor(policy, monkeypatch, _run)

    class _CancelBackend(FakeBackend):
        def submit_turn(self, **kw: Any) -> BackendTurnResult:
            if q_in is not None:
                q_in.put(None)
                assert self.cancelled.wait(5.0)
                return BackendTurnResult(
                    code=None, status="cancelled", error="cancelled"
                )
            return super().submit_turn(**kw)

    with closing(policy):
        res = _solve(
            _CancelBackend(
                [BackendTurnResult(code="c1()"), BackendTurnResult(code="c2()")]
            ),
            policy,
            tmp_path,
            solve_kw={"input_queue": q_in},
        )
    assert (
        res.stop_reason == exp_reason
        and res.stop_info
        and res.stop_info["execution_certain"] is False
    )


@pytest.mark.parametrize("uncertain", [True, False])
def test_loop_tool_cancelled_propagates_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uncertain: bool
) -> None:
    _, policy = make_fake_policy(tmp_path)
    monkeypatch.setattr(
        policy,
        "execute_tool",
        lambda _n, _a: ToolResult(
            data={"code": "tool_cancelled", "error": "stopped"},
            execution_uncertain=uncertain,
        ),
    )
    with closing(policy):
        res = _solve(FakeBackend([BackendTurnResult(code="c1()")]), policy, tmp_path)
    assert (
        res.stop_reason == "cancelled"
        and res.stop_info
        and res.stop_info["execution_certain"] is (not uncertain)
    )


def test_retry_backoff_sequence_caps_at_245s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retry_mod.random, "uniform", lambda _a, b: b)
    loop = StatelessCodeLoop(backend=FakeBackend([]), output_dir=tmp_path)
    assert [loop._retry_backoff_seconds(i) for i in range(6)] == [
        35.0,
        65.0,
        125.0,
        245.0,
        245.0,
        245.0,
    ]
    assert loop._retry_backoff_seconds(10_000) == 245.0


def test_retry_policy_recovers_after_transient_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_MAX_BACKOFF_S", 0.0)
    robot, policy = make_fake_policy(tmp_path)
    bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda _c, _n: (policy._dispatch("finish", {"status": "success"}) and {}) or {},
    )
    turns = [
        _err("stream timeout"),
        BackendTurnResult(code="robo.finish(status='success')"),
    ]
    with closing(policy):
        res = _solve(FakeBackend(turns), policy, tmp_path)
    s = res.stats
    assert (
        res.stop_reason,
        robot.observe_calls,
        s["transient_retries"],
    ) == ("native_task_success", 1, 1)


def test_loop_retry_exhaustion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_MAX_BACKOFF_S", 0.0)
    _, policy = make_fake_policy(tmp_path)
    with closing(policy):
        res = _solve(FakeBackend([_err("503")] * 4), policy, tmp_path, max_turns=3)
    report = json.loads((tmp_path / "stateless/report.json").read_text("utf-8"))
    assert (res.stop_reason, res.stats["transient_retries"], report["stop_detail"]) == (
        "host_error",
        3,
        "transient_retries_exhausted",
    )


def test_loop_permanent_error_vetoes_retry(tmp_path: Path) -> None:
    _, policy = make_fake_policy(tmp_path)
    with closing(policy):
        res = _solve(
            FakeBackend([_err("HTTP 401 unauthorized")]), policy, tmp_path, max_turns=3
        )
    report = json.loads((tmp_path / "stateless/report.json").read_text("utf-8"))
    assert (res.stop_reason, res.stats["transient_retries"], report["stop_detail"]) == (
        "host_error",
        0,
        None,
    )


def test_retry_wall_budget_exhausted_is_invalid_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop_mod.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(retry_mod.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(retry_mod.random, "uniform", lambda _a, b: 0.0)
    _, policy = make_fake_policy(tmp_path)
    with closing(policy):
        res = _solve(
            FakeBackend([_err("503")]),
            policy,
            tmp_path,
            max_turns=3,
            loop_kw={"wall_timeout_s": 33.0},
        )
    fin = finalize_libero(tmp_path, res)
    assert (res.stop_reason, fin["termination_category"], fin["valid"]) == (
        "retry_wall_budget_exhausted",
        "error",
        False,
    )


def test_wall_budget_exhausted_is_valid_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(loop_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(retry_mod.time, "monotonic", lambda: now[0])
    _, policy = make_fake_policy(tmp_path)
    bind_inprocess_executor(
        policy, monkeypatch, lambda _c, _n: now.__setitem__(0, now[0] + 60.0) or {}
    )
    with closing(policy):
        res = _solve(
            FakeBackend(
                [BackendTurnResult(code="x = 1"), BackendTurnResult(code="x = 2")]
            ),
            policy,
            tmp_path,
            loop_kw={"wall_timeout_s": 50.0},
        )
    fin = finalize_libero(tmp_path, res)
    assert (res.stop_reason, fin["termination_category"], fin["valid"]) == (
        "wall_budget_exhausted",
        "timeout",
        True,
    )


class _RaceToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path, *, block_on_release: bool = False) -> None:
        self.entered, self.release, self._block_on_release = (
            threading.Event(),
            threading.Event(),
            block_on_release,
        )
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=EnvState(root), memory=None
        )
        self.add_tools((self.observe, self.move_pose, self.finish))

    def _register_common_tools(self) -> None:
        return

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        return ToolResult(data={"state": {"observation_id": "o1"}})

    @tool(readonly=True)
    def finish(self, status: str = "success") -> ToolResult:
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "stop_reason": "native_task_success",
            }
        )

    @tool
    def move_pose(self) -> ToolResult:
        self.entered.set()
        if self._block_on_release:
            assert self.release.wait(30.0)
            return ToolResult(data={"ok": True})
        op = current_tool_operation()
        assert op is not None and op.cancel_event.wait(30.0)
        raise ToolCancelled("stopped uncertainly")


def test_cell_timeout_latches_uncertainty(tmp_path: Path) -> None:
    robot = _RaceToolkit(tmp_path / "r")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p", timeout_s=30.0)
    with closing(robot), closing(policy), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            lambda: (
                robot.entered.wait(30.0)
                and policy._session._interrupt("timeout", timeout=True, cell=1)
            )
        )
        res = _solve(
            FakeBackend(
                [
                    BackendTurnResult(code="robo.move_pose()"),
                    BackendTurnResult(code="robo.finish()"),
                ]
            ),
            policy,
            tmp_path / "p",
        )
        fut.result(timeout=30.0)
    fin = finalize_libero(tmp_path / "p", res, env_success=True)
    assert (res.stop_reason, res.stats["cells_executed"], fin["valid"]) == (
        "native_task_success",
        2,
        False,
    )


def test_eof_mid_motion_cancels_uncertain(tmp_path: Path) -> None:
    robot = _RaceToolkit(tmp_path / "r")
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p", timeout_s=30.0)
    q_in: queue.Queue[str | None] = queue.Queue()
    with closing(robot), closing(policy), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(lambda: robot.entered.wait(30.0) and q_in.put(None))
        res = _solve(
            FakeBackend([BackendTurnResult(code="robo.move_pose()")]),
            policy,
            tmp_path / "p",
            solve_kw={"input_queue": q_in},
        )
        fut.result(timeout=30.0)
    fin = finalize_libero(tmp_path / "p", res, env_success=True)
    assert (res.stop_reason, fin["termination_category"], fin["valid"]) == (
        "cancelled",
        "cancelled",
        False,
    )


def test_dashboard_replacement_cancels_loop_mid_motion(tmp_path: Path) -> None:
    robot = _RaceToolkit(tmp_path / "r", block_on_release=True)
    policy = StatelessCodePolicyTools(robot, output_dir=tmp_path / "p", timeout_s=30.0)
    dash = SimpleNamespace(
        task_replacement_requested=False, task_finalization_cancelled=False
    )
    backend = FakeBackend([BackendTurnResult(code="robo.move_pose()")])

    def _trigger() -> None:
        assert robot.entered.wait(30.0)
        dash.task_replacement_requested = True
        assert backend.cancelled.wait(30.0)
        robot.release.set()

    try:
        with closing(robot), closing(policy), ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_trigger)
            res = _solve(
                backend,
                policy,
                tmp_path / "p",
                solve_kw={"dashboard_interaction": dash},
            )
            fut.result(timeout=30.0)
    finally:
        robot.release.set()
    fin = finalize_libero(tmp_path / "p", res, env_success=True)
    assert (res.stop_reason, fin["termination_category"], fin["valid"]) == (
        "cancelled",
        "cancelled",
        False,
    )


def test_cancel_during_backend_connection_error_returns_cancelled(
    tmp_path: Path,
) -> None:
    q_in: queue.Queue[str | None] = queue.Queue()
    backend, (_, policy) = (
        _BlockingBackend(raise_exc=ConnectionError("socket closed")),
        make_fake_policy(tmp_path),
    )
    with closing(policy), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(lambda: backend.entered.wait(30.0) and q_in.put(None))
        res = _solve(
            backend, policy, tmp_path, max_turns=3, solve_kw={"input_queue": q_in}
        )
        fut.result(timeout=30.0)
    assert res.stop_reason == "cancelled" and res.error is None


def test_backend_error_before_cancel_returns_host_error(tmp_path: Path) -> None:
    q_in: queue.Queue[str | None] = queue.Queue()
    _, policy = make_fake_policy(tmp_path)
    backend = FakeBackend([_err("HTTP 401 unauthorized", retryable=False)])

    class _CancelAfterErrorWrite(StatelessCodeLoop):
        def _write_turn_artifact(self, *, turn: int, payload: dict[str, Any]) -> None:
            super()._write_turn_artifact(turn=turn, payload=payload)
            if payload.get("stop_reason") == "host_error":
                q_in.put(None)
                assert backend.cancelled.wait(30.0)

    with closing(policy):
        res = _CancelAfterErrorWrite(backend=backend, output_dir=tmp_path).solve(
            system_prompt="SYS",
            user_message="task",
            toolkit=policy,
            max_turns=3,
            input_queue=q_in,
        )
    assert (
        backend.cancelled.is_set()
        and res.stop_reason == "host_error"
        and "401" in (res.error or "")
    )


def test_cancellation_bind_cancels_inflight_turn(tmp_path: Path) -> None:
    _, policy = make_fake_policy(tmp_path)
    cancel, backend = PlannerCancellation(), _BlockingBackend()
    with closing(policy), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(lambda: backend.entered.wait(20.0) and cancel.cancel())
        res = _solve(
            backend, policy, tmp_path, max_turns=3, solve_kw={"cancellation": cancel}
        )
        fut.result(timeout=5.0)
    assert res.stop_reason == "cancelled" and cancel._cancel is None


def test_watcher_start_failure_unbinds_cancellation_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = make_fake_policy(tmp_path)
    cancel, backend = (
        PlannerCancellation(),
        FakeBackend([BackendTurnResult(code="x = 1")]),
    )
    loop = StatelessCodeLoop(backend=backend, output_dir=tmp_path)
    monkeypatch.setattr(
        loop,
        "_start_interrupt_watcher",
        lambda **_: (_ for _ in ()).throw(RuntimeError("thread boom")),
    )
    with closing(policy):
        res = loop.solve(
            system_prompt="SYS",
            user_message="task",
            toolkit=policy,
            max_turns=3,
            cancellation=cancel,
        )
    assert (
        res.stop_reason == "host_error"
        and "thread boom" in (res.error or "")
        and backend.closed
        and cancel._cancel is None
    )


def test_watcher_join_timeout_marks_cleanup_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, policy = make_fake_policy(tmp_path)
    q_in: queue.Queue[str | None] = queue.Queue()
    stuck = threading.Event()

    class _ErrBackend(FakeBackend):
        def cancel(self) -> None:
            super().cancel()
            raise RuntimeError("cancel boom")

    loop = StatelessCodeLoop(
        backend=_ErrBackend([BackendTurnResult(code="x = 1")]), output_dir=tmp_path
    )
    loop._watcher_join_timeout_s = 0.05

    def _stuck(**kw: Any) -> threading.Thread:
        t = threading.Thread(
            target=lambda: (kw["on_cancel"](), stuck.wait(5.0)), daemon=True
        )
        t.start()
        return t

    monkeypatch.setattr(loop, "_start_interrupt_watcher", _stuck)
    try:
        with closing(policy):
            res = loop.solve(
                system_prompt="SYS",
                user_message="task",
                toolkit=policy,
                max_turns=2,
                input_queue=q_in,
            )
        assert res.stop_info is not None and res.stop_info["cleanup_complete"] is False
    finally:
        stuck.set()


class _ViewEnvToolkit(Toolkit):
    _capture_observations = False

    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(), state=EnvState(root), memory=None
        )
        self.step = 0
        self.add_tools((self.view_env_state, self.move_step))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def view_env_state(self) -> ToolResult:
        return ToolResult(
            data={"state": {"step": self.step}, "images": [{"camera": "front"}]},
            images=[f"\x89PNG-{self.step}".encode()],
        )

    @tool
    def move_step(self) -> ToolResult:
        self.step += 1
        tcalls = self.state.tool_call_records()
        if tcalls:
            self.state.register_action(
                tool_call_id=tcalls[-1].tool_call_id,
                source="direct",
                action=Payload("move", {"step": self.step}),
                before_observation_id=None,
                after_observation_id=None,
            )
        return ToolResult(data={"result": {"step": self.step}})

    @tool(readonly=True)
    def finish(self, status: str = "success", summary: str = "") -> ToolResult:
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish",
            }
        )


def test_loop_observes_via_view_env_state_when_observe_absent(tmp_path: Path) -> None:
    tk = _ViewEnvToolkit(tmp_path / "st")
    pol = StatelessCodePolicyTools(
        tk, output_dir=tmp_path / "cp", timeout_s=30.0, max_calls=8
    )
    backend = FakeBackend(
        [
            BackendTurnResult(code="robo.move_step()"),
            BackendTurnResult(code="robo.finish(status='failure')"),
        ]
    )
    with closing(tk), closing(pol):
        res = _solve(backend, pol, tmp_path)
    assert (
        res.stop_reason == "finish"
        and len(backend.calls) == 2
        and backend.calls[1]["context"]["state"]["step"] == 1
    )
    assert (
        backend.calls[1]["images"][0].image_bytes
        != backend.calls[0]["images"][0].image_bytes
    )


def test_extract_observation_robocasa_labels() -> None:
    from robots.robocasa.tools import view_env_state as robocasa_view

    rec = StepRecord(
        1,
        {},
        artifacts={
            "agentview_high.png",
            "wrist_high.png",
            "wrist.png",
            "agentview.png",
        },
    )
    st = SimpleNamespace(
        get=lambda _s: rec,
        latest_record=lambda: rec,
        load_bytes=lambda n, step: n.encode(),
    )
    _, imgs = _extract_observation(
        robocasa_view(state=st), no_images=False, env_state=st
    )  # type: ignore[arg-type]
    assert [(i.image_bytes.decode(), i.label) for i in imgs] == [
        ("agentview_high.png", "Current camera: agentview_high (agentview)"),
        ("wrist_high.png", "Current camera: wrist_high (wrist)"),
    ]


def test_extract_observation_custom_labels_and_no_images() -> None:
    custom = ToolResult(
        data={
            "state": {"ok": 1},
            "images": [
                {"camera": "t", "label": "Reference target"},
                {"camera": "cam_main", "label": "   "},
            ],
        },
        images=[b"a", b"b"],
    )
    assert [i.label for i in _extract_observation(custom, no_images=False)[1]] == [
        "Reference target",
        "Current camera: cam_main",
    ]
    assert _extract_observation(custom, no_images=True)[1] == []


def test_loop_api_backend_links_program_tool_calls_and_actions_jsonl(
    tmp_path: Path,
) -> None:
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models import Model
    from pydantic_ai.usage import RequestUsage

    class _OneTurnModel(Model):
        model_name, system = "test-traj", "openai"

        async def request(self, *_a: Any, **_kw: Any) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "python",
                        {"code": "robo.move_step()\nrobo.finish(status='failure')"},
                        "tc_1",
                    )
                ],
                usage=RequestUsage(input_tokens=40, output_tokens=15),
                finish_reason="tool_call",
            )

    tk = _ViewEnvToolkit(tmp_path / "st")
    tk.state.start_task(instruction="put bowl", config=Payload("test", {}))
    pol = StatelessCodePolicyTools(
        tk, output_dir=tmp_path / "cp", timeout_s=30.0, max_calls=8
    )
    with closing(tk), closing(pol):
        res = _solve(
            ApiStatelessBackend(
                model=_OneTurnModel(), output_dir=tmp_path / "stateless"
            ),
            pol,
            tmp_path,
            max_turns=3,
        )
        tk.state.end_task(status="completed", stop_reason=res.stop_reason or "finish")
    assert res.stop_reason == "finish"
    traj = tk.state.save_planner_trajectory()
    parent_id = json.loads(
        (traj / "planners.jsonl").read_text("utf-8").splitlines()[0]
    )["tool_calls"][0]["tool_call_id"]
    pcalls = [
        json.loads(line)
        for line in (traj / "unlinked_tool_calls.jsonl").read_text("utf-8").splitlines()
    ]
    assert [c["name"] for c in pcalls] == ["move_step", "finish"] and all(
        c["origin"] == "program"
        and c["source_ids"]["rpent.parent_tool_call_id"] == parent_id
        for c in pcalls
    )
    actions = [
        json.loads(line)
        for line in (traj / "actions.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(actions) == 1 and actions[0]["tool_call_id"] == pcalls[0]["tool_call_id"]


def test_loop_propagates_unexpected_observation_state_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path / "st"),
        memory=None,
    )
    pol = StatelessCodePolicyTools(tk, output_dir=tmp_path / "cp", timeout_s=10.0)
    monkeypatch.setattr(
        tk.state,
        "latest_record",
        lambda: (_ for _ in ()).throw(ValueError("corrupted state")),
    )
    with closing(tk), closing(pol):
        res = _solve(
            FakeBackend([BackendTurnResult(code="x=1")]), pol, tmp_path, max_turns=2
        )
    assert res.stop_reason == "host_error" and "corrupted state" in (res.error or "")


def test_loop_cell_write_failure_preserves_receipt_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot, policy = make_fake_policy(tmp_path)
    bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda _c, _n: (
            (policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3]}) and {}) or {}
        ),
    )
    orig_write = Path.write_text

    def _fail_cell_json(self: Path, *a: Any, **kw: Any) -> int:
        if self.name == "cell_000001.json":
            raise OSError("disk full")
        return orig_write(self, *a, **kw)

    monkeypatch.setattr(Path, "write_text", _fail_cell_json)
    backend = FakeBackend(
        [BackendTurnResult(code="c1()"), BackendTurnResult(code="c2()")]
    )
    with closing(policy):
        res = _solve(backend, policy, tmp_path, max_turns=2)
    t1 = json.loads((tmp_path / "stateless/turn_0001.json").read_text("utf-8"))
    assert (
        res.stop_reason == "host_error"
        and "disk full" in (res.error or "")
        and len(backend.calls) == 1
        and robot.step == 1
        and t1["execution"]["primitive_call_count"] == 1
    )


def test_loop_post_accept_capture_error_does_not_reopen_submission_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models import Model
    from pydantic_ai.usage import RequestUsage

    from rpent.session.env_capture import ToolCallCapture

    seen: list[int] = []

    class _TwoCodeModel(Model):
        model_name, system = "test-gate", "openai"

        async def request(self, *_a: Any, **_kw: Any) -> ModelResponse:
            seen.append(1)
            code = "x = 1" if len(seen) == 1 else "x = 2"
            return ModelResponse(
                parts=[ToolCallPart("python", {"code": code}, f"tc_{len(seen)}")],
                usage=RequestUsage(input_tokens=13, output_tokens=5),
                finish_reason="tool_call",
            )

    robot, policy = make_fake_policy(tmp_path)
    robot.state.start_task(instruction="task", config=Payload("test", {}))
    monkeypatch.setattr(
        ToolCallCapture,
        "start",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("capture timeout")),
    )
    backend = ApiStatelessBackend(
        model=_TwoCodeModel(), output_dir=tmp_path / "stateless"
    )
    with closing(policy):
        res = _solve(backend, policy, tmp_path, max_turns=1)
    assert len(seen) == 1 and res.stop_reason == "host_error"
    assert (tmp_path / "stateless/submissions/turn_0001.py").read_text(
        "utf-8"
    ) == "x = 1"


def test_loop_trajectory_feedback_failure_keeps_executed_cell_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models import Model

    from rpent.session import planner_capture

    class _OneCodeModel(Model):
        model_name, system = "test-feedback", "openai"

        async def request(self, *_a: Any, **_kw: Any) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart("python", {"code": "c1()"}, "tc_1")],
                finish_reason="tool_call",
            )

    robot, policy = make_fake_policy(tmp_path)
    robot.state.start_task(instruction="task", config=Payload("test", {}))
    bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda _c, _n: policy._dispatch("move_pose", {"xyz": [0.1, 0.2, 0.3]}) and {},
    )

    sdk_payload = planner_capture.sdk_payload

    def _fail_feedback(kind: str, value: Any) -> Any:
        if kind == "rpent.stateless_cell_feedback":
            raise TypeError("unserializable feedback")
        return sdk_payload(kind, value)

    monkeypatch.setattr(planner_capture, "sdk_payload", _fail_feedback)
    backend = ApiStatelessBackend(
        model=_OneCodeModel(), output_dir=tmp_path / "stateless"
    )
    with closing(policy):
        res = _solve(backend, policy, tmp_path, max_turns=2)
    t1 = json.loads((tmp_path / "stateless/turn_0001.json").read_text("utf-8"))
    assert res.stop_reason == "host_error" and "unserializable" in (res.error or "")
    assert (res.stats["cells_executed"], res.stats["tool_calls"], robot.step) == (
        1,
        1,
        1,
    )
    assert t1["execution"]["primitive_call_count"] == 1


def test_loop_repair_budget_exceeded_preserves_observed_usage(tmp_path: Path) -> None:
    from pydantic_ai import ModelResponse, ToolCallPart
    from pydantic_ai.models import Model
    from pydantic_ai.usage import RequestUsage

    class _OversizedInvalidModel(Model):
        model_name, system = "test-budget", "openai"

        async def request(self, *_a: Any, **_kw: Any) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "python", {"code": "#" + "A" * 5000 + "\ndef bad(:"}, "tc_1"
                    )
                ],
                usage=RequestUsage(input_tokens=13, output_tokens=5),
                finish_reason="tool_call",
            )

    _, policy = make_fake_policy(tmp_path)
    backend = ApiStatelessBackend(
        model=_OversizedInvalidModel(),
        output_dir=tmp_path / "stateless",
        max_input_tokens=1400,
    )
    with closing(policy):
        res = _solve(backend, policy, tmp_path, max_turns=1)
    t1 = json.loads((tmp_path / "stateless/turn_0001.json").read_text("utf-8"))
    assert (
        res.stop_reason,
        res.stats["requests"],
        res.stats["total_input_tokens"],
        res.stats["total_output_tokens"],
    ) == (
        "token_window_exceeded",
        1,
        13,
        5,
    )
    assert t1["usage"]["requests"] == 1 and len(t1["submission_attempts"]) == 1


@pytest.mark.parametrize(
    ("terminated", "truncated", "hint"),
    [(True, False, "success"), (False, True, "failure")],
)
def test_loop_terminal_gate_blocks_motion_allows_writable_finish(
    tmp_path: Path, terminated: bool, truncated: bool, hint: str
) -> None:
    class _WritableFinishTk(Toolkit):
        _capture_observations = False

        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )
            self.moves = 0
            self.add_tools((self.observe, self.move_step, self.peek))
            self.add_tool(self.finish, replace=True)

        @tool(readonly=True)
        def observe(self) -> ToolResult:
            return ToolResult(data={"state": {"moves": self.moves}})

        @tool(readonly=True)
        def peek(self) -> ToolResult:
            return ToolResult(data={"ok": True})

        @tool
        def move_step(self) -> ToolResult:
            self.moves += 1
            return ToolResult(data={"moves": self.moves})

        @tool
        def finish(self, status: str) -> ToolResult:
            return ToolResult(
                data={"_finish": True, "status": status, "stop_reason": "finish"}
            )

    tk = _WritableFinishTk(tmp_path / "st")
    with tk.state.record_step(
        state={"step": 1}, terminated=terminated, truncated=truncated
    ):
        pass
    pol = StatelessCodePolicyTools(tk, output_dir=tmp_path / "cp", timeout_s=10.0)
    code = (
        "assert robo.peek()['ok'] is True\n"
        f"assert 'error' in robo.move_step()\n"
        f"robo.finish(status={hint!r})"
    )
    with closing(tk), closing(pol):
        res = _solve(
            FakeBackend([BackendTurnResult(code=code)]), pol, tmp_path, max_turns=2
        )
    assert (
        res.stop_reason == "finish"
        and res.finish_result is not None
        and res.finish_result["status"] == hint
        and tk.moves == 0
    )
