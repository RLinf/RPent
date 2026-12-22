# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for stateless CodePolicyTools and worker extensions."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.code_policy.toolkit import CodePolicyTools, _summarize_for_log
from rpent.code_policy.worker import _Data, _decode_ndarray_markers, _Robot
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


class _FakeChannel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.include_outputs: list[bool] = []

    def call(
        self, name: str, arguments: dict[str, Any], *, include_output: bool = False
    ) -> Any:
        self.calls.append((name, arguments))
        self.include_outputs.append(include_output)
        return _decode_ndarray_markers(self._handler(name, arguments))


class _StatelessDemoToolkit(Toolkit):
    def __init__(self, root: Path) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.step_count = 0
        self.observe_calls = 0
        self.data_reads: list[Any] = []
        self.add_tools(
            (
                self.observe,
                self.move_step,
                self.data_state,
                self.data_read,
            )
        )
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only observation tool."""
        self.observe_calls += 1
        return ToolResult(
            data={
                "state": {"step": self.step_count, "task": "demo"},
                "images": [
                    {
                        "camera": "front",
                        "observation_id": f"obs_{self.observe_calls}",
                        "width": 4,
                        "height": 4,
                    }
                ],
            },
            images=[b"fake-png"],
        )

    @tool
    def move_step(self, delta: float, trigger_success: bool = False) -> ToolResult:
        """Advance step counter and optionally signal native success."""
        self.step_count += 1
        payload: dict[str, Any] = {
            "result": {"status": "completed", "delta": delta},
            "state": {"step": self.step_count},
        }
        if trigger_success:
            payload["_finish"] = True
            payload["status"] = "success"
            payload["summary"] = "native success"
            payload["stop_reason"] = "native_task_success"
        return ToolResult(data=payload)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read cached state."""
        return ToolResult(data={"step": self.step_count, "cached": True})

    @tool(readonly=True)
    def data_read(self, ref: Any) -> ToolResult:
        """Return an encoded ndarray marker."""
        self.data_reads.append(ref)
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        return ToolResult(
            data={
                "__ndarray__": {
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                    "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
                }
            }
        )

    @tool(readonly=True)
    def finish(self, status: str, summary: str) -> ToolResult:
        """Explicit finish tool."""
        return ToolResult(
            data={
                "result": {"status": "completed", "summary": summary},
                "state": {"step": self.step_count},
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish_requested",
            }
        )

    def get_env_state(self, *, command, result, elapsed_s):
        return ToolResult(data=result)


def test_decode_ndarray_markers_top_level_and_nested():
    arr = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
    marker = {
        "__ndarray__": {
            "dtype": "float32",
            "shape": [2, 2],
            "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    }
    decoded = _decode_ndarray_markers(marker)
    assert isinstance(decoded, np.ndarray)
    assert decoded.dtype == np.float32
    assert decoded.shape == (2, 2)
    assert np.allclose(decoded, arr)
    # Returned array must be writable (independent copy).
    decoded[0, 0] = 99.0
    assert decoded[0, 0] == 99.0

    nested = _decode_ndarray_markers({"arr": marker, "list": [marker, 7]})
    assert isinstance(nested["arr"], np.ndarray)
    assert isinstance(nested["list"][0], np.ndarray)
    assert nested["list"][1] == 7


def test_summarize_for_log_strips_b64_bytes():
    marker = {"__ndarray__": {"dtype": "float32", "shape": [2, 2], "b64": "AAAA"}}
    summarized = _summarize_for_log({"result": marker})
    assert summarized == {
        "result": {"__ndarray__": {"dtype": "float32", "shape": [2, 2], "b64_bytes": 4}}
    }


def test_worker_robot_and_data_proxies_in_process():
    arr = np.ones((2, 2), dtype=np.int16)
    marker = {
        "__ndarray__": {
            "dtype": "int16",
            "shape": [2, 2],
            "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    }

    def handler(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "data_state":
            return {"ok": True}
        if name == "data_read":
            return marker
        if name == "move_step":
            return {"_finish": True, "status": "success"}
        return {"name": name, "args": args}

    channel = _FakeChannel(handler)
    data_proxy = _Data(channel, {"state": [], "read": ["ref"]})
    assert dir(data_proxy) == ["read", "state"]
    assert data_proxy.state() == {"ok": True}
    arr_out = data_proxy.read("token-1")
    assert isinstance(arr_out, np.ndarray)
    assert np.array_equal(arr_out, arr)
    assert channel.calls[-1] == ("data_read", {"ref": "token-1"})
    # Keyword invocation works too.
    arr_kw = data_proxy.read(ref="token-2")
    assert isinstance(arr_kw, np.ndarray)
    assert channel.calls[-1] == ("data_read", {"ref": "token-2"})
    with pytest.raises(TypeError, match="multiple values"):
        data_proxy.read("a", ref="b")
    with pytest.raises(TypeError, match="at most 1"):
        data_proxy.read("a", "b")
    with pytest.raises(AttributeError):
        _ = data_proxy.unknown

    # Default finish_any_tool=False: non-finish tool does not request eager output capture.
    robo_default = _Robot(channel, ["move_step", "finish"], finish_any_tool=False)
    assert robo_default.move_step(delta=0.1) == {"_finish": True, "status": "success"}
    assert channel.include_outputs[-1] is False

    # finish_any_tool=True: every robot call attaches buffered stdout/stderr so the host
    # can terminate the worker immediately when any tool returns _finish=True.
    robo_stateless = _Robot(channel, ["move_step", "finish"], finish_any_tool=True)
    assert robo_stateless.move_step(delta=0.1) == {"_finish": True, "status": "success"}
    assert channel.include_outputs[-1] is True


def test_replan_preserves_receipt_and_blocks_calls_until_next_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _StatelessDemoToolkit(tmp_path / "robot")
    policy = CodePolicyTools(robot, output_dir=tmp_path)

    def observation(*, command, result, elapsed_s):
        return ToolResult(data={"replan_required": True}, images=[b"last-frame"])

    monkeypatch.setattr(robot, "get_env_state", observation)
    try:
        receipt = policy._dispatch("move_step", {"delta": 0.1})
        assert receipt["replan_required"] is True
        for name, args in (("move_step", {"delta": 0.2}), ("data_state", {})):
            with pytest.raises(RuntimeError, match="Replan"):
                policy._dispatch(name, args)
            assert policy._last_result is receipt
            assert policy._images == [b"last-frame"]
            assert policy._calls == 1
        assert robot.step_count == 1

        # Exercise the cell boundary without starting a sandbox worker.
        monkeypatch.setattr(
            policy._session, "execute", lambda code, timeout_s: {"cell": 2}
        )
        policy.python("pass")
        assert policy._dispatch("data_state", {})["step"] == 1
        policy._dispatch("move_step", {"delta": 0.2})
        assert robot.step_count == 2
    finally:
        policy.close()


def test_code_policy_exclude_tools_data_budget_and_finish_any_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _StatelessDemoToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=10.0,
        max_calls=2,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    try:
        assert {t.name for t in policy.robot_tools()} == {"move_step", "finish"}
        assert {t.name for t in policy.data_tools()} == {"data_state", "data_read"}
        assert policy.has_underlying_tool("observe")
        assert not policy.has_underlying_tool("nonexistent")

        obs = policy.execute_host_tool("observe")
        assert obs.data["state"]["step"] == 0
        assert obs.images == [b"fake-png"]

        # Data calls do NOT consume ACT budget (max_calls=2).
        for _ in range(5):
            assert policy._dispatch("data_state", {}) == {"step": 0, "cached": True}
            blob = policy._dispatch("data_read", {"ref": "r1"})
            assert "__ndarray__" in blob
        assert policy._calls == 0
        assert policy._cell_calls == []

        # Regular robo calls DO consume ACT budget and are tracked in _cell_calls.
        r1 = policy._dispatch("move_step", {"delta": 0.1})
        assert r1["result"]["status"] == "completed"
        assert policy._calls == 1
        assert len(policy._cell_calls) == 1
        assert policy._finish_result is None

        # Any tool returning _finish=True sets _finish_result and returns None so
        # CodeSession terminates the worker immediately when finish_any_tool=True.
        r2 = policy._dispatch("move_step", {"delta": 0.2, "trigger_success": True})
        assert r2 is None
        assert policy.finish_result is not None
        assert policy.finish_result["stop_reason"] == "native_task_success"
        assert len(policy._cell_calls) == 2

        # Verify calls.jsonl logged summarized ndarray without raw b64 payload.
        lines = (
            (tmp_path / "code_policy" / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        data_read_entries = [
            json.loads(line)
            for line in lines
            if json.loads(line)["tool"] == "data_read"
        ]
        assert data_read_entries
        assert "b64" not in data_read_entries[0]["result"]["__ndarray__"]
        assert data_read_entries[0]["result"]["__ndarray__"]["b64_bytes"] > 0
    finally:
        policy.close()


def test_real_worker_data_proxy_ndarray_and_base_exception_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _StatelessDemoToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=10.0,
        max_calls=2,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    try:
        # Exclude observe -> AttributeError inside worker.
        res0 = policy.execute_tool("python", {"code": "robo.observe()"})
        assert res0.data["exception"]["type"] == "AttributeError"

        # data.state() & data.read(ref) decode ndarray and do not consume max_calls.
        code1 = (
            "s = data.state()\n"
            "a = data.read('ref-0')\n"
            "b = data.read(ref='ref-1')\n"
            "c = data.read('ref-2')\n"
            "assert s['cached'] is True\n"
            "assert a.shape == (2, 3) and float(a.sum()) == 15.0\n"
            "r = robo.move_step(delta=0.25)\n"
            "assert r['result']['status'] == 'completed'\n"
        )
        res1 = policy.execute_tool("python", {"code": code1})
        assert res1.data["exception"] is None
        assert res1.data["primitive_call_count"] == 1
        assert len(policy.last_cell_calls) == 1
        assert policy.last_cell_calls[0]["tool"] == "move_step"
        assert len(robot.data_reads) == 3

        # Trigger _finish on move_step inside try/except Exception: must stop immediately.
        code2 = (
            "try:\n"
            "    robo.move_step(delta=0.5, trigger_success=True)\n"
            "except Exception:\n"
            "    pass\n"
            "robo.move_step(delta=9.9)\n"
        )
        res2 = policy.execute_tool("python", {"code": code2})
        assert res2.data["_finish"] is True
        assert res2.data["stop_reason"] == "native_task_success"
        # Second move_step(9.9) must NOT have executed!
        assert robot.step_count == 2
        assert len(policy.last_cell_calls) == 1
    finally:
        policy.close()


def test_decode_ndarray_markers_rejects_unsafe_dtypes_shapes_and_lengths():
    valid_bytes = base64.b64encode(np.zeros((2,), dtype=np.float32).tobytes()).decode(
        "ascii"
    )
    # 0-d scalar and empty arrays are valid for allowlisted numeric/bool dtypes.
    scalar_marker = {
        "__ndarray__": {
            "dtype": "bool",
            "shape": [],
            "b64": base64.b64encode(np.bool_(True).tobytes()).decode("ascii"),
        }
    }
    scalar = _decode_ndarray_markers(scalar_marker)
    assert (
        isinstance(scalar, np.ndarray) and scalar.shape == () and bool(scalar) is True
    )

    empty_marker = {"__ndarray__": {"dtype": "uint8", "shape": [0, 3], "b64": ""}}
    empty = _decode_ndarray_markers(empty_marker)
    assert isinstance(empty, np.ndarray) and empty.shape == (0, 3)

    # Disallowed dtypes (object / structured / unicode / unknown) must raise ValueError.
    for bad_dtype in ("object", "O", "i4,f4", "U4", "S4", "complex64", "not_a_dtype"):
        with pytest.raises(ValueError, match="dtype"):
            _decode_ndarray_markers(
                {"__ndarray__": {"dtype": bad_dtype, "shape": [1], "b64": "AAAAAAAA"}}
            )

    # Invalid shapes (negative, bool, float, non-list) must raise ValueError.
    for bad_shape in ([-1], [2, -1], [True], [1.5], ["2"]):
        with pytest.raises(ValueError, match="shape"):
            _decode_ndarray_markers(
                {
                    "__ndarray__": {
                        "dtype": "float32",
                        "shape": bad_shape,
                        "b64": valid_bytes,
                    }
                }
            )

    # Oversized declared shape rejected before decoding.
    with pytest.raises(ValueError, match="exceeds limit"):
        _decode_ndarray_markers(
            {
                "__ndarray__": {
                    "dtype": "float64",
                    "shape": [10000, 10000],
                    "b64": "",
                }
            }
        )

    # Invalid base64 rejected with validate=True.
    with pytest.raises(ValueError, match="base64"):
        _decode_ndarray_markers(
            {"__ndarray__": {"dtype": "uint8", "shape": [2], "b64": "!!!not-b64!!!"}}
        )

    # Byte length mismatch rejected.
    with pytest.raises(ValueError, match="byte length mismatch"):
        _decode_ndarray_markers(
            {"__ndarray__": {"dtype": "float32", "shape": [4], "b64": valid_bytes}}
        )


def test_cancelled_python_call_clears_stale_last_cell_metadata_and_idle_cancel_bumps_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = _StatelessDemoToolkit(tmp_path / "robot")
    policy = CodePolicyTools(
        robot,
        output_dir=tmp_path,
        timeout_s=10.0,
        max_calls=4,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    try:
        res1 = policy.execute_tool(
            "python", {"code": "x = 1; robo.move_step(delta=0.1)"}
        )
        assert res1.data["exception"] is None
        assert len(policy.last_cell_calls) == 1
        assert policy.last_cell_result is not None
        assert policy.namespace_epoch == 0

        # Cancel while IDLE with a live worker -> namespace_epoch increments.
        policy.cancel_active_and_wait()
        assert policy.namespace_epoch == 1

        # Calling python while paused/cancelled returns tool_cancelled and clears stale cell state.
        cancelled = policy.execute_tool("python", {"code": "robo.move_step(delta=0.2)"})
        assert cancelled.data.get("code") == "tool_cancelled"
        assert policy.last_cell_calls == []
        assert policy.last_cell_result is None
    finally:
        policy.close()
