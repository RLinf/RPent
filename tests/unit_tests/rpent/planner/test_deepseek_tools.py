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

"""Native execution provenance and opt-in MCP result contracts."""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.deepseek_tools import ToolBoundary
from rpent.planner.utils.http_mcp_server import mcp_result
from rpent.tools import Toolkit as NativeToolkit
from rpent.tools import ToolResult, tool
from rpent.tools.common import CommonTools


class Toolkit:
    def __init__(self):
        self.calls = []
        self.cancelled = False
        self.result = ToolResult(data={"_finish": True, "status": "success"})

    def list_tools(self):
        return (CommonTools.finish,)

    def execute_tool(self, name, arguments):
        self.calls.append(name)
        return self.result

    def cancel_active_and_wait(self):
        self.cancelled = True


def test_native_finish_latches_before_later_call():
    toolkit = Toolkit()
    boundary = ToolBoundary(toolkit)
    assert boundary.execute_tool("finish", {}).data["_finish"]
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == ["finish"]
    assert boundary.finish_result == toolkit.result.data


def test_finish_with_a_native_path_can_be_delivered(tmp_path):
    toolkit = Toolkit()
    toolkit.result.data["artifact"] = tmp_path
    ledger = tmp_path / "ledger.json"
    boundary = ToolBoundary(toolkit, ledger)
    result = boundary.execute_tool("finish", {})

    assert json.loads(ledger.read_text())["seq"] == 1
    assert boundary.finish_result["artifact"] == tmp_path
    assert mcp_result(result, include_structured=True)["structuredContent"][
        "artifact"
    ] == str(tmp_path)
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == ["finish"]


def test_ledger_write_failure_seals_tool_admission(tmp_path):
    toolkit = Toolkit()
    toolkit.result = ToolResult(data={"moved": True})
    session = tmp_path / "session"
    session.mkdir()
    ledger = session / "ledger.json"
    boundary = ToolBoundary(toolkit, ledger)
    ledger.unlink()
    session.rmdir()

    with pytest.raises(FileNotFoundError):
        boundary.execute_tool("move", {})
    assert boundary.completed_calls == 1
    assert boundary.result_delivery_failed
    assert not boundary.execution_uncertain
    assert boundary.stopped.is_set()
    with pytest.raises(RuntimeError):
        boundary.resume_calls()
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == ["move"]


def test_stale_ledger_is_preserved_without_executing_tools(tmp_path):
    ledger = tmp_path / "ledger.json"
    previous = '{"seq":1,"name":"move"}'
    ledger.write_text(previous)
    toolkit = Toolkit()
    with pytest.raises(FileExistsError):
        ToolBoundary(toolkit, ledger)
    assert ledger.read_text() == previous
    assert toolkit.calls == []


def test_only_one_boundary_can_claim_a_new_ledger(tmp_path):
    toolkit = Toolkit()
    ledger = tmp_path / "ledger.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(ToolBoundary, toolkit, ledger) for _ in range(2)]
    errors = [claim.exception() for claim in claims]
    assert errors.count(None) == 1
    assert sum(isinstance(error, FileExistsError) for error in errors) == 1
    assert json.loads(ledger.read_text()) == {"seq": 0}
    assert toolkit.calls == []


def test_nonfinite_native_success_stops_when_mcp_encodes_the_response():
    toolkit = Toolkit()
    toolkit.result = ToolResult(data={"position": float("nan")})
    boundary = ToolBoundary(toolkit)
    result = boundary.execute_tool("move", {})
    with pytest.raises(ValueError, match="Out of range float"):
        boundary.encode_result(result)
    assert boundary.result_delivery_failed and boundary.stopped.is_set()
    assert not boundary.execution_uncertain
    with pytest.raises(RuntimeError):
        boundary.resume_calls()
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == ["move"]


@pytest.mark.parametrize("payload", [{"error": "refused"}, {"status": "success"}])
def test_refused_or_unmarked_finish_does_not_conclude(payload):
    toolkit = Toolkit()
    toolkit.result = ToolResult(data=payload)
    boundary = ToolBoundary(toolkit)
    boundary.execute_tool("finish", {"status": "success"})
    boundary.execute_tool("move", {})
    assert boundary.finish_result is None
    assert toolkit.calls == ["finish", "move"]


def test_structured_payload_retains_marker_beyond_text_limit():
    result = ToolResult(data={"summary": "x" * 70000, "_finish": True})
    assert mcp_result(result)["content"][0]["text"].endswith("[truncated]")
    assert "structuredContent" not in mcp_result(result)
    assert mcp_result(result, include_structured=True)["structuredContent"]["_finish"]


def test_structured_coordinates_normalize_negative_zero_without_changing_native():
    result = ToolResult(
        data={"result": {"pose": [0.0705, -0.0, 1.0194]}, "note": "literal -0.0"}
    )
    payload = mcp_result(result, include_structured=True)
    structured = payload["structuredContent"]
    text = json.loads(payload["content"][0]["text"])
    assert structured == text == result.data
    assert math.copysign(1, structured["result"]["pose"][1]) == 1
    assert math.copysign(1, text["result"]["pose"][1]) == 1
    assert math.copysign(1, result.data["result"]["pose"][1]) == -1
    assert structured["note"] == "literal -0.0"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_structured_coordinates_reject_nonfinite_values(value):
    with pytest.raises(ValueError, match="Out of range float"):
        mcp_result(ToolResult(data={"pose": [value]}), include_structured=True)


@pytest.mark.parametrize(
    "failure", [None, "nonfinite", "image", "uncertain", "truncated", "serialization"]
)
@pytest.mark.parametrize("with_ledger", [False, True])
def test_business_refusal_requires_a_complete_canonical_payload(
    tmp_path, failure, with_ledger
):
    toolkit = Toolkit()
    toolkit.result = ToolResult(
        data={"error": "business refusal", "position": [-0.0]},
        images=[b"image"]
        if failure in ("image", "truncated", "serialization", "uncertain")
        else [],
        execution_uncertain=failure == "uncertain",
    )
    if failure == "nonfinite":
        toolkit.result.data["position"] = [float("nan")]
    elif failure == "truncated":
        toolkit.result.data["details"] = "x" * 70000
    elif failure == "serialization":
        toolkit.result.data["code"] = "tool_result_serialization_failed"
    path = tmp_path / "ledger.json"
    boundary = ToolBoundary(toolkit, path if with_ledger else None)
    result = boundary.execute_tool("act", {})
    assert result is toolkit.result
    if failure in ("truncated", "serialization", "uncertain"):
        assert boundary.encode_result(result)["isError"]
    if failure == "image":
        legacy = mcp_result(result)
        encoded = boundary.encode_result(result)
        assert legacy["isError"] and not encoded["isError"]
        assert encoded["structuredContent"]["error"] == result.data["error"]
        assert encoded["content"][1:] == legacy["content"][1:]
    assert boundary.execution_uncertain is (failure == "uncertain")
    assert boundary.result_delivery_failed is (
        failure not in (None, "image", "uncertain")
    )
    if with_ledger:
        ledger = json.loads(path.read_text())
        assert ledger["isError"]
        if failure == "image":
            assert ledger["businessErrorImageSha256"] == [
                hashlib.sha256(b"image").hexdigest()
            ]
        if failure in (None, "image"):
            text = mcp_result(result, include_structured=True)["content"][0]["text"]
            assert (
                ledger["canonicalBusinessErrorSha256"]
                == hashlib.sha256(text.encode()).hexdigest()
            )
        else:
            assert ledger["canonicalBusinessErrorSha256"] is None
    if failure in (None, "image"):
        assert not boundary.stopped.is_set()
        toolkit.result = ToolResult(data={"moved": True})
        assert not boundary.execute_tool("move", {}).is_error
        assert toolkit.calls == ["act", "move"]
    else:
        assert boundary.stopped.is_set()
        with pytest.raises(RuntimeError):
            boundary.resume_calls()
        assert boundary.execute_tool("move", {}).is_error
        assert toolkit.calls == ["act"]


def test_cancel_prevents_queued_calls():
    toolkit = Toolkit()
    boundary = ToolBoundary(toolkit)
    boundary.cancel_active_and_wait()
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == []
    assert toolkit.cancelled


def test_cancel_and_resume_reopens_the_native_toolkit(tmp_path):
    toolkit = NativeToolkit(
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    boundary = ToolBoundary(toolkit)
    arguments = {"status": "success", "summary": "Task completed."}
    boundary.cancel_active_and_wait()
    assert boundary.execute_tool("finish", arguments).is_error
    assert toolkit.execute_tool("finish", arguments).is_error
    assert boundary.completed_calls == 0

    boundary.resume_calls()
    result = boundary.execute_tool("finish", arguments)
    assert not result.is_error and result.data == {"_finish": True, **arguments}
    assert boundary.finish_result == result.data and boundary.completed_calls == 1


def test_uncertain_boundary_never_reopens():
    toolkit = Toolkit()
    toolkit.result = ToolResult(data={"acted": True}, execution_uncertain=True)
    boundary = ToolBoundary(toolkit)
    boundary.execute_tool("move", {})
    boundary.cancel_active_and_wait()
    with pytest.raises(RuntimeError, match="uncertain"):
        boundary.resume_calls()
    assert boundary.execute_tool("move", {}).is_error
    assert toolkit.calls == ["move"]


@pytest.mark.parametrize("uncertain_on_error", [False, True])
def test_serialization_failure_cannot_reopen_boundary(tmp_path, uncertain_on_error):
    toolkit = NativeToolkit(
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    calls = []

    @tool(readonly=True, uncertain_on_error=uncertain_on_error)
    def act() -> ToolResult:
        calls.append("act")
        return ToolResult(data={"position": float("nan")})

    toolkit.add_tool(act)
    boundary = ToolBoundary(toolkit)
    boundary.execute_tool("act", {})
    assert boundary.stopped.is_set()
    assert not boundary.execution_uncertain
    assert boundary.result_delivery_failed
    with pytest.raises(RuntimeError, match="uncertain"):
        boundary.resume_calls()
    assert boundary.execute_tool("move", {}).is_error
    assert calls == ["act"]
