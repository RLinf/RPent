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

"""Direct bundled SDK + local MCP contracts, without a Planner or model service."""

from __future__ import annotations

import base64
import io
import json
import shutil
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("deepseek_harness")

from deepseek_harness import HarnessClient, HarnessConfig
from deepseek_harness.errors import JsonRpcError, TransportClosedError
from PIL import Image

from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory.manager import MemoryManager
from rpent.planner import deepseek_config
from rpent.planner.deepseek_tools import ToolBoundary
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils.logging import init_output_dir

SELECTION = {
    "provider": "openai-codex",
    "model": "gpt-6.1-sol",
    "reasoningEffort": "xhigh",
}
PROMPT = "Literal {{RPent}} system policy."
RETRY_POLICY = {
    "mode": "normal",
    "maxRetries": 1,
    "retryableCodes": ["RATE_LIMIT"],
    "initialDelayMs": 10,
    "maxDelayMs": 100,
    "jitterRatio": 0,
}


def call(name):
    return {"name": f"mcp__rpent__{name}", "arguments": {}}


def eventually(read, predicate, timeout=15):
    deadline = time.monotonic() + timeout
    value = None
    while time.monotonic() < deadline:
        value = read()
        if predicate(value):
            return value
        time.sleep(0.02)
    raise AssertionError(f"Runtime did not reach the expected boundary: {value}")


class RecordingToolkit:
    def __init__(self, *, action=None, images=(), refusals=0):
        self.action = action if action is not None else ToolResult(data={"acted": True})
        self.images = list(images)
        self.refusals = refusals
        self.calls = []
        self.cancelled = False

    @property
    def state(self):
        raise RuntimeError("toolkit has no environment state")

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Observe the test scene."""
        return ToolResult(data={"observed": True}, images=self.images)

    @tool
    def act(self) -> ToolResult:
        """Apply one test action."""
        return self.action

    @tool(readonly=True)
    def finish(self) -> ToolResult:
        """Finish after the test condition has been met."""
        if self.refusals:
            self.refusals -= 1
            return ToolResult(data={"error": "not ready", "position": [-0.0]})
        return ToolResult(data={"_finish": True, "status": "success"})

    def list_tools(self):
        return self.observe, self.act, self.finish

    def execute_tool(self, name, arguments):
        self.calls.append(name)
        declaration = next(t for t in self.list_tools() if t.name == name)
        return declaration.handler(
            **declaration.args_schema.model_validate(arguments).model_dump()
        )

    def cancel_active_and_wait(self):
        self.cancelled = True


class BridgeRun:
    def __init__(
        self,
        directory,
        responses,
        *,
        toolkit=None,
        max_steps=10,
        max_tokens=128,
        expected_model=None,
        model_config=None,
        compact=False,
        auto_compact=False,
        summary_model=None,
        bridge_config=None,
    ):
        self.directory = directory
        init_output_dir(directory / "log")
        self.toolkit = toolkit or RecordingToolkit()
        self.boundary = ToolBoundary(self.toolkit, directory / "ledger.json")
        self.server = self.boundary.mcp_server()
        self.client = self.subscription = None
        self.process = None
        self.events = []
        self.previous_turns = 0
        self.session_id = "rpent-foundation-contract"
        self.control_path = directory / "control.json"
        self.requests_path = directory / "requests.jsonl"
        self.compaction_path = directory / "compaction.json"
        try:
            url = self.server.start()
            names = [f"mcp__rpent__{t.name}" for t in self.toolkit.list_tools()]
            patch = deepseek_config.build_runtime_patch(
                mcp_url=url,
                attachment_home=directory / "images",
                tool_timeout_ms=10000,
                bridge_config={
                    "toolNames": names,
                    "systemPrompt": PROMPT,
                    "maxSteps": max_steps,
                    "controlPath": str(self.control_path),
                    "toolLedgerPath": str(self.boundary.ledger_path),
                    **(bridge_config or {}),
                    "expectedSelection": {
                        **SELECTION,
                        **({"model": expected_model} if expected_model else {}),
                    },
                },
            )
            if responses is not None:
                # Override only the live provider. The mock model and its fault
                # hooks must be installed before the bridge creates an agent.
                patch.insert(
                    0,
                    {
                        "insert": [
                            {
                                "id": "rpent-test-model",
                                "name": str(
                                    Path(__file__).parent
                                    / "fixtures/deepseek_model.mjs"
                                ),
                                "config": {
                                    "responses": responses,
                                    "requestsPath": str(self.requests_path),
                                    "compactAfterTurn": 1 if compact else None,
                                    "compactionPath": str(self.compaction_path),
                                    **(model_config or {}),
                                },
                            }
                        ]
                    },
                )
                patch.extend(
                    [
                        {"id": "llm-pi-ai", "disabled": True},
                        {
                            "id": "sdk-jsonrpc-server",
                            "inject": [
                                "sdkAppStartup",
                                "loader",
                                "rpentBridgeReady",
                                "rpentTestModelReady",
                            ],
                        },
                    ]
                )
            if compact or auto_compact:
                policy = {
                    "auto": auto_compact,
                    "retainTokens": 0,
                    "headroomTokens": 128,
                    "maxTokens": 128,
                }
                if summary_model:
                    policy.update(
                        summarizationProvider="openai-codex",
                        summarizationModel=summary_model,
                    )
                patch.append({"id": "compaction-basic", "config": policy})
            path = directory / "patch.json"
            path.write_text(json.dumps(patch))
            self.client = HarnessClient(
                HarnessConfig(
                    profile="sdk",
                    dsh_home=str(directory / "home"),
                    cwd=str(directory),
                    patches=(str(path),),
                    initialize_timeout_seconds=15,
                    request_timeout_seconds=15,
                    shutdown_timeout_seconds=1,
                    env={
                        "DSH_TELEMETRY_DISABLED": "1",
                        "NO_PROXY": "127.0.0.1,localhost,::1",
                        "no_proxy": "127.0.0.1,localhost,::1",
                    },
                )
            )
            self.client.start()
            self.process = self.client._proc
            self.client.initialize(
                cwd=str(directory),
                provider=SELECTION["provider"],
                model=SELECTION["model"],
                reasoning_effort="xhigh",
                max_tokens=max_tokens,
            )
            self.subscription = self.client.subscribe_session_notifications(
                self.session_id
            )
        except BaseException:
            self.close()
            raise

    def state(self, timeout=15):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return json.loads(self.control_path.read_text())
            except FileNotFoundError:
                # Shared filesystems can briefly hide an atomically replaced file.
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)

    def requests(self):
        return (
            [json.loads(line) for line in self.requests_path.read_text().splitlines()]
            if self.requests_path.exists()
            else []
        )

    def drain(self):
        self.subscription.drain(
            lambda n: self.events.append({"method": n.method, "payload": n.payload})
        )
        (self.directory / "events.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in self.events)
        )
        return [
            e["payload"]["event"] for e in self.events if e["method"] == "session.event"
        ]

    def prompt(self, text="Perform the test task"):
        self.previous_turns = sum(e["type"] == "turn/end" for e in self.drain())
        return self.client.session_prompt(
            self.session_id,
            [{"type": "text", "text": text}],
            notification_subscription=self.subscription,
        )

    def idle(self):
        def completed():
            turns = sum(e["type"] == "turn/end" for e in self.drain())
            state = self.state()
            return state if turns > self.previous_turns and state["quiescent"] else None

        return eventually(completed, bool)

    def close(self):
        try:
            self.boundary.cancel_active_and_wait()
        finally:
            try:
                if self.subscription is not None:
                    self.subscription.close()
                if self.client is not None:
                    self.client.close()
                    if self.process is not None:
                        assert self.process.poll() is not None
            finally:
                self.server.stop()


@pytest.fixture
def bridge_run(tmp_path):
    active, directories = [], []

    def create(responses, **kwargs):
        directory = tempfile.TemporaryDirectory(prefix="rpent-")
        directories.append(directory)
        # Preserve startup evidence if the native runtime fails before the
        # fixture can register it for normal teardown.
        run = BridgeRun.__new__(BridgeRun)
        started = time.monotonic()
        try:
            run.__init__(Path(directory.name), responses, **kwargs)
        except BaseException:
            failure = tmp_path / f"failed-runtime-{len(directories)}"
            shutil.copytree(
                directory.name, failure, ignore=shutil.ignore_patterns("home", "images")
            )
            client = getattr(run, "client", None)
            diagnostics = "\n".join(getattr(client, "_stderr_lines", ()))[-8000:]
            (failure / "runtime.stderr.log").write_text(
                deepseek_config.redact_diagnostics(diagnostics)
            )
            raise
        finally:
            (tmp_path / f"startup-{len(directories)}.json").write_text(
                json.dumps(
                    {
                        "elapsed_s": time.monotonic() - started,
                        "runtime_version": deepseek_config.SDK_VERSION,
                        "pid": run.process.pid
                        if getattr(run, "process", None)
                        else None,
                    }
                )
            )
        active.append(run)
        return run

    yield create
    for run in reversed(active):
        run.close()
    for directory in directories:
        directory.cleanup()


def test_production_sdk_patch_starts_without_a_model_request(bridge_run):
    run = bridge_run(None)
    control = run.state()
    assert control["ready"] and control["stopReason"] is None
    assert control["llmRequests"] == [] and run.toolkit.calls == []
    assert control["toolNames"] == sorted(
        f"mcp__rpent__{t.name}" for t in run.toolkit.list_tools()
    )


@pytest.mark.parametrize("kind", ["used", "corrupt", "missing", "directory"])
def test_bridge_rejects_invalid_ledger_before_inference(bridge_run, tmp_path, kind):
    ledger = tmp_path / "ledger.json"
    contents = {"used": '{"seq":1,"name":"act"}', "corrupt": "{"}.get(kind)
    if contents is not None:
        ledger.write_text(contents)
    elif kind == "directory":
        ledger.mkdir()
    toolkit = RecordingToolkit()
    with pytest.raises((TransportClosedError, TimeoutError)):
        bridge_run(
            [{"calls": [call("act")]}],
            toolkit=toolkit,
            bridge_config={"toolLedgerPath": str(ledger)},
        )
    failure = tmp_path / "failed-runtime-1"
    assert (
        "requires a fresh tool ledger" in (failure / "runtime.stderr.log").read_text()
    )
    assert not (failure / "requests.jsonl").exists()
    assert toolkit.calls == []
    assert (ledger.read_text() if ledger.is_file() else None) == contents
    assert ledger.is_dir() == (kind == "directory")


def test_runtime_work_directory_respects_tmpdir(bridge_run, tmp_path, monkeypatch):
    custom = tmp_path / ("custom-" + "x" * 100)
    custom.mkdir()
    monkeypatch.setenv("TMPDIR", str(custom))
    monkeypatch.setattr(tempfile, "tempdir", None)
    run = bridge_run([{"calls": [call("finish")]}])
    assert run.directory.parent == custom
    run.prompt()
    assert run.idle()["stopReason"] == "finish"


def test_finish_and_budget_guard_same_batch_and_next_step(bridge_run):
    run = bridge_run([{"calls": [call("act"), call("finish"), call("act")]}])
    run.prompt()
    state = run.idle()
    assert run.toolkit.calls == ["act", "finish"]
    assert state["stopReason"] == "finish" and state["finishResult"]["_finish"]
    assert state["deniedCalls"][0]["name"] == "mcp__rpent__act"
    budget = bridge_run(
        [{"calls": [call("act")]}, {"calls": [call("act")]}], max_steps=1
    )
    budget.prompt()
    assert budget.idle()["stopReason"] == "budget"
    assert len(budget.requests()) == 1 and budget.toolkit.calls == ["act"]


def test_only_the_finish_tool_can_end_a_session(bridge_run):
    toolkit = RecordingToolkit(
        action=ToolResult(data={"_finish": True, "status": "success"})
    )
    run = bridge_run([{"calls": [call("act"), call("finish")]}], toolkit=toolkit)
    run.prompt()
    assert run.idle()["stopReason"] == "finish"
    assert toolkit.calls == ["act", "finish"]
    assert run.boundary.finish_result == run.idle()["finishResult"]


def test_missing_native_result_record_blocks_later_action(bridge_run, monkeypatch):
    from rpent.planner import deepseek_tools

    monkeypatch.setattr(deepseek_tools, "write_json_atomic", lambda *args: None)
    run = bridge_run([{"calls": [call("act"), call("act")]}, {"text": "done"}])
    run.prompt()
    assert run.idle()["stopReason"] == "tool_transport_error"
    assert run.toolkit.calls == ["act"]


@pytest.mark.parametrize("large_finish", [False, True])
def test_large_native_result_is_complete_but_model_text_is_bounded(
    bridge_run, monkeypatch, large_finish
):
    from rpent.planner.utils import http_mcp_server
    from rpent.tools.base import MAX_TOOL_TEXT_BYTES

    prefix = "NATIVE_RESULT_START" + "x" * 128
    payload = prefix + "x" * MAX_TOOL_TEXT_BYTES + "NATIVE_RESULT_END"

    class LargeToolkit(RecordingToolkit):
        @tool(readonly=True)
        def finish(self) -> ToolResult:
            """Accept completion and retain the complete native evidence."""
            return ToolResult(
                data={"_finish": True, "evidence": payload if large_finish else "ok"}
            )

    wires = []
    convert = http_mcp_server.mcp_result

    def capture(result, **kwargs):
        wire = convert(result, **kwargs)
        wires.append(wire)
        return wire

    monkeypatch.setattr(http_mcp_server, "mcp_result", capture)
    toolkit = LargeToolkit(action=ToolResult(data={"evidence": payload}))
    run = bridge_run(
        [{"calls": [call("act")]}, {"calls": [call("finish"), call("act")]}],
        toolkit=toolkit,
    )
    run.prompt()
    state = run.idle()
    assert state["stopReason"] == "finish"
    assert toolkit.calls == ["act", "finish"]
    assert wires[0]["structuredContent"]["evidence"] == payload
    wire_text = wires[0]["content"][0]["text"]
    assert wire_text.endswith("\n[truncated]")
    assert len(wire_text.encode()) <= MAX_TOOL_TEXT_BYTES
    second_request = run.requests()[1]
    (reply,) = [m for m in second_request["messages"] if m["role"] == "tool"]
    (block,) = reply["content"]
    assert block["type"] == "text" and prefix in block["text"]
    assert "NATIVE_RESULT_END" not in json.dumps(second_request)
    if large_finish:
        assert state["finishResult"]["evidence"] == payload
        assert run.boundary.finish_result["evidence"] == payload


def test_unmarked_prose_and_refused_finish_have_distinct_outcomes(bridge_run):
    prose = bridge_run([{"text": "Task succeeded"}])
    prose.prompt()
    assert prose.idle()["finishResult"] is None and prose.boundary.finish_result is None
    refusal = bridge_run(
        [{"calls": [call("finish")]}, {"calls": [call("act"), call("finish")]}],
        toolkit=RecordingToolkit(refusals=1),
    )
    refusal.prompt()
    assert refusal.idle()["stopReason"] == "finish"
    assert refusal.toolkit.calls == ["finish", "act", "finish"]
    assert "not ready" in json.dumps(refusal.requests()[1])


def test_prompt_allowlist_and_image_geometry_reach_model(bridge_run):
    images = []
    for size in [(256, 256), (1024, 1024)]:
        stream = io.BytesIO()
        Image.new("RGB", size, "blue").save(stream, format="PNG")
        images.append(stream.getvalue())
    run = bridge_run(
        [{"calls": [call("observe")]}, {"calls": [call("finish")]}],
        toolkit=RecordingToolkit(images=images),
    )
    run.prompt()
    state = run.idle()
    requests = run.requests()
    assert requests[0]["messages"][0]["content"] == [{"type": "text", "text": PROMPT}]
    assert {t["name"] for t in requests[0]["tools"]} == set(state["toolNames"])
    model_images = [
        b for m in requests[1]["messages"] for b in m["content"] if b["type"] == "image"
    ]
    assert [
        (b["attachment"]["width"], b["attachment"]["height"]) for b in model_images
    ] == [(256, 256), (1024, 1024)]
    assert len(state["imageChecks"]) == 2
    assert all(
        c["source"]["width"] == c["request"]["width"]
        and c["source"]["height"] == c["request"]["height"]
        for c in state["imageChecks"]
    )
    assert state["observedSelection"]["reasoningEffort"] == "xhigh"


@pytest.mark.parametrize(
    "fault", ["imageStorageFailure", "imageReadFailure", "imageTargetScale"]
)
def test_image_failure_stops_same_batch(bridge_run, fault):
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), "blue").save(stream, format="PNG")
    run = bridge_run(
        [{"calls": [call("observe"), call("act")]}, {"calls": [call("act")]}],
        toolkit=RecordingToolkit(images=[stream.getvalue()]),
        model_config={fault: 0.5 if fault == "imageTargetScale" else True},
    )
    run.prompt()
    assert run.idle()["stopReason"] == "image_pipeline_error"
    assert run.toolkit.calls == ["observe"] and len(run.requests()) == 1


@pytest.mark.parametrize("error", [False, True])
@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_payload_is_not_an_acknowledgement(bridge_run, error, number):
    data = {"position": [number], **({"error": "refused"} if error else {})}
    run = bridge_run(
        [{"calls": [call("act"), call("act")]}, {"calls": [call("finish")]}],
        toolkit=RecordingToolkit(action=ToolResult(data=data)),
    )
    run.prompt()
    assert run.idle()["stopReason"] == "tool_transport_error"
    assert run.toolkit.calls == ["act"] and len(run.requests()) == 1


def test_negative_zero_is_delivered_and_uncertainty_cannot_be_hidden(bridge_run):
    zero = bridge_run(
        [{"calls": [call("act")]}, {"calls": [call("finish")]}],
        toolkit=RecordingToolkit(action=ToolResult(data={"pose": [-0.0]})),
    )
    zero.prompt()
    assert zero.idle()["stopReason"] == "finish"
    assert not zero.state().get("toolDeliveryErrors")
    uncertain = bridge_run(
        [{"calls": [call("act"), call("act")]}],
        toolkit=RecordingToolkit(
            action=ToolResult(data={"acted": True}, execution_uncertain=True)
        ),
    )
    uncertain.prompt()
    assert uncertain.idle()["stopReason"] == "tool_transport_error"
    assert uncertain.boundary.execution_uncertain and uncertain.toolkit.calls == ["act"]


@pytest.mark.parametrize("accepted_finish", [False, True])
def test_final_runtime_output_rejection_blocks_later_action(
    bridge_run, monkeypatch, accepted_finish
):
    from rpent.planner.utils import http_mcp_server

    original = http_mcp_server.mcp_result

    def inject(result, **kwargs):
        wire = original(result, **kwargs)
        wire["structuredContent"]["invalid_signed_zero"] = -0.0
        return wire

    monkeypatch.setattr(http_mcp_server, "mcp_result", inject)
    first = "finish" if accepted_finish else "act"
    run = bridge_run([{"calls": [call(first), call("act")]}])
    run.prompt()
    state = run.idle()
    assert state["stopReason"] == "tool_transport_error"
    assert state["toolDeliveryErrors"][0]["code"] == "INVALID_TOOL_OUTPUT"
    assert run.toolkit.calls == [first]
    assert bool(run.boundary.finish_result) == accepted_finish


@pytest.mark.parametrize(
    "fault",
    [
        "changed",
        "lost",
        "missing_image",
        "changed_image",
        "changed_payload",
        "truncated",
    ],
)
def test_business_refusal_requires_complete_delivery(bridge_run, monkeypatch, fault):
    from rpent.planner.utils import http_mcp_server

    original = http_mcp_server.mcp_result

    def alter(result, **kwargs):
        if fault == "lost":
            raise OSError("Lost the response after the native action")
        wire = original(result, **kwargs)
        if fault == "changed":
            wire["content"][0]["text"] = "Unrelated transport error"
        elif fault == "missing_image":
            wire["content"].pop()
        elif fault == "changed_image":
            wire["content"][1]["data"] = base64.b64encode(b"other bytes").decode()
        elif fault == "changed_payload":
            wire["structuredContent"]["error"] = "changed refusal"
        return wire

    monkeypatch.setattr(http_mcp_server, "mcp_result", alter)
    data = {
        "error": "refused",
        **({"large": "x" * 70000} if fault == "truncated" else {}),
    }
    stream = io.BytesIO()
    Image.new("RGB", (8, 6), "blue").save(stream, format="PNG")
    run = bridge_run(
        [{"calls": [call("act"), call("act")]}],
        toolkit=RecordingToolkit(
            action=ToolResult(
                data=data,
                images=[stream.getvalue()]
                if fault in ("missing_image", "changed_image", "changed_payload")
                else [],
            )
        ),
    )
    run.prompt()
    assert run.idle()["stopReason"] == "tool_transport_error"
    if fault == "truncated":
        assert run.boundary.result_delivery_failed
        assert run.boundary.stopped.is_set()
        with pytest.raises(RuntimeError):
            run.boundary.resume_calls()
        assert run.boundary.execute_tool("act", {}).is_error
    assert run.toolkit.calls == ["act"]


@pytest.mark.parametrize("fault", [None, "imageReadFailure", "loseRefusalText"])
def test_stateful_refusal_delivers_action_observation(bridge_run, tmp_path, fault):
    image = io.BytesIO()
    Image.new("RGB", (16, 12), "blue").save(image, format="PNG")
    calls = []

    class CameraToolkit(Toolkit):
        @tool
        def reset(self) -> ToolResult:
            """Reset the environment within the current quota."""
            calls.append("reset")
            return ToolResult(data={"error": "Reset quota reached; call finish"})

        @tool(readonly=True)
        def finish(self) -> ToolResult:
            """Finish the current task."""
            calls.append("finish")
            return ToolResult(data={"_finish": True})

        def get_env_state(self, *, command, result, elapsed_s):
            assert command == {"action": "reset"}
            assert result["error"] == "Reset quota reached; call finish"
            return ToolResult(data={"view": "front"}, images=[image.getvalue()])

    toolkit = CameraToolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path),
        memory=MemoryManager(tmp_path / "memory"),
    )
    toolkit.add_tool(toolkit.reset)
    toolkit.add_tool(toolkit.finish, replace=True)
    run = bridge_run(
        [{"calls": [call("reset")]}, {"calls": [call("finish")]}],
        toolkit=toolkit,
        model_config={fault: True} if fault else {},
    )
    run.prompt()
    state = run.idle()
    if fault:
        assert calls == ["reset"]
        assert state["stopReason"] == (
            "image_pipeline_error"
            if fault == "imageReadFailure"
            else "tool_transport_error"
        )
    else:
        assert calls == ["reset", "finish"]
        assert state["stopReason"] == "finish"
        reply = run.requests()[1]["messages"]
        assert "Reset quota reached; call finish" in json.dumps(reply)
        images = [
            b["attachment"] for m in reply for b in m["content"] if b["type"] == "image"
        ]
        assert [(i["width"], i["height"]) for i in images] == [(16, 12)]


def test_agent_setup_error_is_terminal_before_first_request(bridge_run, tmp_path):
    flag = tmp_path / "hide-tool"
    run = bridge_run(
        [{"calls": [call("act")]}], model_config={"hideToolPath": str(flag)}
    )
    flag.touch()
    with pytest.raises(JsonRpcError, match="MCP tool disappeared"):
        run.prompt()
    state = run.state()
    assert state["activity"] == "terminal" and state["stopReason"] == "control_error"
    assert "MCP tool disappeared" in state["startupError"]
    assert run.requests() == [] and run.toolkit.calls == []


def test_missing_tool_fails_before_inference(bridge_run, tmp_path):
    toolkit = RecordingToolkit()
    with pytest.raises(
        (TransportClosedError, TimeoutError),
        match="initialize|startup|closed|timed out",
    ):
        bridge_run(
            [{"calls": [call("act")]}],
            toolkit=toolkit,
            bridge_config={
                "toolNames": ["mcp__rpent__missing"],
                "startupTimeoutMs": 100,
            },
        )
    failure = tmp_path / "failed-runtime-1"
    diagnostics = (failure / "runtime.stderr.log").read_text()
    assert "RPent MCP tools unavailable: mcp__rpent__missing" in diagnostics
    assert not (failure / "requests.jsonl").exists()
    assert toolkit.calls == []


def test_model_mismatch_fails_before_inference(bridge_run):
    run = bridge_run([{"calls": [call("act")]}], expected_model="wrong-model")
    with pytest.raises(JsonRpcError, match="model selection differs"):
        run.prompt()
    eventually(run.state, lambda state: state["stopReason"] == "model_mismatch")
    assert run.requests() == [] and run.toolkit.calls == []


@pytest.mark.parametrize("outcome", ["success", "cancel", "missing_end"])
def test_quiescence_requires_the_compaction_end_record(bridge_run, tmp_path, outcome):
    release = tmp_path / "release-summary"
    run = bridge_run(
        [{"text": "Recorded."}, {"purpose": "compaction", "text": "Keep the goal."}],
        compact=True,
        model_config={
            "releaseSummaryPath": str(release),
            "failCompactionEnd": outcome == "missing_end",
            "cancelSummary": outcome == "cancel",
        },
    )
    run.prompt("Original task history. " * 600)
    try:
        pending = eventually(
            run.state,
            lambda s: any(
                r["purpose"] == "compaction" and r["finished"] for r in s["llmRequests"]
            ),
        )
        assert [e["type"] for e in pending["compactions"]] == ["compaction/start"]
        assert not pending["quiescent"]
    finally:
        release.touch()
    state = eventually(
        run.state,
        lambda s: s["quiescent"] or (outcome == "missing_end" and s["stopReason"]),
    )
    if outcome == "missing_end":
        assert state["stopReason"] == "compaction_error" and not state["quiescent"]
        assert not any(e["type"] == "compaction/end" for e in state["compactions"])
    else:
        assert state["quiescent"]
        end = state["compactions"][-1]
        assert end["type"] == "compaction/end"
        assert bool(end.get("failed")) == (outcome == "cancel")
        assert state["stopReason"] == (
            "compaction_error" if outcome == "cancel" else None
        )
    assert run.toolkit.calls == []
    assert len(run.requests()) == 2


@pytest.mark.parametrize(
    "failure", [None, "summary_error", "rate_limit", "wrong_model"]
)
def test_compaction_preserves_identity_policy_and_blocks_failed_summary(
    bridge_run, failure
):
    summary = {
        "text": "Preserve the original task and completed action record.",
        "purpose": "compaction",
    }
    if failure == "summary_error":
        summary = {"error": "Summary failed"}
    elif failure == "rate_limit":
        summary = {"failure": {"code": "RATE_LIMIT", "message": "temporary refusal"}}
    run = bridge_run(
        [
            {"text": "First answer", "purpose": "root"},
            summary,
            {"calls": [call("finish")], "purpose": "root"},
        ],
        compact=True,
        summary_model="wrong-model" if failure == "wrong_model" else None,
        model_config={"retryPolicy": RETRY_POLICY},
    )
    run.prompt("Original task history. " * 600)
    run.idle()
    after_summary = eventually(
        run.state,
        lambda s: (
            s["quiescent"]
            and any(e["type"] == "compaction/end" for e in s["compactions"])
        ),
    )
    if failure:
        reason = "model_mismatch" if failure == "wrong_model" else "compaction_error"
        assert after_summary["stopReason"] == reason
        run.prompt("Do not admit another action")
        state = run.idle()
        assert state["stopReason"] == reason and state["steps"] == 1
        assert run.toolkit.calls == []
        assert len(run.requests()) == (1 if failure == "wrong_model" else 2)
        if failure == "rate_limit":
            # rc2 retries agent requests, not compaction-basic's direct stream.
            assert state["compactions"][-1]["type"] == "compaction/end"
            assert state["compactions"][-1]["failed"]
            (attempt,) = [
                r for r in state["llmRequests"] if r["purpose"] == "compaction"
            ]
            assert attempt["error"]["code"] == "RATE_LIMIT"
            assert attempt["usage"] is None and attempt["providerAttempts"] is None
            assert not any(e["type"].startswith("llm/retry") for e in run.drain())
    else:
        assert after_summary["stopReason"] is None
        run.prompt("Finish using the existing record")
        state = run.idle()
        assert state["stopReason"] == "finish" and run.toolkit.calls == ["finish"]
        assert [r["purpose"] for r in state["llmRequests"]] == [
            "root",
            "compaction",
            "root",
        ]
        assert state["llmRequests"][1]["selection"]["reasoningEffort"] == "xhigh"
        assert all(r["providerAttempts"] is None for r in state["llmRequests"])
        assert "Preserve the original task" in json.dumps(
            run.requests()[-1]["messages"]
        )
        assert PROMPT in json.dumps(run.requests()[-1]["messages"])


@pytest.mark.parametrize("accepted_finish", [False, True])
def test_lost_native_response_seals_admission_and_retains_finish(
    bridge_run, monkeypatch, accepted_finish
):
    from rpent.planner.utils import http_mcp_server

    def lose_response(result, **kwargs):
        raise OSError("Native result was not delivered")

    monkeypatch.setattr(http_mcp_server, "mcp_result", lose_response)
    first = "finish" if accepted_finish else "act"
    run = bridge_run([{"calls": [call(first), call("act")]}, {"calls": [call("act")]}])
    run.prompt()
    assert run.idle()["stopReason"] == "tool_transport_error"
    assert run.toolkit.calls == [first] and len(run.requests()) == 1
    assert bool(run.boundary.finish_result) == accepted_finish
    assert run.boundary.result_delivery_failed and run.boundary.stopped.is_set()
    with pytest.raises(RuntimeError):
        run.boundary.resume_calls()
    assert run.boundary.execute_tool("act", {}).is_error
    assert run.toolkit.calls == [first]


def test_unknown_tool_has_no_native_effect(bridge_run):
    run = bridge_run(
        [
            {"calls": [{"name": "bash", "arguments": {"command": "touch forbidden"}}]},
            {"calls": [call("finish")]},
        ]
    )
    run.prompt()
    assert run.idle()["stopReason"] == "finish"
    assert run.toolkit.calls == ["finish"]
    assert not (run.directory / "forbidden").exists()


def test_close_during_inference_reaps_owned_runtime_without_actions(bridge_run):
    run = bridge_run([{"hang": True}, {"calls": [call("act")]}])
    run.prompt()
    eventually(run.requests, bool)
    run.close()
    assert run.process.poll() is not None and run.toolkit.cancelled
    assert run.toolkit.calls == [] and len(run.requests()) == 1


def test_retry_preserves_root_step_budget_and_observed_attempts(bridge_run):
    run = bridge_run(
        [
            {"failure": {"code": "RATE_LIMIT", "message": "temporary refusal"}},
            {"calls": [call("finish")]},
        ],
        max_steps=1,
        model_config={"retryPolicy": RETRY_POLICY},
    )
    run.prompt()
    state = run.idle()
    assert state["stopReason"] == "finish" and state["steps"] == 1
    assert len(run.requests()) == len(state["llmRequests"]) == 2
    assert state["llmRequests"][0]["usage"] is None
    assert all(request["providerAttempts"] is None for request in state["llmRequests"])
    kinds = [event["type"] for event in run.drain()]
    assert kinds.count("llm/retry") == kinds.count("llm/retry-started") == 1
    assert run.toolkit.calls == ["finish"]


@pytest.mark.parametrize("rate_limited", [False, True])
def test_automatic_compaction_retains_tool_pairing_without_repeating_action(
    bridge_run, rate_limited
):
    class HistoryToolkit(RecordingToolkit):
        @tool(readonly=True)
        def observe(self) -> ToolResult:
            """Read the completed action journal."""
            return ToolResult(
                data={"history": "The single action has already completed. " * 800}
            )

    run = bridge_run(
        [
            {"calls": [call("act"), call("observe")]},
            {
                "text": "Action recorded.",
                "usage": {"inputTokens": 8100, "outputTokens": 7, "totalTokens": 8107},
            },
            {"failure": {"code": "RATE_LIMIT", "message": "temporary refusal"}}
            if rate_limited
            else {
                "text": "Act completed and observe confirmed it. Do not repeat act; finish next.",
                "purpose": "compaction",
            },
            {"calls": [call("finish")], "purpose": "root"},
        ],
        toolkit=HistoryToolkit(),
        auto_compact=True,
        max_tokens=8192,
        model_config={"contextWindow": 16384, "retryPolicy": RETRY_POLICY},
    )
    run.prompt()
    run.idle()
    run.prompt("Finish using the recorded action; do not repeat it")
    state = run.idle()
    if rate_limited:
        assert state["stopReason"] == "compaction_error", state
        assert run.toolkit.calls == ["act", "observe"]
        assert len(run.requests()) == 3
        assert state["compactions"][-1]["failed"]
        assert state["llmRequests"][-1]["error"]["code"] == "RATE_LIMIT"
        assert state["llmRequests"][-1]["usage"] is None
        return
    assert state["stopReason"] == "finish", state
    assert run.toolkit.calls == ["act", "observe", "finish"]
    assert (
        sum(request["purpose"] == "compaction" for request in state["llmRequests"]) == 1
    )
    messages = run.requests()[-1]["messages"]
    calls = {
        block["id"]
        for message in messages
        for block in message["content"]
        if block["type"] == "tool-call"
    }
    results = {
        message.get("toolCallId") or message.get("source", {}).get("callId")
        for message in messages
        if message["role"] == "tool"
    }
    assert calls == results
    assert "Do not repeat act" in json.dumps(messages)
    assert PROMPT in json.dumps(messages)


@pytest.mark.parametrize(
    "config,diagnostic",
    [
        ({"hostControl": {}}, "does not support host control"),
        ({"toolLedgerPath": None}, "requires toolLedgerPath"),
        ({"toolLedgerPath": ""}, "requires toolLedgerPath"),
    ],
)
def test_foundation_rejects_invalid_config_before_inference(
    bridge_run, tmp_path, config, diagnostic
):
    toolkit = RecordingToolkit()
    with pytest.raises((TransportClosedError, TimeoutError)):
        bridge_run(
            [{"calls": [call("act")]}],
            toolkit=toolkit,
            bridge_config=config,
        )
    assert toolkit.calls == []
    failures = list(tmp_path.glob("failed-runtime-*"))
    assert len(failures) == 1
    assert not (failures[0] / "requests.jsonl").exists()
    diagnostics = (failures[0] / "runtime.stderr.log").read_text()
    assert diagnostic in diagnostics
