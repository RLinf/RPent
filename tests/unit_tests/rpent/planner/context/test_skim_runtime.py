# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Owned process and actual model-context capture at the integration boundary."""

import asyncio
import os
import queue
import sys
import threading
import time

import httpx
import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.codex import CodexPlanner, _SkimCodexSession
from rpent.planner.context.skim.capture import ForwardedRequests
from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.runtime import SkimProcess
from rpent.session import EnvState, Payload
from rpent.session.codex_capture import import_codex_trace
from rpent.utils.daemon import ProcessDaemon
from tests.unit_tests.rpent.planner.test_codex_contracts import (
    FakeCodex,
    FakeToolkit,
    FakeTurn,
    install_fake_backend,
)
from tests.unit_tests.rpent.session.codex_trace_support import (
    make_trace,
    record_inference,
)

from .skim_support import _history
from .skim_support import session as session


def _planner(tmp_path, monkeypatch, timeout=0.1):
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    return CodexPlanner(
        output_dir=tmp_path,
        output_path=tmp_path / "codex.txt",
        dashboard_events=NullDashboardEventSink(),
        timeout_s=timeout,
        skim=SkimConfig(0.1, 0.1, 0.1),
        skim_robot="libero",
    )


def test_capture_records_forwarded_input_and_marks_missing_mapping(session, tmp_path):
    source = _history()
    source["tools"] = [{"type": "namespace", "name": "clock"}]
    rewritten = {**session.compact_request(source), "tools": []}
    capture = ForwardedRequests(tmp_path / "forwarded")
    capture.save(source, rewritten)
    trace = make_trace(tmp_path / "trace")
    record_inference(trace, "selected", {**source, "store": False}, [])
    record_inference(
        trace, "missing", {"input": [{"role": "user", "content": "not forwarded"}]}, []
    )
    state = EnvState(tmp_path / "run")
    state.start_task(instruction="move the cup", config=Payload("test", {}))
    stats = import_codex_trace(state, trace.root, request_resolver=capture.resolve)
    selected, missing = state.planner_records()
    assert selected.request.completeness == "complete"
    assert selected.request.data["input"] == rewritten["input"]
    assert selected.request.data["store"] is False
    assert selected.request.data["tools"] == []
    assert missing.request.completeness == "partial"
    assert "input" not in missing.request.data
    assert missing.request.missing["/input"].reason == "capture_failed"
    assert len(stats["errors"]) == 1


def test_owned_process_warms_encoder_and_closes_port(tmp_path, monkeypatch):
    # Keep the real child process and loopback transport, without downloading weights.
    (tmp_path / "sentence_transformers.py").write_text(
        "import numpy as np\n"
        "class SentenceTransformer:\n"
        "    def __init__(self, model, device): assert device == 'cpu'\n"
        "    def encode(self, text, normalize_embeddings): return np.ones(1)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)

    async def exercise():
        process = SkimProcess(
            SkimConfig(0.1, 0.1, 0.1, encoder="not-downloaded"),
            "libero",
            log_path=tmp_path / "skim.log",
        )
        async with httpx.AsyncClient(trust_env=False) as client:
            try:
                url = await asyncio.wait_for(process.start(), timeout=10)
                assert (await client.get(url + "/_skim/ready")).json() == {
                    "ready": True
                }
                rejected = await client.post(
                    url + "/responses",
                    json={"input": [], "previous_response_id": "unsupported"},
                )
                assert rejected.status_code == 422  # no upstream/network needed
            finally:
                await process.stop()
            with pytest.raises(httpx.ConnectError):
                await client.get(url + "/_skim/ready")
        await process.stop()  # idempotent

    asyncio.run(exercise())


@pytest.mark.parametrize("quit_early", [False, True])
def test_shared_planner_stops_stalled_proxy_startup(tmp_path, monkeypatch, quit_early):
    daemons = []

    def stalled_daemon(name, cmd, **kwargs):
        # Substitute only the external process: it never advertises readiness.
        daemon = ProcessDaemon(
            name,
            [sys.executable, "-c", "import time; time.sleep(30)", "--parent-watch"],
            **kwargs,
        )
        daemons.append(daemon)
        return daemon

    monkeypatch.setattr(
        "rpent.planner.context.skim.runtime.ProcessDaemon", stalled_daemon
    )
    planner = _planner(tmp_path, monkeypatch, timeout=10 if quit_early else 0.1)
    inputs = None
    if quit_early:
        inputs = queue.Queue()
        inputs.put(None)
    started = time.monotonic()
    result = planner.solve(
        system_prompt="",
        user_message="test",
        toolkit=FakeToolkit(),
        max_turns=1,
        input_queue=inputs,
    )
    if quit_early:
        assert result.stop_reason not in {"timeout", "planner_error"}
    else:
        assert result.stop_reason == "timeout"
    assert time.monotonic() - started < 5
    assert len(daemons) == 1 and daemons[0].poll() is not None


def test_interactive_timeout_interrupts_sdk_before_stopping_proxy(
    tmp_path, monkeypatch
):
    install_fake_backend(monkeypatch)
    order = []
    run_returned = threading.Event()
    original_run = _SkimCodexSession.run

    async def observe_run(self, prompt):
        try:
            await original_run(self, prompt)
        finally:
            run_returned.set()

    done = asyncio.Event()

    async def stream(self):
        await done.wait()
        terminal = {"status": self.status}
        if self.status == "failed":
            terminal["error"] = {"message": "stream disconnected before completion"}
        yield {"method": "turn/completed", "payload": {"turn": terminal}}

    async def interrupt(self):
        order.append("interrupt")
        self.status = "interrupted"
        done.set()

    original_close = FakeCodex.close

    async def close(self):
        order.append("sdk_close")
        await original_close(self)

    class DrainingToolkit(FakeToolkit):
        def cancel_active_and_wait(self):
            assert run_returned.wait(2)
            super().cancel_active_and_wait()

    async def start(self, *, cancelled=None):
        return "http://127.0.0.1:12345"

    async def stop(self):
        order.append("proxy_stop")
        if not done.is_set():
            FakeCodex.instances[-1].thread.fake_turn.status = "failed"
            done.set()
        await asyncio.sleep(0)

    monkeypatch.setattr(_SkimCodexSession, "run", observe_run)
    monkeypatch.setattr(FakeTurn, "stream", stream)
    monkeypatch.setattr(FakeTurn, "interrupt", interrupt)
    monkeypatch.setattr(FakeCodex, "close", close)
    monkeypatch.setattr(SkimProcess, "start", start)
    monkeypatch.setattr(SkimProcess, "stop", stop)
    planner = _planner(tmp_path, monkeypatch)
    result = planner.solve(
        system_prompt="original",
        user_message="test",
        toolkit=DrainingToolkit(),
        max_turns=1,
        input_queue=queue.Queue(),
    )

    assert result.stop_reason == "timeout"
    assert result.error == "Codex SDK timed out after 0.1s"
    assert order == ["interrupt", "sdk_close", "proxy_stop"]
    instruction, original = (
        FakeCodex.instances[-1].thread.turn_prompts[0][0].split("\n\n", 1)
    )
    assert "image(block)" in instruction and "text(block.text)" in instruction
    assert original == "original\n\ntest"


def test_unmodified_http_capture_reuses_native_input(tmp_path):
    capture = ForwardedRequests(tmp_path)
    request = _history()
    capture.save(request, request)
    payload = Payload("probe", request)
    assert capture.resolve(payload) is payload
    assert next(tmp_path.glob("*.json")).stat().st_size < 100
