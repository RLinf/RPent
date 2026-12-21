# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the full-duplex streaming backend on dev/rpent-lento's StatelessCodeLoop."""

from __future__ import annotations

import json
import threading
import time
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from rpent.cli.stateless import apply_stateless_cli_defaults, validate_stateless_args
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.prompt.stateless_code import (
    QWEN_PYTHON_FORMAT,
    adapt_stateless_system_prompt,
)
from rpent.session import EnvState
from rpent.stateless import (
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
    StatelessCodeLoop,
    StreamingApiStatelessBackend,
    TurnImage,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module

_PNG = b"\x89PNG\r\n\x1a\n"


class _FakeDuplexRobot(Toolkit):
    def __init__(self, root: Path) -> None:
        self.calls: list[str] = []
        self.move_started = threading.Event()
        self.fail_called = threading.Event()
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.add_tools((self.observe, self.move_pose, self.fail_action))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Return observation with one camera frame."""
        return ToolResult(
            data={
                "state": {
                    "observation_id": "obs_1",
                    "robot": {"eef_pos": [0.0, 0.0, 0.3]},
                },
                "images": [
                    {
                        "camera": "agentview",
                        "observation_id": "obs_1",
                        "width": 64,
                        "height": 64,
                    }
                ],
            },
            images=[_PNG],
        )

    @tool(readonly=False)
    def move_pose(self, xyz: list[float]) -> ToolResult:
        """Move robot pose and signal overlap event."""
        self.calls.append(f"move_pose:{xyz}")
        self.move_started.set()
        time.sleep(0.05)
        return ToolResult(data={"status": "completed", "final_eef_pos": xyz})

    @tool(readonly=False)
    def fail_action(self) -> ToolResult:
        """Raise an error for mid-stream abort verification."""
        self.calls.append("fail_action")
        self.fail_called.set()
        raise RuntimeError("boom")

    @tool(readonly=True)
    def finish(self, status: str = "success", summary: str = "") -> ToolResult:
        """Finish episode."""
        self.calls.append(f"finish:{status}")
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish",
            }
        )

    def get_env_state(self, *, command, result, elapsed_s) -> ToolResult:
        return ToolResult(data=result)


def test_streaming_backend_wire_parity_with_api() -> None:
    be = StreamingApiStatelessBackend(
        base_url="http://127.0.0.1:8000/v1",
        model_name="RLinf/Lento-1.0-Qwen3.5",
    )
    sys_prompt = adapt_stateless_system_prompt(
        "Use the registered `python(code=...)` tool to submit.\nEXECUTION LIMITS: {}",
        transport=be.transport_name,
        model=be.model_name,
    )
    assert QWEN_PYTHON_FORMAT.strip() in sys_prompt
    img = TurnImage(label="Current camera: agentview", png_bytes=_PNG)
    body = be._build_body(sys_prompt, '{"turn":1}', [img])
    assert body["model"] == "RLinf/Lento-1.0-Qwen3.5"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "temperature" not in body
    assert body["tools"][0]["function"]["name"] == PYTHON_TOOL_NAME
    assert body["tools"][0]["function"]["parameters"] == PYTHON_TOOL_SCHEMA
    assert "maxLength" not in PYTHON_TOOL_SCHEMA["properties"]["code"]
    assert body["messages"][0] == {"role": "system", "content": sys_prompt}
    uc = body["messages"][1]["content"]
    assert isinstance(uc, list) and len(uc) == 3
    assert uc[0] == {"type": "text", "text": '{"turn":1}'}
    assert uc[1] == {"type": "text", "text": "Current camera: agentview"}
    assert uc[2]["type"] == "image_url"


def test_duplex_stateless_loop_overlaps_execution_and_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / "env")
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol", max_calls=32)
    seen_bodies: list[dict[str, Any]] = []
    overlap_confirmed = {"ok": False}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen_bodies.append(json.loads(raw.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            c1 = {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {
                                        "name": "python",
                                        "arguments": '{"code": "x = 0.1\\nrobo.move_pose(xyz=[x, 0.2, 0.9])\\n',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
            self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
            self.wfile.flush()
            # Prove statement 1 starts executing BEFORE statement 2 finishes streaming!
            overlap_confirmed["ok"] = rob.move_started.wait(timeout=3.0)
            time.sleep(0.08)
            c2 = {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": 'robo.finish(status=\\"success\\", summary=\\"duplex\\")\\n"}'
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
            u = {
                "choices": [],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": 80},
                },
            }
            self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(u)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        be = StreamingApiStatelessBackend(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            model_name="RLinf/Lento-1.0-Qwen",
        )
        loop = StatelessCodeLoop(backend=be, output_dir=tmp_path / "out", max_cells=4)
        res = loop.solve(
            system_prompt="Use the registered `python(code=...)` tool to submit.",
            user_message="Move and finish",
            toolkit=pol,
            max_turns=4,
        )
        assert overlap_confirmed["ok"] is True
        assert res.stop_reason == "finish"
        assert (
            res.finish_result is not None and res.finish_result["status"] == "success"
        )
        assert rob.calls == ["move_pose:[0.1, 0.2, 0.9]", "finish:success"]
        duplex_rep = json.loads(
            (tmp_path / "out" / "stateless" / "duplex_report.json").read_text(
                encoding="utf-8"
            )
        )
        assert duplex_rep["statements_executed"] == 2
        assert duplex_rep["coalesced_statements"] == 1
        assert duplex_rep["overlap"]["total_overlap_saved_ms"] > 0
        turn1 = json.loads(
            (tmp_path / "out" / "stateless" / "turn_0001.json").read_text(
                encoding="utf-8"
            )
        )
        assert turn1["execution"]["cell_id"] == "cell_000001"
        assert turn1["execution"]["primitive_call_count"] == 2
        assert "x = 0.1" in turn1["code"] and "robo.finish" in turn1["code"]
        assert res.stats["total_input_tokens"] == 120
        assert res.stats["total_cached_input_tokens"] == 80
    finally:
        pol.close()
        srv.shutdown()
        srv.server_close()


def test_duplex_mid_stream_abort_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / "env_abort")
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_abort", max_calls=32)
    req_idx = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            cur = req_idx["n"]
            req_idx["n"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if cur == 0:
                    c1 = {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c0",
                                            "function": {
                                                "name": "python",
                                                "arguments": '{"code": "robo.fail_action(); raise RuntimeError(\\"boom\\")\\n',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    rob.fail_called.wait(timeout=3.0)
                    time.sleep(0.15)
                    c2 = {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "arguments": 'robo.move_pose(xyz=[0.9, 0.9, 0.9])\\n"}'
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    c1 = {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c1",
                                            "function": {
                                                "name": "python",
                                                "arguments": '{"code": "robo.finish(status=\\"success\\", summary=\\"recovered\\")\\n"}',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except OSError:
                return

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        be = StreamingApiStatelessBackend(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            model_name="RLinf/Lento-1.0-Qwen",
        )
        loop = StatelessCodeLoop(
            backend=be, output_dir=tmp_path / "out_abort", max_cells=4
        )
        res = loop.solve(
            system_prompt="Use the registered `python(code=...)` tool to submit.",
            user_message="Recover from failure",
            toolkit=pol,
            max_turns=4,
        )
        assert res.stop_reason == "finish"
        assert rob.calls == ["fail_action", "finish:success"]
        turn1 = json.loads(
            (tmp_path / "out_abort" / "stateless" / "turn_0001.json").read_text(
                encoding="utf-8"
            )
        )
        assert turn1["execution"]["exception"] is not None
        assert turn1["duplex"]["stream_aborted"] is True
    finally:
        pol.close()
        srv.shutdown()
        srv.server_close()


def test_cli_stateless_backend_stream_validation() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    early = Namespace(planner="stateless")
    apply_stateless_cli_defaults(parser, early, ["--planner", "stateless"])
    args = Namespace(
        planner="stateless",
        stateless_backend="stream",
        policy_mode="code",
        explore=False,
        base_url="http://127.0.0.1:8000/v1",
        model="RLinf/Lento-1.0",
        stateless_tool_choice="auto",
        model_settings=None,
        async_observer=False,
    )
    validate_stateless_args(
        args,
        argv=[
            "--planner",
            "stateless",
            "--stateless-backend",
            "stream",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "RLinf/Lento-1.0",
        ],
    )


def test_duplex_consecutive_turns_no_keepalive_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    rob = _FakeDuplexRobot(tmp_path / "env_consec")
    pol = CodePolicyTools(rob, output_dir=tmp_path / "pol_consec", max_calls=32)
    req_idx = {"n": 0}
    conn_headers: list[str | None] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            conn_headers.append(self.headers.get("Connection"))
            cur = req_idx["n"]
            req_idx["n"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def _send_chunk(payload: bytes) -> None:
                self.wfile.write(
                    f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n"
                )
                self.wfile.flush()

            if cur == 0:
                c1 = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_t1",
                                        "function": {
                                            "name": "python",
                                            "arguments": '{"code": "robo.move_pose(xyz=[0.1, 0.2, 0.9])\\n"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
                _send_chunk(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                _send_chunk(b"data: [DONE]\n\n")
            else:
                c2 = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_t2",
                                        "function": {
                                            "name": "python",
                                            "arguments": '{"code": "robo.finish(status=\\"success\\", summary=\\"consec\\")\\n"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
                _send_chunk(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
                _send_chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        be = StreamingApiStatelessBackend(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            model_name="RLinf/Lento-1.0-Qwen",
        )
        loop = StatelessCodeLoop(
            backend=be,
            output_dir=tmp_path / "out_consec",
            max_cells=4,
            turn_retry_backoff_s=0.0,
        )
        res = loop.solve(
            system_prompt="Use the registered `python(code=...)` tool to submit.",
            user_message="Two consecutive turns",
            toolkit=pol,
            max_turns=4,
        )
        assert res.stop_reason == "finish"
        assert rob.calls == ["move_pose:[0.1, 0.2, 0.9]", "finish:success"]
        assert conn_headers == ["close", "close"]
        turn2 = json.loads(
            (tmp_path / "out_consec" / "stateless" / "turn_0002.json").read_text(
                encoding="utf-8"
            )
        )
        assert turn2["transient_retries"] == 0
        assert len(turn2["turn_attempts"]) == 1
    finally:
        pol.close()
        srv.shutdown()
        srv.server_close()
