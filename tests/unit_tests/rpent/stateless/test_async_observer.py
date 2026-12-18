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

"""Offline unit tests for ACT-triggered asynchronous environment observation."""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from rpent.cli import main as cli_main
from rpent.cli.stateless import apply_stateless_cli_defaults, validate_stateless_args
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import build_planner
from rpent.session import EnvState
from rpent.stateless.async_observer import (
    ActObservationEvent,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
    _compute_images_diff,
    _encode_observer_image,
    _parse_verdict_json,
)
from rpent.stateless.backends import ApiStatelessBackend
from rpent.stateless.contracts import BackendTurnResult, TurnImage
from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT
from rpent.stateless.loop import StatelessCodeLoop
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


@pytest.fixture(autouse=True)
def _init_output_dir(tmp_path: Path) -> None:
    logging_module.init_output_dir(tmp_path)


@contextmanager
def _loopback_chat_server(
    handler_fn: Callable[[dict[str, Any], int], tuple[int, dict[str, Any]]],
):
    """Run an OpenAI-compatible ``/v1/chat/completions`` loopback server."""
    state = {"count": 0}
    lock = threading.Lock()
    requests_seen: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                state["count"] += 1
                idx = state["count"]
                requests_seen.append(body)
            status, payload = handler_fn(body, idx)
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            try:
                self.wfile.write(encoded)
            except BrokenPipeError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}/v1", requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _chat_text_response(
    content: str, model: str = "Qwen3.8-27B-observer"
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-obs",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


def _chat_python_tool_response(
    code: str,
    *,
    call_id: str = "call_py_1",
    model: str = "Qwen3.8-27B-coder",
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{call_id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
    }


class _LentoLikeRobotToolkit(Toolkit):
    """Minimal robot toolkit exposing move_pose, move_delta, set_gripper, ground, data_state, observe, finish."""

    _capture_observations = False

    def __init__(self, root: Path, *, act_delay_s: float = 0.0) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.step = 0
        self.act_delay_s = act_delay_s
        self.snapshot_calls = 0
        self.observe_calls = 0
        self.executed_acts: list[tuple[str, dict[str, Any]]] = []
        self.add_tools(
            (
                self.observe,
                self.move_pose,
                self.move_delta,
                self.set_gripper,
                self.ground,
                self.data_state,
            )
        )
        self.add_tool(self.finish, replace=True)

    def _current_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        obs_id = f"obs_{self.step:04d}"
        metas = [
            {
                "camera": "agentview",
                "observation_id": obs_id,
                "width": 512,
                "height": 512,
            },
            {"camera": "wrist", "observation_id": obs_id, "width": 512, "height": 512},
        ]
        pngs = [
            f"\x89PNG-agentview-{self.step}".encode(),
            f"\x89PNG-wrist-{self.step}".encode(),
        ]
        return metas, pngs

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        self.snapshot_calls += 1
        return self._current_images()

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        self.observe_calls += 1
        metas, pngs = self._current_images()
        return ToolResult(
            data={
                "state": {
                    "schema": "rpent.lento.current_state.v1",
                    "task": "pick red block",
                    "observation_id": f"obs_{self.step:04d}",
                    "robot": {"eef_position_world_m": [0.0, 0.0, 0.2]},
                },
                "images": metas,
            },
            images=pngs,
        )

    def _run_act(self, name: str, args: dict[str, Any]) -> ToolResult:
        if self.act_delay_s > 0:
            time.sleep(self.act_delay_s)
        self.step += 1
        self.executed_acts.append((name, dict(args)))
        return ToolResult(
            data={
                "result": {
                    "status": "completed",
                    "observation_id": f"obs_{self.step:04d}",
                },
                "state": {
                    "observation_id": f"obs_{self.step:04d}",
                    "robot": {
                        "eef_position_world_m": [0.0, 0.0, 0.2 + 0.01 * self.step]
                    },
                },
            }
        )

    @tool
    def move_pose(self, xyz: list[float]) -> ToolResult:
        """Move end effector to world xyz."""
        return self._run_act("move_pose", {"xyz": xyz})

    @tool
    def move_delta(self, dxyz: list[float]) -> ToolResult:
        """Move end effector by relative dxyz."""
        return self._run_act("move_delta", {"dxyz": dxyz})

    @tool
    def set_gripper(self, gripper: int, steps: int = 10) -> ToolResult:
        """Open or close gripper."""
        return self._run_act("set_gripper", {"gripper": gripper, "steps": steps})

    @tool(readonly=True)
    def ground(self, target: str) -> ToolResult:
        """Read-only grounding query."""
        self.executed_acts.append(("ground", {"target": target}))
        return ToolResult(data={"point_world_m": [0.1, 0.2, 0.05]})

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Read-only cached state."""
        return ToolResult(data={"observation_id": f"obs_{self.step:04d}"})

    @tool
    def finish(self, status: str, summary: str) -> ToolResult:
        """Finish the task."""
        return ToolResult(data={"_finish": True, "status": status, "summary": summary})


class _FakeCoderBackend:
    transport_name = "fake"
    model_name = "Qwen3.8-27B-coder"

    def __init__(self, turns: Sequence[BackendTurnResult]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []
        self.cancelled = False
        self.closed = False

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.calls.append(
            {
                "turn": turn,
                "next_cell_index": next_cell_index,
                "user_text": user_text,
                "images": list(images),
                "timeout_s": timeout_s,
            }
        )
        return self._turns.pop(0)

    def cancel(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        self.closed = True


def test_async_observer_concurrent_non_blocking_multi_act(tmp_path: Path) -> None:
    """Four ACTs in one cell fire four concurrent observer calls without blocking cell completion."""
    inflight = 0
    max_inflight = 0
    seen_tools: list[str] = []
    lock = threading.Lock()

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        nonlocal inflight, max_inflight
        _ = idx
        with lock:
            inflight += 1
            max_inflight = max(max_inflight, inflight)
            text_payload = json.loads(body["messages"][1]["content"][0]["text"])
            seen_tools.append(text_payload["tool"])
        try:
            time.sleep(0.15)
        finally:
            with lock:
                inflight -= 1
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": False,
                    "severity": "none",
                    "summary": "normal progress",
                    "recommended_action": "",
                }
            )
        )

    with _loopback_chat_server(_obs_handler) as (obs_url, requests_seen):
        robot = _LentoLikeRobotToolkit(tmp_path / "env")
        policy = CodePolicyTools(
            robot,
            output_dir=tmp_path / "run",
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                trigger_acts=("move_pose", "move_delta", "set_gripper"),
                max_concurrency=4,
            )
        )
        backend = _FakeCoderBackend(
            [
                BackendTurnResult(
                    code=(
                        "robo.ground(target='cube')\n"
                        "data.state()\n"
                        "robo.move_pose(xyz=[0.1, 0.0, 0.2])\n"
                        "robo.move_delta(dxyz=[0.0, 0.0, -0.05])\n"
                        "robo.set_gripper(gripper=1, steps=10)\n"
                        "robo.move_delta(dxyz=[0.0, 0.0, 0.08])\n"
                        "robo.finish(status='success', summary='done')\n"
                    ),
                    status="completed",
                )
            ]
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "run",
            async_observer=observer,
        )
        try:
            t0 = time.monotonic()
            result = loop.solve(
                system_prompt="Control robot",
                user_message="Pick the cube",
                toolkit=policy,
                max_turns=4,
            )
            elapsed = time.monotonic() - t0
        finally:
            policy.close()

        assert result.stop_reason == "finish"
        assert result.error is None
        assert len(requests_seen) == 4
        assert sorted(seen_tools) == [
            "move_delta",
            "move_delta",
            "move_pose",
            "set_gripper",
        ]
        assert max_inflight >= 2
        assert elapsed < 5.0
        # Non-trigger ground/data_state did not trigger observer; snapshot was called for all 4 ACTs.
        assert robot.snapshot_calls == 4
        assert result.stats["async_observer"]["submitted"] == 4
        assert result.stats["async_observer"]["ok"] == 4
        assert result.stats["async_observer"]["anomalies"] == 0
        assert result.stats["async_observer"]["cell_interrupts"] == 0

        jsonl_lines = [
            json.loads(line)
            for line in (tmp_path / "run" / "stateless" / "async_observer.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(jsonl_lines) == 4
        assert all(item["status"] == "ok" for item in jsonl_lines)
        # Verify multimodal images were actually sent to the observer VLM.
        first_user_parts = requests_seen[0]["messages"][1]["content"]
        img_parts = [p for p in first_user_parts if p.get("type") == "image_url"]
        assert (
            len(img_parts) == 4
        )  # 2 before-cell references (primary + wrist) + 2 post-ACT cameras
        first_text_labels = [
            p["text"] for p in first_user_parts if p.get("type") == "text"
        ]
        assert "BEFORE-CELL REFERENCE (agentview)" in first_text_labels
        assert "BEFORE-CELL REFERENCE (eye_in_hand / wrist)" in first_text_labels


def test_async_observer_interrupts_active_cell_and_recovers(tmp_path: Path) -> None:
    """Anomaly on ACT 1 interrupts cell mid-flight, surfaces alert on turn 2, and recovers."""

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        text_payload = json.loads(body["messages"][1]["content"][0]["text"])
        if text_payload["cell_index"] == 1 and text_payload["tool"] == "move_pose":
            return 200, _chat_text_response(
                json.dumps(
                    {
                        "anomaly": True,
                        "severity": "critical",
                        "summary": "Object slipped during approach",
                        "recommended_action": "Re-localize target before grasping",
                    }
                )
            )
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": False,
                    "severity": "none",
                    "summary": "looks good",
                    "recommended_action": "",
                }
            )
        )

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        robot = _LentoLikeRobotToolkit(tmp_path / "env", act_delay_s=0.25)
        policy = CodePolicyTools(
            robot,
            output_dir=tmp_path / "run",
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
            )
        )
        backend = _FakeCoderBackend(
            [
                BackendTurnResult(
                    code=(
                        "robo.move_pose(xyz=[0.1, 0.0, 0.2])\n"
                        "robo.move_delta(dxyz=[0.0, 0.0, -0.05])\n"
                        "robo.set_gripper(gripper=1, steps=10)\n"
                        "robo.move_delta(dxyz=[0.0, 0.0, 0.05])\n"
                    ),
                    status="completed",
                ),
                BackendTurnResult(
                    code=(
                        "robo.move_pose(xyz=[0.12, 0.0, 0.18])\n"
                        "robo.finish(status='success', summary='recovered')\n"
                    ),
                    status="completed",
                ),
            ]
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "run",
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
            async_observer=observer,
        )
        try:
            result = loop.solve(
                system_prompt="Control robot",
                user_message="Pick the cube",
                toolkit=policy,
                max_turns=5,
            )
        finally:
            policy.close()

        assert result.stop_reason == "finish"
        assert result.stats["cells_executed"] == 2
        assert result.stats["async_observer"]["cell_interrupts"] == 1
        # Cell 1 was interrupted before reaching set_gripper / final move_delta.
        assert len(robot.executed_acts) < 4 or robot.executed_acts[-1][0] == "move_pose"
        turn_1_artifact = json.loads(
            (tmp_path / "run" / "stateless" / "turn_0001.json").read_text(
                encoding="utf-8"
            )
        )
        assert turn_1_artifact["execution"]["stop_reason"] == "observer_interrupted"
        assert turn_1_artifact["execution"]["observer_interrupted"] is True
        # Turn 2 saw the observer alert inside history-first CURRENT_CONTEXT.
        assert "observer_alerts" in backend.calls[1]["user_text"]
        assert "Object slipped during approach" in backend.calls[1]["user_text"]


def test_async_observer_interrupts_inflight_planner_and_replans(tmp_path: Path) -> None:
    """Late anomaly arriving during Coder LLM generation cancels only that turn and replans."""
    turn2_first_started = threading.Event()
    allow_turn2_first_finish = threading.Event()
    coder_calls_seen: list[int] = []

    def _coder_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = body
        coder_calls_seen.append(idx)
        if idx == 1:
            return 200, _chat_python_tool_response(
                "robo.move_pose(xyz=[0.1, 0.0, 0.2])\n", call_id="call_1"
            )
        if idx == 2:
            turn2_first_started.set()
            # Simulate slow generation so the observer anomaly arrives mid-turn.
            allow_turn2_first_finish.wait(timeout=3.0)
            return 200, _chat_python_tool_response(
                "robo.move_delta(dxyz=[0.0, 0.0, 0.05])\n", call_id="call_2_stale"
            )
        return 200, _chat_python_tool_response(
            "robo.finish(status='success', summary='replanned after alert')\n",
            call_id="call_3",
        )

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = (body, idx)
        # Wait until turn 2 Coder request is in-flight before returning anomaly.
        turn2_first_started.wait(timeout=5.0)
        time.sleep(0.05)
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": True,
                    "severity": "warning",
                    "summary": "Gripper missed target in cell 1",
                    "recommended_action": "Re-grasp",
                }
            )
        )

    with (
        _loopback_chat_server(_coder_handler) as (coder_url, coder_reqs),
        _loopback_chat_server(_obs_handler) as (obs_url, _),
    ):
        http_client = httpx.AsyncClient(trust_env=False)
        model = OpenAIChatModel(
            "Qwen3.8-27B-coder",
            provider=OpenAIProvider(
                base_url=coder_url,
                api_key="EMPTY",
                http_client=http_client,
            ),
        )
        backend = ApiStatelessBackend(
            model=model,
            output_dir=tmp_path / "run" / "stateless",
            timeout_s=10.0,
        )
        robot = _LentoLikeRobotToolkit(tmp_path / "env")
        policy = CodePolicyTools(
            robot,
            output_dir=tmp_path / "run",
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                interrupt_planner_on_post_act=True,
                planning_poll_interval_s=0.0,
            )
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "run",
            async_observer=observer,
        )
        try:
            result = loop.solve(
                system_prompt="Control robot",
                user_message="Pick the cube",
                toolkit=policy,
                max_turns=4,
            )
        finally:
            allow_turn2_first_finish.set()
            policy.close()

        assert result.stop_reason == "finish"
        assert result.stats["async_observer"]["planner_interrupts"] == 1
        assert len(coder_calls_seen) == 3
        # Request 3 (the replan of turn 2) includes the observer alert in its user prompt.
        turn2_replan_user = coder_reqs[2]["messages"][1]["content"][0]["text"]
        assert "Gripper missed target in cell 1" in turn2_replan_user


def test_async_observer_stale_and_duplicate_anomaly_suppression(tmp_path: Path) -> None:
    """Duplicate anomalies for one cell interrupt once; late cell-1 anomalies do not interrupt cell 2."""
    release_cell1_obs = threading.Event()
    cell1_obs_started = threading.Event()

    def _infer(event: Any) -> str:
        if event.cell_index == 1:
            cell1_obs_started.set()
            release_cell1_obs.wait(timeout=5.0)
            return json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": f"late cell 1 anomaly {event.act_index}",
                    "recommended_action": "stop",
                }
            )
        return json.dumps(
            {
                "anomaly": False,
                "severity": "none",
                "summary": "ok",
                "recommended_action": "",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(base_url="http://127.0.0.1:18001/v1", model="Qwen"),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    interrupts: list[int] = []
    observer.bind_session(
        task_description="test",
        on_cell_interrupt=lambda v: interrupts.append(v.cell_index) or True,
        on_planner_interrupt=lambda v: interrupts.append(v.cell_index) or True,
    )
    try:
        observer.begin_cell(1, "robo.move_pose(...)\nrobo.move_delta(...)")
        f1 = observer.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            receipt={"observation_id": "obs_1"},
        )
        f2 = observer.submit_act(
            cell_index=1,
            act_index=2,
            tool_name="move_delta",
            arguments={},
            receipt={"observation_id": "obs_2"},
        )
        assert f1 is not None and f2 is not None
        assert cell1_obs_started.wait(timeout=2.0)
        observer.end_cell(1)
        # Advance to cell 2 before cell 1's observer results return.
        observer.begin_cell(2, "robo.finish(...)")
        release_cell1_obs.set()
        v1 = f1.result(timeout=5.0)
        v2 = f2.result(timeout=5.0)
        assert v1.status == "stale"
        assert v2.status == "stale"
        assert interrupts == []
        assert observer.consume_pending_anomalies() == []

        # Now test duplicate anomalies on the active cell (cell 2).
        observer2 = AsyncEnvironmentObserver(
            AsyncObserverConfig(base_url="http://127.0.0.1:18001/v1", model="Qwen"),
            output_dir=tmp_path,
            infer_fn=lambda ev: json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": f"dup {ev.act_index}",
                    "recommended_action": "replan",
                }
            ),
        )
        dup_interrupts: list[int] = []
        observer2.bind_session(
            task_description="test",
            on_cell_interrupt=lambda v: dup_interrupts.append(v.cell_index) or True,
            on_planner_interrupt=None,
        )
        observer2.begin_cell(2, "code")
        fa = observer2.submit_act(
            cell_index=2, act_index=1, tool_name="move_pose", arguments={}, receipt={}
        )
        fb = observer2.submit_act(
            cell_index=2, act_index=2, tool_name="move_delta", arguments={}, receipt={}
        )
        assert fa is not None and fb is not None
        fa.result(timeout=5.0)
        fb.result(timeout=5.0)
        assert dup_interrupts == [2]
        assert len(observer2.consume_pending_anomalies()) == 1
        observer2.close()
    finally:
        observer.close()


def test_cli_validation_and_build_planner_async_observer(tmp_path: Path) -> None:
    """Validate CLI flags and build_planner wiring for --async-observer."""
    parser = cli_main._build_argparser()

    bad_non_stateless = parser.parse_args(
        ["--robot", "libero", "--planner", "api", "--async-observer"]
    )
    with pytest.raises(ValueError, match="requires --planner stateless"):
        validate_stateless_args(
            bad_non_stateless,
            ["--robot", "libero", "--planner", "api", "--async-observer"],
        )

    missing_argv = [
        "--robot",
        "libero",
        "--planner",
        "stateless",
        "--stateless-backend",
        "api",
        "--model",
        "openai-chat:Qwen3.8-27B-coder",
        "--base-url",
        "http://127.0.0.1:18000/v1",
        "--async-observer",
    ]
    early_missing, _ = parser.parse_known_args(missing_argv)
    apply_stateless_cli_defaults(parser, early_missing, missing_argv)
    missing_obs_model = parser.parse_args(missing_argv)
    with pytest.raises(ValueError, match="--observer-model is required"):
        validate_stateless_args(missing_obs_model)

    valid_argv = [
        "--robot",
        "libero",
        "--planner",
        "stateless",
        "--stateless-backend",
        "api",
        "--model",
        "openai-chat:Qwen3.8-27B-coder",
        "--base-url",
        "http://127.0.0.1:18000/v1",
        "--async-observer",
        "--observer-model",
        "Qwen3.8-27B-observer",
        "--observer-base-url",
        "http://127.0.0.1:18001/v1",
    ]
    early_valid, _ = parser.parse_known_args(valid_argv)
    apply_stateless_cli_defaults(parser, early_valid, valid_argv)
    valid_args = parser.parse_args(valid_argv)
    validate_stateless_args(valid_args)

    planner = build_planner(
        "stateless",
        output_dir=tmp_path,
        recipe_tag="test",
        robot_name="libero",
        base_url=valid_args.base_url,
        model=valid_args.model,
        stateless_backend="api",
        dashboard_events=NullDashboardEventSink(),
        async_observer=valid_args.async_observer,
        observer_model=valid_args.observer_model,
        observer_base_url=valid_args.observer_base_url,
        observer_api_key=valid_args.observer_api_key,
    )
    try:
        assert isinstance(planner, StatelessCodeLoop)
        assert planner.async_observer is not None
        cfg = planner.async_observer.config
        assert cfg.model == "Qwen3.8-27B-observer"
        assert cfg.base_url == "http://127.0.0.1:18001/v1"
        assert cfg.max_tokens == 96
        assert cfg.image_max_side == 336
        assert cfg.image_format == "jpeg"
        assert cfg.jpeg_quality == 80
        assert cfg.planning_poll_interval_s == 0.5
        assert cfg.interrupt_planner_on_post_act is True
    finally:
        if (
            isinstance(planner, StatelessCodeLoop)
            and planner.async_observer is not None
        ):
            planner.async_observer.close()
        planner.backend.close()


def test_async_observer_reference_image_and_retry_client(tmp_path: Path) -> None:
    """Verify before-cell reference image ordering and OpenAI retry/keepalive setup."""

    def handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = (body, idx)
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": False,
                    "severity": "none",
                    "summary": "object stayed in place",
                    "recommended_action": "",
                }
            )
        )

    with _loopback_chat_server(handler) as (base_url, requests_seen):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(base_url=base_url, model="Qwen3.8-27B-observer"),
            output_dir=tmp_path,
        )
        try:
            observer.bind_session(
                task_description="Pick the cream cheese",
                on_cell_interrupt=None,
                on_planner_interrupt=None,
            )
            ref_img = TurnImage(
                label="Current camera: agentview",
                png_bytes=b"ref-png",
                meta={"camera": "agentview"},
            )
            post_agent = TurnImage(
                label="Current camera: agentview",
                png_bytes=b"post-agent-png",
                meta={"camera": "agentview"},
            )
            post_wrist = TurnImage(
                label="Current camera: robot0_eye_in_hand",
                png_bytes=b"post-wrist-png",
                meta={"camera": "robot0_eye_in_hand"},
            )
            observer.begin_cell(1, "robo.move_pose(...)", reference_images=[ref_img])
            fut = observer.submit_act(
                cell_index=1,
                act_index=1,
                tool_name="move_pose",
                arguments={"xyz": [0.1, 0.2, 0.3]},
                receipt={"status": "completed"},
                images=[post_agent, post_wrist],
            )
            assert fut is not None
            verdict = fut.result(timeout=5.0)
            observer.end_cell(1)
            assert verdict.status == "ok"
            assert observer._client is not None
            assert observer._client.max_retries == 2
            assert len(requests_seen) == 1
            content = requests_seen[0]["messages"][1]["content"]
            texts = [part["text"] for part in content if part.get("type") == "text"]
            assert (
                len([part for part in content if part.get("type") == "image_url"]) == 3
            )
            assert any(t.startswith("BEFORE-CELL REFERENCE") for t in texts)
            assert any(t.startswith("POST-ACT CURRENT") for t in texts)
            ref_pos = next(
                i for i, t in enumerate(texts) if t.startswith("BEFORE-CELL REFERENCE")
            )
            cur_pos = next(
                i for i, t in enumerate(texts) if t.startswith("POST-ACT CURRENT")
            )
            assert ref_pos < cur_pos
        finally:
            observer.close()


def test_async_observer_suppresses_planner_interrupt_for_explicit_receipt_failure(
    tmp_path: Path,
) -> None:
    """Explicit failure receipts interrupt active cells, but do not interrupt planning after the cell ends."""
    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            interrupt_planner_on_post_act=True,
        ),
        output_dir=tmp_path,
        infer_fn=lambda ev: json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": f"anomaly on cell={ev.cell_index} act={ev.act_index}",
                "recommended_action": "Replan",
            }
        ),
    )
    cell_interrupts: list[int] = []
    planner_interrupts: list[int] = []
    observer.bind_session(
        task_description="Put the bottle on the plate",
        on_cell_interrupt=lambda v: cell_interrupts.append(v.cell_index) or True,
        on_planner_interrupt=lambda v: planner_interrupts.append(v.cell_index) or True,
    )
    try:
        # 1) Explicit failure receipt while cell is actively executing -> interrupts cell!
        observer.begin_cell(1, "robo.move_delta(...); robo.move_delta(...)")
        f1 = observer.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            receipt={
                "result": {"status": "execution_failed", "execution": {"ok": False}}
            },
        )
        assert f1 is not None
        v1 = f1.result(timeout=5.0)
        observer.end_cell(1)
        assert v1.triggered_interrupt is True
        assert cell_interrupts == [1]
        assert planner_interrupts == []
        assert len(observer.consume_pending_anomalies()) == 1

        # 2) Explicit failure receipt arriving after cell ends (during planning) -> suppressed!
        observer.begin_cell(2, "robo.move_delta(...)")
        observer.end_cell(2)
        observer.begin_planning(2)
        f2 = observer.submit_act(
            cell_index=2,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            receipt={"result": {"status": "completed", "execution": {"ok": False}}},
        )
        assert f2 is not None
        v2 = f2.result(timeout=5.0)
        assert v2.triggered_interrupt is False
        assert planner_interrupts == []
        assert observer.consume_pending_anomalies() == []

        # 3) Silent visual anomaly (ok=True / completed) during planning -> interrupts planner!
        observer.begin_cell(3, "robo.set_gripper(gripper=1)")
        observer.end_cell(3)
        observer.begin_planning(3)
        f3 = observer.submit_act(
            cell_index=3,
            act_index=1,
            tool_name="set_gripper",
            arguments={"gripper": 1},
            receipt={"result": {"status": "completed", "execution": {"ok": True}}},
        )
        assert f3 is not None
        v3 = f3.result(timeout=5.0)
        assert v3.triggered_interrupt is True
        assert planner_interrupts == [3]
        assert len(observer.consume_pending_anomalies()) == 1

        st = observer.stats()
        assert st["cell_interrupts"] == 1
        assert st["planner_interrupts"] == 1
        assert st["suppressed_planner_interrupts"] == 1
    finally:
        observer.close()


def _make_solid_png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    import io

    from PIL import Image

    img = Image.new("RGB", (width, height), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_compact_verdict_parse_and_jpeg_downscale_encoding() -> None:
    """Compact {'anomaly':false} parses cleanly and 512px PNG shrinks to <=336px JPEG."""
    parsed = _parse_verdict_json('{"anomaly":false}')
    assert parsed == (False, "none", "", "")

    png_512 = _make_solid_png_bytes(512, 512, (20, 120, 220))
    mime_sub, b64 = _encode_observer_image(
        png_512, max_side=336, image_format="jpeg", jpeg_quality=80
    )
    assert mime_sub == "jpeg"
    decoded = base64.b64decode(b64)
    assert len(decoded) < len(png_512) * 5 + 4096
    import io

    from PIL import Image

    with Image.open(io.BytesIO(decoded)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.size == (336, 336)

    # Dummy non-image bytes fall back cleanly without raising.
    fallback_mime, fallback_b64 = _encode_observer_image(b"\x89PNG-dummy-bytes")
    assert fallback_mime == "png"
    assert base64.b64decode(fallback_b64) == b"\x89PNG-dummy-bytes"

    img_a = [
        TurnImage(label="agentview", png_bytes=png_512, meta={"camera": "agentview"})
    ]
    png_changed = _make_solid_png_bytes(512, 512, (220, 30, 30))
    img_b = [
        TurnImage(
            label="agentview", png_bytes=png_changed, meta={"camera": "agentview"}
        )
    ]
    assert _compute_images_diff(img_a, img_a) == 0.0
    assert _compute_images_diff(img_a, img_b) > 50.0


def test_default_interrupts_post_act_silent_anomaly_and_opt_out_keeps_alert(
    tmp_path: Path,
) -> None:
    """Default config interrupts planning on silent post-ACT anomalies; opt-out still queues alerts."""

    def payload_fn(_ev: Any) -> str:
        return json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": "table state shifted",
                "recommended_action": "replan",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
        ),
        output_dir=tmp_path / "default",
        infer_fn=payload_fn,
    )
    planner_interrupts: list[int] = []
    observer.bind_session(
        task_description="Pick the block",
        on_cell_interrupt=lambda _v: False,
        on_planner_interrupt=lambda v: planner_interrupts.append(v.cell_index) or True,
    )
    try:
        observer.begin_cell(1, "robo.move_pose(...)")
        observer.end_cell(1)
        observer.begin_planning(2)
        fut = observer.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            receipt={"result": {"status": "completed", "execution": {"ok": True}}},
        )
        assert fut is not None
        verdict = fut.result(timeout=5.0)
        assert verdict.triggered_interrupt is True
        assert planner_interrupts == [1]
        assert len(observer.consume_pending_anomalies()) == 1
        observer.end_planning(2)
    finally:
        observer.close()

    # Even when interrupt_planner_on_post_act=False, silent visual alerts are queued (never dropped).
    observer_no_int = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            interrupt_planner_on_post_act=False,
        ),
        output_dir=tmp_path / "opt_out",
        infer_fn=payload_fn,
    )
    opt_out_interrupts: list[int] = []
    observer_no_int.bind_session(
        task_description="Pick the block",
        on_cell_interrupt=lambda _v: False,
        on_planner_interrupt=lambda v: opt_out_interrupts.append(v.cell_index) or True,
    )
    try:
        observer_no_int.begin_cell(1, "robo.move_pose(...)")
        observer_no_int.end_cell(1)
        observer_no_int.begin_planning(2)
        fut2 = observer_no_int.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            receipt={"result": {"status": "completed", "execution": {"ok": True}}},
        )
        assert fut2 is not None
        verdict2 = fut2.result(timeout=5.0)
        assert verdict2.triggered_interrupt is False
        assert opt_out_interrupts == []
        assert observer_no_int.stats()["suppressed_planner_interrupts"] == 1
        alerts = observer_no_int.consume_pending_anomalies()
        assert len(alerts) == 1
        assert alerts[0].summary == "table state shifted"
        observer_no_int.end_planning(2)
    finally:
        observer_no_int.close()

    import argparse

    from rpent.cli.stateless import add_stateless_cli_args, validate_stateless_args

    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="stateless")
    parser.add_argument("--policy-mode", default="code")
    parser.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    parser.add_argument("--model", default="Qwen3.8-27B")
    add_stateless_cli_args(parser)
    args = parser.parse_args(
        [
            "--stateless-backend",
            "api",
            "--async-observer",
            "--observer-model",
            "Qwen3.8-27B-observer",
            "--observer-base-url",
            "http://127.0.0.1:18001/v1",
        ]
    )
    validate_stateless_args(args, [])
    cfg = AsyncObserverConfig(
        base_url="http://127.0.0.1:18001/v1",
        model="Qwen3.8-27B-observer",
    )
    assert cfg.max_tokens == 96
    assert cfg.image_max_side == 336
    assert cfg.image_format == "jpeg"
    assert cfg.jpeg_quality == 80
    assert cfg.planning_poll_interval_s == 0.5


def test_staggered_planning_camera_monitor_skips_unchanged_and_interrupts_on_shift(
    tmp_path: Path,
) -> None:
    """Planning monitor skips VLM when camera is unchanged and interrupts/refreshes only when shifted."""
    img_t0 = _make_solid_png_bytes(64, 64, (40, 40, 40))
    img_tk = _make_solid_png_bytes(64, 64, (230, 50, 50))
    live_state = {"frame": img_t0, "polls": 0, "refreshed": 0}
    vlm_calls: list[str] = []
    interrupted_event = threading.Event()

    def _capture_live() -> tuple[list[dict[str, Any]], list[bytes]]:
        live_state["polls"] += 1
        # Keep first 2 polls identical to t0, then inject scene shift at t_k > t0.
        if live_state["polls"] >= 3:
            live_state["frame"] = img_tk
        return [{"camera": "agentview"}], [live_state["frame"]]

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            planning_poll_interval_s=0.05,
            planning_diff_threshold=4.0,
        ),
        output_dir=tmp_path,
        infer_fn=lambda ev: (
            vlm_calls.append(ev.tool_name),
            json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": "Target moved during planning",
                    "recommended_action": "Re-localize target",
                }
            ),
        )[1],
    )
    observer.bind_session(
        task_description="Pick the cream cheese",
        on_cell_interrupt=lambda _v: False,
        on_planner_interrupt=lambda _v: (
            interrupted_event.set(),
            True,
        )[1],
        on_capture_live_images=_capture_live,
    )
    try:
        ref = [
            TurnImage(label="agentview", png_bytes=img_t0, meta={"camera": "agentview"})
        ]
        observer.begin_planning(1, reference_images=ref)
        assert interrupted_event.wait(timeout=3.0)
        observer.end_planning(1)
        st = observer.stats()
        assert st["planning_polls"] >= 3
        assert st["planning_polls_unchanged"] >= 2
        assert st["planning_vlm_checks"] == 1
        assert st["planning_monitor_interrupts"] == 1
        assert vlm_calls == ["planning_camera_monitor"]
        alerts = observer.consume_pending_anomalies()
        assert len(alerts) == 1
        assert "Target moved during planning" in alerts[0].summary
    finally:
        observer.close()


def test_end_planning_drains_inflight_capture_without_waiting_on_slow_vlm(
    tmp_path: Path,
) -> None:
    """end_planning() waits for an active capture_cb() (~ms) but returns even if VLM is slow."""
    img_t0 = _make_solid_png_bytes(64, 64, (20, 20, 20))
    img_tk = _make_solid_png_bytes(64, 64, (220, 40, 40))
    capture_entered = threading.Event()
    allow_capture_exit = threading.Event()
    capture_finished = threading.Event()
    vlm_started = threading.Event()
    release_vlm = threading.Event()
    call_idx = {"n": 0}

    def _capture_live() -> tuple[list[dict[str, Any]], list[bytes]]:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            capture_entered.set()
            assert allow_capture_exit.wait(timeout=2.0)
            capture_finished.set()
        return [{"camera": "agentview"}], [img_tk]

    def _slow_infer(_ev: Any) -> str:
        vlm_started.set()
        release_vlm.wait(timeout=5.0)
        return '{"anomaly":false}'

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            planning_poll_interval_s=0.02,
            planning_diff_threshold=4.0,
        ),
        output_dir=tmp_path,
        infer_fn=_slow_infer,
    )
    observer.bind_session(
        task_description="Pick the block",
        on_cell_interrupt=lambda _v: False,
        on_planner_interrupt=lambda _v: False,
        on_capture_live_images=_capture_live,
    )
    try:
        ref = [
            TurnImage(label="agentview", png_bytes=img_t0, meta={"camera": "agentview"})
        ]
        observer.begin_planning(1, reference_images=ref)
        assert capture_entered.wait(timeout=2.0)

        end_done = threading.Event()
        threading.Thread(
            target=lambda: (observer.end_planning(1), end_done.set()),
            daemon=True,
        ).start()
        # end_planning must wait while capture_cb is still in flight.
        assert not end_done.wait(timeout=0.08)
        allow_capture_exit.set()
        assert capture_finished.wait(timeout=2.0)
        # As soon as capture returns, end_planning completes without waiting for VLM.
        assert end_done.wait(timeout=1.0)

        # Verify VLM phase also doesn't block a subsequent end_planning/begin_cell.
        observer.begin_planning(2, reference_images=ref)
        assert vlm_started.wait(timeout=2.0)
        t0 = time.monotonic()
        observer.begin_cell(1, "robo.move_pose(...)")
        assert time.monotonic() - t0 < 0.5
    finally:
        release_vlm.set()
        observer.close()


def test_silent_anomaly_during_idle_and_cell_finish_race_preserved(
    tmp_path: Path,
) -> None:
    """Silent visual anomalies finishing in idle or racing cell_cb=False remain queued."""
    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            interrupt_planner_on_post_act=False,
        ),
        output_dir=tmp_path,
        infer_fn=lambda ev: json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": f"corn dropped cell {ev.cell_index}",
                "recommended_action": "Regrasp corn",
            }
        ),
    )
    observer.bind_session(
        task_description="Pick corn",
        on_cell_interrupt=lambda _v: False,
        on_planner_interrupt=lambda _v: False,
    )
    try:
        # 1) Cell finishes while observer runs; verdict finishes in idle phase.
        observer.begin_cell(1, "robo.move_delta(dxyz=[0, 0, 0.1])")
        observer.end_cell(1)
        f1 = observer.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            receipt={"result": {"status": "completed", "execution": {"ok": True}}},
        )
        assert f1 is not None
        v1 = f1.result(timeout=5.0)
        assert v1.status == "anomaly"
        alerts1 = observer.consume_pending_anomalies()
        assert len(alerts1) == 1
        assert alerts1[0].summary == "corn dropped cell 1"

        # 2) Cell finishes between lock release and cell_cb(False) -> still queued!
        observer.begin_cell(2, "robo.set_gripper(gripper=1)")
        f2 = observer.submit_act(
            cell_index=2,
            act_index=1,
            tool_name="set_gripper",
            arguments={"gripper": 1},
            receipt={"result": {"status": "completed", "execution": {"ok": True}}},
        )
        assert f2 is not None
        v2 = f2.result(timeout=5.0)
        assert v2.status == "anomaly"
        observer.end_cell(2)
        alerts2 = observer.consume_pending_anomalies()
        assert len(alerts2) == 1
        assert alerts2[0].summary == "corn dropped cell 2"
    finally:
        observer.close()


def test_planning_monitor_late_anomaly_interrupts_newly_started_cell(
    tmp_path: Path,
) -> None:
    """Planning-monitor anomaly finishing right as end_planning starts next cell interrupts it."""
    img_t0 = _make_solid_png_bytes(64, 64, (20, 20, 20))
    img_tk = _make_solid_png_bytes(64, 64, (220, 40, 40))
    vlm_started = threading.Event()
    allow_vlm_return = threading.Event()
    cell_interrupts: list[int] = []

    def _infer(_ev: Any) -> str:
        vlm_started.set()
        allow_vlm_return.wait(timeout=5.0)
        return json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": "Object displaced during planning",
                "recommended_action": "Re-localize object",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:18001/v1",
            model="Qwen3.8-27B-observer",
            planning_poll_interval_s=0.02,
            planning_diff_threshold=4.0,
        ),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    observer.bind_session(
        task_description="Pick object",
        on_cell_interrupt=lambda v: cell_interrupts.append(v.cell_index) or True,
        on_planner_interrupt=lambda _v: False,
        on_capture_live_images=lambda: ([{"camera": "agentview"}], [img_tk]),
    )
    try:
        ref = [
            TurnImage(label="agentview", png_bytes=img_t0, meta={"camera": "agentview"})
        ]
        observer.begin_planning(1, reference_images=ref)
        assert vlm_started.wait(timeout=3.0)
        # Planner submits cell 1 based on stale t0 before VLM finishes.
        observer.end_planning(1)
        observer.begin_cell(1, "robo.move_pose(...)")
        allow_vlm_return.set()

        deadline = time.monotonic() + 3.0
        while not cell_interrupts and time.monotonic() < deadline:
            time.sleep(0.02)
        assert cell_interrupts == [0] or observer.stats()["cell_interrupts"] == 1
        alerts = observer.consume_pending_anomalies()
        assert len(alerts) == 1
        assert alerts[0].summary == "Object displaced during planning"
    finally:
        allow_vlm_return.set()
        observer.close()


def test_replan_exhaustion_disables_third_planner_cancel_and_keeps_running(
    tmp_path: Path,
) -> None:
    """When observer interrupts planning twice, the 3rd attempt is not cancelled into episode abort."""
    turn1_calls = {"n": 0}
    turn1_first_started = threading.Event()
    turn1_second_started = threading.Event()
    allow_turn1_finish = threading.Event()

    def _coder_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = body
        turn1_calls["n"] += 1
        if idx == 1:
            return 200, _chat_python_tool_response(
                "robo.move_pose(xyz=[0.1, 0.0, 0.2])\n", call_id="c1"
            )
        if idx == 2:
            turn1_first_started.set()
            allow_turn1_finish.wait(timeout=3.0)
            return 200, _chat_python_tool_response("x = 1\n", call_id="c2_stale")
        if idx == 3:
            turn1_second_started.set()
            allow_turn1_finish.wait(timeout=3.0)
            return 200, _chat_python_tool_response("x = 2\n", call_id="c3_stale")
        return 200, _chat_python_tool_response(
            "robo.finish(status='success', summary='done')\n", call_id="c4"
        )

    img_t0 = _make_solid_png_bytes(64, 64, (10, 10, 10))
    img_tk = _make_solid_png_bytes(64, 64, (230, 20, 20))
    poll_state = {"n": 0}

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = (body, idx)
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": True,
                    "severity": "warning",
                    "summary": f"shift_{idx}",
                    "recommended_action": "replan",
                }
            )
        )

    class _ShiftRobot(_LentoLikeRobotToolkit):
        def capture_live_observation_images(
            self,
        ) -> tuple[list[dict[str, Any]], list[bytes]]:
            poll_state["n"] += 1
            if turn1_first_started.is_set() or turn1_second_started.is_set():
                return [{"camera": "agentview"}], [img_tk]
            return [{"camera": "agentview"}], [img_t0]

    with (
        _loopback_chat_server(_coder_handler) as (coder_url, _),
        _loopback_chat_server(_obs_handler) as (obs_url, _),
    ):
        http_client = httpx.AsyncClient(trust_env=False)
        model = OpenAIChatModel(
            "Qwen3.8-27B-coder",
            provider=OpenAIProvider(
                base_url=coder_url, api_key="EMPTY", http_client=http_client
            ),
        )
        backend = ApiStatelessBackend(
            model=model,
            output_dir=tmp_path / "run" / "stateless",
            timeout_s=10.0,
        )
        robot = _ShiftRobot(tmp_path / "env")
        policy = CodePolicyTools(
            robot,
            output_dir=tmp_path / "run",
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                planning_poll_interval_s=0.03,
                planning_diff_threshold=4.0,
                interrupt_planner_on_post_act=False,
            )
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "run",
            async_observer=observer,
        )
        try:
            result = loop.solve(
                system_prompt="Control robot",
                user_message="Pick cube",
                toolkit=policy,
                max_turns=4,
            )
        finally:
            allow_turn1_finish.set()
            policy.close()

        assert result.stop_reason == "finish"
        assert result.stats["async_observer"]["planner_interrupts"] == 2


def test_mid_act_every_step_latest_wins_single_flight_coalescing(
    tmp_path: Path,
) -> None:
    """Rapid every-step mid-ACT frames coalesce to the latest frame without blocking."""
    first_entered = threading.Event()
    release_first = threading.Event()
    seen_steps: list[int] = []
    seen_bodies: list[dict[str, Any]] = []
    inflight = 0
    max_inflight = 0
    lock = threading.Lock()

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        nonlocal inflight, max_inflight
        _ = idx
        text_block = body["messages"][1]["content"][0]["text"]
        payload = json.loads(text_block.split("\n", 1)[1])
        step_idx = int(payload["step_index"])
        with lock:
            inflight += 1
            max_inflight = max(max_inflight, inflight)
            seen_steps.append(step_idx)
            seen_bodies.append(body)
        if step_idx == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)
        with lock:
            inflight -= 1
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    before_png = _make_solid_png_bytes(32, 32, (20, 40, 60))
    before_img = TurnImage(
        label="Current camera: agentview",
        png_bytes=before_png,
        meta={"camera": "agentview"},
    )

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                enable_mid_act_observer=True,
                mid_act_min_interval_s=0.0,
                mid_act_pixel_diff_threshold=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            observer.bind_session(
                task_description="Lift the bottle",
                on_cell_interrupt=lambda _v: False,
                on_planner_interrupt=lambda _v: False,
            )
            observer.begin_cell(1, "robo.move_delta([0, 0, 0.2])", [before_img])
            observer.begin_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2]},
                before_images=[before_img],
            )
            rgb_step1 = np.full((32, 32, 3), 50, dtype=np.uint8)
            assert observer.submit_act_step(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2]},
                step_index=1,
                control_steps=1,
                eef_pos=[0.1, 0.2, 0.3],
                gripper_qpos=[0.02, -0.02],
                target_pos=[0.1, 0.2, 0.5],
                frames=[
                    {"camera": "agentview", "rgb": rgb_step1},
                    {"camera": "eye_in_hand", "rgb": rgb_step1},
                ],
            )
            assert first_entered.wait(timeout=5.0)

            t0 = time.monotonic()
            for step in range(2, 21):
                rgb = np.full((32, 32, 3), min(255, 50 + step * 5), dtype=np.uint8)
                assert observer.submit_act_step(
                    cell_index=1,
                    act_index=1,
                    tool_name="move_delta",
                    arguments={"dxyz": [0.0, 0.0, 0.2]},
                    step_index=step,
                    control_steps=step,
                    eef_pos=[0.1, 0.2, 0.3 + step * 0.005],
                    gripper_qpos=[0.001, -0.001],
                    target_pos=[0.1, 0.2, 0.5],
                    frames=[
                        {"camera": "agentview", "rgb": rgb},
                        {"camera": "eye_in_hand", "rgb": rgb},
                    ],
                )
            enqueue_elapsed = time.monotonic() - t0
            assert enqueue_elapsed < 0.2

            release_first.set()
            observer.wait_pending(timeout_s=5.0)
            stats = observer.stats()
        finally:
            release_first.set()
            observer.close()

        assert max_inflight == 1
        assert seen_steps == [1, 20]
        assert stats["mid_act_steps_received"] == 20
        assert stats["mid_act_submitted"] == 2
        assert stats["mid_act_anomalies"] == 0
        assert stats["mid_act_cell_interrupts"] == 0

        # Verify dedicated mid-ACT prompt, telemetry, and JPEG-encoded raw frames.
        sys_prompt = seen_bodies[1]["messages"][0]["content"]
        assert "IN-PROGRESS" in sys_prompt
        assert "commanded_gripper=OPEN" in sys_prompt
        user_parts = seen_bodies[1]["messages"][1]["content"]
        assert "IN-PROGRESS mid-ACT snapshot at step_index=20" in user_parts[0]["text"]
        text_labels = [p["text"] for p in user_parts if p.get("type") == "text"]
        assert any(lbl.startswith("BEFORE ACT") for lbl in text_labels)
        assert any(lbl.startswith("CURRENT MID-ACT") for lbl in text_labels)
        img_urls = [
            p["image_url"]["url"] for p in user_parts if p.get("type") == "image_url"
        ]
        assert len(img_urls) == 3
        assert all(url.startswith("data:image/jpeg;base64,") for url in img_urls)


def test_mid_act_anomaly_interrupts_multi_step_libero_move_delta(
    tmp_path: Path,
) -> None:
    """Mid-ACT anomaly aborts an active LIBERO move_delta early via _step_env cancellation."""
    from scipy.spatial.transform import Rotation

    from robots.libero.lento.surface import LentoLiberoToolkit

    class _SlowFakeLiberoEnv:
        def __init__(self) -> None:
            self.terminated = False
            self.truncated = False
            self.native_success = False
            self.return_all_frames = False
            self.pos = np.array([0.0, 0.0, 0.30], dtype=np.float64)
            self.rot = Rotation.from_euler("x", np.pi)
            self.gripper_qpos = np.array([0.001, -0.001], dtype=np.float64)
            self.actions: list[np.ndarray] = []
            self.last_obs = self._obs()

        def _obs(self) -> dict[str, Any]:
            states = np.zeros(8, dtype=np.float32)
            states[:3] = self.pos
            states[6:8] = self.gripper_qpos
            val = min(255, 20 + len(self.actions) * 3)
            return {
                "main_images": np.full((16, 16, 3), val, dtype=np.uint8),
                "wrist_images": np.full((16, 16, 3), val, dtype=np.uint8),
                "states": states,
                "task_descriptions": "pick up the bottle",
            }

        def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
            self.last_obs = self._obs()
            return self.last_obs, {}

        def step(
            self, action: np.ndarray
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            act = np.asarray(action, dtype=np.float64).copy()
            self.actions.append(act)
            time.sleep(0.02)
            self.pos = self.pos + act[:3] * 0.05
            self.last_obs = self._obs()
            return self.last_obs, 0.0, False, False, {}

        def raw_obs(self) -> dict[str, Any]:
            return {
                "robot0_eef_pos": self.pos.copy(),
                "robot0_eef_quat": self.rot.as_quat().copy(),
                "robot0_gripper_qpos": self.gripper_qpos.copy(),
            }

        def get_task_language(self) -> str:
            return "pick up the bottle"

        def check_success(self) -> bool:
            return False

        def get_pad_contacts(self) -> dict[str, Any]:
            return {"left": [], "right": []}

        def render_camera(
            self,
            camera_name: str = "agentview",
            height: int = 16,
            width: int = 16,
            depth: bool = False,
        ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
            _ = camera_name
            rgb = np.full((height, width, 3), 100, dtype=np.uint8)
            if depth:
                return rgb, np.full((height, width), 0.5, dtype=np.float32)
            return rgb

        def get_camera_meta(
            self,
            camera_name: str = "agentview",
            height: int = 16,
            width: int = 16,
        ) -> dict[str, Any]:
            _ = camera_name
            return {
                "width": width,
                "height": height,
                "depth_near": 0.1,
                "depth_far": 5.0,
                "intrinsic_K": [
                    [float(width), 0.0, width / 2.0],
                    [0.0, float(height), height / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                "extrinsic_cam2world": np.eye(4).tolist(),
            }

    mid_act_calls: list[int] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        text = body["messages"][1]["content"][0]["text"]
        if "IN-PROGRESS mid-ACT snapshot" in text:
            payload = json.loads(text.split("\n", 1)[1])
            mid_act_calls.append(int(payload["step_index"]))
            return 200, _chat_text_response(
                json.dumps(
                    {
                        "anomaly": True,
                        "severity": "critical",
                        "summary": "Bottle dropped onto table during lift",
                        "recommended_action": "Stop lift and re-grasp bottle",
                    }
                )
            )
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    env = _SlowFakeLiberoEnv()
    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        robot = LentoLiberoToolkit(
            runtime_kwargs={"env": env},
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            state_output_dir=tmp_path / "env_state",
            image_size=16,
            pointing_mode="pixel",
        )
        policy = CodePolicyTools(
            robot,
            output_dir=tmp_path / "run",
            exclude_tools=("observe",),
            data_tool_prefix="data_",
            finish_any_tool=True,
        )
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                enable_mid_act_observer=True,
            )
        )
        backend = _FakeCoderBackend(
            [
                BackendTurnResult(
                    code=(
                        "robo.move_delta("
                        "dxyz=[0.0, 0.0, 0.25], "
                        "gripper='hold', "
                        "max_steps=60, "
                        "step_clip=0.005, "
                        "tol=0.003)\n"
                    ),
                    status="completed",
                ),
                BackendTurnResult(
                    code="robo.finish(status='stuck', summary='replan after drop')\n",
                    status="completed",
                ),
            ]
        )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "run",
            async_observer=observer,
        )
        try:
            result = loop.solve(
                system_prompt="Control robot",
                user_message="Pick up the bottle",
                toolkit=policy,
                max_turns=4,
            )
        finally:
            policy.close()
            robot.close()

        assert result.stop_reason == "finish_requested"
        # Full move_delta(0.25m, step_clip=0.005) would take ~50 steps; mid-ACT warmed up >=4 steps
        # and aborted early after 2 confirmed anomalies.
        assert 4 <= len(env.actions) < 40
        assert len(mid_act_calls) >= 2
        assert all(step >= 4 for step in mid_act_calls)
        obs_stats = result.stats["async_observer"]
        assert obs_stats["mid_act_steps_received"] >= 4
        assert obs_stats["mid_act_submitted"] >= 2
        assert obs_stats["mid_act_anomalies"] == 1
        assert obs_stats["cell_interrupts"] == 1
        assert obs_stats["mid_act_cell_interrupts"] == 1
        assert len(backend.calls) == 2
        assert "Bottle dropped onto table during lift" in backend.calls[1]["user_text"]

        report = json.loads(
            (tmp_path / "run" / "stateless" / "report.json").read_text(encoding="utf-8")
        )
        assert report["async_observer"]["mid_act_cell_interrupts"] == 1
        assert report["async_observer"]["mid_act_steps_received"] >= 1


def test_mid_act_anomaly_after_cell_exit_preserved_and_interrupts_planner(
    tmp_path: Path,
) -> None:
    """Mid-ACT anomaly finishing after cell exit is preserved in idle and interrupts planning."""
    gate_idle = threading.Event()
    entered_idle = threading.Event()
    gate_plan = threading.Event()
    entered_plan = threading.Event()
    planner_interrupts: list[str] = []

    def _infer(event: Any) -> str:
        if event.cell_index == 1:
            entered_idle.set()
            gate_idle.wait(timeout=5.0)
            return json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": "displaced bottle at cell 1 exit",
                    "recommended_action": "re-localize",
                }
            )
        entered_plan.set()
        gate_plan.wait(timeout=5.0)
        return json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": "dropped bottle entering turn 2 planning",
                "recommended_action": "re-grasp",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:9999/v1",
            model="Qwen3.8-27B-observer",
            include_images=False,
            planning_poll_interval_s=0.0,
            mid_act_min_steps=1,
            mid_act_confirm_count=1,
        ),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    try:
        observer.bind_session(
            task_description="Pick bottle",
            on_cell_interrupt=lambda _v: False,
            on_planner_interrupt=lambda v: planner_interrupts.append(v.summary) or True,
        )
        # Case 1: cell 1 finishes into idle before mid-ACT verdict returns.
        observer.begin_cell(1, "robo.move_delta([0, 0, 0.2])")
        observer.begin_act(
            cell_index=1, act_index=1, tool_name="move_delta", arguments={}
        )
        observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            step_index=5,
        )
        assert entered_idle.wait(timeout=5.0)
        observer.end_act(cell_index=1, act_index=1)
        observer.end_cell(1)
        gate_idle.set()
        observer.wait_pending(timeout_s=5.0)

        alerts_1 = observer.consume_pending_anomalies()
        assert len(alerts_1) == 1
        assert alerts_1[0].summary == "displaced bottle at cell 1 exit"
        assert planner_interrupts == []

        # Case 2: cell 2 exits and planning starts before mid-ACT verdict returns.
        observer.begin_cell(2, "robo.move_delta([0, 0, 0.2])")
        observer.begin_act(
            cell_index=2, act_index=1, tool_name="move_delta", arguments={}
        )
        observer.submit_act_step(
            cell_index=2,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            step_index=8,
        )
        assert entered_plan.wait(timeout=5.0)
        observer.end_act(cell_index=2, act_index=1)
        observer.end_cell(2)
        observer.begin_planning(2, allow_interrupt=True)
        gate_plan.set()
        observer.wait_pending(timeout_s=5.0)

        alerts_2 = observer.consume_pending_anomalies()
        assert len(alerts_2) == 1
        assert alerts_2[0].summary == "dropped bottle entering turn 2 planning"
        assert planner_interrupts == ["dropped bottle entering turn 2 planning"]
        stats = observer.stats()
        assert stats["mid_act_anomalies"] == 2
        assert stats["planner_interrupts"] == 1
    finally:
        gate_idle.set()
        gate_plan.set()
        observer.close()


def test_mid_act_mailbox_cleared_on_act_end_and_no_double_interrupt(
    tmp_path: Path,
) -> None:
    """ACT end clears queued mailbox frames so stale steps never leak; cells interrupt once."""
    first_entered = threading.Event()
    release_first = threading.Event()
    seen: list[tuple[int, int, int]] = []
    cell_interrupt_calls: list[int] = []

    def _infer(event: Any) -> str:
        step_idx = int(event.receipt["step_index"])
        seen.append((event.cell_index, event.act_index, step_idx))
        if event.cell_index == 1 and event.act_index == 1 and step_idx == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)
            return json.dumps({"anomaly": False})
        if event.cell_index == 2:
            return json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": "collision detected",
                    "recommended_action": "abort",
                }
            )
        return json.dumps({"anomaly": False})

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:9999/v1",
            model="Qwen3.8-27B-observer",
            include_images=False,
            planning_poll_interval_s=0.0,
            mid_act_min_steps=1,
            mid_act_confirm_count=1,
        ),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    try:
        observer.bind_session(
            task_description="Test mailbox cleanup",
            on_cell_interrupt=lambda v: (
                cell_interrupt_calls.append(v.cell_index) or True
            ),
            on_planner_interrupt=lambda _v: False,
        )
        observer.begin_cell(1, "robo.move_pose([0.1, 0.2, 0.3])")
        observer.begin_act(
            cell_index=1, act_index=1, tool_name="move_pose", arguments={}
        )
        observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            step_index=1,
        )
        assert first_entered.wait(timeout=5.0)

        # Queue newer frames for (1, 1) while step 1 is in flight, then end ACT 1.
        for step in range(2, 6):
            observer.submit_act_step(
                cell_index=1,
                act_index=1,
                tool_name="move_pose",
                arguments={},
                step_index=step,
            )
        observer.end_act(cell_index=1, act_index=1)
        # Late step after end_act is rejected.
        assert not observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            step_index=6,
        )
        release_first.set()
        observer.wait_pending(timeout_s=5.0)
        observer.end_cell(1)
        assert seen == [(1, 1, 1)]

        # Cell 2 triggers one mid-ACT cell interrupt; subsequent steps never double-interrupt.
        observer.begin_cell(2, "robo.move_delta([0, 0, 0.2])")
        observer.begin_act(
            cell_index=2, act_index=1, tool_name="move_delta", arguments={}
        )
        observer.submit_act_step(
            cell_index=2,
            act_index=1,
            tool_name="move_delta",
            arguments={},
            step_index=1,
        )
        observer.wait_pending(timeout_s=5.0)
        for step in range(2, 6):
            observer.submit_act_step(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={},
                step_index=step,
            )
        observer.wait_pending(timeout_s=5.0)
        observer.end_act(cell_index=2, act_index=1)
        observer.end_cell(2)

        assert cell_interrupt_calls == [2]
        stats = observer.stats()
        assert stats["cell_interrupts"] == 1
        assert stats["mid_act_cell_interrupts"] == 1
        assert stats["mid_act_submitted"] == 2
    finally:
        release_first.set()
        observer.close()


def test_mid_act_warmup_skip_tools_and_consecutive_confirmation(
    tmp_path: Path,
) -> None:
    """Default mid-ACT guardrails enforce step-4 warmup, skip set_gripper, and confirm 2-of-3 sliding anomalies."""
    verdict_seq = [
        # Step 4: 1st blip (unconfirmed: window [T])
        {
            "anomaly": True,
            "severity": "warning",
            "summary": "single blip",
            "recommended_action": "wait",
        },
        # Step 5: normal (window [T, F])
        {"anomaly": False},
        # Step 6: normal -> pushes blip out of 3-step window (window [F, F])
        {"anomaly": False},
        # Step 7: 1st anomaly after two normals (window [F, F, T] -> still 1/3, unconfirmed)
        {
            "anomaly": True,
            "severity": "critical",
            "summary": "dropped bottle 1",
            "recommended_action": "re-grasp",
        },
        # Step 8: normal (window [F, T, F])
        {"anomaly": False},
        # Step 9: 2nd anomaly within 3 steps -> window [T, F, T] -> 2-of-3 confirms!
        {
            "anomaly": True,
            "severity": "critical",
            "summary": "dropped bottle 2",
            "recommended_action": "re-grasp",
        },
    ]
    seen_steps: list[int] = []
    cell_interrupts: list[int] = []

    def _infer(event: Any) -> str:
        seen_steps.append(int(event.receipt["step_index"]))
        return json.dumps(verdict_seq.pop(0))

    cfg = AsyncObserverConfig(
        base_url="http://127.0.0.1:9999/v1",
        model="Qwen3.8-27B-observer",
        include_images=False,
        planning_poll_interval_s=0.0,
    )
    assert cfg.mid_act_min_steps == 4
    assert cfg.mid_act_skip_tools == ("set_gripper",)
    assert cfg.mid_act_confirm_count == 2

    observer = AsyncEnvironmentObserver(cfg, output_dir=tmp_path, infer_fn=_infer)
    try:
        observer.bind_session(
            task_description="Lift bottle",
            on_cell_interrupt=lambda v: cell_interrupts.append(v.cell_index) or True,
            on_planner_interrupt=lambda _v: False,
        )
        # Post-ACT still observes set_gripper, while mid-ACT skips it completely.
        assert observer.should_observe("set_gripper") is True
        assert observer.should_observe_mid_act("set_gripper") is False

        observer.begin_cell(
            1, "robo.set_gripper(1); robo.move_delta([0, 0, 0.2], gripper='hold')"
        )
        observer.begin_act(
            cell_index=1, act_index=1, tool_name="set_gripper", arguments={"gripper": 1}
        )
        for step in range(1, 15):
            assert not observer.submit_act_step(
                cell_index=1,
                act_index=1,
                tool_name="set_gripper",
                arguments={"gripper": 1},
                step_index=step,
            )
        observer.end_act(cell_index=1, act_index=1)
        assert observer.stats()["mid_act_steps_received"] == 0
        assert observer.stats()["mid_act_submitted"] == 0

        # Steps 1..3 of move_delta increment mid_act_steps_received but never dispatch VLM checks.
        observer.begin_act(
            cell_index=1,
            act_index=2,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
        )
        for step in range(1, 4):
            assert observer.submit_act_step(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
                step_index=step,
            )
        observer.wait_pending(timeout_s=5.0)
        assert seen_steps == []
        assert observer.stats()["mid_act_steps_received"] == 3
        assert observer.stats()["mid_act_submitted"] == 0

        # Step 4 (T), 5 (F), 6 (F), 7 (T), 8 (F): zero interrupts so far.
        for step in (4, 5, 6, 7, 8):
            assert observer.submit_act_step(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
                step_index=step,
            )
            observer.wait_pending(timeout_s=5.0)
        assert seen_steps == [4, 5, 6, 7, 8]
        assert cell_interrupts == []
        assert observer.consume_pending_anomalies() == []
        assert observer.stats()["mid_act_unconfirmed_anomalies"] == 2
        assert observer.stats()["mid_act_anomalies"] == 0

        # Step 9 (2nd anomaly in [T, F, T]): confirmed -> interrupts immediately!
        assert observer.submit_act_step(
            cell_index=1,
            act_index=2,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
            step_index=9,
        )
        observer.wait_pending(timeout_s=5.0)
        assert seen_steps == [4, 5, 6, 7, 8, 9]
        assert cell_interrupts == [1]
        alerts = observer.consume_pending_anomalies()
        assert len(alerts) == 1
        assert alerts[0].summary == "dropped bottle 2"
        stats = observer.stats()
        assert stats["mid_act_steps_received"] == 9
        assert stats["mid_act_submitted"] == 6
        assert stats["mid_act_anomalies"] == 1
        assert stats["cell_interrupts"] == 1
        assert stats["mid_act_cell_interrupts"] == 1
    finally:
        observer.close()


def test_approach_anchor_reference_and_stale_measurements_loop(tmp_path: Path) -> None:
    """Verify Approach Anchor propagation (<=4 images), CLOSE clearing, await_cell_pending, and stale measurements filtering."""
    from rpent.stateless.loop import (
        _attach_late_alerts_to_last_cell,
        _enrich_cell_calls_with_observer_alert,
        _state_with_measurements_cutoff,
    )

    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    anchor_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=_make_solid_png_bytes(32, 32, (10, 20, 30)),
        meta={"camera": "agentview"},
    )
    anchor_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=_make_solid_png_bytes(32, 32, (30, 20, 10)),
        meta={"camera": "wrist"},
    )
    cell2_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=_make_solid_png_bytes(32, 32, (90, 90, 90)),
        meta={"camera": "agentview"},
    )
    cell2_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=_make_solid_png_bytes(32, 32, (80, 80, 80)),
        meta={"camera": "wrist"},
    )

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                enable_mid_act_observer=True,
                mid_act_min_interval_s=0.0,
                mid_act_pixel_diff_threshold=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            observer.begin_cell(
                1,
                "robo.move_pose(target={'query': 'red cap on bbq sauce', 'camera': 'agentview'}, gripper=-1)",
                reference_images=[anchor_agent, anchor_wrist],
            )
            observer.end_cell(1)

            # Cell 2 OPEN descent should swap slot 0 to APPROACH ANCHOR and stay <= 4 images.
            observer.begin_cell(
                2,
                "robo.move_delta([0, 0, -0.1], gripper=-1)",
                reference_images=[cell2_agent, cell2_wrist],
            )
            observer.begin_act(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            )
            rgb_a = np.full((32, 32, 3), 120, dtype=np.uint8)
            rgb_w = np.full((32, 32, 3), 130, dtype=np.uint8)
            assert observer.submit_act_step(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
                step_index=1,
                frames=[
                    {"camera": "agentview", "rgb": rgb_a},
                    {"camera": "wrist", "rgb": rgb_w},
                ],
            )
            assert observer.await_cell_pending(2, timeout_s=5.0) is True
            observer.end_act(cell_index=2, act_index=1)
            observer.end_cell(2)

            # CLOSE gripper clears the approach anchor.
            observer.begin_cell(
                3,
                "robo.set_gripper(gripper=1, steps=20)",
                reference_images=[cell2_agent, cell2_wrist],
            )
            observer.begin_act(
                cell_index=3,
                act_index=1,
                tool_name="set_gripper",
                arguments={"gripper": 1, "steps": 20},
            )
            fut = observer.submit_act(
                cell_index=3,
                act_index=1,
                tool_name="set_gripper",
                arguments={"gripper": 1, "steps": 20},
                receipt={"status": "completed"},
                images=[cell2_agent, cell2_wrist],
            )
            assert fut is not None
            assert observer.await_cell_pending(3, timeout_s=5.0) is True
            observer.end_cell(3)
        finally:
            observer.close()

    assert len(seen_requests) == 2
    mid_parts = seen_requests[0]["messages"][1]["content"]
    assert len([p for p in mid_parts if p.get("type") == "image_url"]) <= 4
    mid_labels = [p["text"] for p in mid_parts[1:] if p.get("type") == "text"]
    assert mid_labels[0] == "APPROACH ANCHOR (agentview before target localization)"
    assert (
        json.loads(mid_parts[0]["text"].split("\n", 1)[1])["target_query"]
        == "red cap on bbq sauce"
    )

    post_parts = seen_requests[1]["messages"][1]["content"]
    assert len([p for p in post_parts if p.get("type") == "image_url"]) <= 4
    assert observer._approach_anchor_primary is None

    # Verify loop helpers enrich interrupted feedback and strip stale measurements.
    alert = {
        "cell_index": 2,
        "act_index": 1,
        "severity": "critical",
        "summary": "Target displaced",
        "recommended_action": "Lift and re-localize",
    }
    enriched = _enrich_cell_calls_with_observer_alert(
        [
            {
                "tool": "move_delta",
                "arguments": {"dxyz": [0, 0, -0.1]},
                "result": {
                    "code": "tool_cancelled",
                    "error": "tool operation interrupted",
                    "interrupted": True,
                },
            }
        ],
        alert,
        interrupted=True,
    )
    assert "do NOT close gripper" in enriched[0]["result"]["error"]
    recs = [
        {
            "cell": 1,
            "calls": [
                {
                    "tool": "move_pose",
                    "arguments": {},
                    "result": {"status": "completed"},
                }
            ],
            "observer_interrupted": False,
        }
    ]
    _attach_late_alerts_to_last_cell(recs, 1, [alert])
    assert "observer_alerts" in recs[0]
    assert "do NOT close gripper" in recs[0]["calls"][0]["result"]["observer_warning"]
    trimmed = _state_with_measurements_cutoff(
        {"measurements": [{"a": 1}, {"a": 2}], "other": 9}, 1
    )
    assert trimmed["measurements"] == [{"a": 2}]
    assert trimmed["other"] == 9


def test_mid_act_commanded_gripper_intent_and_finger_gap_rendering(
    tmp_path: Path,
) -> None:
    """Mid-ACT prompt labels OPEN vs CLOSE/HOLD intent and reports finger_gap_m."""
    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                include_images=False,
                planning_poll_interval_s=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            observer.begin_cell(1, "robo.move_delta([0, 0, -0.1], gripper=-1)")
            # Case 1: OPEN commanded gripper with open fingers.
            observer.begin_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            )
            observer.submit_act_step(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
                step_index=8,
                eef_pos=[0.1, 0.2, 0.3],
                gripper_qpos=[0.04, -0.04],
                target_pos=[0.1, 0.2, 0.2],
            )
            observer.wait_pending(timeout_s=5.0)
            observer.end_act(cell_index=1, act_index=1)

            # Case 2: CLOSE/HOLD commanded gripper with empty closed fingers.
            observer.begin_act(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.18], "gripper": "hold"},
            )
            observer.submit_act_step(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.18], "gripper": "hold"},
                step_index=8,
                eef_pos=[0.1, 0.2, 0.38],
                gripper_qpos=[0.001, -0.001],
                target_pos=[0.1, 0.2, 0.48],
            )
            observer.wait_pending(timeout_s=5.0)
            observer.end_act(cell_index=1, act_index=2)
        finally:
            observer.close()

        assert len(seen_requests) == 2
        sys_prompt = seen_requests[0]["messages"][0]["content"]
        assert "HARD RULE FOR commanded_gripper=OPEN" in sys_prompt
        assert "NEVER flag" in sys_prompt
        assert "RULES FOR commanded_gripper=CLOSE/HOLD" in sys_prompt

        open_text = seen_requests[0]["messages"][1]["content"][0]["text"]
        assert "commanded_gripper: OPEN" in open_text
        open_payload = json.loads(open_text.split("\n", 1)[1])
        assert open_payload["commanded_gripper"] == "OPEN"
        assert open_payload["telemetry"]["finger_gap_m"] == 0.08

        hold_text = seen_requests[1]["messages"][1]["content"][0]["text"]
        assert "commanded_gripper: CLOSE/HOLD" in hold_text
        hold_payload = json.loads(hold_text.split("\n", 1)[1])
        assert hold_payload["commanded_gripper"] == "CLOSE/HOLD"
        assert hold_payload["telemetry"]["finger_gap_m"] == 0.002


def test_mid_act_preserves_primary_and_wrist_before_act_references_and_open_prompt(
    tmp_path: Path,
) -> None:
    """Mid-ACT preserves both primary and wrist BEFORE ACT images and sharpens OPEN displacement prompt."""
    from rpent.stateless.async_observer import select_observer_reference_images

    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    agent_png = _make_solid_png_bytes(32, 32, (20, 40, 60))
    overhead_png = _make_solid_png_bytes(32, 32, (30, 50, 70))
    wrist_png = _make_solid_png_bytes(32, 32, (80, 40, 20))
    before_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=agent_png,
        meta={"camera": "agentview"},
    )
    before_overhead = TurnImage(
        label="Current camera: overhead",
        png_bytes=overhead_png,
        meta={"camera": "overhead"},
    )
    before_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=wrist_png,
        meta={"camera": "wrist"},
    )

    # Selection prioritizes [primary, wrist] even with extra cameras or reversed input order.
    selected_three = select_observer_reference_images(
        [before_agent, before_overhead, before_wrist]
    )
    assert [img.meta["camera"] for img in selected_three] == ["agentview", "wrist"]
    selected_reversed = select_observer_reference_images([before_wrist, before_agent])
    assert [img.meta["camera"] for img in selected_reversed] == ["agentview", "wrist"]

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                enable_mid_act_observer=True,
                mid_act_min_interval_s=0.0,
                mid_act_pixel_diff_threshold=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            observer.begin_cell(
                1,
                "robo.move_delta([0, 0, -0.12], gripper=-1)",
                reference_images=[before_agent, before_wrist],
            )
            observer.begin_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.12], "gripper": -1},
            )
            rgb_agent = np.full((32, 32, 3), 100, dtype=np.uint8)
            rgb_wrist = np.full((32, 32, 3), 140, dtype=np.uint8)
            assert observer.submit_act_step(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.12], "gripper": -1},
                step_index=8,
                control_steps=34,
                eef_pos=[-0.2, -0.06, 0.19],
                gripper_qpos=[0.04, -0.04],
                target_pos=[-0.2, -0.06, 0.09],
                frames=[
                    {"camera": "agentview", "rgb": rgb_agent},
                    {"camera": "eye_in_hand", "rgb": rgb_wrist},
                ],
            )
            observer.wait_pending(timeout_s=5.0)
            observer.end_act(cell_index=1, act_index=1)

            # After ACT 1 completes, submit_act refreshes BEFORE ACT with BOTH primary + wrist.
            fut = observer.submit_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.12], "gripper": -1},
                receipt={"status": "completed"},
                images=[before_agent, before_wrist],
            )
            assert fut is not None
            fut.result(timeout=5.0)

            observer.begin_act(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.05], "gripper": "open"},
            )
            assert observer.submit_act_step(
                cell_index=1,
                act_index=2,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.05], "gripper": "open"},
                step_index=9,
                control_steps=43,
                eef_pos=[-0.2, -0.06, 0.14],
                gripper_qpos=[0.04, -0.04],
                target_pos=[-0.2, -0.06, 0.09],
                frames=[
                    {"camera": "agentview", "rgb": rgb_agent},
                    {"camera": "eye_in_hand", "rgb": rgb_wrist},
                ],
            )
            observer.wait_pending(timeout_s=5.0)
            observer.end_act(cell_index=1, act_index=2)
            observer.end_cell(1)
        finally:
            observer.close()

    mid_requests = [
        req
        for req in seen_requests
        if "IN-PROGRESS mid-ACT snapshot" in req["messages"][1]["content"][0]["text"]
    ]
    assert len(mid_requests) == 2

    for expected_step, req in zip((8, 9), mid_requests, strict=True):
        sys_prompt = req["messages"][0]["content"]
        assert "BEFORE ACT (wrist/eye_in_hand)" in sys_prompt
        assert "CURRENT MID-ACT (wrist/eye_in_hand)" in sys_prompt
        assert "disappeared, moved, or been shifted away" in sys_prompt
        assert "NEVER flag" in sys_prompt

        user_parts = req["messages"][1]["content"]
        header_text = user_parts[0]["text"]
        assert "commanded_gripper: OPEN" in header_text
        assert "BEFORE ACT (wrist/eye_in_hand)" in header_text
        assert "CURRENT MID-ACT (wrist/eye_in_hand)" in header_text

        text_labels = [p["text"] for p in user_parts[1:] if p.get("type") == "text"]
        assert text_labels == [
            "BEFORE ACT (agentview)",
            "BEFORE ACT (eye_in_hand / wrist)",
            f"CURRENT MID-ACT (agentview, step {expected_step})",
            f"CURRENT MID-ACT (eye_in_hand / wrist, step {expected_step})",
        ]
        img_urls = [
            p["image_url"]["url"] for p in user_parts if p.get("type") == "image_url"
        ]
        assert len(img_urls) == 4
        assert all(url.startswith("data:image/jpeg;base64,") for url in img_urls)


def test_post_act_set_gripper_includes_empty_close_rule_and_finger_gap_telemetry(
    tmp_path: Path,
) -> None:
    """Post-ACT set_gripper(1) exposes CLOSE/HOLD intent, finger_gap_m, and both reference cameras."""
    from rpent.stateless.async_observer import _parse_verdict_json

    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(
            json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": "Gripper closed on empty air with no object grasped",
                    "recommended_action": "Open gripper and re-localize target",
                }
            )
        )

    ref_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=_make_solid_png_bytes(32, 32, (20, 30, 40)),
        meta={"camera": "agentview"},
    )
    ref_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=_make_solid_png_bytes(32, 32, (40, 30, 20)),
        meta={"camera": "wrist"},
    )
    post_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=_make_solid_png_bytes(32, 32, (25, 35, 45)),
        meta={"camera": "agentview"},
    )
    post_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=_make_solid_png_bytes(32, 32, (45, 35, 25)),
        meta={"camera": "wrist"},
    )

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                planning_poll_interval_s=0.0,
            ),
            output_dir=tmp_path,
        )
        try:
            observer.begin_cell(
                3,
                "robo.set_gripper(gripper=1, steps=20)",
                reference_images=[ref_agent, ref_wrist],
            )
            fut = observer.submit_act(
                cell_index=3,
                act_index=1,
                tool_name="set_gripper",
                arguments={"gripper": 1, "steps": 20},
                receipt={
                    "result": {"status": "completed", "steps_used": 20},
                    "state": {
                        "robot": {
                            "gripper_qpos_m": [0.001, -0.001],
                            "control_steps": 99,
                        }
                    },
                },
                images=[post_agent, post_wrist],
            )
            assert fut is not None
            verdict = fut.result(timeout=5.0)
            observer.end_cell(3)
        finally:
            observer.close()

    assert verdict.anomaly is True
    assert verdict.severity == "critical"
    assert len(seen_requests) == 1

    sys_prompt = seen_requests[0]["messages"][0]["content"]
    assert "EMPTY-GRASP RULE FOR GRIPPER CLOSE" in sys_prompt
    assert "finger_gap_m" in sys_prompt

    user_parts = seen_requests[0]["messages"][1]["content"]
    payload = json.loads(user_parts[0]["text"])
    assert payload["tool"] == "set_gripper"
    assert payload["commanded_gripper"] == "CLOSE/HOLD"
    assert payload["finger_gap_m"] == 0.002

    text_labels = [p["text"] for p in user_parts[1:] if p.get("type") == "text"]
    assert text_labels == [
        "BEFORE-CELL REFERENCE (agentview)",
        "BEFORE-CELL REFERENCE (eye_in_hand / wrist)",
        "POST-ACT CURRENT (agentview)",
        "POST-ACT CURRENT (eye_in_hand / wrist)",
    ]
    img_parts = [p for p in user_parts if p.get("type") == "image_url"]
    assert len(img_parts) == 4

    # Verdict JSON parser also accepts "reason" as a fallback alias for "summary".
    parsed = _parse_verdict_json(
        json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "reason": "Target object displaced/missing under gripper during approach",
            }
        )
    )
    assert parsed == (
        True,
        "critical",
        "Target object displaced/missing under gripper during approach",
        "",
    )


def test_timed_mid_act_poller_dedup_interrupt_and_step_backoff(
    tmp_path: Path,
) -> None:
    """Verify for_camera_stream preset, frame byte dedup, timed interrupt, step backoff, and thread cleanup."""
    preset = AsyncObserverConfig.for_camera_stream(
        base_url="http://127.0.0.1:9999/v1",
        model="Qwen3.8-27B-observer",
        stream_interval_s=1.5,
    )
    assert preset.mid_act_poll_interval_s == 1.5
    assert preset.planning_poll_interval_s == 1.5
    assert preset.mid_act_min_steps == 1
    assert preset.mid_act_confirm_count == 1

    preset_fast = AsyncObserverConfig.for_camera_stream(
        base_url="http://127.0.0.1:9999/v1",
        model="Qwen3.8-27B-observer",
        stream_interval_s=0.5,
        mid_act_min_steps=3,
    )
    assert preset_fast.mid_act_confirm_count == 2
    assert preset_fast.mid_act_min_steps == 3

    frame_a = _make_solid_png_bytes(16, 16, (10, 10, 10))
    frame_b = _make_solid_png_bytes(16, 16, (90, 90, 90))
    frame_c = _make_solid_png_bytes(16, 16, (180, 180, 180))
    # First 3 polls return identical bytes to BEFORE ACT / previous poll, then 2 distinct frames.
    stream_seq = [frame_a, frame_a, frame_a, frame_b, frame_c]
    lock = threading.Lock()
    vlm_calls: list[int] = []
    cell_interrupts: list[int] = []

    def _capture() -> tuple[list[dict[str, Any]], list[bytes]]:
        with lock:
            img = stream_seq.pop(0) if len(stream_seq) > 1 else stream_seq[0]
        return [{"camera": "agentview"}], [img]

    def _infer(event: ActObservationEvent) -> str:
        vlm_calls.append(int(event.receipt["step_index"]))
        return json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": "displaced target",
                "recommended_action": "re-localize",
            }
        )

    cfg = AsyncObserverConfig(
        base_url="http://127.0.0.1:9999/v1",
        model="Qwen3.8-27B-observer",
        include_images=True,
        planning_poll_interval_s=0.0,
        mid_act_poll_interval_s=0.03,
        mid_act_min_steps=1,
        mid_act_confirm_count=2,
    )
    observer = AsyncEnvironmentObserver(cfg, output_dir=tmp_path, infer_fn=_infer)
    try:
        observer.bind_session(
            task_description="Pick corn",
            on_cell_interrupt=lambda v: cell_interrupts.append(v.cell_index) or True,
            on_planner_interrupt=lambda _v: False,
            on_capture_live_images=_capture,
        )
        ref = TurnImage(
            label="Current camera: agentview",
            png_bytes=frame_a,
            meta={"camera": "agentview"},
        )
        observer.begin_cell(1, "robo.move_delta([0, 0, -0.1])", reference_images=[ref])
        observer.begin_act(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            before_images=[ref],
        )
        deadline = time.monotonic() + 5.0
        while not cell_interrupts and time.monotonic() < deadline:
            time.sleep(0.02)
        observer.end_act(cell_index=1, act_index=1)
        observer.end_cell(1)
        observer.wait_pending(timeout_s=5.0)

        assert cell_interrupts == [1]
        # Identical frames were skipped; only the 2 distinct frames triggered VLM checks.
        assert vlm_calls == [1, 2]
        st = observer.stats()
        assert st["mid_act_polls"] >= 3
        assert st["mid_act_polls_unchanged"] >= 1
        assert st["mid_act_cell_interrupts"] == 1
        assert st["mid_act_poll_interval_s"] == 0.03

        # Step-driven backoff: direct submit_act_step sets _active_act_step_driven=True.
        observer.begin_cell(2, "robo.move_delta([0, 0, -0.1])", reference_images=[ref])
        observer.begin_act(
            cell_index=2,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            before_images=[ref],
        )
        assert observer.submit_act_step(
            cell_index=2,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            step_index=1,
            frames=[{"camera": "agentview", "png_bytes": frame_b}],
        )
        assert observer._active_act_step_driven is True
        observer.end_act(cell_index=2, act_index=1)
        observer.end_cell(2)
    finally:
        observer.close()
    assert observer._mid_act_poll_threads == set()


def test_mid_act_error_does_not_suppress_next_frame_and_prunes_ended_windows(
    tmp_path: Path,
) -> None:
    """Mid-ACT VLM errors do not advance diff/interval throttle, and ended ACT windows prune."""
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def _infer(event: ActObservationEvent) -> str:
        step = int(event.receipt["step_index"])
        calls.append(step)
        if step == 4:
            return "not-json"
        if step == 5:
            started.set()
            assert release.wait(timeout=5.0)
        return json.dumps({"anomaly": False})

    cfg = AsyncObserverConfig(
        base_url="http://127.0.0.1:9999/v1",
        model="Qwen3.8-27B-observer",
        include_images=True,
        planning_poll_interval_s=0.0,
        mid_act_min_interval_s=60.0,
        mid_act_pixel_diff_threshold=200.0,
        mid_act_min_steps=4,
    )
    observer = AsyncEnvironmentObserver(cfg, output_dir=tmp_path, infer_fn=_infer)
    try:
        observer.begin_cell(1, "robo.move_delta([0, 0, -0.1], gripper=-1)")
        observer.begin_act(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
        )
        same_rgb = np.full((16, 16, 3), 50, dtype=np.uint8)
        observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            step_index=4,
            frames=[{"camera": "agentview", "rgb": same_rgb}],
        )
        deadline = time.monotonic() + 5.0
        while observer.stats()["errors"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert observer.stats()["errors"] == 1

        # Identical frame within 60s must still run because step 4 errored.
        observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_delta",
            arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            step_index=5,
            frames=[{"camera": "agentview", "rgb": same_rgb}],
        )
        assert started.wait(timeout=5.0)
        # End ACT while step 5 inference is in flight; window must be pruned when it finishes.
        observer.end_act(cell_index=1, act_index=1)
        release.set()
        observer.wait_pending(timeout_s=5.0)
        observer.end_cell(1)
    finally:
        observer.close()

    assert calls == [4, 5]
    assert (1, 1) not in observer._mid_act_windows


def test_anchored_descent_approach_includes_hold_and_post_act_target_check(
    tmp_path: Path,
) -> None:
    """Anchored descent attaches APPROACH ANCHOR for HOLD descent (<=4 images) and excludes lift."""
    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    anchor_agent = TurnImage(
        label="Current camera: agentview",
        png_bytes=_make_solid_png_bytes(32, 32, (15, 25, 35)),
        meta={"camera": "agentview"},
    )
    anchor_wrist = TurnImage(
        label="Current camera: wrist",
        png_bytes=_make_solid_png_bytes(32, 32, (35, 25, 15)),
        meta={"camera": "wrist"},
    )
    extra_img = TurnImage(
        label="Current camera: overhead",
        png_bytes=_make_solid_png_bytes(32, 32, (99, 99, 99)),
        meta={"camera": "overhead"},
    )

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                planning_poll_interval_s=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            # Cell 1: localize basket -> post_act includes target_check.
            observer.begin_cell(
                1,
                "robo.move_pose(target={'query': 'woven basket', 'camera': 'agentview'}, gripper='hold')",
                reference_images=[anchor_agent, anchor_wrist],
            )
            fut = observer.submit_act(
                cell_index=1,
                act_index=1,
                tool_name="move_pose",
                arguments={
                    "target": {"query": "woven basket", "camera": "agentview"},
                    "gripper": "hold",
                },
                receipt={"status": "completed"},
                images=[anchor_agent, anchor_wrist, extra_img],
            )
            assert fut is not None
            fut.result(timeout=5.0)
            observer.end_cell(1)

            # Cell 2: HOLD descent into basket keeps APPROACH ANCHOR.
            observer.begin_cell(
                2,
                "robo.move_delta([0, 0, -0.15], gripper='hold')",
                reference_images=[anchor_agent, anchor_wrist],
            )
            observer.begin_act(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.15], "gripper": "hold"},
            )
            observer.submit_act_step(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.15], "gripper": "hold"},
                step_index=1,
                frames=[
                    {
                        "camera": "agentview",
                        "rgb": np.full((16, 16, 3), 80, dtype=np.uint8),
                    },
                    {
                        "camera": "wrist",
                        "rgb": np.full((16, 16, 3), 90, dtype=np.uint8),
                    },
                    {
                        "camera": "overhead",
                        "rgb": np.full((16, 16, 3), 10, dtype=np.uint8),
                    },
                ],
            )
            assert observer.await_cell_pending(2, timeout_s=5.0) is True
            observer.end_act(cell_index=2, act_index=1)
            observer.end_cell(2)

            # Cell 3: Upward HOLD lift (dz > 0.02) does NOT attach APPROACH ANCHOR.
            observer.begin_cell(
                3,
                "robo.move_delta([0, 0, 0.2], gripper='hold')",
                reference_images=[anchor_agent, anchor_wrist],
            )
            observer.begin_act(
                cell_index=3,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
            )
            observer.submit_act_step(
                cell_index=3,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.2], "gripper": "hold"},
                step_index=1,
                frames=[
                    {
                        "camera": "agentview",
                        "rgb": np.full((16, 16, 3), 85, dtype=np.uint8),
                    },
                    {
                        "camera": "wrist",
                        "rgb": np.full((16, 16, 3), 95, dtype=np.uint8),
                    },
                ],
            )
            assert observer.await_cell_pending(3, timeout_s=5.0) is True
            observer.end_act(cell_index=3, act_index=1)
            observer.end_cell(3)
        finally:
            observer.close()

    assert len(seen_requests) == 3
    post_payload = json.loads(seen_requests[0]["messages"][1]["content"][0]["text"])
    assert post_payload["target_query"] == "woven basket"
    assert "target_check" in post_payload

    for req in seen_requests:
        parts = req["messages"][1]["content"]
        assert len([p for p in parts if p.get("type") == "image_url"]) <= 4

    descent_labels = [
        p["text"]
        for p in seen_requests[1]["messages"][1]["content"][1:]
        if p.get("type") == "text"
    ]
    assert descent_labels[0] == "APPROACH ANCHOR (agentview before target localization)"

    lift_labels = [
        p["text"]
        for p in seen_requests[2]["messages"][1]["content"][1:]
        if p.get("type") == "text"
    ]
    assert lift_labels[0] == "BEFORE ACT (agentview)"


def test_observer_prompts_payload_stays_under_four_images_and_trims_code() -> None:
    """User message builders trim mid-ACT code excerpt and enforce <= 4 images."""
    from rpent.stateless.observer_prompts import build_mid_act_user_message

    png = _make_solid_png_bytes(16, 16, (10, 20, 30))
    imgs = [
        TurnImage(label=f"cam_{i}", png_bytes=png, meta={"camera": f"cam_{i}"})
        for i in range(5)
    ]
    event = ActObservationEvent(
        request_id="mid_0001_0001_s0004_abc",
        cell_index=1,
        act_index=1,
        tool_name="move_delta",
        arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
        receipt={"step_index": 4, "control_steps": 10, "telemetry": {}},
        task_description="Pick item",
        cell_code="x = 1\n" * 200,
        images=imgs,
        reference_images=imgs,
        mode="mid_act",
    )
    parts = build_mid_act_user_message(
        event, max_side=336, image_format="jpeg", jpeg_quality=80
    )
    assert len([p for p in parts if p.get("type") == "image_url"]) == 4
    payload = json.loads(parts[0]["text"].split("\n", 1)[1])
    assert len(payload["cell_code_excerpt"]) <= 300


def test_open_retreat_skips_mid_act_and_close_hold_checks_destination(
    tmp_path: Path,
) -> None:
    """Upward OPEN retreats skip mid-ACT (preventing FP), while CLOSE/HOLD checks destination shift."""
    seen_requests: list[dict[str, Any]] = []

    def _obs_handler(body: dict[str, Any], idx: int) -> tuple[int, dict[str, Any]]:
        _ = idx
        seen_requests.append(body)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    png_a = _make_solid_png_bytes(16, 16, (20, 40, 60))
    png_w = _make_solid_png_bytes(16, 16, (60, 40, 20))
    ref_a = TurnImage(label="agentview", png_bytes=png_a, meta={"camera": "agentview"})
    ref_w = TurnImage(label="wrist", png_bytes=png_w, meta={"camera": "wrist"})

    with _loopback_chat_server(_obs_handler) as (obs_url, _):
        observer = AsyncEnvironmentObserver(
            AsyncObserverConfig(
                base_url=obs_url,
                model="Qwen3.8-27B-observer",
                planning_poll_interval_s=0.0,
                mid_act_min_steps=1,
            ),
            output_dir=tmp_path,
        )
        try:
            # 1. Upward OPEN retreat must skip mid-ACT completely, while post-ACT carries retreat_note.
            assert observer.should_observe_mid_act("move_delta") is True
            assert (
                observer.should_observe_mid_act(
                    "move_delta", {"dxyz": [0.0, 0.0, 0.12], "gripper": -1}
                )
                is False
            )
            observer.begin_cell(
                1,
                "robo.move_delta(dxyz=[0, 0, 0.12], gripper=-1)",
                reference_images=[ref_a, ref_w],
            )
            observer.begin_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.12], "gripper": -1},
            )
            assert (
                observer.submit_act_step(
                    cell_index=1,
                    act_index=1,
                    tool_name="move_delta",
                    arguments={"dxyz": [0.0, 0.0, 0.12], "gripper": -1},
                    step_index=6,
                    frames=[
                        {
                            "camera": "agentview",
                            "rgb": np.zeros((16, 16, 3), dtype=np.uint8),
                        }
                    ],
                )
                is False
            )
            observer.end_act(cell_index=1, act_index=1)
            fut1 = observer.submit_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, 0.12], "gripper": -1},
                receipt={"status": "completed"},
                images=[ref_a, ref_w],
            )
            assert fut1 is not None
            fut1.result(timeout=5.0)
            observer.end_cell(1)

            # 2. CLOSE/HOLD lift/transport inspects destination container displacement in mid-ACT and post-ACT.
            observer.begin_cell(
                2,
                "robo.move_delta(dxyz=[0.09, 0.16, 0.04], gripper='hold')",
                reference_images=[ref_a, ref_w],
            )
            observer.begin_act(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.09, 0.16, 0.04], "gripper": "hold"},
            )
            assert (
                observer.submit_act_step(
                    cell_index=2,
                    act_index=1,
                    tool_name="move_delta",
                    arguments={"dxyz": [0.09, 0.16, 0.04], "gripper": "hold"},
                    step_index=4,
                    frames=[
                        {
                            "camera": "agentview",
                            "rgb": np.full((16, 16, 3), 70, dtype=np.uint8),
                        },
                        {
                            "camera": "wrist",
                            "rgb": np.full((16, 16, 3), 80, dtype=np.uint8),
                        },
                    ],
                )
                is True
            )
            observer.wait_pending(timeout_s=5.0)
            observer.end_act(cell_index=2, act_index=1)
            fut2 = observer.submit_act(
                cell_index=2,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.09, 0.16, 0.04], "gripper": "hold"},
                receipt={"status": "completed"},
                images=[ref_a, ref_w],
            )
            assert fut2 is not None
            fut2.result(timeout=5.0)
            observer.end_cell(2)
            assert observer.stats()["mid_act_submitted"] == 1
        finally:
            observer.close()

    assert len(seen_requests) == 3
    retreat_payload = json.loads(seen_requests[0]["messages"][1]["content"][0]["text"])
    assert "retreat_note" in retreat_payload

    mid_hold_text = seen_requests[1]["messages"][1]["content"][0]["text"]
    assert "destination/container" in mid_hold_text
    assert "destination/container" in seen_requests[1]["messages"][0]["content"]

    post_hold_payload = json.loads(
        seen_requests[2]["messages"][1]["content"][0]["text"]
    )
    assert "transport_check" in post_hold_payload


def test_end_act_aborts_in_flight_mid_act_request_as_stale(tmp_path: Path) -> None:
    """Ending an act/cell aborts an in-flight mid-ACT HTTP request promptly without error."""
    entered = threading.Event()
    release = threading.Event()

    def _slow_mid_act_handler(
        body: dict[str, Any], idx: int
    ) -> tuple[int, dict[str, Any]]:
        _ = (body, idx)
        entered.set()
        release.wait(timeout=5.0)
        return 200, _chat_text_response(json.dumps({"anomaly": False}))

    png_a = _make_solid_png_bytes(16, 16, (20, 40, 60))
    ref_a = TurnImage(label="agentview", png_bytes=png_a, meta={"camera": "agentview"})

    with _loopback_chat_server(_slow_mid_act_handler) as (obs_url, _):
        cfg = AsyncObserverConfig(
            base_url=obs_url,
            model="Qwen3.8-27B-observer",
            planning_poll_interval_s=0.0,
            mid_act_min_steps=1,
        )
        assert cfg.mid_act_min_interval_s == 0.25
        observer = AsyncEnvironmentObserver(cfg, output_dir=tmp_path)
        try:
            observer.begin_cell(
                1,
                "robo.move_delta(dxyz=[0, 0, -0.1], gripper=-1)",
                reference_images=[ref_a],
            )
            observer.begin_act(
                cell_index=1,
                act_index=1,
                tool_name="move_delta",
                arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
            )
            assert (
                observer.submit_act_step(
                    cell_index=1,
                    act_index=1,
                    tool_name="move_delta",
                    arguments={"dxyz": [0.0, 0.0, -0.1], "gripper": -1},
                    step_index=1,
                    frames=[
                        {
                            "camera": "agentview",
                            "rgb": np.full((16, 16, 3), 50, dtype=np.uint8),
                        }
                    ],
                )
                is True
            )
            assert entered.wait(timeout=2.0) is True
            t0 = time.monotonic()
            observer.end_act(cell_index=1, act_index=1)
            observer.end_cell(1)
            observer.wait_pending(timeout_s=2.0)
            elapsed_s = time.monotonic() - t0
            assert elapsed_s < 1.5
            stats = observer.stats()
            assert stats["errors"] == 0
            assert stats["stale"] >= 1
        finally:
            release.set()
            observer.close()


def test_stale_mid_act_verdict_after_act1_end_does_not_interrupt_act2(
    tmp_path: Path,
) -> None:
    """A late mid-ACT anomaly from ended ACT 1 must be stale and not interrupt ACT 2."""
    act1_entered = threading.Event()
    release_act1 = threading.Event()
    cell_interrupts: list[tuple[int, int]] = []

    def _infer(event: Any) -> str:
        if event.cell_index == 1 and event.act_index == 1:
            act1_entered.set()
            release_act1.wait(timeout=5.0)
            return json.dumps(
                {
                    "anomaly": True,
                    "severity": "critical",
                    "summary": "stale anomaly from act 1",
                    "recommended_action": "replan",
                }
            )
        return json.dumps(
            {
                "anomaly": True,
                "severity": "critical",
                "summary": "real anomaly during act 2",
                "recommended_action": "replan",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:9999/v1",
            model="Qwen3.8-27B-observer",
            include_images=False,
            planning_poll_interval_s=0.0,
            mid_act_min_steps=1,
            mid_act_confirm_count=1,
            mid_act_min_interval_s=0.0,
        ),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    try:
        observer.bind_session(
            task_description="Multi-act cell handoff",
            on_cell_interrupt=lambda v: (
                cell_interrupts.append((v.cell_index, v.act_index)) or True
            ),
            on_planner_interrupt=lambda _v: False,
        )
        observer.begin_cell(
            1,
            "robo.move_pose([0.1, 0.2, 0.3])\nrobo.move_delta([0.0, 0.0, -0.05])",
        )
        observer.begin_act(
            cell_index=1, act_index=1, tool_name="move_pose", arguments={}
        )
        assert observer.submit_act_step(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            step_index=1,
        )
        assert act1_entered.wait(timeout=5.0)

        # ACT 1 finishes and ACT 2 begins before ACT 1's mid-ACT verdict returns.
        observer.end_act(cell_index=1, act_index=1)
        observer.begin_act(
            cell_index=1, act_index=2, tool_name="move_delta", arguments={}
        )
        release_act1.set()
        observer.wait_pending(timeout_s=5.0)

        # Stale ACT 1 mid-ACT verdict must NOT interrupt ACT 2 or queue an alert.
        assert cell_interrupts == []
        assert observer.consume_pending_anomalies() == []
        stats_mid = observer.stats()
        assert stats_mid["stale"] == 1
        assert stats_mid["cell_interrupts"] == 0
        assert stats_mid["mid_act_anomalies"] == 0

        # A real anomaly during active ACT 2 still interrupts the cell normally.
        assert observer.submit_act_step(
            cell_index=1,
            act_index=2,
            tool_name="move_delta",
            arguments={},
            step_index=1,
        )
        observer.wait_pending(timeout_s=5.0)
        observer.end_act(cell_index=1, act_index=2)
        observer.end_cell(1)

        assert cell_interrupts == [(1, 2)]
        alerts = observer.consume_pending_anomalies()
        assert len(alerts) == 1
        assert alerts[0].act_index == 2
        assert alerts[0].summary == "real anomaly during act 2"
    finally:
        release_act1.set()
        observer.close()


def test_begin_cell_prunes_stale_older_cell_alerts_and_end_act_scopes_abort(
    tmp_path: Path,
) -> None:
    """begin_cell drops stale alerts from earlier cells; end_act(1,1) ignores act(1,2)."""
    act2_entered = threading.Event()
    release_act2 = threading.Event()

    def _infer(event: Any) -> str:
        if event.mode == "mid_act" and event.cell_index == 1 and event.act_index == 2:
            act2_entered.set()
            release_act2.wait(timeout=5.0)
            return json.dumps({"anomaly": False})
        return json.dumps(
            {
                "anomaly": True,
                "severity": "warning",
                "summary": f"late alert cell {event.cell_index}",
                "recommended_action": "replan",
            }
        )

    observer = AsyncEnvironmentObserver(
        AsyncObserverConfig(
            base_url="http://127.0.0.1:9999/v1",
            model="Qwen3.8-27B-observer",
            include_images=False,
            planning_poll_interval_s=0.0,
            mid_act_min_steps=1,
            mid_act_confirm_count=1,
            mid_act_min_interval_s=0.0,
        ),
        output_dir=tmp_path,
        infer_fn=_infer,
    )
    try:
        observer.begin_cell(1, "robo.move_pose(...)\nrobo.move_delta(...)")
        observer.begin_act(
            cell_index=1, act_index=2, tool_name="move_delta", arguments={}
        )
        assert observer.submit_act_step(
            cell_index=1,
            act_index=2,
            tool_name="move_delta",
            arguments={},
            step_index=1,
        )
        assert act2_entered.wait(timeout=5.0)

        abort_seq_before = observer._mid_act_abort_seq
        # Ending ACT 1 must not bump abort seq for in-flight ACT 2.
        observer.end_act(cell_index=1, act_index=1)
        assert observer._mid_act_abort_seq == abort_seq_before

        release_act2.set()
        observer.wait_pending(timeout_s=5.0)
        observer.end_act(cell_index=1, act_index=2)
        observer.end_cell(1)

        # Late post-ACT alert from cell 1 arriving in idle before begin_cell(2) is pruned.
        fut = observer.submit_act(
            cell_index=1,
            act_index=1,
            tool_name="move_pose",
            arguments={},
            receipt={"status": "completed", "ok": True},
        )
        assert fut is not None
        fut.result(timeout=5.0)
        observer.begin_cell(2, "robo.move_delta(...)")
        observer.end_cell(2)
        assert observer.consume_pending_anomalies() == []
    finally:
        release_act2.set()
        observer.close()
