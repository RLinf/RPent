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

"""Terminal contracts against the actual Dashboard routes without robot services."""

from __future__ import annotations

import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from rpent.dashboard.events import RunStartedEvent, TranscriptEvent
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.dashboard.terminal.client import Client, call_states
from rpent.dashboard.terminal.controls import Controls
from rpent.session.base import StepRecord


@pytest.fixture
def backend(tmp_path, monkeypatch):
    spec = {
        "task": {
            "command": "/start",
            "usage": "/start <seed>",
            "display": "seed {seed}",
            "output_slug": "s{seed}",
            "fields": [{"name": "seed", "kind": "integer", "suggestions": [1, 2]}],
        },
        "runtime_components": [],
        "primitives": [],
    }
    state = DashboardState(output_dir=tmp_path, dashboard_spec=spec)
    state.shared_services_ready()
    server = DashboardServer(state=state, planner="api", model="initial")
    with TestClient(server._app) as transport:
        monkeypatch.setattr(httpx, "Client", lambda **kw: transport)
        yield state, Client("http://testserver", interactive=True)


def start(state, session):
    session.send("/start 1")
    assert state.wait_for_task(timeout=0).request["seed"] == 1
    state.emit(RunStartedEvent())
    state.set_planner_activity("busy", accepting_input=True)
    session.refresh()


def test_read_only(backend):
    state, session = backend
    session.interactive = False
    ui = Controls(session)
    for cmd in [
        "/start 1",
        "/model changed",
        "/check",
        "/primitive test {}",
        "/interrupt",
    ]:
        ui.submit(cmd)
        assert "Read only" in ui.note
    assert state.wait_for_task(timeout=0) is None
    assert session.get("/api/session/config")["model"] == "initial"
    ui.close()


def test_messages_model_and_interrupt(backend):
    state, session = backend
    ui = Controls(session)
    ui.submit("/model next")
    assert session.config["model"] == "next"
    start(state, session)
    ui.tick()
    ui.submit("look again")
    ui.tick()
    message = session.state["interaction"]["messages"][0]
    assert message["text"] == "look again"
    assert message["message_id"] in ui.info("messages")[0]
    ui.submit("/withdraw " + message["message_id"])
    assert state.claim_next_pending_message() is None
    ui.submit("/interrupt")
    assert state.snapshot()["interaction"]["interrupt_requested"]
    ui.close()


def test_incremental_trace_and_action(backend):
    state, session = backend
    start(state, session)
    state.emit(
        TranscriptEvent(
            {"type": "tool_call", "tool": "python", "args": {"code": "x = 1"}}
        )
    )
    state.on_step(StepRecord(1, {}, command={"action": "inspect", "count": 3}))
    session.refresh()
    assert call_states(session.events) == ["running"]
    state.emit(
        TranscriptEvent(
            {"type": "tool_result", "tool": "python", "result": {"ok": False}}
        )
    )
    session.refresh()
    assert call_states(session.events) == ["failed"]
    assert len(session.timeline) == 1
    ui = Controls(session)
    ui.submit("/step 1")
    assert "inspect" in " ".join(ui.info("step"))
    ui.close()


def test_request_change_discards_stale_reply(backend):
    _, session = backend
    ui = Controls(session)
    ui.buf = "/done"
    session.state["operator"]["pending"] = {
        "id": "new",
        "kind": "reset",
        "prompt": "Ready?",
    }
    ui.tick()
    assert not ui.buf and ui.draft == "/done"
    assert "Ready?" in ui.hint and "done" in ui.commands
    assert "success" not in ui.commands
    assert session.context["request_id"] == "new"
    ui.close()


def test_manual_action_and_check(backend, monkeypatch):
    _, session = backend
    ui = Controls(session)
    calls = []
    monkeypatch.setattr(
        session, "write", lambda *args: calls.append(args) or {"ok": False}
    )
    ui.submit("/primitive inspect {}")
    assert not calls
    session.state["primitives_available"] = True
    ui.submit("/primitive inspect []")
    assert not calls
    ui.submit('/primitive inspect {"count":3}')
    ui.job.result(timeout=1)
    ui.tick()
    assert calls == [
        ("/api/session/primitive", {"name": "inspect", "arguments": {"count": 3}})
    ]
    ui.submit("/check")
    ui.job.result(timeout=1)
    ui.tick()
    assert "failed" in ui.note
    ui.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminal")
def test_render_resize_and_keyboard(backend, monkeypatch):
    pytest.importorskip("cv2")
    from rpent.dashboard.terminal import view

    state, session = backend
    monkeypatch.setattr(view, "mode", "ascii")
    ui = view.Dashboard(session)
    assert "RPent" in ui.draw(120, 40)
    ui.buf = "/start "
    assert ui.matches() == ["start 1", "start 2"]
    ui.key("\t")
    assert ui.buf == "/start 1"
    ui.key("\033")
    start(state, session)
    state.emit(
        TranscriptEvent(
            {"type": "tool_call", "tool": "python", "args": {"code": "x=1"}}
        )
    )
    session.refresh()
    assert "python" in ui.draw(90, 26)
    assert ui.pulsing_rows
    assert "Expand" in ui.draw(25, 10)
    ui.key("\033")
    assert state.snapshot()["interaction"]["interrupt_requested"]
    ui.close()


def test_new_task_resets_both_cursors(backend):
    state, session = backend
    start(state, session)
    state.emit(TranscriptEvent({"type": "text", "text": "old"}))
    state.on_step(StepRecord(1, {}, command={"action": "old"}))
    session.refresh()
    state.complete_task(state="succeeded")
    session.send("/start 2")
    state.wait_for_task(timeout=0)
    state.emit(TranscriptEvent({"type": "text", "text": "new"}))
    state.on_step(StepRecord(1, {}, command={"action": "new"}))
    session.refresh()
    assert session.events == [{"type": "text", "text": "new"}]
    assert [x["action"] for x in session.timeline] == ["new"]


def test_episode_and_action_video_cleanup(backend, tmp_path):
    cv2 = pytest.importorskip("cv2")
    from pathlib import Path

    import numpy as np

    state, session = backend
    start(state, session)
    target = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    if not writer.isOpened():
        pytest.skip("MP4 encoder unavailable")
    for _ in range(5):
        writer.write(np.full((48, 64, 3), 120, dtype=np.uint8))
    writer.release()
    state.video_path = target
    state._action_video_paths[1] = target
    state.complete_task(state="succeeded")
    session.refresh()
    for step in (None, 1):
        movie = session.movie(step)
        path = Path(movie.tmp.name)
        try:
            assert movie.frame().shape == (48, 64, 3)
            movie.start -= 2
            assert movie.frame() is None
        finally:
            movie.close()
        assert not path.exists()


def test_launch_scopes_shutdown_to_child(monkeypatch):
    import signal
    from unittest.mock import Mock

    from rpent.dashboard.terminal import launch

    child = Mock()
    child.poll.return_value = None

    def spawn(cmd, **kw):
        assert cmd[-2:] == ["--dashboard-host", "127.0.0.1"]
        assert "--dashboard" in cmd
        kw["stdout"].write(b"Dashboard: http://127.0.0.1:8888\n")
        kw["stdout"].flush()
        return child

    monkeypatch.setattr(launch.subprocess, "Popen", spawn)
    with launch.backend(["--robot", "test"]) as url:
        assert url == "http://127.0.0.1:8888"
    child.send_signal.assert_called_once_with(signal.SIGINT)
    child.wait.assert_called_once()


def test_commands_reject_disconnected_writes(backend):
    _, session = backend
    session.error = "disconnected"
    with pytest.raises(ValueError, match="disconnected"):
        session.send("/start 1")


def test_stream_uses_backend_snapshot_without_repolling(backend, monkeypatch):
    state, session = backend
    start(state, session)
    requests = []
    get = session.get

    def logged(path, **params):
        requests.append(path)
        return get(path, **params)

    monkeypatch.setattr(session, "get", logged)
    state.set_planner_activity("idle")
    session.snapshots.append(state.snapshot())
    session.tick()
    assert session.state["interaction"]["planner_activity"] == "idle"
    assert not requests
    state.emit(TranscriptEvent({"type": "text", "text": "new"}))
    session.snapshots.append(state.snapshot())
    session.tick()
    assert requests == ["/api/session/transcript"]
    state.on_step(StepRecord(1, {}, command={"action": "inspect"}))
    session.snapshots.append(state.snapshot())
    session.tick()
    assert requests[-1] == "/api/session/state"
    assert len(session.timeline) == 1


def test_camera_tabs_prefer_high_resolution(backend):
    _, session = backend
    frames = {
        "agentview": True,
        "agentview_high": True,
        "agentview_policy": True,
        "wrist": True,
        "wrist_high": True,
    }
    session.state["frame_available"] = frames
    ui = Controls(session)
    assert session.cameras == ["agentview", "wrist"]
    assert session.camera_sources[ui.cam] == "agentview_high"
    ui.submit("/camera")
    assert session.camera_sources[ui.cam] == "wrist_high"
    frames["wrist_high"] = False
    assert session.camera_sources[ui.cam] == "wrist"
    frames["side"] = True
    assert session.cameras == ["agentview", "wrist", "side"]
    ui.close()


def test_logo_tracks_service_readiness_and_stops(backend, monkeypatch):
    pytest.importorskip("cv2")
    from rpent.dashboard.terminal import view

    _, session = backend
    monkeypatch.setattr(view, "mode", "kitty")
    monkeypatch.setattr(view, "color", True)
    session.spec["runtime_components"] = [
        {"name": "env", "scope": "unique", "label": "ENV"},
        {"name": "model", "scope": "shared", "label": "Model"},
    ]
    session.state["runtime"] = {
        "env": {"status": "pending"},
        "model": {"status": "ready"},
    }
    assert view.logo_readiness(session) == 1
    session.state["session_state"] = "task_starting"
    assert view.logo_readiness(session) == 0.5
    ui = view.Dashboard(session)
    ui.draw(120, 40)
    session.state["runtime"]["env"]["status"] = "ready"
    session.state["session_state"] = "running"
    for _ in range(20):
        ui.draw(120, 40)
    assert ui.badge_frame == len(view.kitty_view.frames("running")) // 2
    ui.started -= 1.3
    assert "\033_G" not in ui.draw(120, 40)
    session.error = "offline"
    assert view.logo_readiness(session) == 0
    ui.close()
