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

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rpent.dashboard.events import (
    RunStartedEvent,
    RuntimeStatusEvent,
    StepRecordEvent,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import (
    DashboardInteractionError,
    DashboardMessageConflictError,
    InteractionUnavailableError,
    UnknownDashboardMessageError,
)
from rpent.dashboard.spec import DashboardSpec
from rpent.dashboard.state import DashboardState
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils.logging import init_output_dir

DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <mode> <seed>",
        "fields": (
            {"name": "mode", "choices": ("pick", "place")},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{mode} / seed {seed}",
        "output_slug": "{mode}_s{seed}",
    },
    "runtime_components": (
        {"name": "model", "label": "MODEL", "scope": "shared"},
        {"name": "env", "label": "ENV", "scope": "unique"},
    ),
    "primitives": ("move_to",),
}


def _state(tmp_path: Path) -> DashboardState:
    init_output_dir(tmp_path)
    return DashboardState(
        output_dir=tmp_path,
        dashboard_spec=DASHBOARD_SPEC,
    )


def _ready_state(tmp_path: Path) -> DashboardState:
    state = _state(tmp_path)
    state.shared_services_ready()
    return state


def _claim_started_task(
    state: DashboardState,
    command: str = "/rpent-task pick 1",
):
    state.submit_input(command)
    claimed = state.wait_for_task(timeout=0)
    assert claimed is not None
    state.emit(RunStartedEvent())
    return claimed


def test_dashboard_task_commands_validate_and_latest_unclaimed_request_wins(
    tmp_path: Path,
) -> None:
    state = _state(tmp_path)
    with pytest.raises(InteractionUnavailableError, match="still starting"):
        state.submit_input("/rpent-task pick 0")

    state.shared_services_ready()
    for command, message in (
        ("/rpent-other pick 0", "unknown Dashboard command"),
        ("/rpent-task pick", "expected /rpent-task"),
        ("/rpent-task inspect 0", "unsupported mode"),
        ("/rpent-task pick seed", "seed must be an integer"),
        ("/rpent-task pick -1", "seed must be at least 0"),
    ):
        with pytest.raises(ValueError, match=message):
            state.submit_input(command)

    state.submit_input("/rpent-task pick 1")
    state.submit_input("/rpent-task place 2")
    claimed = state.wait_for_task(timeout=0)

    assert claimed is not None
    assert claimed.number == 1
    assert claimed.request == {"mode": "place", "seed": 2}
    assert claimed.output_dir == tmp_path / "tasks" / "0001_place_s2"
    assert state.wait_for_task(timeout=0) is None
    snapshot = state.snapshot()
    assert snapshot["current_task"] == {"label": "place / seed 2"}
    assert snapshot["pending_task"] is None
    assert snapshot["control_error"] is None


def test_dashboard_task_replacement_seals_input_and_resets_only_unique_runtime(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path)
    first = _claim_started_task(state)
    state.emit(RuntimeStatusEvent("model", "ready"))
    state.emit(RuntimeStatusEvent("env", "ready"))
    state.set_planner_activity("idle", accepting_input=True)
    pending = state.submit_input("try a different grasp")

    state.submit_input("/rpent-task place 3")

    replacing = state.snapshot()
    assert first.number == 1
    assert state.task_replacement_requested is True
    assert replacing["session_state"] == "switch_pending"
    assert replacing["interaction"]["messages"] == [
        {
            "message_id": pending.message_id,
            "text": "try a different grasp",
            "status": "unsent",
            "error": None,
        }
    ]
    assert state.claim_next_pending_message() is None

    state.complete_task_replacement()
    state.complete_task(state="cancelled")

    completed = state.snapshot()
    assert completed["runtime"] == {
        "model": {"status": "ready", "error": None},
        "env": {"status": "pending", "error": None},
    }
    assert completed["session_state"] == "task_starting"
    assert completed["pending_task"] == {"label": "place / seed 3"}
    second = state.wait_for_task(timeout=0)
    assert second is not None
    assert second.number == 2
    assert second.request == {"mode": "place", "seed": 3}


def test_dashboard_message_lifecycle_is_ordered_and_returns_detached_values(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.set_planner_activity("idle", accepting_input=True)

    withdrawn = state.submit_input("withdraw this")
    withdrawn.status = "sent"
    assert state.withdraw_message(withdrawn.message_id).status == "withdrawn"

    sent = state.submit_input("send this")
    assert state.claim_next_pending_message().message_id == sent.message_id
    assert state.mark_message_sent(sent.message_id).status == "sent"
    with pytest.raises(DashboardMessageConflictError, match="not sending"):
        state.mark_message_sent(sent.message_id)

    failed = state.submit_input("fail this")
    assert state.claim_next_pending_message().message_id == failed.message_id
    marked_failed = state.mark_message_failed(failed.message_id, "backend failed")
    assert marked_failed.status == "failed"
    assert marked_failed.error == "backend failed"

    unsent = state.submit_input("restore this")
    assert state.claim_next_pending_message().message_id == unsent.message_id
    assert state.mark_message_unsent(unsent.message_id).status == "unsent"
    with pytest.raises(UnknownDashboardMessageError, match="unknown Dashboard message"):
        state.mark_message_sent("missing")

    assert [item["status"] for item in state.snapshot()["interaction"]["messages"]] == [
        "withdrawn",
        "sent",
        "failed",
        "unsent",
    ]


@pytest.mark.parametrize("stop", ["shutdown", "fatal"])
def test_failed_interrupt_during_session_teardown_keeps_the_original_state(
    tmp_path, stop
):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)

    class Driver:
        async def interrupt(self):
            if stop == "fatal":
                state.fail_session("manual action outcome unknown")
            else:
                state.request_shutdown()
            raise RuntimeError("driver stopped during interrupt")

    async def run():
        control = PlannerInteractionControl(
            interaction=state,
            cancel_active_and_wait=lambda: None,
            resume_calls=lambda: pytest.fail("session resumed after teardown"),
            emit_user=lambda _: None,
            emit_initial_user=lambda: None,
        )
        await control.start()
        assert state.request_interrupt() == "accepted"
        await control.run(Driver())

    asyncio.run(run())
    assert state.planner_activity == "ended"
    state.complete_interrupt(error="late interrupt callback")
    if stop == "fatal":
        assert state.snapshot()["error"] == "manual action outcome unknown"
    else:
        assert state.shutdown_requested


def test_dashboard_interrupt_lifecycle_accepts_only_busy_active_tasks(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path)
    assert state.request_interrupt() == "noop"

    _claim_started_task(state)
    state.set_planner_activity("idle", accepting_input=True)
    pending = state.submit_input("queued during the run")
    assert state.request_interrupt() == "noop"
    state.set_planner_activity("busy")

    assert state.request_interrupt() == "accepted"
    assert state.request_interrupt() == "duplicate"
    assert state.claim_next_pending_message() is None
    assert state.claim_interrupt_request() is True
    assert state.claim_interrupt_request() is False
    state.complete_interrupt("backend interrupt failed")

    interaction = state.snapshot()["interaction"]
    assert interaction["interrupt_requested"] is False
    assert interaction["last_error"] == "backend interrupt failed"
    assert state.claim_next_pending_message().message_id == pending.message_id
    with pytest.raises(DashboardInteractionError, match="no interrupt request"):
        state.complete_interrupt()


@tool(json_schema_extra={"additionalProperties": False})
def move_to() -> ToolResult:
    """Move the robot."""
    return ToolResult(data={"ok": True})


def test_dashboard_primitives_are_available_only_while_planner_is_idle(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    tool_result = ToolResult(data={"ok": True})
    toolkit.execute_tool.return_value = tool_result
    state.bind_toolkit(toolkit)

    assert state.snapshot()["primitives_available"] is False
    with pytest.raises(InteractionUnavailableError, match="not available"):
        state.primitive_specs()
    with pytest.raises(InteractionUnavailableError, match="not available"):
        state.execute_primitive("move_to", {})

    state.set_planner_activity("idle", accepting_input=True)
    assert state.snapshot()["primitives_available"] is True
    assert state.primitive_specs() == [
        {"name": move_to.name, "input_schema": move_to.input_schema}
    ]
    assert state.execute_primitive("move_to", {}) is tool_result

    state.set_planner_activity("busy")
    assert state.snapshot()["primitives_available"] is False
    with pytest.raises(InteractionUnavailableError, match="not available"):
        state.execute_primitive("move_to", {})


def test_dashboard_discovers_step_pngs_and_serves_only_current_frames(tmp_path):
    from fastapi.testclient import TestClient

    from rpent.dashboard.server import DashboardServer

    state = _ready_state(tmp_path)
    claimed = _claim_started_task(state)
    env_state = EnvState(claimed.output_dir)
    with TestClient(DashboardServer(state=state)._app) as client:
        assert client.get("/api/session/state").json()["frame_available"] == {}
        with env_state.record_step(state={}):
            env_state.save("navview.png", np.zeros((2, 2, 3), dtype=np.uint8))
            env_state.save("overhead.png", np.ones((2, 2, 3), dtype=np.uint8))
            env_state.save("depth.npz", np.zeros((2, 2)))
            env_state.save("metadata.json", {"camera": "overhead"})
            env_state.save("expired.png", np.zeros((2, 2, 3), dtype=np.uint8))
        env_state.artifact_path("expired.png").unlink()
        state.emit(StepRecordEvent(env_state.get(0), env_state))
        assert client.get("/api/session/state").json()["frame_available"] == {
            "navview": True,
            "overhead": True,
        }
        response = client.get("/api/session/frame", params={"kind": "overhead"})
        assert response.headers["content-type"] == "image/png"
        assert response.content == env_state.load_bytes("overhead.png")
        assert (
            client.get("/api/session/frame", params={"kind": "depth"}).status_code
            == 404
        )

        with env_state.record_step(state={}):
            env_state.save("wrist.png", np.ones((2, 2, 3), dtype=np.uint8))
        state.emit(StepRecordEvent(env_state.get(1), env_state))
        assert client.get("/api/session/state").json()["frame_available"] == {
            "wrist": True
        }
        assert (
            client.get("/api/session/frame", params={"kind": "overhead"}).status_code
            == 404
        )


def test_dashboard_events_project_runtime_usage_timeline_and_frames(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.emit(RuntimeStatusEvent("model", "ready"))
    state.emit(UsageEvent(inp=3, out=4, tool_calls=1))
    state.emit(TranscriptEvent({"type": "assistant", "text": "working"}))
    state.begin_planner_session()
    state.emit(UsageEvent(inp=2, out=1, tool_calls=2))
    env_state = EnvState(tmp_path / "env")
    with env_state.record_step(
        state={"phase": 1},
        terminated=True,
        command={"action": "move_to", "arm": "left"},
        result={
            "position": np.asarray([1.0, 2.0, 3.0]),
            "path": Path("artifact.json"),
        },
        elapsed_s=0.5,
    ):
        env_state.save("camera.png", np.zeros((2, 2, 3), dtype=np.uint8))
    record = env_state.latest_record()
    assert record is not None
    state.emit(StepRecordEvent(record, env_state))

    detail = state.session_detail()
    assert detail["usage"] == {"in": 5, "out": 5, "tool_calls": 3}
    assert detail["runtime"]["model"] == {"status": "ready", "error": None}
    assert detail["timeline"] == [
        {
            "step": 0,
            "action": "move_to",
            "args": {"arm": "left"},
            "result": {"position": [1.0, 2.0, 3.0], "path": "artifact.json"},
            "elapsed_s": 0.5,
            "terminated": True,
            "truncated": False,
            "has_action_video": False,
        }
    ]
    assert state.events_since(0) == [{"type": "assistant", "text": "working"}]
    assert state.frame("camera") == env_state.load_bytes("camera.png")
    assert state.frame("unknown") is None
    with pytest.raises(ValueError, match="unknown runtime component"):
        state.emit(RuntimeStatusEvent("missing", "ready"))
    with pytest.raises(ValueError, match="unknown runtime status"):
        state.emit(RuntimeStatusEvent("model", "unknown"))


def test_dashboard_step_events_offset_new_traces_and_resolve_action_video(
    tmp_path: Path,
) -> None:
    state = _ready_state(tmp_path / "dashboard")
    _claim_started_task(state)

    first_env = EnvState(tmp_path / "first")
    with first_env.record_step(
        state={"phase": 1},
        command={"action": "move_to", "arm": "left"},
        result={"position": np.asarray([1, 2, 3])},
        elapsed_s=0.25,
    ):
        first_env.save("camera.png", np.zeros((2, 2, 3), dtype=np.uint8))
        first_env.save("action.mp4", b"first-video")
    first_record = first_env.latest_record()
    assert first_record is not None
    state.emit(StepRecordEvent(first_record, first_env))

    second_env = EnvState(tmp_path / "second")
    with second_env.record_step(
        state={"phase": 2},
        terminated=True,
        command={"action": "release", "arm": "right"},
        result={"released": True},
        elapsed_s=0.5,
    ):
        second_env.save("camera.png", np.ones((2, 2, 3), dtype=np.uint8))
    second_record = second_env.latest_record()
    assert second_record is not None
    state.emit(StepRecordEvent(second_record, second_env))

    detail = state.session_detail()
    assert [item["step"] for item in detail["timeline"]] == [0, 1]
    assert detail["timeline"][0]["result"] == {"position": [1, 2, 3]}
    assert detail["timeline"][1]["terminated"] is True
    assert state.frame("camera") == second_env.load_bytes("camera.png")
    assert state.action_video_path(0) == first_env.artifact_path("action.mp4", step=0)


@pytest.mark.parametrize("wrapped", [False, True])
def test_manual_primitive_blocks_resume_and_hands_off_result(tmp_path, wrapped):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    state.bind_toolkit(toolkit)
    state.set_planner_activity("idle", accepting_input=True)

    def execute(name, args):
        state.submit_input("continue")
        assert state.claim_next_pending_message() is None
        assert not state.snapshot()["primitives_available"]
        result = {
            "executed_steps": 150,
            "success": False,
            "stop_reason": "no_progress",
            "recoverable": True,
        }
        if wrapped:
            result = {"state": {}, "log": {"result": result}}
        return ToolResult(data=result)

    toolkit.execute_tool.side_effect = execute
    state.execute_primitive("move_to", {})
    message = state.claim_next_pending_message()
    assert "150" in message.text and "do not replay" in message.text
    assert '"stop_reason": "no_progress"' in message.text
    assert '"success": false' in message.text
    assert message.text.endswith("continue")
    # A model submission is reserved even before activity becomes busy.
    with pytest.raises(InteractionUnavailableError):
        state.execute_primitive("move_to", {})


def test_manual_result_does_not_resume_agent_without_user_message(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"error": "timeout"})
    state.bind_toolkit(toolkit)
    state.set_planner_activity("idle", accepting_input=True)
    state.execute_primitive("move_to", {})
    assert state.claim_next_pending_message() is None
    state.submit_input("inspect state")
    assert "timeout" in state.claim_next_pending_message().text


@pytest.mark.parametrize("initial_status", ["sending", "failed"])
def test_late_consumption_confirmation_stays_closed_and_rejects_old_task_ids(
    tmp_path, initial_status
):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.set_planner_activity("idle", accepting_input=True)
    consumed = state.submit_input("same text across tasks")
    state.claim_next_pending_message()
    if initial_status == "failed":
        state.mark_message_failed(consumed.message_id, "submission ACK lost")
    queued = state.submit_input("never consumed")
    state.claim_next_pending_message()
    state.seal_interaction()
    confirmed = state.reconcile_consumed_message(consumed.message_id)
    assert confirmed.text == "same text across tasks"
    assert state.reconcile_consumed_message(consumed.message_id) is None
    assert not state.reconcile_consumed_message("foreign-id")
    messages = state.snapshot()["interaction"]["messages"]
    assert [message["status"] for message in messages] == ["sent", "unsent"]
    assert state.planner_activity == "ended"
    state.complete_task(state="cancelled")
    _claim_started_task(state, "/rpent-task place 2")
    state.set_planner_activity("idle", accepting_input=True)
    current = state.submit_input("same text across tasks")
    state.claim_next_pending_message()
    assert not state.reconcile_consumed_message(consumed.message_id)
    assert not state.reconcile_consumed_message(queued.message_id)
    assert current.message_id not in {consumed.message_id, queued.message_id}
    assert state.snapshot()["interaction"]["messages"][0]["status"] == "sending"
    assert state.planner_activity == "idle"


def _confirm_manual_pause(state):
    state.set_planner_activity("busy", accepting_input=True)
    assert state.request_interrupt() == "accepted"
    assert state.claim_interrupt_request()
    state.complete_interrupt()
    state.set_planner_activity("idle")


@pytest.mark.parametrize("write_fails", [False, True])
def test_manual_resume_refreshes_observation_and_retains_records_until_consumed(
    tmp_path,
    write_fails,
):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 3})
    toolkit.refresh_observation.return_value = ToolResult(
        data={"state": "fresh"}, images=[b"png"]
    )
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    journal = state.video_path.parent / "manual_actions.jsonl"
    if write_fails:
        journal.mkdir(parents=True)
        state.execute_primitive("move_to", {})
        journal.rmdir()
        assert state.snapshot()["interaction"]["last_error"] is None
        assert "manual_actions.jsonl" in state.events_since(0)[-1]["text"]
    state.execute_primitive("move_to", {})
    toolkit.execute_tool.assert_called_with("move_to", {})
    assert '"source": "dashboard"' in journal.read_text()
    state.submit_input("continue")
    message = state.claim_next_pending_message()
    assert message.observation.images == [b"png"]
    assert message.source == "dashboard_continuation"
    assert message.operator_text == message.as_dict()["text"] == "continue"
    assert "observation" not in message.as_dict()
    assert "operator_text" not in message.as_dict()
    state.withdraw_message(message.message_id)
    assert state.claim_message_withdrawals() == [message.message_id]
    state.complete_message_withdrawal(message.message_id, withdrawn=True)
    state.submit_input("try again")
    retry = state.claim_next_pending_message()
    assert '"executed_steps": 3' in retry.text
    assert toolkit.refresh_observation.call_count == 2
    toolkit.get_env_state.assert_not_called()
    state.mark_message_sent(retry.message_id)
    state.submit_input("next")
    assert state.claim_next_pending_message().observation is None


def test_api_interrupt_retains_an_unconsumed_manual_action_for_the_next_message(
    tmp_path,
):
    from fastapi.testclient import TestClient

    from rpent.dashboard.planner_control import PlannerInteractionControl
    from rpent.dashboard.server import DashboardServer
    from rpent.planner.api_loop import _Session

    state = _ready_state(tmp_path)
    task = _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 73})
    toolkit.exploration_continuation.return_value = None
    state.bind_toolkit(toolkit)
    driver = _Session(MagicMock(), "dashboard-test", interactive=True)
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=toolkit.cancel_active_and_wait,
        resume_calls=toolkit.resume_calls,
        emit_user=lambda text: None,
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        submit_while_busy=True,
    )
    driver.control = control

    async def run(client):
        await control.start()
        await control.complete(driver)
        assert (
            client.post(
                "/api/session/primitive",
                json={"name": "move_to", "arguments": {}, "generation": task.number},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/session/messages", json={"text": "first continuation"}
            ).status_code
            == 202
        )
        await control._process(driver)
        assert driver.inbox.qsize() == 1
        assert (
            client.post(
                "/api/session/interrupt", json={"generation": task.number}
            ).status_code
            == 202
        )
        await control._process(driver)
        assert driver.inbox.empty()
        assert state.snapshot()["interaction"]["messages"][0]["status"] == "unsent"
        assert (
            client.post(
                "/api/session/messages", json={"text": "second continuation"}
            ).status_code
            == 202
        )
        await control._process(driver)
        second = driver.inbox.get_nowait()
        assert '"executed_steps": 73' in second.text

    with TestClient(DashboardServer(state=state)._app) as client:
        asyncio.run(run(client))


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("outcome", ["sent", "failed", "withdrawn"])
def test_successive_messages_share_only_unconfirmed_manual_actions(
    tmp_path, refresh, outcome
):
    import gc
    import weakref

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=refresh, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 7})
    toolkit.refresh_observation.side_effect = lambda: ToolResult(
        data={"view": "updated"}, images=[b"current camera frame"]
    )
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    first = state.submit_input("first")
    state.submit_input("second")
    outgoing = state.claim_next_pending_message()
    assert '"executed_steps": 7' in outgoing.text
    if refresh:
        assert outgoing.observation.images == [b"current camera frame"]
        previous_frame = weakref.ref(outgoing.observation)
    assert state.claim_next_pending_message() is None
    if outcome == "sent":
        state.mark_message_sent(first.message_id)
    elif outcome == "failed":
        state.mark_message_failed(first.message_id, "request refused")
    else:
        state.withdraw_message(first.message_id)
        state.complete_message_withdrawal(first.message_id, withdrawn=True)
    del outgoing
    if refresh:
        gc.collect()
        assert previous_frame() is None
    second = state.claim_next_pending_message()
    assert ('"executed_steps": 7' in second.text) is (outcome != "sent")


@pytest.mark.parametrize("refresh", [False, True])
def test_late_consumption_confirms_only_actions_attached_to_that_message(
    tmp_path, refresh
):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=refresh, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.side_effect = [
        ToolResult(data={"executed_steps": n}) for n in (7, 13)
    ]
    toolkit.refresh_observation.return_value = ToolResult(data={"view": "updated"})
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    first = state.submit_input("first")
    assert '"executed_steps": 7' in state.claim_next_pending_message().text
    state.mark_message_failed(first.message_id, "missing submit acknowledgement")
    state.execute_primitive("move_to", {})
    assert state.reconcile_consumed_message(first.message_id)
    assert state.reconcile_consumed_message(first.message_id) is None
    _confirm_manual_pause(state)
    state.submit_input("continue")
    following = state.claim_next_pending_message()
    assert '"executed_steps": 7' not in following.text
    assert '"executed_steps": 13' in following.text


def test_new_planner_session_hands_off_only_undelivered_actions(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    assert state.begin_planner_session() == []
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.side_effect = [
        ToolResult(data={"executed_steps": n}) for n in (7, 13)
    ]
    state.bind_toolkit(toolkit)
    state.configure_planner_control(
        refresh_manual_observations=False, withdraw_queued=True
    )
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    delivered = state.submit_input("delivered")
    state.claim_next_pending_message()
    state.mark_message_sent(delivered.message_id)
    state.execute_primitive("move_to", {})
    old = state.submit_input("discard this instruction")
    state.claim_next_pending_message()
    state.withdraw_message(old.message_id)
    state.unbind_toolkit(toolkit)

    actions = state.begin_planner_session()
    assert len(actions) == 1 and '"executed_steps": 13' in actions[0]
    assert state.claim_message_withdrawals() == []
    assert state.reconcile_consumed_message(old.message_id) is None
    assert state.snapshot()["interaction"]["messages"][-1]["status"] == "unsent"
    fresh = MagicMock(spec=Toolkit)
    state.bind_toolkit(fresh)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    _confirm_manual_pause(state)
    assert state.snapshot()["primitives_available"]
    state.submit_input("inspect the fresh scene")
    message = state.claim_next_pending_message()
    assert message.text == "inspect the fresh scene"
    assert message.observation is None
    fresh.refresh_observation.assert_not_called()
    assert state.begin_planner_session() == []


def test_failed_refresh_preserves_manual_history_for_an_explicit_retry(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 4})
    toolkit.refresh_observation.side_effect = [
        RuntimeError("camera offline"),
        ToolResult(data={"state": "fresh"}),
    ]
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    state.submit_input("continue")
    assert state.claim_next_pending_message() is None
    snapshot = state.snapshot()["interaction"]
    assert snapshot["messages"][-1]["status"] == "failed"
    assert "camera offline" in snapshot["messages"][-1]["error"]
    assert state.claim_next_pending_message() is None
    retry = state.submit_input("resume with a fresh observation")
    message = state.claim_next_pending_message()
    assert message.message_id == retry.message_id
    assert '"executed_steps": 4' in message.text

    state.reconcile_consumed_message(retry.message_id)
    interaction = state.snapshot()["interaction"]
    assert interaction["last_error"] is None
    assert "camera offline" in interaction["messages"][0]["error"]


@pytest.mark.parametrize("consume_first", [False, True])
def test_withdrawal_losing_consumption_race_preserves_sent_status(
    tmp_path, consume_first
):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    state.set_planner_activity("busy", accepting_input=True)
    state.submit_input("steer")
    message = state.claim_next_pending_message()
    state.withdraw_message(message.message_id)
    if consume_first:
        state.reconcile_consumed_message(message.message_id)
    state.complete_message_withdrawal(message.message_id, withdrawn=False)
    if not consume_first:
        assert state.snapshot()["interaction"]["messages"][-1]["error"] is None
        state.reconcile_consumed_message(message.message_id)
    observed = state.snapshot()["interaction"]["messages"][-1]
    assert observed["status"] == "sent"
    assert "consumed" in observed["error"]


def test_submit_failure_clears_withdrawal_and_retains_the_original_error(tmp_path):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    state.set_planner_activity("busy", accepting_input=True)
    message = state.submit_input("steer")

    class Driver:
        async def submit(self, queued):
            state.withdraw_message(queued.message_id)
            raise RuntimeError("runtime refused input")

    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=lambda text: pytest.fail(text),
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        submit_while_busy=True,
    )
    asyncio.run(control._process(Driver()))
    control.message_discarded(message.message_id)
    control.message_discarded(message.message_id)
    state.mark_message_failed(message.message_id, "duplicate error")
    assert state.claim_message_withdrawals() == []
    state.complete_message_withdrawal(message.message_id, withdrawn=False)
    observed = state.snapshot()["interaction"]["messages"][-1]
    assert observed["status"] == "failed"
    assert observed["error"] == "RuntimeError: runtime refused input"
    assert not observed.get("withdrawal_requested")


def test_consumption_evidence_survives_a_later_submit_failure(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.set_planner_activity("idle", accepting_input=True)
    message = state.submit_input("consume before acknowledgement")
    state.claim_next_pending_message()
    assert state.reconcile_consumed_message(message.message_id)
    state.mark_message_failed(message.message_id, "submission ACK lost")
    observed = state.snapshot()["interaction"]["messages"][-1]
    assert observed["status"] == "sent"
    assert observed.get("error") is None


def test_fatal_session_stays_sealed_after_task_completion_and_late_start(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.bind_toolkit(MagicMock(spec=Toolkit))
    state.set_planner_activity("idle", accepting_input=True)
    state.request_task({"mode": "place", "seed": 2})
    state.fail_session("toolkit drain failed")
    state.complete_task(state="succeeded")
    state.shared_services_ready()
    state.emit(RunStartedEvent())
    state.fail_session("later cleanup error")
    snapshot = state.snapshot()
    assert snapshot["session_state"] == "fatal"
    assert snapshot["state"] == "failed"
    assert snapshot["error"] == "toolkit drain failed"
    assert snapshot["pending_task"] is None
    assert not snapshot["primitives_available"]
    assert state.wait_for_task(timeout=0) is None
    with pytest.raises(InteractionUnavailableError, match="fatal"):
        state.begin_planner_session()
    with pytest.raises(InteractionUnavailableError, match="fatal"):
        state.request_task({"mode": "pick", "seed": 3})


def test_explore_continuation_queues_at_idle_and_interrupt_pauses(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.begin_planner_session()
    state.set_planner_activity("idle", accepting_input=True)
    from types import SimpleNamespace

    toolkit = SimpleNamespace(
        exploration_continuation=lambda **kwargs: "read current state and continue"
    )
    state.bind_toolkit(toolkit)
    state.continue_exploration()
    message = state.claim_next_pending_message()
    assert message.text == "read current state and continue"
    state.mark_message_sent(message.message_id)
    state.request_interrupt()  # idle Esc also suppresses automatic restart
    state.continue_exploration()
    assert state.claim_next_pending_message() is None
    state.continue_exploration(explicit=True)
    assert state.claim_next_pending_message() is not None


def test_exploration_continuation_keeps_manual_details_out_of_dashboard_messages(
    tmp_path,
):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.dashboard_spec = {
        **state.dashboard_spec,
        "operator_commands": {"/continue": None},
    }
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 7})
    toolkit.exploration_continuation.return_value = "Inspect the current scene."
    state.bind_toolkit(toolkit)
    state.set_planner_activity("idle", accepting_input=True)
    state.execute_primitive("move_to", {})
    state.submit_input("/continue")

    shown = []
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=shown.append,
        emit_initial_user=lambda: None,
    )

    submitted = []

    class Driver:
        async def submit(self, message):
            submitted.append(message)
            return 1

    asyncio.run(control._process(Driver()))
    (message,) = submitted
    assert message.source == "exploration_continuation"
    assert '"executed_steps": 7' in message.text
    assert (
        state.snapshot()["interaction"]["messages"][-1]["text"]
        == "Inspect the current scene."
    )
    assert shown == ["Inspect the current scene."]


def test_explore_continuation_does_not_queue_when_busy_or_rule_blocks(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.begin_planner_session()
    state.set_planner_activity("busy", accepting_input=True)
    from types import SimpleNamespace

    calls = []
    state.bind_toolkit(
        SimpleNamespace(exploration_continuation=lambda: calls.append(1))
    )
    state.continue_exploration()
    assert calls == []
    state.set_planner_activity("idle")
    state.continue_exploration()
    assert calls == [1]
    assert state.claim_next_pending_message() is None


def test_interrupt_during_rule_read_prevents_automatic_resubmit(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.begin_planner_session()
    state.set_planner_activity("idle", accepting_input=True)
    from types import SimpleNamespace

    def check():
        state.request_interrupt()
        return "continue"

    state.bind_toolkit(SimpleNamespace(exploration_continuation=check))
    state.continue_exploration()
    assert state.claim_next_pending_message() is None


def test_interrupt_withdraws_unsent_automatic_continuation(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.begin_planner_session()
    state.set_planner_activity("idle", accepting_input=True)
    from types import SimpleNamespace

    state.bind_toolkit(SimpleNamespace(exploration_continuation=lambda: "continue"))
    state.continue_exploration()
    state.request_interrupt()
    assert state.claim_next_pending_message() is None


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("fault", ["execution", "delivery", "exception", "serialized"])
def test_uncertain_manual_action_seals_task_and_session(tmp_path, refresh, fault):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=refresh, withdraw_queued=refresh
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    result = ToolResult(
        data={"error": "encoding failed", "code": "tool_result_serialization_failed"}
        if fault == "serialized"
        else {},
        execution_uncertain=fault == "execution",
    )
    if fault == "delivery":
        result = MagicMock(spec=ToolResult, execution_uncertain=False)
        result.to_dict.side_effect = ValueError("result encoding failed")
    if fault == "exception":
        toolkit.execute_tool.side_effect = RuntimeError("execution outcome unavailable")
    else:
        toolkit.execute_tool.return_value = result
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)

    if fault == "execution":
        from fastapi.testclient import TestClient

        from rpent.dashboard.server import DashboardServer

        with TestClient(DashboardServer(state=state)._app) as client:
            response = client.post(
                "/api/session/primitive", json={"name": "move_to", "arguments": {}}
            )
        assert response.status_code == 422
        assert "uncertain" in response.json()["error"]
    elif fault == "serialized":
        assert state.execute_primitive("move_to", {}) is result
    else:
        with pytest.raises((RuntimeError, ValueError)):
            state.execute_primitive("move_to", {})
    state.complete_task(state="succeeded")
    assert state.session_state == "fatal"
    assert state.planner_activity == "ended"
    assert not state.snapshot()["primitives_available"]
    with pytest.raises(InteractionUnavailableError):
        state.request_task({"mode": "place", "seed": 2})


@pytest.mark.parametrize("next_task_claimed", [False, True])
def test_uncertain_manual_result_during_teardown_stays_with_its_task(
    tmp_path, next_task_claimed
):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=False
    )
    previous_log = state.video_path.parent / "manual_actions.jsonl"
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    entered, detached = Event(), Event()

    def act(name, arguments):
        entered.set()
        assert detached.wait(5)
        return ToolResult(execution_uncertain=True)

    toolkit.execute_tool.side_effect = act
    toolkit.cancel_active_and_wait.side_effect = detached.set
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    version, before = state.wait_for_snapshot(-1, timeout=0)
    assert not before["interaction"]["interrupt_available"]
    with ThreadPoolExecutor() as pool:
        action = pool.submit(state.execute_primitive, "move_to", {})
        assert entered.wait(5)
        _, active = state.wait_for_snapshot(version, timeout=0)
        assert active["interaction"]["interrupt_available"]
        state.request_task({"mode": "place", "seed": 2})
        if next_task_claimed:
            assert state.wait_for_task(timeout=0) is not None
        state.unbind_toolkit(toolkit)
        assert action.result().execution_uncertain

    assert json.loads(previous_log.read_text())["execution_certain"] is False
    if next_task_claimed:
        assert state.session_state == "task_starting"
        assert not (state.video_path.parent / "manual_actions.jsonl").exists()
    else:
        state.complete_task(state="succeeded")
        assert state.session_state == "fatal"
        assert state.wait_for_task(timeout=0) is None


def test_slow_manual_journal_allows_status_reads_but_unbind_waits(
    tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Event

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=False
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(execution_uncertain=True)
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)

    journal = state.video_path.parent / "manual_actions.jsonl"
    opened, release, draining = Event(), Event(), Event()
    original_open = Path.open

    def slow_open(path, *args, **kwargs):
        if path == journal:
            opened.set()
            assert release.wait(10)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", slow_open)
    toolkit.cancel_active_and_wait.side_effect = draining.set
    with ThreadPoolExecutor(max_workers=3) as pool:
        action = pool.submit(state.execute_primitive, "move_to", {})
        try:
            assert opened.wait(5)
            assert pool.submit(lambda: state.session_state).result(timeout=2) == "fatal"
            unbind = pool.submit(state.unbind_toolkit, toolkit)
            assert draining.wait(2)
            assert not unbind.done()
        finally:
            release.set()
        assert action.result(timeout=5).execution_uncertain
        unbind.result(timeout=5)
    assert journal.is_file()


def test_uncertain_refresh_cannot_be_retried_or_replaced(tmp_path):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 1})
    toolkit.refresh_observation.return_value = ToolResult(
        data={}, execution_uncertain=True
    )
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    state.submit_input("continue")

    assert state.claim_next_pending_message() is None
    assert state.session_state == "fatal"
    assert state.planner_activity == "ended"
    assert state.claim_next_pending_message() is None
    toolkit.refresh_observation.assert_called_once_with()


@pytest.mark.parametrize(
    "command",
    ["interrupt", "replace", "shutdown", "cancel", "withdraw", "detach", "seal"],
)
@pytest.mark.parametrize("refresh_fails", [False, True])
def test_control_drains_blocked_refresh_without_submitting_input(
    tmp_path, command, refresh_fails
):
    import threading

    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=True
    )
    toolkit = MagicMock(spec=Toolkit)
    toolkit.list_tools.return_value = (move_to,)
    toolkit.execute_tool.return_value = ToolResult(data={"executed_steps": 1})
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def refresh():
        entered.set()
        try:
            assert release.wait(2), "controller never cancelled the blocked refresh"
            if refresh_fails:
                raise RuntimeError("observation cancelled")
            return ToolResult(data={"state": "fresh"})
        finally:
            exited.set()

    def cancel():
        calls.append("cancel")
        release.set()

    class Driver:
        async def submit(self, message):
            calls.append("submit")
            return 1

        async def interrupt(self):
            assert exited.is_set()
            calls.append("interrupt")
            return 0

    toolkit.refresh_observation.side_effect = refresh
    toolkit.cancel_active_and_wait.side_effect = cancel
    state.bind_toolkit(toolkit)
    _confirm_manual_pause(state)
    state.execute_primitive("move_to", {})
    message = state.submit_input("continue")
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=cancel,
        resume_calls=lambda: None,
        emit_user=lambda text: calls.append("user"),
        emit_initial_user=lambda: None,
        refresh_manual_observations=True,
    )

    async def scenario():
        driver = Driver()
        version, before = state.wait_for_snapshot(-1, timeout=0)
        assert not before["interaction"]["interrupt_available"]
        completion = asyncio.create_task(control._process(driver))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            _, active = state.wait_for_snapshot(version, timeout=0)
            assert active["interaction"]["interrupt_available"]
            if command == "interrupt":
                assert state.request_interrupt() == "accepted"
            elif command == "replace":
                state.request_task({"mode": "place", "seed": 2})
            elif command == "shutdown":
                state.request_shutdown()
            elif command == "detach":
                await asyncio.to_thread(state.unbind_toolkit, toolkit)
            elif command == "seal":
                control.end()
            elif command == "cancel":
                control.end()
                completion.cancel()
            else:
                state.withdraw_message(message.message_id)
                release.set()
            if command == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(completion, 1)
            else:
                await asyncio.wait_for(completion, 1)
            assert exited.is_set()
            await control._process(driver)
        finally:
            release.set()
            if not completion.done():
                await completion

    asyncio.run(scenario())
    assert "submit" not in calls and "user" not in calls
    assert ("cancel" in calls) is (command != "withdraw")
    interaction = state.snapshot()["interaction"]
    message = interaction["messages"][-1]
    assert message["status"] == ("withdrawn" if command == "withdraw" else "unsent")
    assert message["error"] is None
    assert interaction["last_error"] is None
    toolkit.execute_tool.assert_called_once_with("move_to", {})


@pytest.mark.parametrize(
    "command", ["/done", "/continue", "/success", "/failure", "/abort"]
)
@pytest.mark.parametrize("exploration", [False, True])
def test_fatal_session_refuses_operator_replies(tmp_path, command, exploration):
    state = _ready_state(tmp_path)
    task = _claim_started_task(state)
    toolkit = MagicMock(spec=[*dir(Toolkit), "request_direct_verdict"])
    state.bind_toolkit(toolkit)
    state.operator = MagicMock()
    state.operator.snapshot.return_value = {
        "id": "pending",
        "kind": "reset" if command in ("/done", "/abort") else "verdict",
    }
    state.operator_exploration = exploration
    state.fail_session("cleanup failed")
    with pytest.raises(InteractionUnavailableError, match="fatal"):
        state.submit_input(
            command,
            operator_context={"generation": task.number, "request_id": "pending"},
        )
    state.operator.reply.assert_not_called()
    toolkit.request_direct_verdict.assert_not_called()


@pytest.mark.parametrize("stop", ["before_submit", "during_submit", "withdrawn"])
def test_stopped_message_is_never_submitted_or_failed_again(tmp_path, stop):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=lambda text: pytest.fail(text),
        emit_initial_user=lambda: None,
    )
    calls = []

    class Driver:
        async def submit(self, message):
            calls.append(message.message_id)
            if stop == "during_submit":
                control.end()
            else:
                assert state.withdraw_message(message.message_id).withdrawal_requested
                state.complete_message_withdrawal(message.message_id, withdrawn=True)
            raise RuntimeError("driver closed")

    async def run():
        state.configure_planner_control(
            refresh_manual_observations=False, withdraw_queued=True
        )
        state.set_planner_activity("idle", accepting_input=True)
        message = state.submit_input("do not replay me")
        if stop == "before_submit":
            claim = control._claim_message

            async def claim_then_stop():
                result = await claim()
                control.end()
                return result

            control._claim_message = claim_then_stop
        await control._process(Driver())
        assert calls == ([] if stop == "before_submit" else [message.message_id])

    asyncio.run(run())
    interaction = state.snapshot()["interaction"]
    assert interaction["messages"][0]["status"] == (
        "withdrawn" if stop == "withdrawn" else "unsent"
    )
    assert interaction["last_error"] is None


def test_manual_controls_require_confirmed_pause_when_a_driver_needs_fresh_views(
    tmp_path,
):
    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.configure_planner_control(
        refresh_manual_observations=True, withdraw_queued=False
    )
    state.bind_toolkit(MagicMock(spec=Toolkit))
    state.set_planner_activity("idle", accepting_input=True)
    assert not state.snapshot()["primitives_available"]
    assert state.request_interrupt() == "accepted"
    assert state.claim_interrupt_request()
    state.complete_interrupt("pause was refused")
    assert not state.snapshot()["primitives_available"]
    _confirm_manual_pause(state)
    assert state.snapshot()["primitives_available"]
    state.set_planner_activity("busy")
    state.set_planner_activity("idle")
    assert not state.snapshot()["primitives_available"]


def test_old_browser_controls_cannot_act_on_a_new_task(tmp_path):
    state = _ready_state(tmp_path)
    state.dashboard_spec = {
        **state.dashboard_spec,
        "operator_commands": {"/continue": None},
    }
    _claim_started_task(state)
    old_generation = state.snapshot()["task_generation"]
    state.complete_task(state="succeeded")
    _claim_started_task(state, "/rpent-task place 2")
    state.set_planner_activity("busy", accepting_input=True)
    with pytest.raises(InteractionUnavailableError, match="active task changed"):
        state.submit_input(
            "old message", operator_context={"generation": old_generation}
        )
    with pytest.raises(InteractionUnavailableError, match="active task changed"):
        state.request_interrupt(generation=old_generation)
    with pytest.raises(InteractionUnavailableError, match="active task changed"):
        state.execute_primitive("move_to", {}, generation=old_generation)
    assert not state.snapshot()["interaction"]["messages"]
    assert not state.snapshot()["interaction"]["interrupt_requested"]

    toolkit = MagicMock(spec=Toolkit)
    toolkit.exploration_continuation.return_value = "Inspect the new task."
    state.bind_toolkit(toolkit)
    state.set_planner_activity("idle", accepting_input=True)

    with pytest.raises(InteractionUnavailableError, match="active task changed"):
        state.submit_input("/continue", operator_context={"generation": old_generation})
    toolkit.exploration_continuation.assert_not_called()
    assert not state.snapshot()["interaction"]["messages"]

    current = state.snapshot()["task_generation"]
    state.submit_input("/continue", operator_context={"generation": current})
    toolkit.exploration_continuation.assert_called_once_with(explicit=True)
    assert (
        state.snapshot()["interaction"]["messages"][0]["text"]
        == "Inspect the new task."
    )


@pytest.mark.parametrize(
    ("new_turn", "control_event", "expected_activity"),
    [
        (False, None, "busy"),
        (True, None, "idle"),
        (True, "end", "ended"),
        (True, "failed_interrupt", "busy"),
    ],
)
def test_withdrawal_accounts_only_for_the_turn_created_by_that_message(
    tmp_path, new_turn, control_event, expected_activity
):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    withdrawn = []

    class Driver:
        async def submit(self, message):
            return int(new_turn)

        async def interrupt(self):
            raise RuntimeError("backend is still running")

    async def scenario():
        async def withdraw(message_id):
            withdrawn.append(message_id)
            if control_event == "end":
                control.end()
            return True

        control = PlannerInteractionControl(
            interaction=state,
            cancel_active_and_wait=lambda: None,
            resume_calls=lambda: None,
            emit_user=lambda text: pytest.fail(text),
            emit_initial_user=lambda: None,
            defer_message_ack=True,
            submit_while_busy=True,
            withdraw=withdraw,
            queue_until_complete=control_event == "failed_interrupt",
        )
        driver = Driver()
        await control.start()
        if new_turn:
            await control.complete(driver)
        message = state.submit_input("wait for the next decision")
        await control._process(driver)
        if control_event == "failed_interrupt":
            assert state.request_interrupt() == "accepted"
            await control._process(driver)
            await control.complete(driver)
        assert state.withdraw_message(message.message_id).withdrawal_requested
        await control._process(driver)
        assert withdrawn == [message.message_id]
        assert state.planner_activity == expected_activity
        assert state.snapshot()["interaction"]["messages"][0]["status"] == (
            "unsent" if control_event == "end" else "withdrawn"
        )
        control.end()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "receipt",
    [
        "before_error",
        "after_error",
        "discard_before_error",
        "rejected",
        "before_success",
    ],
)
def test_serial_turn_accounts_for_consumption_once_across_submit_and_interrupt(
    tmp_path, receipt
):
    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    submitted, shown = [], []
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=shown.append,
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        queue_until_complete=True,
        submit_while_busy=receipt != "after_error",
    )

    class Driver:
        async def submit(self, message):
            submitted.append(message.text)
            if message.text == "first":
                if receipt == "discard_before_error":
                    control.message_discarded(message.message_id)
                if receipt in {"before_error", "before_success"}:
                    control.message_started(message.message_id, message.text)
                if receipt != "before_success":
                    raise OSError("submit failed")
            return 1

        async def interrupt(self):
            return 0  # The active turn reports completion separately.

    async def scenario():
        driver = Driver()
        await control.start()
        first = state.submit_input("first")
        if receipt.startswith("before_"):
            state.submit_input("second")
        await control.complete(driver)
        assert submitted == ["first"]
        if not receipt.startswith("before_"):
            state.submit_input("second")
        if receipt == "rejected":
            control.message_discarded(first.message_id)
        else:
            control.message_started(first.message_id, first.text)
            control.message_started(first.message_id, first.text)
            control.message_discarded(first.message_id)
            await control._process(driver)
            assert submitted == ["first"]
            assert state.request_interrupt() == "accepted"
            await control._process(driver)
            assert state.planner_activity == "busy"
            assert submitted == ["first"]
            await control.complete(driver)
        await control._process(driver)
        assert submitted == ["first", "second"]
        assert shown == ([] if receipt == "rejected" else ["first"])
        await control.complete(driver)
        await control.complete(driver)
        assert state.planner_activity == "idle"
        control.end()
        await control.complete(driver)
        assert state.planner_activity == "ended"
        assert submitted == ["first", "second"]

    asyncio.run(scenario())


@pytest.mark.parametrize("serial", [True, False])
@pytest.mark.parametrize(
    "retired_by", ["none", "complete", "interrupt", "start_during_interrupt"]
)
def test_consumption_after_discard_preserves_the_actual_turn_boundary(
    tmp_path, retired_by, serial
):
    from unittest.mock import AsyncMock

    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.exploration_continuation.return_value = None
    state.bind_toolkit(toolkit)
    shown = []
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=shown.append,
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        queue_until_complete=serial,
        submit_while_busy=not serial,
        refresh_manual_observations=True,
    )
    driver = AsyncMock()
    driver.submit.return_value = 1

    async def scenario():
        await control.start()
        first = state.submit_input("first")
        await control.complete(driver)
        control.message_discarded(first.message_id)
        if retired_by in {"interrupt", "start_during_interrupt"}:

            async def interrupt():
                if retired_by == "start_during_interrupt":
                    control.message_started(first.message_id, first.text)
                return 1  # This turn will not emit another completion.

            driver.interrupt.side_effect = interrupt
            assert state.request_interrupt() == "accepted"
            await control._process(driver)
            assert state.snapshot()["primitives_available"]
        elif retired_by == "complete":
            await control.complete(driver)
        control.message_started(first.message_id, first.text)
        control.message_started(first.message_id, first.text)
        assert shown == ["first"]
        assert state.planner_activity == ("busy" if retired_by == "none" else "idle")
        if retired_by in {"interrupt", "start_during_interrupt"}:
            assert state.snapshot()["primitives_available"]
        state.submit_input("next")
        await control._process(driver)
        if retired_by == "none" and serial:
            assert driver.submit.await_count == 1
            await control.complete(driver)
        assert driver.submit.await_count == 2

    asyncio.run(scenario())


@pytest.fixture
def nonserial_control(tmp_path):
    from unittest.mock import AsyncMock

    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    toolkit = MagicMock(spec=Toolkit)
    toolkit.exploration_continuation.return_value = None
    state.bind_toolkit(toolkit)
    shown = []
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=shown.append,
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        submit_while_busy=True,
        refresh_manual_observations=True,
    )
    driver = AsyncMock()
    driver.interrupt.return_value = 0
    return state, control, driver, shown


@pytest.mark.parametrize("started_during_submit", [False, True])
def test_nonserial_new_turn_stays_busy_until_both_requests_complete(
    nonserial_control, started_during_submit
):
    state, control, driver, shown = nonserial_control

    async def submit(message):
        if message.text == "first":
            if started_during_submit:
                control.message_started(message.message_id, message.text)
            raise OSError("missing submit response")
        return 1

    driver.submit.side_effect = submit

    async def scenario():
        await control.start()
        await control.complete(driver)
        first = state.submit_input("first")
        await control._process(driver)
        control.message_started(first.message_id, first.text)
        control.message_started(first.message_id, first.text)
        assert shown == ["first"]
        assert state.request_interrupt() == "accepted"
        await control._process(driver)
        assert state.planner_activity == "busy"
        assert not state.snapshot()["primitives_available"]
        state.submit_input("second")
        await control._process(driver)
        await control.complete(driver)
        assert state.planner_activity == "busy"
        await control.complete(driver)
        assert state.planner_activity == "idle"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "submitted_idle, next_turn",
    [
        pytest.param(False, "none", id="steering-after-original-turn-completes"),
        pytest.param(False, "running", id="steering-while-another-turn-runs"),
        pytest.param(True, "none", id="new-turn-after-its-own-completion"),
        pytest.param(True, "finished", id="new-turn-after-another-turn-completes"),
    ],
)
def test_late_receipt_counts_only_an_unfinished_new_turn(
    nonserial_control, submitted_idle, next_turn
):
    state, control, driver, shown = nonserial_control
    driver.submit.side_effect = [OSError("missing submit response"), 1]

    async def scenario():
        await control.start()
        if submitted_idle:
            await control.complete(driver)
        first = state.submit_input("first")
        await control._process(driver)
        if next_turn == "finished":
            state.submit_input("second")
            await control._process(driver)
        await control.complete(driver)
        if next_turn == "running":
            state.submit_input("second")
            await control._process(driver)
        control.message_started(first.message_id, first.text)
        control.message_started(first.message_id, first.text)
        assert shown == ["first"]
        if next_turn != "none":
            assert state.request_interrupt() == "accepted"
            await control._process(driver)
        assert state.planner_activity == ("idle" if next_turn == "none" else "busy")
        if next_turn != "none":
            await control.complete(driver)
        assert state.planner_activity == "idle"

    asyncio.run(scenario())


def test_late_receipt_preserves_an_already_accepted_turn(tmp_path):
    from unittest.mock import AsyncMock

    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=lambda text: None,
        emit_initial_user=lambda: None,
        defer_message_ack=True,
        queue_until_complete=True,
        submit_while_busy=True,
    )
    driver = AsyncMock()
    driver.submit.side_effect = [OSError("acknowledgement lost"), 1, 1]

    async def scenario():
        await control.start()
        first = state.submit_input("first")
        state.submit_input("second")
        await control.complete(driver)
        assert driver.submit.await_count == 2
        state.submit_input("third")
        control.message_started(first.message_id, first.text)
        await control.complete(driver)
        assert driver.submit.await_count == 2
        assert state.planner_activity == "busy"
        await control.complete(driver)
        assert [call.args[0].text for call in driver.submit.await_args_list] == [
            "first",
            "second",
            "third",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("queued_turns", [0, 2])
def test_manual_pause_survives_late_turn_completions(tmp_path, queued_turns):
    import asyncio
    from unittest.mock import AsyncMock

    from rpent.dashboard.planner_control import PlannerInteractionControl

    state = _ready_state(tmp_path)
    _claim_started_task(state)
    state.bind_toolkit(MagicMock(spec=Toolkit))
    control = PlannerInteractionControl(
        interaction=state,
        cancel_active_and_wait=lambda: None,
        resume_calls=lambda: None,
        emit_user=lambda text: None,
        emit_initial_user=lambda: None,
        refresh_manual_observations=True,
        submit_while_busy=True,
    )
    driver = AsyncMock()
    driver.interrupt.return_value = 0
    driver.submit.return_value = 1

    async def scenario():
        await control.start()
        for index in range(queued_turns):
            state.submit_input(f"follow-up {index}")
            await control._process(driver)
        assert state.request_interrupt() == "accepted"
        await control._process(driver)
        for _ in range(queued_turns):
            await control.complete(driver)
            assert state.planner_activity == "busy"
            assert not state.snapshot()["primitives_available"]
        await control.complete(driver)
        assert state.snapshot()["primitives_available"]
        state.submit_input("Continue the task")
        await control._process(driver)
        assert not state.snapshot()["primitives_available"]

    asyncio.run(scenario())
