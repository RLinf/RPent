# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.yam.primitives import YamPrimitives
from rpent.tools import tool


def test_operator_ready_and_verdict_are_required(toolkit_factory, receipt):
    toolkit = toolkit_factory()
    result = toolkit.execute_tool("reset", {})
    assert result.data["awaiting_operator"] and toolkit._session_attempt == 0
    receipt("ready")
    toolkit.execute_tool("reset", {})
    assert toolkit._session_attempt == 1
    pending = toolkit.execute_tool("finish", {"status": "success", "summary": "claim"})
    assert pending.data["awaiting_operator"] and not pending.data.get("_finish", False)
    assert not toolkit.solved()
    assert toolkit.exploration_continuation() is None
    assert toolkit.exploration_continuation(explicit=True)


@pytest.mark.parametrize(
    "event,mode,budget,attempt,finished,status",
    [
        ("success", "exploration", 2, 1, True, "success"),
        ("abort", "exploration", 2, 1, True, "failure"),
        ("failure", "exploration", 2, 1, False, "retry"),
        ("failure", "exploration", 2, 2, True, "failure"),
        ("failure", "exploration", 0, 1, True, "failure"),
        ("failure", "evaluation", 2, 1, True, "failure"),
    ],
)
@pytest.mark.parametrize("requested_status", ["success", "failure"])
def test_finish_respects_operator_verdict_and_attempt_budget(
    toolkit_factory,
    ready_client,
    receipt,
    event,
    mode,
    budget,
    attempt,
    finished,
    status,
    requested_status,
):
    toolkit = toolkit_factory(mode=mode)
    toolkit._attempts_per_session = budget
    toolkit._session_attempt = attempt
    receipt(event)
    result = toolkit.execute_tool(
        "finish", {"status": requested_status, "summary": "agent claim"}
    )
    assert (
        result.data.get("_finish", False) is finished
        and result.data["status"] == status
    )
    assert toolkit.solved() is (event == "success")
    if event != "success":
        assert toolkit.write_recipe("unverified") == ""


def test_pi05_executes_five_steps_per_chunk(ready_client, env):
    calls = []

    def predict(observation):
        calls.append(observation)
        return np.repeat(observation["states"][None, :], 30, axis=0)

    primitives = YamPrimitives(
        env=ready_client,
        model=SimpleNamespace(predict=predict),
        check_cancelled=lambda: None,
    )
    with pytest.raises(ValueError, match="use_length=5"):
        primitives.pi05_act(use_length=30)
    assert not calls and not env._runtime.commands
    result = primitives.pi05_act(chunks=2)
    assert result["completed"] and result["executed_steps"] == 10
    assert len(calls) == 2 and len(env._runtime.commands) == 10


@pytest.mark.parametrize(
    "prediction, message",
    [
        (np.zeros((5, 14)), "VLA shape"),
        (np.zeros((30, 13)), "VLA shape"),
        (np.zeros((1, 30, 14)), "VLA shape"),
        (np.full((30, 14), np.nan), "finite"),
        (np.full((30, 14), np.inf), "finite"),
    ],
)
def test_pi05_rejects_invalid_prediction_before_motion(
    ready_client, env, prediction, message
):
    primitives = YamPrimitives(
        env=ready_client,
        model=SimpleNamespace(predict=lambda observation: prediction),
        check_cancelled=lambda: None,
    )
    with pytest.raises(ValueError, match=message):
        primitives.pi05_act()
    assert not env._runtime.commands


def test_pi05_saturates_grippers_without_changing_model_output(ready_client, env):
    prediction = np.repeat(env._runtime.qpos[None, :], 30, axis=0)
    prediction[:, [6, 13]] = [-0.5, 1.5]
    primitives = YamPrimitives(
        env=ready_client,
        model=SimpleNamespace(predict=lambda observation: prediction),
        check_cancelled=lambda: None,
    )
    result = primitives.pi05_act()
    assert result["executed_steps"] == 5 and len(env._runtime.commands) == 5
    assert np.array_equal(np.asarray(env._runtime.commands)[:, [6, 13]], [[0, 1]] * 5)
    assert np.array_equal(prediction[:, [6, 13]], [[-0.5, 1.5]] * 30)


def test_stop_rpc_error_waits_for_active_tool_before_propagating(
    toolkit_factory, ready_client, monkeypatch
):
    toolkit = toolkit_factory()
    entered = threading.Event()
    release = threading.Event()
    stop_attempted = threading.Event()
    cancel_finished = threading.Event()

    @tool(readonly=True)
    def active_tool():
        entered.set()
        assert release.wait(5)
        toolkit.raise_if_cancelled()

    def failed_stop():
        stop_attempted.set()
        raise TimeoutError("stop RPC failed")

    def cancel():
        try:
            toolkit.cancel_active_and_wait()
        finally:
            cancel_finished.set()

    toolkit.add_tool(active_tool)
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(ready_client, "request_stop", failed_stop)
        active = pool.submit(toolkit.execute_tool, "active_tool", {})
        try:
            assert entered.wait(5)
            cancellation = pool.submit(cancel)
            assert stop_attempted.wait(5)
            assert not cancel_finished.wait(0.05)
        finally:
            release.set()
        with pytest.raises(TimeoutError, match="stop RPC failed"):
            cancellation.result(timeout=5)
        assert active.result(timeout=5).data["interrupted"] is True


def test_stale_receipt_not_reused_after_reset(ready_client, env, receipt):
    old = env._episode_id
    receipt("success")
    assert ready_client.read_control_state()[1]["episode_status"]["eval_success"]
    receipt("ready")
    ready_client.reset()
    receipt("success", episode_id=old)
    current = ready_client.read_control_state()[1]["episode_status"]
    assert current["episode_id"] != old and not current["eval_success"]
    receipt("abort")
    assert ready_client.read_control_state()[1]["episode_status"]["stop_requested"]


@pytest.mark.parametrize("pose_name", ["reset", "park_on_close"])
@pytest.mark.parametrize("new_stop", [False, True])
def test_configured_motion_checks_new_stop_before_next_command(
    env, monkeypatch, pose_name, new_stop
):
    env.observe()
    env._stop_requested.set()  # An existing latch permits operator reset/park.
    target = env._runtime.qpos.copy()
    target[0] += 0.01
    env.config[pose_name] = {
        "enabled": True,
        "left_qpos": target[:7].tolist(),
        "right_qpos": target[7:].tolist(),
        "duration_s": 1.0,
        "max_joint_delta": 0.01,
        "tolerance": 0.01,
        "timeout_s": 2.0,
    }

    def move_to_qpos(target, *, cancelled, **kwargs):
        for step in range(3):
            if cancelled():
                env._runtime.hold()
                raise RuntimeError("YAM move cancelled")
            env._runtime.command(target)
            if step == 0 and new_stop:
                env.request_stop()
        return env._runtime.hold()

    monkeypatch.setattr(env._runtime, "move_to_qpos", move_to_qpos, raising=False)
    operation = env.reset_to_configured_qpos if pose_name == "reset" else env.close
    if new_stop:
        with pytest.raises(RuntimeError, match="cancelled"):
            operation()
        assert len(env._runtime.commands) == 1
        assert "hold" in env._runtime.events and "close" not in env._runtime.events
        assert env.is_started() and env._stop_requested.is_set()
    else:
        operation()
        assert len(env._runtime.commands) == 3


@pytest.mark.parametrize("stop_stage", ["read_target", "after_park"])
def test_shutdown_keeps_output_after_late_stop(env, monkeypatch, stop_stage):
    env.observe()
    env.config["park_on_close"] = {"enabled": True}

    if stop_stage == "read_target":
        target = env._runtime.qpos
        env.config["park_on_close"].update(
            left_qpos=target[:7].tolist(),
            right_qpos=target[7:].tolist(),
            duration_s=1.0,
            max_joint_delta=0.01,
            tolerance=0.01,
            timeout_s=2.0,
        )
        reader = env._read_active_target_locked

        def read_target():
            result = reader()
            env._stop_generation = getattr(env, "_stop_generation", 0) + 1
            return result

        monkeypatch.setattr(env, "_read_active_target_locked", read_target)
        monkeypatch.setattr(
            env._runtime,
            "move_to_qpos",
            lambda target, **kwargs: env._runtime.hold(),
            raising=False,
        )
    else:
        monkeypatch.setattr(
            env, "_move_to_configured_qpos", lambda name, **kwargs: env.request_stop()
        )
    with pytest.raises(RuntimeError, match="cancelled"):
        env.close()
    assert env.is_started() and "close" not in env._runtime.events


@pytest.mark.parametrize(
    "result,included",
    [
        ({"success": False, "recoverable": True, "executed_steps": 2}, True),
        ({"success": False, "recoverable": True, "executed_steps": 0}, False),
        ({"error": "response lost"}, True),
        ({"error": "plan refused", "motion_refused": True}, False),
    ],
)
def test_recipe_keeps_issued_motion_unless_execution_was_refused(
    toolkit_factory, ready_client, receipt, monkeypatch, result, included
):
    toolkit = toolkit_factory()
    monkeypatch.setattr(
        toolkit._primitives,
        "move_to",
        lambda **kwargs: result,
    )
    toolkit.execute_tool("move_to", {"arm": "right", "xyz": [0, 0, 0]})
    receipt("success")
    toolkit.execute_tool("render", {})
    text = Path(toolkit.write_recipe("solved")).read_text()
    assert ('"action": "move_to"' in text) == included


def test_lento_rejects_autorepeat():
    from robots.yam.tasks import LENTO_KEY_CODES, lento_verdict

    events = [
        {"code": key, "value": value} for key in LENTO_KEY_CODES for value in (1, 0)
    ]
    assert lento_verdict(events)["outcome"] == "verified"
    events.insert(1, {"code": LENTO_KEY_CODES[0], "value": 2})
    assert lento_verdict(events)["outcome"] == "mismatch"


def test_keyboard_close_failure_still_stops_and_saves(
    toolkit_factory, ready_client, monkeypatch
):
    ready_client.server_meta["task_id"] = 4
    toolkit = toolkit_factory()
    toolkit._task._keyboard_fd = -1  # os.close raises EBADF
    stop, save = Mock(), Mock()
    monkeypatch.setattr(ready_client, "request_stop", stop)
    monkeypatch.setattr(toolkit, "_save_episode_video", save)
    toolkit.close()
    stop.assert_called_once()
    save.assert_called_once()
    assert toolkit._task._keyboard_fd is None


@pytest.mark.parametrize("view", ["left", "right"])
def test_wrist_segment_feedback(toolkit_factory, ready_client, view):
    context = Mock()
    segment = context.named_segmenter.return_value.segment
    segment.return_value = SimpleNamespace(found=True, mask=np.ones((2, 3), bool))
    toolkit = toolkit_factory(inference_context=context)
    args = {"view": view, "step": 0, "point": [2, 1]}
    invalid = toolkit.execute_tool("segment", args)
    assert invalid.is_error and not invalid.execution_uncertain
    segment.assert_not_called()
    result = toolkit.execute_tool("segment", {**args, "point": [1, 2]})
    segment.assert_called_once_with(
        toolkit.state.load_bytes(f"{view}_rgb.png"), point_xy=(2, 1)
    )
    assert result.data["valid_depth_pixels"] == 6
    world = toolkit.state.load(f"{view}_world_xyz.npy")
    np.testing.assert_allclose(result.data["xyz_median"], np.median(world, axis=(0, 1)))
    assert toolkit.state.exists(result.data["mask_artifact"])
    assert result.images == [toolkit.state.load_bytes(result.data["overlay_artifact"])]


@pytest.fixture
def sorting_toolkit(toolkit_factory, ready_client):
    ready_client.server_meta["task_id"] = 3
    observer = SimpleNamespace(
        url="http://localhost/v1", model_id="qwen", timeout_s=1, api_key=None
    )
    toolkit = toolkit_factory(inference_context=Mock(observer=observer))
    for _ in range(3):
        toolkit.execute_tool("set_gripper", {"arm": "right", "val": 0})
        toolkit.execute_tool("release", {"arm": "right"})
    return toolkit


def test_sort_reset_discards_pending_verdict(
    sorting_toolkit, client, receipt, monkeypatch, tmp_path
):
    def reset_during_request(_client, _request):
        receipt("ready")
        client.reset()
        return Mock(json=lambda: {"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr("httpx.Client.send", reset_during_request)
    manifest = tmp_path / "state" / "states.json"
    before = manifest.read_bytes()
    result = sorting_toolkit.execute_tool("verify_sorted_blocks", {})
    assert "episode changed" in result.data["error"]
    assert manifest.read_bytes() == before
    assert sorting_toolkit._task.result is None


def test_sort_verdict_uses_one_recorded_wrist_frame(
    sorting_toolkit, client, monkeypatch
):
    import base64
    import hashlib
    import json

    toolkit = sorting_toolkit
    observe = client.observe
    captures = []

    def changing_frame():
        observation, info = observe()
        wrist = observation["views"]["right"]["rgb"]
        wrist[:] = len(captures) + 1
        captures.append(wrist.copy())
        return observation, info

    monkeypatch.setattr(client, "observe", changing_frame)
    response = Mock()
    answer = (
        '<think>checking</think>\n```json\n{"pink":"IN","green":"IN","blue":"IN"}\n```'
    )
    response.json.return_value = {"choices": [{"message": {"content": answer}}]}
    send = Mock(return_value=response)
    monkeypatch.setattr("httpx.Client.send", send)
    emit = Mock()
    monkeypatch.setattr(toolkit, "_dashboard_events", SimpleNamespace(emit=emit))
    first = toolkit.execute_tool("verify_sorted_blocks", {})
    assert not first.is_error, first.data
    step = first.data["step"]
    verdict = first.data["demo_result"]
    assert verdict["outcome"] == "verified"
    assert len(captures) == 1 and verdict["step"] == step
    emit.assert_called_once()
    event = emit.call_args.args[0]
    assert event.record.step_idx == step
    assert event.record.result["demo_result"] == verdict
    wrist = event.env_state.load_bytes("right_rgb.png", step=step)
    content = json.loads(send.call_args.args[0].content)["messages"][0]["content"]
    sent = base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1])
    assert sent == wrist == first.images[-1]
    assert hashlib.sha256(wrist).hexdigest() == verdict["sha256"]

    later = toolkit.execute_tool("render", {})
    assert later.data["step"] > step and later.images[-1] != wrist
    emit.reset_mock()
    cached = toolkit.execute_tool("verify_sorted_blocks", {})
    assert cached.data["step"] == step and cached.data["demo_result"] == verdict
    assert cached.images == first.images
    assert len(captures) == 2
    send.assert_called_once()
    emit.assert_not_called()
