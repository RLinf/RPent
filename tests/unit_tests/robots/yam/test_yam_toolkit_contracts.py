# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.yam import tools
from robots.yam.primitives import YAM_PI05_MAX_CHUNKS_CAP, YamPrimitives
from rpent.session import EnvState
from rpent.tools import ToolResult, tool
from rpent.tools.exploration import AttemptBudget


def test_operator_ready_and_verdict_are_required(toolkit_factory, receipt):
    toolkit = toolkit_factory()
    result = toolkit.execute_tool("reset", {})
    assert (
        result.data["awaiting_operator"]
        and toolkit._attempt_budget.session_attempt == 0
    )
    receipt("ready")
    toolkit.execute_tool("reset", {})
    assert toolkit._attempt_budget.session_attempt == 1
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
    toolkit._attempt_budget = AttemptBudget(budget, initial_attempt=attempt)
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


def test_world_queries_use_the_requested_step_and_full_box_before_sampling(tmp_path):
    state = EnvState(tmp_path)
    world = np.full((4, 5, 3), 99.0)
    world[0, 1:4] = np.nan
    world[1:3, 1:4] = [
        [[1, 2, 3], [4, np.nan, 6], [3, 4, 5]],
        [[5, 6, 7], [8, 9, np.inf], [15, 16, 17]],
    ]
    with state.record_step(state={"step_idx": 0, "artifacts": {"top": {}}}) as step:
        state.save("top_world_xyz.npy", world, step=step)
    with state.record_step(state={"step_idx": 1, "artifacts": {"top": {}}}) as step:
        state.save("top_world_xyz.npy", np.full_like(world, 100), step=step)

    sample = tools.sample_world_xyz(state, view="top", pixels=[[1, 2]], step=0).data
    assert sample["frame"] == "left_base"
    assert sample["samples"][0]["valid_points"] == 4
    assert sample["samples"][0]["xyz"] == [4, 5, 6]
    box = tools.query_world_map(
        state, view="top", bbox=[1, 1, 3, 4], max_points=2, step=0
    ).data
    assert box["frame"] == "left_base" and box["step_idx"] == 0
    assert box["valid_points"] == 4 and box["returned_points"] == 2
    assert box["xyz_median"] == [4, 5, 6]
    assert box["points"] == [
        {"pixel": [1, 1], "xyz": [1, 2, 3]},
        {"pixel": [2, 3], "xyz": [15, 16, 17]},
    ]


def test_world_query_distinguishes_missing_view_from_missing_map(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={"step_idx": 0, "artifacts": {"top": {}}}):
        pass

    def error(view):
        return tools.sample_world_xyz(state, view=view, pixels=[[0, 0]]).data["error"]

    assert error("left")["message"] == "The requested view is unavailable."
    assert error("top")["message"] == "This view has no persisted world map."


def test_history_keeps_camera_order_and_only_skips_missing_files(toolkit_factory):
    state = toolkit_factory().state
    images = [
        state.load_bytes(f"{view}_rgb.png", step=0) for view in ("top", "left", "right")
    ]
    assert tools.view_env_state(state=state).images == images
    with state.record_step(state={}) as step:
        state.save("top_rgb.png", np.full((2, 3, 3), 42, dtype=np.uint8), step=step)
    state.prune_artifacts(("left_rgb.png",), step=step, keep_last=1)
    assert tools.view_env_state(state=state, step=0).images == [images[0], images[2]]
    state.artifact_path("left_rgb.png", step=0).mkdir()
    with pytest.raises(IsADirectoryError):
        tools.view_env_state(state=state, step=0)


def test_qpos_updates_preserve_commanded_targets_and_each_waypoint(ready_client, env):
    robot = YamPrimitives(env=ready_client, check_cancelled=lambda: None)
    initial = env._runtime.target.copy()
    # Measured joints can lag behind the controller's last accepted target.
    env._runtime.qpos[0] -= 0.01
    left = [0.12, 0.22, 0.32, 0.02, 0.03, 0.04]
    result = robot.apply_qpos_updates(
        [
            {"arm": "right", "gripper": 0.4},
            {"arm": "left", "arm_qpos": left},
        ]
    )
    assert result["executed_actions"] == 2
    first, second = env._runtime.commands
    np.testing.assert_allclose(first, [*initial[:13], 0.4])
    np.testing.assert_allclose(second, [*left, *initial[6:13], 0.4])


def test_qpos_rejects_out_of_range_gripper_and_stale_episode(ready_client, env):
    robot = YamPrimitives(env=ready_client, check_cancelled=lambda: None)
    with pytest.raises(ValueError, match="gripper must be finite and within"):
        robot.apply_qpos_updates(
            [
                {"arm": "right", "gripper": 0.5},
                {"arm": "left", "gripper": 1.1},
            ]
        )
    with pytest.raises(RuntimeError, match="Episode changed"):
        robot.apply_qpos_updates(
            [{"arm": "right", "gripper": 0.5}], expected_episode_id="old"
        )
    assert not env._runtime.commands


def test_rotate_wrist_composes_yaw_in_world_frame():
    # A non-unit 90-degree roll distinguishes world yaw from local yaw.
    q = np.sqrt(2)
    info = {
        "robot_state": {"left_eef_pose": [0.1, 0.2, 0.3, q, q, 0, 0]},
        "episode_status": {"episode_id": "current"},
    }
    client = Mock(execution_capabilities={})
    client.observe.return_value = ({}, info)
    client.plan_arm_path.return_value = {"status": "Failed", "reason": "unreachable"}
    robot = YamPrimitives(env=client, check_cancelled=lambda: None)
    robot.rotate_wrist(arm="left", delta_yaw_deg=-90)
    arm, target = client.plan_arm_path.call_args.args
    assert arm == "left"
    np.testing.assert_allclose(target, [0.1, 0.2, 0.3, 1, 1, -1, -1])


def test_pi05_executes_five_steps_per_chunk(ready_client, env):
    calls = []

    def predict(observation):
        calls.append(observation)
        return np.repeat(observation["states"][None, :], 30, axis=0)

    primitives = YamPrimitives(
        env=ready_client,
        model=SimpleNamespace(predict=predict, reset=lambda: None, is_stateless=True),
        check_cancelled=lambda: None,
    )
    with pytest.raises(ValueError, match="use_length=5"):
        primitives.pi05_act(use_length=30)
    with pytest.raises(
        ValueError,
        match=rf"max_chunks must be an integer in \[1, {YAM_PI05_MAX_CHUNKS_CAP}\]",
    ):
        primitives.pi05_act(max_chunks=YAM_PI05_MAX_CHUNKS_CAP + 1)
    assert not calls and not env._runtime.commands
    result = primitives.pi05_act(max_chunks=2)
    assert isinstance(result, ToolResult)
    assert result.data["completed"] and result.data["executed_steps"] == 10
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
        model=SimpleNamespace(
            predict=lambda observation: prediction,
            reset=lambda: None,
            is_stateless=True,
        ),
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
        model=SimpleNamespace(
            predict=lambda observation: prediction,
            reset=lambda: None,
            is_stateless=True,
        ),
        check_cancelled=lambda: None,
    )
    result = primitives.pi05_act()
    assert isinstance(result, ToolResult)
    assert result.data["executed_steps"] == 5 and len(env._runtime.commands) == 5
    assert np.array_equal(np.asarray(env._runtime.commands)[:, [6, 13]], [[0, 1]] * 5)
    assert np.array_equal(prediction[:, [6, 13]], [[-0.5, 1.5]] * 30)


def test_yam_toolkit_mounts_pi05_act_via_action_model_provider(
    toolkit_factory, ready_client, env, tmp_path, monkeypatch
):
    from rpent.tools.robot.action_model import ActionModelProvider

    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path / "output")
    no_model = toolkit_factory(model=None)
    assert "pi05_act" not in {t.name for t in no_model.list_tools()}

    calls = []

    def predict(observation):
        calls.append(observation)
        return np.repeat(observation["states"][None, :], 30, axis=0)

    toolkit = toolkit_factory(
        model=SimpleNamespace(predict=predict, reset=lambda: None, is_stateless=True)
    )
    assert any(
        isinstance(p, ActionModelProvider) and p.name == "yam.pi05"
        for p in toolkit._providers
    )
    spec_by_name = {t.name: t for t in toolkit.list_tools()}
    assert "pi05_act" in spec_by_name
    params = spec_by_name["pi05_act"].args_schema.model_json_schema()["properties"]
    assert "max_chunks" in params and "chunks" not in params
    assert params["max_chunks"]["default"] == 1
    assert params["max_chunks"]["maximum"] == 100
    assert params["use_length"]["const"] == 5
    assert "prompt" in params

    refused = toolkit.execute_tool("pi05_act", {"chunks": 1})
    assert "error" in refused.data
    assert not calls and not env._runtime.commands

    outcome = toolkit.execute_tool("pi05_act", {"max_chunks": 2})
    assert "tool_result" not in outcome.data
    payload = outcome.data["log"]["result"]
    assert payload["completed"] is True
    assert payload["requested_steps"] == 10
    assert payload["executed_steps"] == 10
    assert payload["stop_reason"] == "completed"
    assert payload["success"] is True
    assert payload["prompt"] == env.task_language
    assert isinstance(payload["episode_status"], dict)
    assert len(calls) == 2 and len(env._runtime.commands) == 10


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


def test_cancel_active_and_wait_runs_hooks_unlocked_and_skips_stop_when_idle(
    toolkit_factory, ready_client, monkeypatch
):
    from rpent.tools.toolkit import current_tool_operation

    toolkit = toolkit_factory()
    entered = threading.Event()
    release = threading.Event()
    stops = []
    callback_unlocked = []
    stop_unlocked = []

    def _probe_unlocked(target):
        acquired = []

        def probe():
            if toolkit._scheduler.condition.acquire(timeout=1):
                acquired.append(True)
                toolkit._scheduler.condition.release()

        worker = threading.Thread(target=probe)
        worker.start()
        worker.join(timeout=2)
        target.append(bool(acquired))

    def fake_stop():
        stops.append(True)
        _probe_unlocked(stop_unlocked)

    @tool(readonly=True)
    def blocking_read():
        op = current_tool_operation()
        assert op is not None
        op.on_cancel(lambda: _probe_unlocked(callback_unlocked))
        entered.set()
        assert release.wait(5)
        toolkit.raise_if_cancelled()

    toolkit.add_tool(blocking_read)
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(ready_client, "request_stop", fake_stop)
        toolkit.cancel_active_and_wait()
        assert stops == []
        toolkit.resume_calls()

        active = pool.submit(toolkit.execute_tool, "blocking_read", {})
        try:
            assert entered.wait(5)
            toolkit_cancel = pool.submit(toolkit.cancel_active_and_wait)
            with toolkit._scheduler.condition:
                assert toolkit._scheduler.condition.wait_for(
                    lambda: toolkit._scheduler.paused, timeout=3
                )
            release.set()
            toolkit_cancel.result(timeout=5)
            assert active.result(timeout=5).data["interrupted"] is True
        finally:
            release.set()
    assert callback_unlocked == [True]
    assert stops == [True]
    assert stop_unlocked == [True]
