# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robots.yam import tools
from robots.yam.primitives import YamPrimitives
from rpent.session import EnvState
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


def test_world_queries_use_complete_points_and_full_box_statistics(tmp_path):
    state = EnvState(tmp_path)
    world = np.array(
        [
            [[1, 2, 3], [np.nan, 5, np.nan], [3, 4, 5]],
            [[9, np.nan, 9], [5, 6, 7], [15, 16, 17]],
        ]
    )
    with state.record_step(state={"step_idx": 0, "artifacts": {"top": {}}}) as step:
        state.save("top_world_xyz.npy", world, step=step)
    with state.record_step(state={"step_idx": 1, "artifacts": {"top": {}}}) as step:
        state.save("top_world_xyz.npy", np.full_like(world, 100), step=step)

    sample = tools.sample_world_xyz(state, view="top", pixels=[[0, 0]], step=0).data
    assert sample["frame"] == "left_base"
    assert sample["samples"] == [
        {"pixel": [0, 0], "valid": True, "xyz": [3, 4, 5], "valid_points": 2}
    ]
    box = tools.query_world_map(
        state, view="top", bbox=[0, 0, 2, 3], max_points=2, step=0
    ).data
    assert box["frame"] == "left_base" and box["step_idx"] == 0
    assert box["bbox_interval"] == "half_open"
    assert box["valid_points"] == 4 and box["returned_points"] == 2
    assert box["xyz_median"] == [4, 5, 6]
    subbox = tools.query_world_map(state, view="top", bbox=[0, 0, 2, 2], step=0).data
    assert subbox["valid_points"] == 2 and subbox["xyz_max"] == [5, 6, 7]
    assert box["points"] == [
        {"pixel": [0, 0], "xyz": [1, 2, 3]},
        {"pixel": [1, 2], "xyz": [15, 16, 17]},
    ]


def test_world_query_requires_a_complete_xyz_triple(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={"step_idx": 0, "artifacts": {"top": {}}}) as step:
        state.save(
            "top_world_xyz.npy",
            np.array([[[1, np.nan, 3], [np.nan, 2, np.nan]]]),
            step=step,
        )
    result = tools.sample_world_xyz(state, view="top", pixels=[[0, 0]])
    assert result.data["error"] == {
        "code": "no_valid_world_points",
        "message": "The requested pixel neighborhood has no finite xyz.",
        "pixel": [0, 0],
    }


def test_world_query_distinguishes_missing_step_view_and_map(tmp_path):
    state = EnvState(tmp_path)

    def error(view):
        return tools.sample_world_xyz(state, view=view, pixels=[[0, 0]]).data["error"]

    assert error("top") == {
        "code": "state_not_found",
        "message": "The requested YAM state does not exist.",
        "step": -1,
    }
    with state.record_step(state={"step_idx": 0, "artifacts": {"top": {}}}):
        pass
    assert error("left") == {
        "code": "view_not_found",
        "message": "The requested view is unavailable.",
        "view": "left",
        "available_views": ["top"],
    }
    assert error("top") == {
        "code": "world_xyz_not_found",
        "message": "This view has no persisted world map.",
        "view": "top",
        "step_idx": 0,
    }
    with state.record_step(state={"step_idx": 1, "artifacts": {"top": {}}}) as step:
        state.save("top_world_xyz.npy", np.zeros((2, 3)), step=step)
    assert error("top") == {
        "code": "world_xyz_shape",
        "message": "A YAM world map must have shape [H,W,3].",
        "actual_shape": [2, 3],
    }


def test_history_preserves_camera_order_and_skips_pruned_images(toolkit_factory):
    toolkit = toolkit_factory()
    state = toolkit.state
    images = [
        state.load_bytes(f"{view}_rgb.png", step=0) for view in ("top", "left", "right")
    ]
    assert len(set(images)) == 3
    assert toolkit.execute_tool("view_env_state", {"step": 0}).images == images
    with state.record_step(state={}) as step:
        state.save("left_rgb.png", np.full((2, 3, 3), 42, dtype=np.uint8), step=step)
    state.prune_artifacts(("left_rgb.png",), step=step, keep_last=1)
    result = toolkit.execute_tool("view_env_state", {"step": 0})
    assert result.data["step"] == 0
    assert result.images == [images[0], images[2]]


def test_history_only_suppresses_missing_files(toolkit_factory):
    state = toolkit_factory().state
    image = state.artifact_path("left_rgb.png", step=0)
    image.unlink()
    assert tools.view_env_state(state=state).images == [
        state.load_bytes(name, step=0) for name in ("top_rgb.png", "right_rgb.png")
    ]
    image.mkdir()
    with pytest.raises(IsADirectoryError):
        tools.view_env_state(state=state)


def test_qpos_updates_preserve_commanded_targets_and_each_waypoint(ready_client, env):
    robot = YamPrimitives(env=ready_client, check_cancelled=lambda: None)
    initial = env._runtime.target.copy()
    # Measured joints can lag behind the controller's last accepted target.
    env._runtime.qpos[0] -= 0.01
    left = [0.12, 0.22, 0.32, 0.02, 0.03, 0.04]
    result = robot.apply_qpos_updates(
        [{"arm": "right", "gripper": 0.4}, {"arm": "left", "arm_qpos": left}]
    )
    assert result["executed_actions"] == 2
    first, second = env._runtime.commands
    np.testing.assert_allclose(first, [*initial[:13], 0.4])
    np.testing.assert_allclose(second, [*left, *initial[6:13], 0.4])


def test_qpos_rejects_out_of_range_gripper_and_stale_episode(ready_client, env):
    robot = YamPrimitives(env=ready_client, check_cancelled=lambda: None)
    with pytest.raises(ValueError, match="gripper must be finite and within"):
        robot.apply_qpos_updates([{"arm": "left", "gripper": 1.1}])
    with pytest.raises(RuntimeError, match="Episode changed"):
        robot.apply_qpos_updates(
            [{"arm": "right", "gripper": 0.5}], expected_episode_id="old"
        )
    assert not env._runtime.commands


@pytest.mark.parametrize("arm, yaw, scale", [("right", 90, 1), ("left", -90, 2)])
def test_rotate_wrist_composes_yaw_in_world_frame(arm, yaw, scale):
    # Starting with 90 degrees of roll distinguishes world yaw from local yaw.
    q = scale * np.sqrt(0.5)
    info = {
        "robot_state": {f"{arm}_eef_pose": [0.1, 0.2, 0.3, q, q, 0, 0]},
        "episode_status": {"episode_id": "current"},
    }
    targets = []

    def plan_arm_path(selected_arm, target):
        assert selected_arm == arm
        targets.append(target)
        return {"status": "Failed", "reason": "unreachable"}

    client = SimpleNamespace(
        execution_capabilities={},
        observe=lambda: ({}, info),
        plan_arm_path=plan_arm_path,
    )
    robot = YamPrimitives(env=client, check_cancelled=lambda: None)
    result = robot.rotate_wrist(arm=arm, delta_yaw_deg=yaw)
    assert result["stop_reason"] == "plan_failed"
    assert result["requested_delta_yaw_deg"] == yaw
    half = scale / 2
    signed = half if yaw > 0 else -half
    np.testing.assert_allclose(targets, [[0.1, 0.2, 0.3, half, half, signed, signed]])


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
