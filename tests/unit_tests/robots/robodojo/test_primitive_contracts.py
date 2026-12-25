# Copyright 2026 The RPent Authors.
"""CPU contracts for native motion composition and saved-frame perception."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robodojo import agent_support
from robots.robodojo import robot_spec, tools
from robots.robodojo.env_client import ActionRejected, ExecutionSyncError
from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.toolkit import RoboDojoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.tools.toolkit import ToolCancelled, current_tool_operation


class MotionEnv:
    def __init__(self):
        self.step_count = 0
        self.step_limit = 100
        self.success = False
        self.updates = []
        self.plans = []
        self.resets = 0
        self.reads = 0
        self.depth = 2.0
        self.pose = [0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0]
        self.opening = {"left": 1.0, "right": 0.3}
        self.path = np.arange(60, dtype=float).reshape(10, 6) / 100
        self.plan_status = "Success"
        self.paused = False
        self.closed = False

    @property
    def episode_ended(self):
        return self.success or self.step_count >= self.step_limit

    def pause_execution(self):
        self.paused = True

    def resume_execution(self):
        self.paused = False

    def end_execution(self):
        self.closed = True

    def accept_observation_step(self, before, after):
        if before != after or after != self.step_count:
            raise ExecutionSyncError(
                "native control advanced during observation capture"
            )

    def get_status(self):
        return {
            "step": self.step_count,
            "step_limit": self.step_limit,
            "success": self.success,
            "safety": {"hidden_object_pose": [9, 9, 9]},
            "score": 100,
        }

    def get_motion_state(self):
        return {
            **{f"{arm}_eef_pose": self.pose.copy() for arm in self.opening},
            **{f"{arm}_gripper": value for arm, value in self.opening.items()},
        }

    def plan_arm_path(self, arm, target_pose):
        self.plans.append((arm, target_pose))
        return {"status": self.plan_status, "position": self.path.tolist()}

    def step_joint_update(self, arm, arm_qpos=None, gripper=None):
        self.updates.append({"arm": arm, "arm_qpos": arm_qpos, "gripper": gripper})
        self.step_count += 1
        if gripper is not None:
            self.opening[arm] = gripper
        return {
            "executed_actions": 1,
            "episode_status": self.get_status(),
            "terminated": self.success,
            "truncated": self.step_count >= self.step_limit,
        }

    def get_obs(self):
        self.reads += 1
        return {
            "instruction": "Move the object.",
            "state": {},
            "vision": {
                "cam_head": {
                    "color": np.full((3, 3, 3), self.reads, np.uint8),
                    "depth": np.full((3, 3), self.depth),
                    "intrinsic_matrix": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
                    "extrinsic_matrix": np.eye(4),
                }
            },
        }

    def get_task_language(self):
        return "Move the object."

    def is_success(self):
        return self.success

    def reset(self):
        self.resets += 1
        self.success = False
        self.step_count = 0


@pytest.fixture
def motion():
    env = MotionEnv()
    return env, RoboDojoPrimitives(env=env, check_cancelled=lambda: None)


@pytest.mark.parametrize("arm", ["left", "right"])
@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_gripper_endpoints_interpolation_and_other_target(motion, arm, value):
    env, primitive = motion
    before = env.opening.copy()
    result = primitive.set_gripper(arm=arm, val=value).data
    np.testing.assert_allclose(
        [u["gripper"] for u in env.updates], np.linspace(before[arm], value, 11)[1:]
    )
    assert all(u["arm_qpos"] is None for u in env.updates)
    other = "right" if arm == "left" else "left"
    assert env.opening[other] == before[other]
    assert result["completed"] and result["executed_steps"] == 10
    assert result["gripper_val"] == value
    assert (
        "safety" not in result["episode_status"]
        and "score" not in result["episode_status"]
    )


@pytest.mark.parametrize("value", [-1.0, 1.1, np.nan, np.inf])
def test_invalid_gripper_never_moves(motion, value):
    env, primitive = motion
    with pytest.raises(ValueError):
        primitive.set_gripper(arm="left", val=value)
    with pytest.raises(ValueError):
        primitive.release(arm="left", val=value)
    assert not env.updates


def test_release_defaults_open_and_budget_is_partial(motion):
    env, primitive = motion
    env.opening["left"] = 0
    env.step_limit = 4
    result = primitive.release(arm="left").data
    assert not result["completed"]
    assert result["executed_steps"] == 4 and result["requested_steps"] == 10
    assert result["stop_reason"] == "budget_exhausted"
    assert result["episode_status"]["remaining_steps"] == 0
    assert env.opening["left"] == pytest.approx(0.4)


def test_cancellation_retains_acknowledged_progress(motion):
    env, primitive = motion

    def cancel():
        if len(env.updates) == 4:
            raise ToolCancelled("stop")

    primitive._check_cancelled = cancel
    result = primitive.set_gripper(arm="left", val=0).data
    assert result["executed_steps"] == 4
    assert not result["completed"] and result["interrupted"]
    assert result["episode_status"]["remaining_steps"] == 96


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("release", {"arm": "right"}),
        ("move_to", {"arm": "right", "xyz": [0.1, 0.2, 0.9]}),
    ],
)
def test_ambiguous_mutation_timeout_is_not_retried(motion, name, arguments):
    env, primitive = motion

    def fail(**kwargs):
        env.updates.append(kwargs)
        raise TimeoutError("reply lost")

    env.step_joint_update = fail
    native = getattr(primitive, name)(**arguments)
    result = native.data
    assert native.execution_uncertain
    assert len(env.updates) == 1
    assert result["execution_uncertain"] and not result["completed"]
    assert result["executed_steps"] == 0 and result["error"] == "reply lost"
    assert result["stop_reason"] == "execution_unknown"
    if name == "move_to":
        assert not result["reached"] and result["move_status"] == "not_reached"


def test_native_runtime_stop_is_not_reported_as_success(motion):
    env, primitive = motion
    env.step_joint_update = lambda **kwargs: {
        "executed_actions": 0,
        "episode_status": env.get_status(),
        "terminated": False,
        "truncated": False,
    }
    result = primitive.release(arm="left").data
    assert not result["success"] and not result["completed"]
    assert result["stop_reason"] == "runtime_failure"
    assert result["executed_steps"] == 0
    assert result["error"] and not result["execution_uncertain"]


@pytest.mark.parametrize(
    "substeps,indices",
    [(0, list(range(10))), (1, [9]), (3, [0, 4, 9]), (25, list(range(10)))],
)
def test_move_path_sampling_and_measured_feedback(motion, substeps, indices):
    env, primitive = motion
    result = primitive.move_to(arm="left", xyz=[0.1, 0.2, 0.9], substeps=substeps).data
    np.testing.assert_allclose([u["arm_qpos"] for u in env.updates], env.path[indices])
    assert env.plans[0][1][3:] == env.pose[3:]
    assert all(u["gripper"] is None for u in env.updates)
    assert result["completed"] and result["final_dist_m"] == pytest.approx(0.1)
    assert result["reached"] is False and result["move_status"] == "not_reached"

    # When the arm arrives within tolerance, reached and move_status report arrival.
    env.pose = [0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0]
    arrived = primitive.move_to(arm="left", xyz=[0.1, 0.2, 0.9], substeps=substeps).data
    assert arrived["reached"] is True and arrived["move_status"] == "reached"
    assert arrived["final_dist_m"] == pytest.approx(0.0)
    assert arrived["orientation_error_rad"] == pytest.approx(0.0)


def test_move_to_preserves_progress_on_cancel_and_can_resume(motion):
    env, primitive = motion
    cancel_requested = True

    def cancel_after_two():
        if cancel_requested and len(env.updates) >= 2:
            raise ToolCancelled("stop")

    primitive._check_cancelled = cancel_after_two
    result = primitive.move_to(arm="left", xyz=env.pose[:3], substeps=5).data
    assert env.paused and result["interrupted"] and result["stop_reason"] == "cancelled"
    assert result["executed_steps"] == len(env.updates) == 2
    assert not result["reached"] and result["move_status"] == "not_reached"

    plans_before = len(env.plans)
    with pytest.raises(ToolCancelled, match="stop"):
        primitive.move_to(arm="left", xyz=env.pose[:3])
    assert len(env.plans) == plans_before and len(env.updates) == 2

    cancel_requested = False
    env.resume_execution()
    resumed = primitive.move_to(
        arm="left", xyz=env.pose[:3], gripper=0.5, substeps=2
    ).data
    assert resumed["completed"] and resumed["reached"]
    assert resumed["executed_steps"] == 2 and len(env.updates) == 4
    assert env.opening["left"] == 0.5


def test_move_to_reports_rejected_waypoint(motion):
    env, primitive = motion

    def reject(**kwargs):
        raise ActionRejected("out of joint limits")

    env.step_joint_update = reject
    result = primitive.move_to(arm="left", xyz=[0.1, 0.2, 0.9], substeps=2)
    assert not result.execution_uncertain and result.data["executed_steps"] == 0
    assert result.data["stop_reason"] == "rejected"
    assert result.data["error"] == "out of joint limits"
    assert not result.data["reached"] and result.data["move_status"] == "not_reached"
    assert result.data["final_dist_m"] == pytest.approx(0.1)


def test_move_to_preserves_acknowledged_step_on_sync_loss(motion):
    env, primitive = motion

    def lose_sync(**update):
        env.updates.append(update)
        env.step_count += 1
        raise ExecutionSyncError(
            "sync lost",
            feedback={
                "executed_actions": 1,
                "episode_status": env.get_status(),
                "terminated": False,
                "truncated": False,
            },
            execution_uncertain=True,
        )

    env.step_joint_update = lose_sync
    result = primitive.move_to(arm="left", xyz=env.pose[:3], substeps=2)
    assert result.execution_uncertain and result.data["execution_uncertain"]
    assert result.data["executed_steps"] == len(env.updates) == 1
    assert result.data["stop_reason"] == "execution_unknown"
    assert result.data["error"] == "sync lost"
    assert not result.data["reached"] and result.data["move_status"] == "not_reached"


def test_planning_failure_does_not_execute_or_change_orientation(motion):
    env, primitive = motion
    env.plan_status = "Fail"
    quat = [0.0, 1.0, 0.0, 0.0]
    result = primitive.move_to(arm="right", xyz=[0, 0, 1], quat=quat).data
    assert len(env.plans) == 1 and env.plans[0][1][3:] == quat
    assert not env.updates and result["stop_reason"] == "plan_failed"
    assert result["reached"] is False and result["move_status"] == "plan_failed"


def test_move_to_keeps_execution_receipt_when_final_pose_is_unavailable(motion):
    env, primitive = motion

    def unavailable():
        raise ConnectionError("pose unavailable")

    env.get_motion_state = unavailable
    result = primitive.move_to(
        arm="left", xyz=env.pose[:3], quat=env.pose[3:], substeps=2
    ).data
    assert result["completed"] and result["executed_steps"] == len(env.updates) == 2
    assert not result["reached"] and result["move_status"] == "not_reached"
    assert result["feedback_error"] == "pose unavailable"
    assert "final_eef_xyz" not in result and "final_dist_m" not in result


def test_rotation_is_world_z_not_local_axis(motion):
    env, primitive = motion
    env.pose[3:] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    primitive.rotate_wrist(arm="left", delta_yaw_deg=90)
    np.testing.assert_allclose(env.plans[0][1][3:], [0.5, 0.5, 0.5, 0.5])
    assert env.plans[0][1][:3] == env.pose[:3]


def test_native_state_distinguishes_command_from_measurement(make_native):
    env, _ = make_native()
    state = agent_support._motion_state(env)
    assert state["left_gripper"] == pytest.approx(0.5)
    assert state["targets"]["left_ee_joint_state"] == [0.0]
    assert state["targets"]["left_arm_joint_state"] == [0.4] * 6


@pytest.mark.parametrize("arm", ["left", "right"])
def test_native_waypoint_holds_all_other_targets(make_agent, arm, make_native):
    env, _ = make_native()
    agent = make_agent(env)
    agent.get_status = lambda: {
        "step": env.take_action_cnt[0],
        "step_limit": env.step_lim,
        "success": False,
    }
    captured = []

    def step(action, *, expected_step=None, capture=False):
        captured.append(deepcopy(action))
        env.take_action_cnt[0] += 1
        return (
            {"feedback": "post-action"},
            0.0,
            False,
            {"executed_actions": 1, "status": agent.get_status()},
        )

    agent.step_native = step
    agent._observation = lambda: {"feedback": "post-action"}
    before = agent.get_motion_state()["targets"]
    result = agent.step_joint_update(arm, gripper=0.25)
    expected = deepcopy(before)
    expected[f"{arm}_ee_joint_state"] = [0.25]
    assert captured == [expected] and result["executed_actions"] == 1
    assert result["observation"] == {"feedback": "post-action"}
    assert result["episode_status"] == agent.get_status()
    assert "status" not in result
    assert agent.get_motion_state()["targets"] == before
    with pytest.raises(ValueError, match="joint limits"):
        agent.step_joint_update(arm, arm_qpos=[100.0] * 6)
    with pytest.raises(ValueError, match="finite"):
        agent.step_joint_update(arm, gripper=float("nan"))
    assert len(captured) == 1
    env.take_action_cnt[0] = env.step_lim
    assert agent.step_joint_update(arm, gripper=0)["executed_actions"] == 0
    assert len(captured) == 1


def test_native_plan_transforms_world_frame_without_motion(make_native):
    env, plans = make_native()
    result = agent_support._plan_arm_path(env, "left", [1.1, 2.2, 3.3, 2, 0, 0, 0])
    np.testing.assert_allclose(plans[0]["target_ee_pose"], [0.1, 0.2, 0.3, 1, 0, 0, 0])
    assert result["status"] == "Success" and env.take_action_cnt == [0]
    with pytest.raises(ValueError, match="quaternion"):
        agent_support._plan_arm_path(env, "left", [1, 2, 3, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        agent_support._plan_arm_path(env, "left", [np.nan, 2, 3, 1, 0, 0, 0])
    assert len(plans) == 1


@pytest.fixture
def toolkit_factory(tmp_path, monkeypatch):
    from rpent.utils import logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)

    def create(mode="evaluation", attempts=5, sam3=None):
        env = MotionEnv()
        toolkit = RoboDojoToolkit(
            primitives_kwargs={"env": env, "sam3_client": sam3},
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "memory"),
            mode=mode,
            attempts_per_session=attempts,
            state_output_dir=tmp_path / mode,
        )
        return env, toolkit

    return create


@pytest.mark.parametrize(
    "stop_reason, steps, error, uncertain",
    [
        ("completed", 1, None, False),
        ("rejected", 0, "out of joint limits", False),
        ("synchronization_lost", 1, "sync lost", False),
        ("execution_unknown", 1, "sync lost", True),
        ("budget_exhausted", 1, None, False),
    ],
)
def test_cancel_during_move_to_keeps_native_outcome_and_pauses(
    toolkit_factory, stop_reason, steps, error, uncertain
):
    env, toolkit = toolkit_factory()
    episode_ended = stop_reason == "budget_exhausted"
    if episode_ended:
        env.step_limit = 1
    substeps = 2 if episode_ended else 1
    native_step = env.step_joint_update
    in_flight = Event()

    def step(**update):
        operation = current_tool_operation()
        assert operation is not None
        in_flight.set()
        assert operation.cancel_event.wait(timeout=5)
        if stop_reason == "rejected":
            raise ActionRejected(error)
        feedback = native_step(**update)
        if error:
            raise ExecutionSyncError(
                error, feedback=feedback, execution_uncertain=uncertain
            )
        return feedback

    env.step_joint_update = step
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            motion = pool.submit(
                toolkit.execute_tool,
                "move_to",
                {"arm": "left", "xyz": env.pose[:3], "substeps": substeps},
            )
            assert in_flight.wait(timeout=5)
            toolkit.cancel_active_and_wait()
            result = motion.result()
        assert env.paused
        native = result.data["log"]["result"]
        assert native.get("stop_reason") == stop_reason
        assert native["executed_steps"] == len(env.updates) == steps
        assert native["episode_status"]["step"] == steps
        assert native["episode_ended"] is episode_ended
        assert native["completed"] is (stop_reason == "completed")
        assert native.get("error") == error
        assert result.execution_uncertain is uncertain
    finally:
        toolkit.close()


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("release", {"arm": "right"}),
        ("move_to", {"arm": "right", "xyz": [0.1, 0.2, 0.9]}),
    ],
)
def test_ambiguous_mutation_preserves_toolkit_execution_provenance(
    toolkit_factory, name, arguments
):
    env, toolkit = toolkit_factory()

    def fail(**kwargs):
        env.updates.append(kwargs)
        raise TimeoutError("reply lost")

    env.step_joint_update = fail
    try:
        result = toolkit.execute_tool(name, arguments)
        assert result.execution_uncertain and result.is_error
        native = result.data["log"]["result"]
        assert native["execution_uncertain"] and not native["completed"]
        assert native["executed_steps"] == 0 and native["error"] == "reply lost"
        assert len(env.updates) == 1
    finally:
        toolkit.close()


@pytest.mark.parametrize("mode", ["evaluation", "exploration"])
def test_observations_and_motion_report_budget_at_capture_time(toolkit_factory, mode):
    env, toolkit = toolkit_factory(mode=mode)
    initial_budget = {"step": 0, "step_limit": 100, "remaining_steps": 100}
    initial = toolkit.execute_tool("view_env_state", {}).data
    assert initial["episode_status"] == initial_budget
    calls = [
        ("set_gripper", {"arm": "left", "val": 0, "steps": 4}, 4),
        ("move_to", {"arm": "left", "xyz": [0.1, 0.2, 0.9], "substeps": 5}, 9),
        ("rotate_wrist", {"arm": "left", "delta_yaw_deg": 1, "substeps": 1}, 10),
        ("release", {"arm": "left", "steps": 2}, 12),
    ]
    for name, arguments, used in calls:
        result = toolkit.execute_tool(name, arguments)
        assert not result.is_error
        budget = {"step": used, "step_limit": 100, "remaining_steps": 100 - used}
        assert result.data["episode_status"] == budget
        assert result.data["log"]["result"]["episode_status"] == {
            **budget,
            "success": False,
        }
    assert result.data["step"] == 4
    reads = env.reads
    assert toolkit.execute_tool("view_env_state", {}).data["episode_status"] == budget
    assert (
        toolkit.execute_tool("view_env_state", {"step": 0}).data["episode_status"]
        == initial_budget
    )
    assert env.reads == reads and env.step_count == 12
    if mode == "exploration":
        reset = toolkit.execute_tool("reset", {}).data
        assert reset["episode_status"] == initial_budget
        assert (
            toolkit.execute_tool("view_env_state", {"step": 4}).data["episode_status"]
            == budget
        )
    toolkit.close()


def test_queries_and_segmentation_use_requested_saved_frame(toolkit_factory):
    images = []
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 1] = False

    def segment(image, **kwargs):
        images.append(image)
        return SimpleNamespace(found=True, score=0.9, mask=mask, box=[0, 0, 3, 3])

    env, toolkit = toolkit_factory(sam3=SimpleNamespace(segment=segment))
    env.depth = 4
    toolkit.execute_tool("render", {})
    before = env.reads
    sample = toolkit.execute_tool(
        "sample_world_xyz",
        {"view": "head", "pixels": [[1, 1]], "step": 0, "neighborhood": 0},
    ).data
    assert sample["samples"][0]["xyz"] == [0, 0, -2]
    assert toolkit.execute_tool(
        "back_project", {"row": 1, "col": 1, "step": 1}
    ).data == {
        "camera": "cam_head",
        "step_idx": 1,
        "pixel": [1, 1],
        "depth_m": 4.0,
        "world_xyz": [0, 0, -4],
    }
    assert toolkit.execute_tool("back_project", {"row": 1, "col": 1, "step": 0}).data[
        "world_xyz"
    ] == [0, 0, -2]
    response = toolkit.execute_tool("segment", {"text_prompt": "ring", "step": 0})
    result = response.data
    assert result["step_idx"] == 0 and result["centroid_in_mask"] is False
    assert mask[tuple(result["point_rc"])]
    np.testing.assert_array_equal(images[0], np.ones((3, 3, 3)))
    assert env.reads == before
    assert toolkit._state.latest_step == 1
    assert len(response.images) == 1
    overlay = toolkit._state.load(result["overlay_artifact"], step=0)
    np.testing.assert_array_equal(overlay[1, 1], [1, 1, 1])
    assert overlay[0, 0, 0] > overlay[0, 0, 1]
    assert (
        toolkit._state.load(result["segment_artifact"], step=0)["point_rc"]
        == result["point_rc"]
    )
    again = toolkit.execute_tool("segment", {"text_prompt": "ring", "step": 0}).data
    assert again["segment_artifact"] != result["segment_artifact"]


def test_segmentation_failure_keeps_manual_localization_available(toolkit_factory):
    def fail(*args, **kwargs):
        raise TimeoutError("SAM3 unavailable")

    env, toolkit = toolkit_factory(sam3=SimpleNamespace(segment=fail))
    reads = env.reads
    result = toolkit.execute_tool("segment", {"text_prompt": "bottle"})
    assert result.is_error and "SAM3 unavailable" in result.data["error"]
    assert "back_project" in result.data["fallback"]
    assert not toolkit.execute_tool("back_project", {"row": 1, "col": 1}).is_error
    assert env.reads == reads


def test_segmentation_no_mask_explains_manual_fallback(toolkit_factory):
    from components.models.sam3.client import Sam3Result

    _, toolkit = toolkit_factory(
        sam3=SimpleNamespace(
            segment=lambda *args, **kwargs: Sam3Result(
                found=False, score=0.1, reason="score below threshold"
            )
        )
    )
    response = toolkit.execute_tool("segment", {"text_prompt": "bottle"})
    assert not response.is_error
    assert response.data["found"] is False
    assert response.data["score"] == 0.1
    assert response.data["reason"] == "score below threshold"
    assert "back_project" in response.data["fallback"]
    assert not response.images


def test_segmentation_reports_artifact_write_failure(toolkit_factory, monkeypatch):
    from components.models.sam3.client import Sam3Result

    _, toolkit = toolkit_factory(
        sam3=SimpleNamespace(
            segment=lambda *args, **kwargs: Sam3Result(
                found=True, score=0.9, mask=np.ones((3, 3), dtype=bool)
            )
        )
    )
    monkeypatch.setattr(toolkit._state, "save", lambda *args, **kwargs: None)
    response = toolkit.execute_tool("segment", {"text_prompt": "bottle"})
    assert response.is_error
    assert "persist" in response.data["error"]
    assert "overlay_artifact" not in response.data
    assert len(response.images) == 1


def test_invalid_depth_and_half_open_regions(toolkit_factory):
    env, toolkit = toolkit_factory()
    record = toolkit._state.latest_record()
    world = toolkit._state.load("head_world_xyz.npy", step=0)
    world[0, 0] = np.inf
    world[0, 1] = np.nan
    toolkit._state.save("head_world_xyz.npy", world, step=0)
    for col in (0, 1):
        assert toolkit.execute_tool("back_project", {"row": 0, "col": col}).is_error
    assert toolkit.execute_tool("back_project", {"row": 3, "col": 0}).is_error
    result = tools.query_world_map(
        toolkit._state, view="head", bbox=[0, 0, 2, 2], max_points=1
    ).data
    assert result["valid_points"] == 2 and result["returned_points"] == 1
    assert all(0 <= coordinate < 2 for coordinate in result["points"][0]["pixel"])
    result = tools.sample_world_xyz(toolkit._state, view="head", pixels=[[0, 0]]).data
    assert np.isfinite(result["samples"][0]["xyz"]).all()
    assert result["samples"][0]["valid_points"] == 2
    assert tools.sample_world_xyz(toolkit._state, view="head", pixels=[[3, 0]]).is_error
    assert record.step_idx == 0
    depth = np.array([[0, -1], [np.inf, np.nan]])
    assert np.isnan(tools._world_from_depth(depth, np.eye(3), np.eye(4))).all()


def test_reset_attempt_budget_and_history_are_runtime_enforced(toolkit_factory):
    env, toolkit = toolkit_factory(mode="exploration")
    assert env.resets == 1
    assert toolkit.execute_tool(
        "finish", {"status": "failure", "summary": "try"}
    ).is_error
    for attempt in range(2, 6):
        result = toolkit.execute_tool("reset", {}).data
        assert result["log"]["result"]["attempt"] == attempt
    assert env.resets == 5
    assert toolkit.execute_tool("reset", {}).is_error
    assert env.resets == 5 and toolkit._state.get(0).step_idx == 0
    assert toolkit.execute_tool(
        "finish", {"status": "failure", "summary": "done"}
    ).data["_finish"]
    toolkit.close()
    # No env.close: the same runtime serves the next planner session.


def test_solved_reset_refused_and_only_successful_attempt_exported(toolkit_factory):
    env, toolkit = toolkit_factory(mode="exploration")
    toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0, "steps": 1})
    toolkit.execute_tool("reset", {})
    original = env.step_joint_update

    def succeed(**kwargs):
        result = original(**kwargs)
        env.success = True
        return result

    env.step_joint_update = succeed
    toolkit.execute_tool("release", {"arm": "left", "steps": 1})
    assert toolkit.execute_tool("reset", {}).is_error
    path = toolkit.write_recipe("example")
    import json
    from pathlib import Path

    recipe = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert recipe == [{"action": "release", "arm": "left", "steps": 1}]


@pytest.mark.parametrize("policy_tool", ["vpp2_act", "awomo05_act"])
def test_recipe_preserves_sam3_call_order_and_excludes_failed_attempts(
    toolkit_factory, policy_tool
):
    import json
    from pathlib import Path

    def segment(image, *, text_prompt, **kwargs):
        if text_prompt == "service error":
            raise RuntimeError("SAM3 unavailable")
        return SimpleNamespace(
            found=text_prompt != "missing",
            score=0.9,
            mask=np.ones(image.shape[:2], dtype=bool),
            box=[0, 0, 3, 3],
        )

    env, toolkit = toolkit_factory(
        mode="exploration", sam3=SimpleNamespace(segment=segment)
    )
    toolkit.execute_tool("segment", {"text_prompt": "failed attempt"})
    toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0, "steps": 1})
    policy_command = {"action": policy_tool, "chunks": 2}
    if policy_tool == "vpp2_act":
        policy_command["instruction"] = "Move the object."
    toolkit.get_env_state(
        command=policy_command, result={"completed": True}, elapsed_s=0
    )
    assert toolkit.write_recipe("unsolved") == ""
    toolkit.execute_tool("segment", {"text_prompt": "before reset"})
    toolkit.execute_tool("reset", {})
    source_step = toolkit._state.latest_step
    first = {"text_prompt": "object", "step": source_step}
    toolkit.execute_tool("segment", first)
    toolkit.execute_tool("segment", {"text_prompt": "missing"})
    toolkit.execute_tool("segment", {"text_prompt": "service error"})
    toolkit.execute_tool("back_project", {"row": 1, "col": 1})
    toolkit.execute_tool("set_gripper", {"arm": "left", "val": 0, "steps": 1})
    toolkit.get_env_state(
        command={**policy_command, "chunks": 1},
        result={"error": "policy unavailable"},
        elapsed_s=0,
    )
    toolkit.get_env_state(
        command=policy_command, result={"completed": True}, elapsed_s=0
    )

    # Two later queries of the same saved image must stay after the motion,
    # rather than being sorted by image step or deduplicated.
    later = {"text_prompt": "object again", "step": source_step, "min_score": 0.5}
    toolkit.execute_tool("segment", later)
    toolkit.execute_tool("segment", later)
    original = env.step_joint_update

    def succeed(**kwargs):
        result = original(**kwargs)
        env.success = True
        return result

    env.step_joint_update = succeed
    toolkit.execute_tool("release", {"arm": "left", "steps": 1})
    final = {"text_prompt": "final observation"}
    toolkit.execute_tool("segment", final)
    toolkit.execute_tool("finish", {"status": "success", "summary": "done"})
    path = toolkit.write_recipe("example")
    recipe = [json.loads(line) for line in Path(path).read_text().splitlines()]
    assert recipe == [
        {"action": "segment", "camera": "cam_head", "min_score": 0.2, **first},
        {"action": "set_gripper", "arm": "left", "val": 0, "steps": 1},
        policy_command,
        {"action": "segment", "camera": "cam_head", **later},
        {"action": "segment", "camera": "cam_head", **later},
        {"action": "release", "arm": "left", "steps": 1},
        {
            "action": "segment",
            "camera": "cam_head",
            "min_score": 0.2,
            "step": None,
            **final,
        },
    ]
    toolkit.close()


def test_failed_reset_does_not_consume_an_attempt(toolkit_factory):
    env, toolkit = toolkit_factory(mode="exploration")
    original = env.reset

    def fail():
        raise RuntimeError("reset failed")

    env.reset = fail
    assert toolkit.execute_tool("reset", {}).is_error
    env.reset = original
    result = toolkit.execute_tool("reset", {}).data
    assert result["log"]["result"]["attempt"] == 2


def test_explore_defaults_and_scene_identity_in_config(tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task", "put_bottles_into_dustbin", "--seed", "2", "--layout", "3"]
    )
    args.output_dir = tmp_path
    args.explore = True
    config = robot_spec._parse_config(args)
    assert args.explore_attempts_per_session == 5 and args.explore_sessions == 3
    assert config.task_desc["seed"] == 2 and config.task_desc["layout"] == 3
    assert config.recipe_tag.endswith("s2_l3")
    prompt = robot_spec.get_robot_spec().prompts.render(
        "system", variables={**config.prompt_vars, "output_dir": str(tmp_path)}
    )
    assert "5 attempts" in " ".join(prompt.split())
    args.random = True
    with pytest.raises(ValueError, match="fixed seed/layout"):
        robot_spec._validate_args(args)


@pytest.mark.parametrize("mode", ["evaluation", "eval-fair", "explore"])
@pytest.mark.parametrize("backend", ["vpp2", "awomo05"])
@pytest.mark.parametrize("backend_flag", ["--am-backend", "--vla-backend"])
def test_policy_prompts_match_configured_backend(tmp_path, mode, backend, backend_flag):
    import argparse

    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task", "put_bottles_into_dustbin", backend_flag, backend]
    )
    args.output_dir = tmp_path
    args.explore = mode == "explore"
    args.planner = "flash" if mode == "eval-fair" else "api"
    config = robot_spec._parse_config(args)
    variables = {**config.prompt_vars, "output_dir": str(tmp_path)}
    prompts = robot_spec.get_robot_spec().prompts
    prompt = " ".join(prompts.render("system", variables=variables).split())
    assert f"{backend}_act(" in prompt
    other = "vpp2" if backend == "awomo05" else "awomo05"
    assert f"{other}_act(" not in prompt
    assert "{{" not in prompt
    if backend == "awomo05":
        assert "no instruction parameter" in prompt
        assert "8, 16 and 24 actions" in prompt
        assert "VPP2" not in prompt
        assert "clarify the instruction" not in prompt
        if mode == "explore":
            assert "retry: instruction" not in prompt
    else:
        assert "vpp2_act(instruction, chunks=1)" in prompt
        assert "24, 48 and 72 actions" in prompt

    task = prompts.render("user", variables=variables)
    expected = (
        "Awomo05 native joint targets"
        if backend == "awomo05"
        else "VPP2 native EE16 targets"
    )
    if mode == "eval-fair":
        assert f"{args.task} / layout {args.layout}" in task
        assert "native" not in task
    else:
        assert expected in task
    assert "{{" not in task


@pytest.mark.parametrize("task", ["stack_blocks", "stack_blocks_random"])
def test_evaluation_references_seed_zero_without_changing_output_identity(
    tmp_path, task
):
    import argparse

    parser = argparse.ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(["--task", task, "--seed", "1", "--layout", "3"])
    args.output_dir = tmp_path
    config = robot_spec._parse_config(args)
    assert config.recipe_tag == f"{task}_s1_l3"
    assert config.prompt_vars["reference_tag"] == f"{task}_s0_l0"
    prompt = robot_spec.get_robot_spec().prompts.render(
        "system", variables={**config.prompt_vars, "output_dir": str(tmp_path)}
    )
    memory = config.prompt_vars["memory_dir"]
    assert f"{memory}/task-specific/{task}_s0_l0.json" in prompt
    assert f"{memory}/task-specific/{task}_s0_l0_recipe.jsonl" in prompt
    assert f"{memory}/task-family/task-family_robodojo_arx_x5_t{task}.md" in prompt
    assert f"{tmp_path}/{task}_s1_l3.json" in prompt
    assert f"{memory}/task-specific/{task}_s1_l3" not in prompt
    other = "stack_blocks" if task.endswith("_random") else "stack_blocks_random"
    assert f"{memory}/task-specific/{other}_s0_l0" not in prompt
    assert "{{" not in prompt


def test_exploration_memory_can_be_published_and_read_by_evaluation(
    tmp_path, monkeypatch
):
    import json

    from rpent.robots.robot_spec import RunConfig
    from rpent.utils import logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    root = tmp_path / "memory"
    tag = "general_pickup_s0_l0"
    config = RunConfig(
        recipe_tag=tag,
        output_dir=tmp_path,
        prompt_vars={"memory_dir": str(root)},
        task_desc={"task": "general_pickup", "seed": 0, "layout": 0},
    )
    env = MotionEnv()
    toolkit = robot_spec.get_toolkit(
        runtime_kwargs={"env": env},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=tmp_path / "sessions" / "session_001",
    )
    proposal = root / "_internal" / "inbox" / tag / "task-family_draft.md"
    content = (
        "---\nscope: task-family\nsuite: robodojo\nregime: arx_x5\n"
        "task_id: general_pickup\ntask_language: Move the object.\n"
        f"evidence:\n  cells: [{tag}]\nconfidence: single-shot\n---\n"
        "Re-localize the target after a reset.\n"
    )
    assert not toolkit.execute_tool(
        "write_text_file", {"path": str(proposal), "content": content}
    ).is_error
    assert toolkit.execute_tool(
        "write_text_file", {"path": str(root / "MEMORY.md"), "content": "overwrite"}
    ).is_error
    original = env.step_joint_update

    def succeed(**kwargs):
        result = original(**kwargs)
        env.success = True
        return result

    env.step_joint_update = succeed
    toolkit.execute_tool("release", {"arm": "left", "steps": 1})
    toolkit.write_recipe(tag)
    (tmp_path / f"{tag}.json").write_text(json.dumps({"success": True}))
    merged = toolkit.memory.merge_memory(
        cell_tag=tag, run_state_dir=tmp_path, solved=True
    )
    assert merged["task-family"] == 1 and merged["task"] == 1
    assert toolkit.memory.validate() == []
    toolkit.close()

    evaluation = robot_spec.get_toolkit(
        runtime_kwargs={"env": MotionEnv()},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        state_output_dir=tmp_path / "evaluation",
    )
    leaf = next((root / "task-family").glob("*.md"))
    result = evaluation.execute_tool("read_text_file", {"path": str(leaf)})
    assert "Re-localize" in result.data["content"]
    assert evaluation.execute_tool(
        "write_text_file", {"path": str(proposal), "content": content}
    ).is_error
    assert "reset" not in {tool.name for tool in evaluation.list_tools()}
    evaluation.close()


@pytest.mark.parametrize(
    "success, partial, expected", [(True, 40, 100), (False, 40, 40), (False, None, 0)]
)
def test_score_uses_native_cache_without_advancing_reward_state(
    make_agent, success, partial, expected
):
    from components.sim.robodojo.env_facade import RoboDojoEnvFacade
    from robots.robodojo.env_client import RoboDojoEnvClient

    checks = []

    def verdict(env_idx):
        checks.append(env_idx)
        return success

    native = SimpleNamespace(is_success=verdict)
    if partial is not None:
        native.get_score = lambda: pytest.fail("must not register scoring again")
        native.reward_manager = SimpleNamespace(get_score=lambda: [partial])
    facade = RoboDojoEnvFacade(make_agent(native))
    client = object.__new__(RoboDojoEnvClient)
    client._client = SimpleNamespace(call=lambda method: facade._rpc[method]())
    toolkit = object.__new__(RoboDojoToolkit)
    toolkit.eval_fair = False
    toolkit._primitives = SimpleNamespace(env=client)
    assert toolkit.evaluation_metrics(success=client.is_success()) == {
        "score": expected
    }
    assert checks == [0]
    if not success and partial is not None:
        native.reward_manager.get_score = lambda: [15]
        assert toolkit.evaluation_metrics(success=False) == {"score": 15}


def test_score_read_failure_and_restricted_mode_are_not_zero():
    def unavailable():
        raise ConnectionError("environment disconnected")

    toolkit = object.__new__(RoboDojoToolkit)
    toolkit.eval_fair = False
    toolkit._primitives = SimpleNamespace(env=SimpleNamespace(get_score=unavailable))
    assert toolkit.evaluation_metrics(success=False) == {
        "score": None,
        "score_error": "ConnectionError: environment disconnected",
    }
    assert toolkit.evaluation_metrics(success=None) == {"score": None}
    toolkit.eval_fair = True
    assert toolkit.evaluation_metrics(success=True) == {"score": None}


def action():
    return [0.1] * 12 + [0.25, 0.75]


@pytest.mark.parametrize("operation", ["primitive", "vpp2", "awomo05"])
@pytest.mark.parametrize("stop", ["end_flag", "budget", "success", "success_at_limit"])
def test_shared_execution_distinguishes_end_flag_from_budget(boundary, operation, stop):
    b = boundary
    applied = b.agent.venv.envs[0].apply_action
    if stop in ("budget", "success_at_limit"):
        b.native.step_lim = 2
    b.agent.get_status = lambda: {
        "step": b.native.take_action_cnt[0],
        "step_limit": b.native.step_lim,
        "success": stop in ("success", "success_at_limit")
        and b.native.take_action_cnt[0] >= 2,
    }

    def apply(*args, **kwargs):
        applied(*args, **kwargs)
        if stop == "end_flag" and b.native.take_action_cnt[0] == 2:
            b.native.end_flag[0] = True

    b.agent.venv.envs[0].apply_action = apply
    inferences, observations = [], []

    def infer(*args):
        inferences.append(True)
        return [action()] * (8 if operation == "awomo05" else 24)

    model = SimpleNamespace(
        infer=infer,
        get_action=infer,
        reset_session=lambda: None,
        update_obs=lambda obs, step: observations.append(step),
        end_episode=lambda: None,
    )
    primitive = RoboDojoPrimitives(
        env=b.env,
        vla_client=model,
        vla_backend="awomo05" if operation == "awomo05" else "vpp2",
        check_cancelled=lambda: None,
    )

    def run():
        if operation == "primitive":
            return primitive.set_gripper(arm="right", val=0.7, steps=4).data
        if operation == "vpp2":
            return primitive.vpp2_act(instruction="Move the object.", chunks=2).data
        return primitive.awomo05_act(chunks=2).data

    try:
        result = run()
        expected_reason = (
            "native_success"
            if stop in ("success", "success_at_limit")
            else "budget_exhausted"
            if stop == "budget"
            else "episode_end"
        )
        assert result["executed_steps"] == len(b.applied) == 2
        assert result["stop_reason"] == expected_reason
        assert result["episode_ended"] and not result["completed"]
        assert b.env.episode_ended
        again = run()
        assert again["stop_reason"] == expected_reason
        assert again["executed_steps"] == 0 and len(b.applied) == 2
        assert len(inferences) == int(operation != "primitive")
        if operation == "awomo05":
            assert observations == [0, 1]
    finally:
        primitive.close()


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
@pytest.mark.parametrize("cancel_at", [0, 1])
def test_policy_cancel_reinfers_after_resume(
    policy_runtime, backend, horizon, cancel_at
):
    cancelled = True

    def check():
        if (
            cancelled
            and env.frame == cancel_at
            and any(event[0] == "infer" for event in policy.events)
        ):
            raise ToolCancelled("cancelled before action")

    env, policy, primitive = policy_runtime(backend, check_cancelled=check)
    act = getattr(primitive, f"{backend}_act")
    arguments = {"instruction": "stack blocks"} if backend == "vpp2" else {}
    first = act(chunks=2, **arguments)
    assert first.is_error and first.data["stop_reason"] == "cancelled"
    assert first.data["executed_steps"] == cancel_at
    cancelled = False
    env.resume_execution()
    resumed = act(**arguments)
    assert not resumed.is_error and resumed.data["executed_steps"] == horizon
    assert [e for e in policy.events if e[0] == "infer"] == [
        ("infer", 0),
        ("infer", cancel_at),
    ]


@pytest.mark.parametrize("backend,horizon", [("vpp2", 24), ("awomo05", 8)])
@pytest.mark.parametrize(
    "chunks,limit,done_at", [(1, 100, None), (2, 100, None), (2, 3, None), (2, 100, 3)]
)
def test_policy_chunk_progress(
    policy_runtime, backend, horizon, chunks, limit, done_at
):
    env, policy, primitive = policy_runtime(backend, limit=limit, done_at=done_at)
    act = getattr(primitive, f"{backend}_act")
    result = act(
        chunks=chunks, **({"instruction": "stack blocks"} if backend == "vpp2" else {})
    ).data
    steps = min(chunks * horizon, limit, done_at or limit)
    assert result["requested_chunks"] == chunks
    assert result["executed_steps"] == env.frame == steps
    assert result["executed_chunks"] == steps // horizon
    assert result["completed"] is (steps == chunks * horizon)
    assert [e[1] for e in policy.events if e[0] == "infer"] == list(
        range(0, steps, horizon)
    )


@pytest.mark.parametrize("mode", ["dev", "explore", "eval-fair"])
def test_unset_policy_backend_uses_same_default_in_all_prompts(mode):
    from robots.robodojo.prompt_bundle import system_prompt, user_prompt

    for builder in (system_prompt, user_prompt):
        default = builder({"mode": mode})
        assert builder({"mode": mode, "vla_backend": None}) == default
        assert builder({"mode": mode, "vla_backend": "vpp2"}) == default


@pytest.fixture
def r1_motion(tmp_path, monkeypatch):
    """Exercise live jaw measurements with two moving finger links per arm."""
    import sys
    from itertools import product
    from unittest.mock import Mock

    from robots.robodojo import rollout_env
    from robots.robodojo.rollout import RoboDojoPrimitives as EpisodePrimitives

    env = MotionEnv()
    env.get_score = lambda: 25.0
    urdf = tmp_path / "jaw.urdf"
    urdf.write_text(
        '<robot><joint name="a" type="prismatic"><child link="inner"/></joint>'
        '<joint name="b" type="prismatic"><child link="outer"/></joint></robot>'
    )
    manager = env.robot_manager = Mock()
    manager.scene.env_prim_paths = ["/scene"]
    manager.robot_list, manager.robot_key = [], []
    roots = []
    for arm in ("left", "right"):
        manager.robot_list.append(
            SimpleNamespace(
                arm_name=arm,
                type="target",
                base_link="base",
                urdf_path=urdf,
                gripper_joints_name=["a", "b"],
            )
        )
        root = Mock()
        root.GetPath.return_value = f"/scene/{arm}"
        roots.append(root)
        manager.robot_key.append(
            SimpleNamespace(cfg=SimpleNamespace(prim_path=root.GetPath()))
        )

    def link_pose(robot, link, ids, *, is_relative):
        if link == "base":
            return {0: [0, 0.2 if robot.arm_name == "left" else -0.2, 0]}
        gap = 0.02 if robot.arm_name == "left" else 0.005
        y = (gap + 0.001) * (-1 if link == "inner" else 1)
        return {0: [0, y, 0.02, 1, 0, 0, 0]}

    manager.get_real_endpose.return_value = {0: [0, 0, 0, 1, 0, 0, 0]}
    manager.get_link_pose.side_effect = link_pose
    omni = Mock()
    omni.usd.get_context.return_value.get_stage.return_value.Traverse.return_value = (
        roots
    )
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni.usd)
    vertices = np.array(list(product((-0.001, 0.001), repeat=3)))
    monkeypatch.setattr(rollout_env, "_vertices_in_link", lambda *args: vertices)
    monkeypatch.setattr(
        rollout_env, "_support_surface", lambda *a, **kw: ("table", [0, 0, 0])
    )
    env.scene_manager = Mock()
    calibration = rollout_env.calibrate(env)
    return EpisodePrimitives(
        env=env,
        check_cancelled=lambda: None,
        calibration=calibration,
        jaw_reader=lambda: rollout_env.measure_jaws(env, calibration["tools"]),
    )


def test_r1_uses_native_planner_receipts_and_private_progress(r1_motion):
    episode = r1_motion
    assert episode.robot_state()["left"]["pose"]["xyz"] == [0.1, 0.2, 0.82]
    assert "selected arm" in episode.action_hint
    assert episode.jaw_mm() == {"left": 40.0, "right": 10.0}
    result = episode.move_to("right", [0.1, 0.2, 0.82])
    arm, target = episode.env.plans[0]
    assert arm == "right"
    assert target == pytest.approx(episode.env.pose)
    assert result.data["status"] == "reached"
    assert episode.env_steps == len(episode.env.updates) == 10
    assert "episode_status" not in result.data
    assert "move_status" not in result.data and "final_eef_xyz" not in result.data
    assert episode.progress() == 0.25
    episode.set_gripper("left", 0.0)
    assert episode.env.opening == {"left": 0.0, "right": 0.3}


def test_r1_camera_batch_reads_one_snapshot_and_masks_invalid_depth(r1_motion):
    frame = {
        "color": np.zeros((2, 2, 3), np.uint8),
        "distance_to_image_plane": np.array([0, -1, np.inf, 0.25]).reshape(2, 2, 1),
        "intrinsic_matrix": np.eye(3),
        "extrinsic_matrix": np.eye(4),
    }
    observations = []

    def observe():
        observations.append(True)
        return {"vision": dict.fromkeys(r1_motion.cameras, frame)}

    r1_motion.env.get_obs = observe
    captures = r1_motion.capture_all()
    assert list(captures) == list(r1_motion.cameras) and len(observations) == 1
    for rgb, depth, meta in captures.values():
        np.testing.assert_equal(depth, [[np.nan, np.nan], [np.nan, 0.25]])
        np.testing.assert_equal(meta["camera_to_world"], np.eye(4))
        assert meta["env_steps"] == 0


def test_r1_camera_disconnect_ends_episode_without_uncertain_motion(r1_motion):
    def disconnect():
        raise ConnectionError("camera disconnected")

    r1_motion.env.get_obs = disconnect
    with pytest.raises(ConnectionError, match="camera disconnected"):
        r1_motion.capture_all()
    assert r1_motion.ended and not r1_motion.env.updates
    assert r1_motion.infrastructure_error["execution_uncertain"] is False


def test_r1_rejection_and_uncertain_action_are_distinct(r1_motion):
    episode = r1_motion
    episode.env.plan_status = "Failed"
    result = episode.move_to("left", [0, 0, 0.2])
    assert result.data["status"] == "partial"
    assert result.data["reason"] == "plan_failed" and result.data["env_steps"] == 0
    assert not episode.env.updates and not episode.ended
    episode.env.plan_status = "Success"
    attempts = []

    def disconnect(**action):
        attempts.append(action)
        raise TimeoutError("response lost")

    episode.env.step_joint_update = disconnect
    result = episode.set_gripper("right", 0.0)
    assert result.data["stop_reason"] == "execution_unknown"
    assert episode.ended and episode.infrastructure_error
    assert episode.infrastructure_error["execution_uncertain"] is True
    assert not episode.terminal_flags({})["truncated"]
    assert len(attempts) == 1
    assert episode.robot_state()["state_stale"]


@pytest.mark.parametrize("uncertain", [False, True])
def test_r1_reports_whether_a_failed_settling_step_may_have_run(r1_motion, uncertain):
    env = r1_motion.env
    measure = env.get_motion_state
    env.get_motion_state = lambda: {
        **measure(),
        "targets": {"left_arm_joint_state": env.path[-1]},
    }
    step = env.step_joint_update

    def reject_hold(**action):
        if env.step_count == len(env.path):
            if uncertain:
                raise TimeoutError("lost reply")
            raise ActionRejected("hold rejected")
        return step(**action)

    env.step_joint_update = reject_hold
    result = r1_motion.move_to("left", [0.11, 0.2, 0.82])
    assert result.data["status"] == "error"
    assert result.execution_uncertain is uncertain
    assert result.data["stop_reason"] == (
        "execution_unknown" if uncertain else "rejected"
    )
    assert result.data["error"] == ("lost reply" if uncertain else "hold rejected")
    assert r1_motion.env_steps == len(env.path)
    assert r1_motion.ended is uncertain


def test_r1_propagates_native_cancellation_without_settling(r1_motion):
    env = r1_motion.env

    def cancel_after_two():
        if len(env.updates) >= 2:
            raise ToolCancelled("stop")

    r1_motion.native._check_cancelled = cancel_after_two
    with pytest.raises(ToolCancelled, match="stop"):
        r1_motion.move_to("left", [0.1, 0.2, 0.82])
    assert env.paused and r1_motion.env_steps == len(env.updates) == 2
    assert r1_motion.infrastructure_error is None


@pytest.mark.parametrize(
    "name,steps,reason",
    [("../task", 100, "task_name"), ("MovePlate", 0, "max_episode_steps")],
)
def test_r1_rejects_invalid_tasks_before_native_import(name, steps, reason):
    from robots.robodojo.rollout import open_episode

    with (
        pytest.raises(ValueError, match=reason),
        open_episode({"task_name": name}, max_episode_steps=steps),
    ):
        pytest.fail("invalid task was launched")


@pytest.mark.parametrize(
    "score,expected", [(0.25, 0.0025), (100.0, 1.0), (-1.0, 0.0), (float("nan"), 0.0)]
)
def test_r1_converts_native_percent_without_claiming_success(
    r1_motion, score, expected
):
    r1_motion.env.get_score = lambda: score
    assert r1_motion.progress() == pytest.approx(expected)
    assert not r1_motion.native_success()
