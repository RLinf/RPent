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

"""Behavior shared across robot primitives and differences visible to callers."""

from unittest.mock import Mock

import numpy as np
import pytest

from robots.franka.perception import pose7_to_matrix
from robots.libero.tools import LiberoPrimitives
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robotwin import tools as robotwin
from robots.robotwin.primitives import RoboTwinPrimitives
from robots.yam import tools as yam
from robots.yam.geometry import pose_to_matrix
from robots.yam.primitives import YamPrimitives
from rpent.session import EnvState
from rpent.tools.move_to.orientation import quat_to_rotmat


def test_pose_rotation_preserves_platform_quaternion_order():
    # Both inputs encode the same 90 degree rotation about Z, with a non-unit quaternion.
    expected = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    np.testing.assert_allclose(
        quat_to_rotmat([2, 0, 0, 2]), np.array(expected)[:3, :3], atol=1e-14
    )
    np.testing.assert_allclose(
        pose_to_matrix([1, 2, 3, 2, 0, 0, 2]), expected, atol=1e-14
    )
    np.testing.assert_allclose(
        pose7_to_matrix([1, 2, 3, 0, 0, 2, 2]), expected, atol=1e-14
    )


def test_pose_rotation_preserves_invalid_input_handling():
    with pytest.raises(ValueError, match="^quaternion must be non-zero$"):
        quat_to_rotmat(np.zeros(4))
    with pytest.raises(ValueError, match="quaternion must be 4 finite numbers"):
        quat_to_rotmat([1, np.nan, 0, 0])
    with pytest.raises(ValueError, match="target_pose quaternion must be non-zero"):
        pose_to_matrix(np.zeros(7))
    with pytest.raises(ValueError, match="zero-norm quaternion"):
        pose7_to_matrix(np.zeros(7))
    with pytest.raises(ValueError, match="target_pose must contain only finite values"):
        pose_to_matrix([1, 2, 3, 1, np.nan, 0, 0])
    transform = pose7_to_matrix([1, 2, 3, np.nan, 0, 0, 1])
    assert np.isnan(transform[:3, :3]).all()
    np.testing.assert_array_equal(transform[:3, 3], [1, 2, 3])


@pytest.mark.parametrize("primitives", [RoboTwinPrimitives, YamPrimitives])
@pytest.mark.parametrize(
    "bad_update, message",
    [
        ({"arm": "both", "gripper": 0.3}, "arm must be 'left' or 'right'"),
        ({"arm": "right"}, "arm_qpos and/or gripper"),
        ({"arm": "left", "arm_qpos": [0] * 5}, "arm_qpos must be finite"),
        ({"arm": "left", "arm_qpos": [0] * 5 + [np.nan]}, "arm_qpos must be finite"),
        ({"arm": "right", "gripper": np.inf}, "gripper must be finite"),
    ],
)
def test_qpos_batch_rejects_invalid_tail_before_motion(primitives, bad_update, message):
    env = Mock(terminated=False, truncated=False)
    kwargs = {"seed": 0} if primitives is RoboTwinPrimitives else {}
    robot = primitives(env=env, check_cancelled=lambda: None, **kwargs)
    with pytest.raises(ValueError, match=message):
        robot.apply_qpos_updates([{"arm": "left", "gripper": 0.3}, bad_update])
    env.step.assert_not_called()
    env.chunk_step.assert_not_called()


def test_robotwin_keeps_finite_gripper_values_outside_the_yam_range():
    target = np.linspace(0.1, 0.9, 14)
    env = Mock(
        terminated=False,
        truncated=False,
        last_info={"robot_state": {"qpos_target14": target.copy()}},
    )
    env.step.return_value = (
        {},
        0,
        False,
        False,
        {"executed_actions": 1, "episode_status": {}},
    )
    robot = RoboTwinPrimitives(env=env, seed=0, check_cancelled=lambda: None)
    robot.apply_qpos_updates([{"arm": "right", "gripper": 1.1}])
    np.testing.assert_array_equal(env.step.call_args.args[0], [*target[:13], 1.1])
    np.testing.assert_array_equal(env.last_info["robot_state"]["qpos_target14"], target)


def test_robocasa_action_renders_only_while_recording(tmp_path):
    env = Mock()
    env.validate_action.return_value = np.zeros(12)
    env.render_camera.return_value = np.ones((2, 2, 3), dtype=np.float32)
    robot = RoboCasaPrimitives(env, workdir=tmp_path, hi_res=False)
    action = [0.0] * 12
    robot.execute_action(action)
    env.render_camera.assert_not_called()
    robot.start_recording()
    robot.execute_action(action)
    frames = robot.stop_recording()
    robot.execute_action(action)
    env.render_camera.assert_called_once_with(
        camera_name="agentview", height=256, width=256, depth=False
    )
    assert len(frames) == 1 and frames[0].dtype == np.uint8


@pytest.mark.parametrize(
    "platform, task_key, task_value, truncated",
    [(robotwin, "task_name", "pick", False), (yam, "task_id", 7, True)],
    ids=["robotwin", "yam"],
)
@pytest.mark.parametrize(
    "event", [{"stop_requested": True}, {"terminal_event": "failure"}]
)
def test_recorded_view_metadata_and_episode_stop(
    tmp_path, platform, task_key, task_value, truncated, event
):
    state = EnvState(tmp_path)
    top = {
        "rgb": np.zeros((2, 3, 3), dtype=np.uint8),
        "world_xyz": np.ones((2, 3, 3)),
        "camera_meta": {"name": "top"},
    }
    if platform is yam:
        top["world_xyz_limitation"] = "fixed camera"
    views = {
        "top": top,
        "left": {"depth": np.ones((3, 4))},
        "right": {"camera_meta": {}},
    }
    record = platform.dump_observation(
        {
            task_key: task_value,
            "task_language": "pick",
            "robot_state": {},
            "views": views,
        },
        env_state=state,
        status={"take_action_cnt": 2, "step_lim": 10, **event},
        log=None,
    )
    assert not record.terminated
    assert record.truncated is truncated
    assert record.state[task_key] == task_value
    assert record.artifacts == {
        "top_rgb.png",
        "top_world_xyz.npy",
        "top_camera_meta.json",
        "left_depth.npy",
        "right_camera_meta.json",
    }
    assert record.state["artifacts"]["left"]["depth"] == str(
        state.artifact_path("left_depth.npy", step=record.step_idx)
    )
    specs = record.state["view_specs"]
    assert set(specs) == {"top", "left"}
    assert specs["left"]["image_shape"] == [3, 4]
    assert specs["top"]["image_shape"] == [2, 3]
    assert specs["top"]["coordinate_space"] == "top"
    assert specs["top"]["pixel_order"] == "row_col"
    if platform is yam:
        assert specs["top"]["world_xyz_limitation"] == "fixed camera"


@pytest.mark.parametrize("platform", [robotwin, yam], ids=["robotwin", "yam"])
def test_recording_failure_discards_only_the_partial_step(tmp_path, platform):
    state = EnvState(tmp_path)
    depth = np.ones((2, 3))
    with state.record_step(state={"step_idx": 0}) as step:
        state.save("top_depth.npy", depth, step=step)
    # The next depth write succeeds before an existing file blocks the map directory.
    state.artifact_path("top_world_xyz.npy", step=1).parent.write_bytes(b"blocked")
    observation = {
        "task_id": 7,
        "task_name": "pick",
        "task_language": "pick",
        "robot_state": {},
        "views": {"top": {"depth": depth * 2, "world_xyz": np.zeros((2, 3, 3))}},
    }
    with pytest.raises(RuntimeError, match="failed to record step 1") as exc:
        platform.dump_observation(
            observation,
            env_state=state,
            status={"take_action_cnt": 1, "step_lim": 10},
            log=None,
        )
    assert isinstance(exc.value.__cause__, FileExistsError)
    assert state.latest_step == 0
    np.testing.assert_array_equal(state.load("top_depth.npy", step=0), depth)
    assert not state.artifact_path("top_depth.npy", step=1).exists()


@pytest.mark.parametrize("platform", ["libero", "robocasa", "robotwin"])
def test_recording_slices_are_independent_across_episodes(tmp_path, platform):
    first, second = (np.full((2, 3, 3), n, dtype=np.uint8) for n in (1, 2))
    env = Mock()
    if platform == "libero":
        robot = LiberoPrimitives(env, None, Mock(), check_cancelled=lambda: None)
    elif platform == "robocasa":
        env.render_camera.return_value = first
        robot = RoboCasaPrimitives(env, workdir=tmp_path, hi_res=False)
    else:
        robot = RoboTwinPrimitives(env=env, seed=0, check_cancelled=lambda: None)

    def record(image):
        robot.record_frame({"main_images": image} if platform == "libero" else image)

    robot.start_recording()
    assert robot.frame_slice(0) == []
    if platform == "robocasa":
        robot.record_frame()
    else:
        record(first)
    cursor = robot.recorded_frame_count()
    record(second)
    if platform == "robocasa":
        env.render_camera.assert_called_once()
    assert cursor == 1 and robot.recorded_frame_count() == 2
    clip = robot.frame_slice(cursor)
    episode = robot.stop_recording()
    assert robot.recorded_frame_count() == 0
    robot.start_recording()
    record(first)
    robot.start_recording()
    assert robot.stop_recording() == []
    np.testing.assert_array_equal(clip, [second])
    assert clip[0] is episode[1]
    np.testing.assert_array_equal(episode, [first, second])
