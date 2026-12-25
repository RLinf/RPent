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

"""Observable differences between robot adapters using the same helpers."""

import numpy as np
import pytest

from robots.franka.perception import pose7_to_matrix
from robots.robodojo import tools as robodojo
from robots.robotwin import tools as robotwin
from robots.yam import tools as yam
from robots.yam.geometry import matrix_to_xyz_wxyz, pose_to_matrix
from rpent.session import EnvState


def test_pose_adapters_keep_quaternion_order_and_normalization():
    # Both encode a 90-degree rotation around Z, in wxyz and xyzw order.
    expected = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    np.testing.assert_allclose(
        pose_to_matrix([1, 2, 3, 2, 0, 0, 2]), expected, atol=1e-14
    )
    np.testing.assert_allclose(
        pose7_to_matrix([1, 2, 3, 0, 0, 2, 2]), expected, atol=1e-14
    )


def test_pose_adapters_keep_their_missing_position_policy():
    assert np.isnan(pose7_to_matrix([np.nan, 2, 3, 0, 0, 0, 1])[0, 3])
    with pytest.raises(ValueError, match="target_pose must contain only finite values"):
        pose_to_matrix([np.nan, 2, 3, 1, 0, 0, 0])


def test_yam_keeps_a_positive_scalar_for_positive_trace_rotations():
    # At -110 degrees the largest quaternion component is the negative X component.
    angle = np.deg2rad(-110) / 2
    pose = [1, 2, 3, np.cos(angle), np.sin(angle), 0, 0]
    np.testing.assert_allclose(
        matrix_to_xyz_wxyz(pose_to_matrix(pose)), pose, atol=1e-12
    )


def test_only_robotwin_accepts_a_neighborhood_without_complete_points(tmp_path):
    state = EnvState(tmp_path)
    # The last point is outside the clipped window at (0, 0).
    world = np.array([[[1, np.nan, 3], [np.nan, 2, np.nan], [99, 99, 99]]])
    with state.record_step(
        state={"step_idx": 0, "artifacts": {"head": {}, "top": {}}}
    ) as step:
        state.save("head_world_xyz.npy", world, step=step)
        state.save("top_world_xyz.npy", world, step=step)

    result = robotwin.sample_world_xyz(state, view="head", pixels=[[0, 0]])
    sample = result.data["samples"][0]
    assert sample["valid"] and sample["xyz"] == [1, 2, 3]
    assert sample["valid_points"] == 0 and sample["valid_coordinates"] == [1, 1, 1]
    box = robotwin.query_world_map(state, view="head", bbox=[0, 0, 1, 2])
    assert box.data["error"]["code"] == "no_valid_world_points"
    for platform, view in [(robodojo, "head"), (yam, "top")]:
        result = platform.sample_world_xyz(state, view=view, pixels=[[0, 0]])
        assert result.data["error"]["code"] == "no_valid_world_points"


@pytest.mark.parametrize(
    "platform, view, name, missing",
    [
        (robotwin, "head", "RoboTwin", "RoboTwin state artifact"),
        (yam, "top", "YAM", "YAM state"),
    ],
)
def test_world_map_errors_keep_the_platform_name(
    tmp_path, platform, view, name, missing
):
    state = EnvState(tmp_path)
    result = platform.query_world_map(state, view=view, bbox=[0, 0, 1, 2])
    assert result.data["error"] == {
        "code": "state_not_found",
        "message": f"The requested {missing} does not exist.",
        "step": -1,
    }
    with state.record_step(state={"step_idx": 0, "artifacts": {view: {}}}) as step:
        state.save(f"{view}_world_xyz.npy", np.zeros((2, 3)), step=step)
    error = platform.sample_world_xyz(state, view=view, pixels=[[0, 0]]).data["error"]
    assert error["code"] == "world_xyz_shape"
    assert error["message"] == f"A {name} world map must have shape [H,W,3]."
    assert error["actual_shape"] == [2, 3]


@pytest.mark.parametrize("platform", [robotwin, yam], ids=["robotwin", "yam"])
def test_observation_records_mixed_views_and_platform_metadata(tmp_path, platform):
    state = EnvState(tmp_path)
    top = {"rgb": np.zeros((2, 3, 3), dtype=np.uint8), "world_xyz": np.ones((4, 6, 3))}
    if platform is yam:
        top["world_xyz_limitation"] = "fixed camera"
    record = platform.dump_observation(
        {
            "task_id": 7,
            "task_name": "pick",
            "task_language": "pick",
            "robot_state": {},
            "truncated": False,
            "views": {
                "top": top,
                "left": {"depth": np.ones((3, 4))},
                "right": {"camera_meta": {}},
            },
        },
        env_state=state,
        status={"stop_requested": True, "take_action_cnt": 2, "step_lim": 10},
        log=None,
    )
    assert not record.terminated
    assert record.truncated is (platform is yam)
    assert record.artifacts == {
        "top_rgb.png",
        "top_world_xyz.npy",
        "left_depth.npy",
        "right_camera_meta.json",
    }
    specs = record.state["view_specs"]
    assert set(specs) == {"top", "left"}
    assert specs["top"]["image_shape"] == [2, 3]
    assert specs["left"] == {
        "image_shape": [3, 4],
        "coordinate_space": "left",
        "pixel_order": "row_col",
    }
    assert record.state["artifacts"]["left"]["depth"] == str(
        state.artifact_path("left_depth.npy", step=0)
    )
    if platform is yam:
        assert specs["top"]["world_xyz_limitation"] == "fixed camera"
