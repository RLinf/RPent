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


"""Measured frame and prompt contracts without simulator imports."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.tools.r1.geometry import quaternion_wxyz, rotation_from_wxyz
from robots.robotwin.r1 import open_episode
from rpent.robots.base import get_robot_spec


def test_robotwin_full_description_sanitization_and_dynamic_instantiation():
    from robots.robotwin.instructions import (
        resolve_robotwin_full_description,
        sanitize_full_description,
    )

    dirty = "Place <the geen block> on <the red mat> (THIS MUST BE REFERRED TO) using BOTH!!! arms simultaneously!!!"
    clean = sanitize_full_description(dirty)
    assert "<" not in clean and ">" not in clean
    assert "THIS MUST BE REFERRED TO" not in clean
    assert "green block" in clean
    assert "BOTH!!!" not in clean and "simultaneously!!!" not in clean

    # Dynamic instantiation for place_a2b_left ({A} & {B})
    resolved = resolve_robotwin_full_description(
        "place_a2b_left",
        task_info={"info": {"{A}": "blue mug", "{B}": "wooden coaster"}},
        raw_full_description="Put <object A> to the left of <object B>.",
    )
    assert "blue mug" in resolved and "wooden coaster" in resolved
    assert "<" not in resolved

    # Dynamic placeholder {a} expansion in put_object_cabinet
    resolved_cab = resolve_robotwin_full_description(
        "put_object_cabinet",
        task_info={"info": {"{A}": "red apple", "{a}": "left"}},
        raw_full_description="Use {a} to open the cabinet and place the target inside.",
    )
    assert (
        "{a}" not in resolved_cab
        and "left arm" in resolved_cab
        and "red apple" in resolved_cab
    )


@pytest.mark.parametrize(
    "task, phrase",
    [
        ("place_container_plate", "Target container: an amber bowl."),
        ("place_object_scale", "Target object: an amber bowl."),
        ("place_mouse_pad", "Target mat color: blue."),
        ("adjust_bottle", "the right arm"),
    ],
)
def test_description_uses_the_scene_target_and_arm(task, phrase):
    from robots.robotwin.instructions import resolve_robotwin_full_description

    result = resolve_robotwin_full_description(
        task,
        task_info={"A": "box", "B": "blue", "a": "right"},
        raw_full_description="Use the correct arm.",
        object_loader=lambda key: {"seen": ["an amber bowl" if key == "blue" else key]},
    )
    assert phrase in result


def test_dual_arm_camera_contract_uses_robot_spec():
    assert get_robot_spec("robotwin").open_episode is not None
    with pytest.raises(ValueError, match="task name"):
        with open_episode({"task_name": "../invalid", "seed": 12}):
            pytest.fail("invalid task reached the simulator")
    with pytest.raises(ValueError, match="render_quality"):
        with open_episode(
            {"task_name": "adjust_bottle", "seed": 0}, render_quality="bad"
        ):
            pytest.fail("invalid quality reached the simulator")


def test_batched_quaternions_round_trip():
    pose = Rotation.from_euler("xyz", [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    native = quaternion_wxyz(pose)
    np.testing.assert_allclose(native[1], [1, 0, 0, 0])
    np.testing.assert_allclose(rotation_from_wxyz(native).as_matrix(), pose.as_matrix())


def test_grasp_frame_from_mounted_links_and_box_contacts():
    from robots.robotwin.calibration import RobotwinFrame, robotwin_calibration

    def box(position, half):
        def pose(point):
            matrix = np.eye(4)
            matrix[:3, 3] = point
            return SimpleNamespace(p=point, to_transformation_matrix=lambda: matrix)

        shape = SimpleNamespace(half_size=half, get_local_pose=lambda: pose([0, 0, 0]))
        return SimpleNamespace(
            get_pose=lambda: pose(position), get_collision_shapes=lambda: [shape]
        )

    robot = SimpleNamespace()
    for arm, y in (("left", 0.2), ("right", -0.2)):
        mount = box([0, y, 0], [0.01] * 3)
        setattr(robot, arm + "_arm_joints", [SimpleNamespace(parent_link=mount)])
        setattr(robot, "get_" + arm + "_tcp_pose", lambda: [0, 0, 0.1, 1, 0, 0, 0])
        setattr(robot, "get_" + arm + "_ee_pose", lambda: [0, 0, 0, 1, 0, 0, 0])
        fingers = [box([0, dy, 0.1], [0.01] * 3) for dy in (-0.03, 0.03)]
        setattr(
            robot,
            arm + "_gripper",
            [(SimpleNamespace(child_link=link), 1, 0) for link in fingers],
        )
    task = SimpleNamespace(robot=robot, table=box([0, 0, -0.05], [0.5, 0.5, 0.05]))
    calibration = robotwin_calibration(task)
    frame = RobotwinFrame.from_calibration(calibration)
    assert frame.coordinates.table_height_m == 0
    for arm in ("left", "right"):
        offsets = calibration["pad_offsets_in_finger_m"][arm]
        np.testing.assert_allclose(offsets, [[0, 0.01, 0], [0, -0.01, 0]], atol=1e-12)
        tcp = getattr(robot, "get_" + arm + "_tcp_pose")()
        model = frame.model_pose(tcp, arm)
        target = frame.world_target(model["xyz"], model["orientation_rpy"], tcp, arm)
        np.testing.assert_allclose(target, tcp, atol=0.0002)
