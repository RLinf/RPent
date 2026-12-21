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

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.robotwin.rollout import open_episode
from rpent.robots.base import get_robot_spec
from rpent.spatial.orientation import quat_to_rotmat, rotmat_to_wxyz


def test_missing_robotwin_assets_are_a_host_error(monkeypatch):
    monkeypatch.delenv("ROBOTWIN_ASSETS_PATH", raising=False)
    with (
        pytest.raises(RuntimeError, match="ROBOTWIN_ASSETS_PATH"),
        open_episode({"task_name": "lift", "seed": 0}),
    ):
        pytest.fail("started RoboTwin without assets")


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
    assert (
        resolve_robotwin_full_description(
            task,
            task_info={"A": "box", "B": "blue", "a": "right"},
            raw_full_description="   ",
            object_loader=lambda key: {"seen": [key]},
        )
        == ""
    )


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
    poses = [
        Rotation.from_euler("xyz", [1.0, 0.0, 0.0]).as_matrix(),
        np.eye(3),
    ]
    quats = [rotmat_to_wxyz(mat) for mat in poses]
    np.testing.assert_allclose(quats[1], [1, 0, 0, 0])
    for q, mat in zip(quats, poses, strict=True):
        np.testing.assert_allclose(quat_to_rotmat(q), mat, atol=1e-12)


def test_ended_reason_reported_when_episode_ends_mid_action():
    from types import SimpleNamespace

    from robots.robotwin.rollout import RoboTwinPrimitives

    prim = object.__new__(RoboTwinPrimitives)
    prim._max_episode_steps = 10
    prim.env_steps = 9
    prim._success = False
    prim._check_cancelled = lambda: None
    prim.env = SimpleNamespace(
        truncated=False,
        last_info={
            "episode_status": {"eval_success": False},
            "robot_state": {
                "left_tcp_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "left_eef_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "qpos_target14": np.zeros(14),
            },
        },
        plan_arm_path=lambda arm, pose: {
            "status": "Success",
            "position": np.zeros((2, 6)),
            "velocity": np.zeros((2, 6)),
        },
        chunk_step=lambda *a, **kw: (None, 0.0, False, False, {"executed_actions": 1}),
        measured_grippers=lambda: {"left": {"opening": 0.9}},
    )
    prim._execute_arm_path = lambda arm, pos, vel: setattr(prim, "env_steps", 10)
    move_res = prim._move_arm(
        "left",
        np.array(
            [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
        ),
    )
    assert move_res.data["status"] == "partial"
    assert move_res.data["reason"] == "truncated"

    prim.env_steps = 9
    prim._success = False

    def step_to_success(*a, **kw):
        prim._success = True
        return (None, 1.0, True, False, {"executed_actions": 1})

    prim.env.chunk_step = step_to_success
    grip_res = prim.set_gripper("left", 0.0)
    assert grip_res.data["status"] == "partial"
    assert grip_res.data["reason"] == "terminated"


def test_blank_task_info_values_normalize_to_none():
    from robots.robotwin.instructions import resolve_robotwin_full_description

    resolved = resolve_robotwin_full_description(
        "place_a2b_left",
        task_info={"info": {"{A}": "   ", "{B}": ""}},
        raw_full_description="Put <object A> to the left of <object B>.",
    )
    assert "Target object" not in resolved
    assert "Put object A to the left of object B." in resolved
