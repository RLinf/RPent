# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab cuRobo motion planner adapter."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robots.robodojo.xpolicylab.motion import MotionPlanner


def test_motion_planner_loads_configuration_once_and_uses_each_arm_pose(
    tmp_path, monkeypatch
):
    robots = [
        {"default_root_pos": [x, 0, 0.1], "default_root_rot": [1, 0, 0, 0]}
        for x in [-1, 1]
    ]
    for name, config in {
        "env_cfg/robot/dual_x5.yml": {"robots": robots},
        "env_cfg/sim/sim_config.yml": {"dt": 0.02},
        "Assets/Robots/x5/robot_config.yml": {
            "arm_joints_name": ["joint"],
            "gripper_joints_name": ["grip"],
        },
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(config))
    factory = Mock()
    monkeypatch.setitem(
        sys.modules,
        "env.planner_manager.curobo_planner",
        SimpleNamespace(CuroboPlanner=factory),
    )
    motion = MotionPlanner(tmp_path)
    factory.assert_not_called()
    plan = factory.return_value.plan_path
    for arm, robot in zip(("left", "right"), robots, strict=True):
        assert (
            motion.plan_arm_path(arm, [1, 2, 3, 0, 2, 0, 0], [0.5]) is plan.return_value
        )
        plan.assert_called_with(
            curr_joint_pos=[0.5],
            target_ee_pose=[1, 2, 3, 0, 1, 0, 0],
            real_robot_pose=robot["default_root_pos"] + robot["default_root_rot"],
        )
    factory.assert_called_once_with(
        robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
        active_joints_name=["joint"],
        all_joints=["joint", "grip"],
        dt=0.02,
        yml_path=str(tmp_path / "Assets/Robots/x5/curobo.yml"),
        table_height=pytest.approx(0.64),
    )
    with pytest.raises(ValueError, match="nonzero"):
        motion.plan_arm_path("left", [0] * 7, [0.5])
    assert plan.call_count == 2
