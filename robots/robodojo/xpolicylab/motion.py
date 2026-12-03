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

"""Policy-side cuRobo planning for official RoboDojo observations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


class MotionPlanner:
    """Load the fixed robot and simulator configuration on first motion."""

    def __init__(self, runtime_root: str | Path | None) -> None:
        self.runtime_root = runtime_root
        self.planner = None
        self.robots = None

    def _initialize(self, arm: str) -> None:
        from env.planner_manager.curobo_planner import CuroboPlanner

        if self.runtime_root is None:
            from env.global_configs import ROOT_DIR

            self.runtime_root = ROOT_DIR
        root = Path(self.runtime_root)
        config = yaml.safe_load((root / "env_cfg/robot/dual_x5.yml").read_text())
        self.robots = dict(zip(("left", "right"), config["robots"], strict=True))
        robot_dir = root / "Assets/Robots/x5"
        spec = yaml.safe_load((robot_dir / "robot_config.yml").read_text())
        sim = yaml.safe_load((root / "env_cfg/sim/sim_config.yml").read_text())
        self.planner = CuroboPlanner(
            robot_origin_pose=[0, 0, 0, 1, 0, 0, 0],
            active_joints_name=spec["arm_joints_name"],
            all_joints=spec["arm_joints_name"] + spec["gripper_joints_name"],
            dt=sim["dt"],
            yml_path=str(robot_dir / "curobo.yml"),
            table_height=0.74 - self.robots[arm]["default_root_pos"][2],
        )

    def plan_arm_path(
        self, arm: str, target_pose: list[float], joints: list[float]
    ) -> dict[str, Any]:
        """Plan a world-frame link6 target from actual joint feedback."""
        if self.planner is None:
            self._initialize(arm)
        robot = self.robots[arm]
        target = np.asarray(target_pose, dtype=float)
        if (
            target.shape != (7,)
            or not np.isfinite(target).all()
            or np.linalg.norm(target[3:]) < 1e-8
        ):
            raise ValueError("Expected finite xyz + nonzero wxyz quaternion")
        target[3:] /= np.linalg.norm(target[3:])
        return self.planner.plan_path(
            curr_joint_pos=joints,
            target_ee_pose=target.tolist(),
            real_robot_pose=robot["default_root_pos"] + robot["default_root_rot"],
        )
