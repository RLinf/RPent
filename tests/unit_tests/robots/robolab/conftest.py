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

"""A single deterministic plant behind the real RoboLab RPC facade."""

from __future__ import annotations

import numpy as np
import pytest

from robots.robolab.env_client import RoboLabEnvClient
from robots.robolab.env_server import RoboLabEnvFacade
from robots.robolab.tcp_calibration import POSE_CONTRACT
from robots.robolab.toolkit import RoboLabToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir


class Plant:
    """Use Cartesian pose as seven synthetic joints to make stale reads visible."""

    supports_droid_motion = True
    action_bounds = {"low": np.full(8, -10.0), "high": np.full(8, 10.0)}
    meta = {"task": "BananaInBowlTask", "seed": 0}

    def __init__(self):
        self.episode = 0
        self.actions = []
        self.calls = []
        self.after_rpc = {}
        self.stalled = False
        self.reject_ik = False
        self.finish_at = None
        self.success = None
        self.grip = 0
        self.finger_angles = [0.3]

    def connect(self):
        self.facade = RoboLabEnvFacade(self, self.meta)
        return RoboLabEnvClient(self, expected_meta=self.meta)

    def call(self, method, args=(), kwargs=None, **options):
        self.calls.append(method)
        reply = self.facade._dispatch(method, args, kwargs or {})
        if method in self.after_rpc:
            self.after_rpc[method](reply)
        return reply

    @property
    def finger_angle(self):
        return self.finger_angles[min(len(self.actions), len(self.finger_angles) - 1)]

    def _obs(self):
        image = np.full((1, 6, 8, 3), len(self.actions), dtype=np.uint8)
        return {
            "states": np.array([[*self.joints, self.finger_angle]]),
            "task_descriptions": ["Put the banana in the bowl."],
            "main_images": image,
            "wrist_images": image.copy(),
        }

    def reset(self):
        self.episode += 1
        self.actions.clear()
        self.joints = [0.0, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0]
        return self._obs(), {}

    def get_status(self):
        done = len(self.actions) == self.finish_at
        return [
            {
                "steps": len(self.actions),
                "step_limit": 100,
                "success": self.success if done else None,
                "terminated": done and self.success is True,
                "truncated": done and self.success is not True,
            }
        ]

    def motion_state(self):
        return {
            "episode_id": str(self.episode),
            "state_id": f"{self.episode}:{len(self.actions)}",
            "control_steps": len(self.actions),
            "task_status": self.get_status()[0],
            "robot": {
                "pose_contract": POSE_CONTRACT,
                "eef_position_world_m": self.joints[:3],
                "eef_quaternion_xyzw": self.joints[3:],
                "arm_joint_positions_rad": self.joints.copy(),
                "gripper_joint_positions_rad": [self.finger_angle],
            },
            "arm_limits_rad": np.tile([-2.0, 2.0], (7, 1)),
            "gripper_target_native": self.grip,
        }

    def solve_ik(self, xyz, quaternion_xyzw, expected_state_id):
        current = self.motion_state()["state_id"]
        if current != expected_state_id:
            return {"ok": False, "reason": "stale_state", "state_id": current}
        if self.reject_ik:
            return {"ok": False, "reason": "ik_joint_limit", "state_id": current}
        return {
            "ok": True,
            "joint_positions_rad": [*xyz, *quaternion_xyzw],
            "state_id": current,
        }

    def step(self, action):
        assert action.shape == (1, 8)
        self.actions.append(action[0].copy())
        if not self.stalled:
            self.joints = action[0, :7].tolist()
        self.grip = int(action[0, -1])
        status = self.get_status()[0]
        return self._obs(), [0.0], [status["terminated"]], [status["truncated"]], {}

    def render_camera(self, name):
        return self._obs()["main_images"][0]


@pytest.fixture
def plant():
    return Plant()


@pytest.fixture
def make_toolkit(tmp_path, plant):
    init_output_dir(tmp_path)

    def create(model=None):
        return RoboLabToolkit(
            env=plant.connect(),
            model=model,
            dashboard_events=NullDashboardEventSink(),
            memory=None,
            output_dir=tmp_path,
        )

    return create


@pytest.fixture
def toolkit(make_toolkit):
    return make_toolkit()
