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


"""Exercise the main RoboCasa client and the physical PandaOmron controller."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.sim.robocasa import env_server
from components.sim.robocasa.calibration import PandaOmron
from robots.robocasa import r1
from rpent.components.env.facade import BaseEnvFacade


def _native():
    def part(bounds, **extra):
        v = np.array(bounds)
        return SimpleNamespace(
            input_type="delta",
            output_min=-v,
            output_max=v,
            input_min=-np.ones_like(v),
            input_max=np.ones_like(v),
            **extra,
        )

    rot = Rotation.from_euler("z", np.pi / 2).as_matrix()
    controller = SimpleNamespace(
        part_controllers={
            "right": part(
                [0.05] * 3 + [0.5] * 3, input_ref_frame="base", origin_ori=rot
            ),
            "base": SimpleNamespace(
                init_ori=np.eye(3),
                get_base_pose=lambda: (None, rot),
                actuator_min=np.array([-2.0, -1.0, -1.0]),
                actuator_max=np.array([2.0, 1.0, 1.0]),
            ),
            "torso": part([0.025]),
            "right_gripper": object(),
        },
        update_state=lambda: None,
        create_action_vector=lambda values: values,
    )
    robot = SimpleNamespace(
        composite_controller=controller,
        gripper={"right": SimpleNamespace(joints=["a", "b"])},
    )
    model = SimpleNamespace(
        jnt_range=np.array([[0, 0.04], [-0.04, 0]]), joint_name2id=["a", "b"].index
    )
    return SimpleNamespace(
        robots=[robot], control_freq=20, sim=SimpleNamespace(model=model)
    )


def test_native_controller_orders_actions_and_inverts_actuator_scaling():
    controller = PandaOmron(_native())
    assert controller.max_gap == pytest.approx(0.08)
    arm = controller.action(arm=[0.025, 0, 0, 0, 0, 0.2], grip=-1.0)
    assert arm["right_gripper"] == [-1.0]
    assert arm["base_mode"] == -1
    np.testing.assert_allclose(arm["right"], [0, -0.5, 0, 0, 0, 0.4], atol=1e-7)
    move = controller.action(velocity=[0.2, 0.1, 0.3], lift=0.005, grip=0.2)
    assert move["base_mode"] == 1
    np.testing.assert_allclose(move["base"], [0.2, 0.05, 0.3])
    np.testing.assert_allclose(move["torso"], [0.2])


class Kitchen(env_server.RoboCasaEnvFacade):
    def __init__(self, *args, **kwargs):
        BaseEnvFacade.__init__(self)
        self.env = _native()
        self.closed = False
        self.count = 0
        self._meta = kwargs
        self.x = 0.0
        self.steps = []
        self.lose_reply = False

    def measured(self):
        return {
            "coordinate_calibration": {
                "base_xyz": [self.x, 0, 0],
                "base_rotation": np.eye(3),
                "table_top_xyz": [0, 0, 0.8],
                "tcp": "grip_site",
            },
            "site_xyz": [self.x + 0.4, 0, 1.1],
            "site_rotation": np.eye(3),
            "wrist_to_site_in_site": [0, 0, 1],
            "jaw_slide_axes_site": [[1, 0, 0], [-1, 0, 0]],
            "mobile_base_xyz": [self.x, 0, 0],
            "mobile_base_rotation": np.eye(3),
            "lift_m": 0.1,
        }

    def reset(self):
        self.count += 1
        return {"robot0_gripper_qpos": [0.04, -0.04]}

    def step(self, flat_action):
        self.steps.append(flat_action)
        if self.lose_reply:
            raise ConnectionError("lost acknowledgement")
        self.x += flat_action["base"][0] / self.env.control_freq
        return {"robot0_gripper_qpos": [0.04, -0.04]}, 0, False, {}

    def get_task_language(self):
        return "Pick up the cup."

    def check_success(self):
        return False

    def render_camera(self, camera_name, height, width, depth):
        colors = np.zeros((4, 6, 3), np.uint8)
        colors[-1] = 255
        return colors, np.full((4, 6), 1.0)

    def get_camera_meta(self, camera_name, height=None, width=None):
        return {
            "intrinsic": [[6, 0, 3], [0, 6, 2], [0, 0, 1]],
            "extrinsic_cam2world": np.eye(4).tolist(),
            "depth_near": 0.01,
            "depth_far": 8,
        }

    def close(self):
        self.closed = True


@pytest.fixture
def mobile(monkeypatch):
    kitchen = Kitchen(camera_h=4, camera_w=6)
    monkeypatch.setattr(r1, "RoboCasaEnvFacade", lambda *a, **kw: kitchen)
    monkeypatch.setattr(
        PandaOmron, "coordinate_calibration", lambda self: kitchen.measured()
    )
    with r1.open_episode(
        {"task_name": "PickPlace", "seed": 8},
        max_episode_steps=8,
        native_image_size=True,
    ) as kit:
        yield kitchen, kit
    assert kitchen.closed


def test_rotated_base_rejects_out_of_range_command_without_stepping(mobile):
    kitchen, kit = mobile
    part = kitchen.env.robots[0].composite_controller.part_controllers["base"]
    part.get_base_pose = lambda: (None, Rotation.from_euler("z", np.pi / 4).as_matrix())
    part.actuator_max = np.array([0.35, 0.35, 0.5])
    part.actuator_min = -part.actuator_max
    kit.initial_observation()
    result = kit.execute_tool(
        "execute_actions",
        {
            "actions": [
                {
                    "action": "move_base",
                    "vx": 35,
                    "vy": 35,
                    "yaw_rate": 0,
                    "duration_s": 0.2,
                }
            ]
        },
    )
    assert not kitchen.steps
    assert result.data["results"][0]["status"] == "error"
    assert kit.infrastructure_error is None and kit.completion_result() is None


@pytest.mark.parametrize(
    "action",
    [
        {"action": "move_base", "vx": 20, "vy": 0, "yaw_rate": 0, "duration_s": 0.2},
        {"action": "move_lift", "delta_cm": 5, "duration_s": 0.2},
    ],
)
def test_uncertain_mobile_step_never_sends_another_command(mobile, action):
    kitchen, kit = mobile
    kit.initial_observation()
    kitchen.lose_reply = True
    kit.execute_tool("execute_actions", {"actions": [action]})
    assert len(kitchen.steps) == 1, action
    assert kit.infrastructure_error is not None


def test_mobile_episode_resets_once_and_refreshes_coordinates(mobile):
    kitchen, kit = mobile
    opening = kit.initial_observation()
    assert len(opening.images) == 3 and kitchen.count == 1
    assert opening.data["coordinates"]["frame_version"] == 0
    result = kit.execute_tool(
        "execute_actions",
        {
            "actions": [
                {
                    "action": "move_base",
                    "vx": 20,
                    "vy": 0,
                    "yaw_rate": 0,
                    "duration_s": 0.2,
                }
            ]
        },
    )
    assert not result.is_error, result.data
    assert len(kitchen.steps) == 4
    assert kitchen.x == pytest.approx(0.03)
    assert not np.any(kitchen.steps[-1]["base"])
    assert result.data["coordinates"]["frame_version"] > 0
    assert not kitchen.closed
