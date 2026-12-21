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
from robots.robocasa import rollout as r1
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
        eef_site_id={"right": 1},
        robot_model=SimpleNamespace(eef_name={"right": "hand"}),
    )
    model = SimpleNamespace(
        jnt_range=np.array([[0, 0.04], [-0.04, 0]]),
        joint_name2id=["a", "b", "mobilebase0_joint_mobile_yaw"].index,
        jnt_axis=np.array([[1.0, 0, 0], [-1.0, 0, 0], [0.0, 0, 1.0]]),
        jnt_bodyid=[3, 4, 0],
        body_name2id=[
            "mobilebase0_base",
            "mobilebase0_support",
            "hand",
            "left_pad",
            "right_pad",
        ].index,
        site_name2id=["mobilebase0_center", "grip_site"].index,
        site_bodyid=[1, 2],
        geom_id2name=lambda i: "",
        body_id2name=[
            "mobilebase0_base",
            "mobilebase0_support",
            "hand",
            "left_pad",
            "right_pad",
        ].__getitem__,
        get_joint_qpos_addr=lambda name: 0,
    )
    data = SimpleNamespace(
        site_xpos=np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 1.1]]),
        site_xmat=np.tile(np.eye(3), (2, 1, 1)),
        body_xpos=np.zeros((5, 3)),
        body_xmat=np.tile(np.eye(3), (5, 1, 1)),
        xanchor=np.zeros((3, 3)),
        qpos=[0.1],
    )
    data.body_xpos[2] = [0.4, 0, 0.1]
    return SimpleNamespace(
        robots=[robot],
        control_freq=20,
        model=SimpleNamespace(mujoco_arena=None),
        sim=SimpleNamespace(model=model, data=data),
        counter=SimpleNamespace(get_ext_sites=lambda relative: {3: [0, 0, 0.8]}),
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
    base = controller.parts["base"]
    low, high = base.actuator_min, base.actuator_max
    bias, weight = 0.5 * (high + low), 0.5 * (high - low)
    # Pinned MobileBaseJointVelocityController.set_goal multiplies action by R_z(-theta).
    theta = np.pi / 2
    applied = bias + weight * (
        Rotation.from_euler("z", -theta).as_matrix() @ move["base"]
    )
    np.testing.assert_allclose(
        applied,
        Rotation.from_euler("z", theta).as_matrix() @ np.array([0.2, 0.1, 0.3]),
        atol=1e-7,
    )
    np.testing.assert_allclose(move["torso"], [0.2])

    # With unequal limits a diagonal heading distinguishes the two yaw signs.
    base.init_ori = Rotation.from_euler("z", np.pi / 4).as_matrix()
    move = controller.action(velocity=[0.2, 0, 0], grip=0.2)
    theta = np.pi / 4
    applied = bias + weight * (
        Rotation.from_euler("z", -theta).as_matrix() @ move["base"]
    )
    np.testing.assert_allclose(
        applied,
        Rotation.from_euler("z", theta).as_matrix() @ np.array([0.2, 0, 0]),
        atol=1e-7,
    )


class Kitchen(env_server.RoboCasaEnvFacade):
    def __init__(self, *args, **kwargs):
        BaseEnvFacade.__init__(self)
        self.env = _native()
        self.closed = False
        self.count = 0
        self._meta = kwargs
        self.steps = []
        self.reads = 0
        self.lose_reply = False
        self.blocked = False

    def reset(self):
        self.count += 1
        return {"robot0_gripper_qpos": [0.04, -0.04]}

    def step(self, flat_action):
        self.steps.append(flat_action)
        if self.lose_reply:
            raise ConnectionError("lost acknowledgement")
        if self.blocked:
            return {}, 0, False, {}
        base_cmd = flat_action.get("base")
        if base_cmd is not None:
            part = self.env.robots[0].composite_controller.part_controllers["base"]
            _, curr = part.get_base_pose()
            theta = np.arctan2(curr[1, 0], curr[0, 0]) - np.arctan2(
                part.init_ori[1, 0], part.init_ori[0, 0]
            )
            low, high = part.actuator_min, part.actuator_max
            goal = Rotation.from_euler("z", -theta).as_matrix() @ np.asarray(base_cmd)
            vel = 0.5 * (high + low) + 0.5 * (high - low) * goal
            dt = 1.0 / self.env.control_freq
            # Slide joints translate along init_ori; yaw rotates mobilebase0_base around xanchor.
            dxy = part.init_ori[:2, :2] @ (vel[:2] * dt)
            self.env.sim.data.xanchor[2, :2] += dxy
            self.env.sim.data.site_xpos[:, :2] += dxy
            dyaw = float(vel[2] * dt)
            if dyaw:
                new_rot = (
                    Rotation.from_matrix(self.env.sim.data.body_xmat[0])
                    * Rotation.from_euler("z", dyaw)
                ).as_matrix()
                self.env.sim.data.body_xmat[0] = new_rot
                part.get_base_pose = lambda r=new_rot: (None, r)
            # mobilebase0_base origin sits +0.21 m in front of joint_mobile_yaw.
            self.env.sim.data.body_xpos[0] = self.env.sim.data.xanchor[2] + (
                self.env.sim.data.body_xmat[0] @ np.array([0.21, 0.0, 0.0])
            )
        lift = flat_action.get("torso", [0])[0] * 0.025
        self.env.sim.data.site_xpos[:, 2] += lift
        self.env.sim.data.qpos[0] += lift
        return {"robot0_gripper_qpos": [0.04, -0.04]}, 0, False, {}

    def get_task_language(self):
        return "Pick up the cup."

    def check_success(self):
        return False

    def render_camera(self, camera_name, height, width, depth):
        self.reads += 1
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


def test_invalid_budget_fails_before_opening_the_kitchen(monkeypatch):
    monkeypatch.setattr(
        r1, "RoboCasaEnvFacade", lambda *a, **kw: pytest.fail("started")
    )
    with (
        pytest.raises(ValueError, match="max_episode_steps"),
        r1.open_episode({"task_name": "PickPlace", "seed": 8}, max_episode_steps=0),
    ):
        pytest.fail("invalid budget accepted")


def test_bad_native_controller_closes_the_kitchen(monkeypatch):
    kitchen = Kitchen(camera_h=4, camera_w=6)
    kitchen.env.control_freq = 0
    monkeypatch.setattr(r1, "RoboCasaEnvFacade", lambda *a, **kw: kitchen)
    with (
        pytest.raises(RuntimeError, match="control frequency"),
        r1.open_episode({"task_name": "PickPlace", "seed": 8}),
    ):
        pytest.fail("invalid controller reached the agent")
    assert kitchen.closed


@pytest.fixture
def mobile(monkeypatch):
    kitchen = Kitchen(camera_h=4, camera_w=6)
    monkeypatch.setattr(r1, "RoboCasaEnvFacade", lambda *a, **kw: kitchen)
    with r1.open_episode(
        {"task_name": "PickPlace", "seed": 8},
        max_episode_steps=8,
        native_image_size=True,
    ) as kit:
        yield kitchen, kit
    assert kitchen.closed


def test_stalled_base_reports_measured_shortfall_and_stops(mobile):
    kitchen, kit = mobile
    kit.initial_observation()
    kitchen.blocked = True
    result = kit.adapter.move_base(0.35, duration_s=0.3)
    assert result.data["reason"] == "limited_motion"
    assert result.data["translation_shortfall_m"] == pytest.approx(0.0875)
    assert not np.any(kitchen.steps[-1]["base"])


@pytest.mark.parametrize(
    ("max_steps", "reason", "steps"),
    [(8, "budget_exhausted", 8), (64, "blocked_or_joint_limit", 12)],
)
def test_stalled_lift_respects_the_remaining_steps(mobile, max_steps, reason, steps):
    kitchen, kit = mobile
    kit.initial_observation()
    kitchen.blocked = True
    arm = kit.adapter
    arm._max_episode_steps = max_steps
    result = arm.move_lift(0.12)
    assert result.data["reason"] == reason
    assert result.data["height_error_m"] == 0.12
    assert len(kitchen.steps) == steps and not np.any(kitchen.steps[-1]["torso"])


def test_one_remaining_step_is_reserved_for_stopping_the_base(mobile):
    kitchen, kit = mobile
    kit.initial_observation()
    arm = kit.adapter
    arm.env_steps = arm._max_episode_steps - 1
    result = arm.move_base(0.2, duration_s=0.2)
    assert result.data["reason"] == "budget_exhausted"
    assert result.data["executed_steps"] == len(kitchen.steps) == 1
    assert not np.any(kitchen.steps[0]["base"])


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


def test_base_limits_stop_motion_before_the_remaining_budget_is_spent(mobile):
    kitchen, kit = mobile
    part = kitchen.env.robots[0].composite_controller.part_controllers["base"]
    part.get_base_pose = lambda: (
        None,
        Rotation.from_euler("z", np.pi / 4 if kitchen.steps else 0).as_matrix(),
    )
    part.actuator_max = np.array([0.35, 0.35, 0.5])
    part.actuator_min = -part.actuator_max
    kit.initial_observation()
    result = kit.adapter.move_base(0.35, 0.35, duration_s=1)
    assert result.data["reason"] == "limited_motion"
    assert result.data["executed_steps"] == len(kitchen.steps) == 2
    assert not np.any(kitchen.steps[-1]["base"]) and not kit.adapter.ended


def test_mobile_episode_resets_once_and_refreshes_coordinates(mobile):
    kitchen, kit = mobile
    opening = kit.initial_observation()
    assert len(opening.images) == kitchen.reads == 3 and kitchen.count == 1
    assert "jaw_mm" not in opening.data["state"]
    assert opening.data["state"]["finger_gap_cm"] == pytest.approx(8.0)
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
    # Base starts rotated +90 deg in _native(), so local +vx moves along world +Y.
    assert kitchen.env.sim.data.site_xpos[0, 1] == pytest.approx(0.03)
    assert kitchen.reads == 6
    assert not np.any(kitchen.steps[-1]["base"])
    assert result.data["coordinates"]["frame_version"] > 0
    assert not kitchen.closed


def test_pure_yaw_turn_tracks_pivot_anchor_not_offset_base_body(monkeypatch):
    kitchen = Kitchen(camera_h=4, camera_w=6)
    kitchen.env.robots[0].composite_controller.part_controllers[
        "base"
    ].get_base_pose = lambda: (None, np.eye(3))
    kitchen.env.sim.data.body_xpos[0] = [0.21, 0.0, 0.0]
    monkeypatch.setattr(r1, "RoboCasaEnvFacade", lambda *a, **kw: kitchen)
    with r1.open_episode(
        {"task_name": "PickPlace", "seed": 8},
        max_episode_steps=30,
        native_image_size=True,
    ) as kit:
        kit.initial_observation()
        result = kit.adapter.move_base(0.0, 0.0, yaw_rate=0.5, duration_s=1.0)
        assert result.data["status"] == "commanded"
        assert result.data["translation_error_m"] == pytest.approx(0.0, abs=1e-4)
        assert result.data["yaw_change_rad"] == pytest.approx(0.475, abs=1e-3)


def test_raised_mount_and_arm_report_the_same_measured_pose(mobile):
    kitchen, kit = mobile
    kit.initial_observation()
    arm = kit.adapter
    result = arm.move_lift(0.05, duration_s=0.25)
    assert result.data["status"] == "reached"
    assert result.data["mount_height_change_m"] == pytest.approx(0.05)
    assert result.data["executed_steps"] == len(kitchen.steps)
    assert arm.move_to(arm.robot_state()["pose"]["xyz"]).data["env_steps"] == 0
    assert arm.set_gripper(0.0).data["reason"] == "blocked"
    assert kitchen.steps[-1]["right_gripper"][0] > 0


def test_kitchen_without_a_counter_uses_the_floor_not_an_appliance(monkeypatch):
    kitchen = Kitchen(camera_h=4, camera_w=6)
    env = kitchen.env
    env.counter = None
    model, data = env.sim.model, env.sim.data
    model.ngeom = 2
    model.geom_id2name = ["slotR_floor", "floor"].__getitem__
    model.geom_type = [6, 0]
    model.geom_bodyid = [1, 0]
    model.geom_contype = [1, 1]
    model.geom_size = np.ones((2, 3))
    data.geom_xmat = [np.eye(3)] * 2
    data.geom_xpos = [[0, 0, 0.4], [0, 0, -0.1]]
    monkeypatch.setattr(r1, "RoboCasaEnvFacade", lambda *a, **kw: kitchen)
    with r1.open_episode(
        {"task_name": "PickPlace", "seed": 8}, include_jaw_mm=True
    ) as kit:
        first = kit.initial_observation()
        assert first.data["state"]["jaw_mm"] == 80
        assert "finger_gap_cm" not in first.data["state"]
        assert (
            kit.adapter.control.coordinate_calibration()["support_surface_source"]
            == "floor"
        )


def test_mobile_batch_argument_hint_covers_all_mobile_actions(mobile):
    _, kit = mobile
    hint = kit.argument_hints["execute_actions"]
    for token in ("move_base", "move_lift", "move_to", "set_gripper", "observe"):
        assert token in hint


def test_open_episode_validates_seed_range_and_ignores_rldx_reset_seed(monkeypatch):
    import sys
    from types import ModuleType

    with (
        pytest.raises(ValueError, match="seed"),
        r1.open_episode({"task_name": "PickPlace", "seed": 2**32}),
    ):
        pytest.fail("out-of-range seed accepted")

    fake_env = SimpleNamespace(seed=7, rng=None, reset=lambda: {"ok": True})
    fake_robocasa = ModuleType("robocasa")
    fake_rc_envs = ModuleType("robocasa.environments")
    fake_rc_kitchen_pkg = ModuleType("robocasa.environments.kitchen")
    fake_rc_kitchen = ModuleType("robocasa.environments.kitchen.kitchen")

    class FakeKitchen:
        pass

    class KnownTaskEnv(FakeKitchen):
        pass

    fake_rc_kitchen.Kitchen = FakeKitchen
    fake_robosuite = ModuleType("robosuite")
    fake_robosuite.make = lambda **kw: fake_env
    fake_controllers = ModuleType("robosuite.controllers")
    fake_controllers.load_composite_controller_config = lambda **kw: {}
    fake_envs = ModuleType("robosuite.environments")
    fake_base = ModuleType("robosuite.environments.base")
    fake_base.REGISTERED_ENVS = {"KnownTask": KnownTaskEnv, "Lift": object}
    for name, mod in (
        ("robocasa", fake_robocasa),
        ("robocasa.environments", fake_rc_envs),
        ("robocasa.environments.kitchen", fake_rc_kitchen_pkg),
        ("robocasa.environments.kitchen.kitchen", fake_rc_kitchen),
        ("robosuite", fake_robosuite),
        ("robosuite.controllers", fake_controllers),
        ("robosuite.environments", fake_envs),
        ("robosuite.environments.base", fake_base),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    for bad_task in ("NoSuchTask", "Lift"):
        with pytest.raises(ValueError, match="Unknown RoboCasa task"):
            r1.open_episode({"task_name": bad_task, "seed": 3}).__enter__()

    monkeypatch.setenv("RLDX_RESET_SEED", "999999")
    facade = env_server.RoboCasaEnvFacade(
        "KnownTask", seed=7, respect_reset_seed_env=False
    )
    facade.reset()
    assert fake_env.seed == 7
    assert fake_env.rng is None

    seen_kwargs: list[dict] = []

    def capture_facade(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return Kitchen(camera_h=4, camera_w=6)

    monkeypatch.setattr(r1, "RoboCasaEnvFacade", capture_facade)
    with r1.open_episode({"task_name": "KnownTask", "seed": 7}):
        pass
    assert seen_kwargs == [
        {
            "split": "target",
            "seed": 7,
            "camera_h": 1024,
            "camera_w": 1024,
            "respect_reset_seed_env": False,
        }
    ]


def test_native_success_does_not_query_env_after_infrastructure_error(mobile):
    kitchen, kit = mobile
    kit.initial_observation()
    calls = 0

    def counting_success():
        nonlocal calls
        calls += 1
        return True

    kitchen.check_success = counting_success
    prim = kit.adapter
    prim.record_failure({"action": "move_to", "message": "lost reply"})
    assert prim.native_success() is False
    assert calls == 0


def test_open_episode_validates_render_quality_and_preserves_cache_on_error(
    monkeypatch,
):
    from unittest.mock import Mock

    cache = Mock()
    monkeypatch.setattr(
        r1, "RoboCasaEnvFacade", lambda *a, **kw: pytest.fail("should not start")
    )
    with (
        pytest.raises(ValueError, match="render_quality"),
        r1.open_episode(
            {"task_name": "PickPlace", "seed": 8},
            cache=cache,
            render_quality="bad",
        ),
    ):
        pytest.fail("invalid render_quality accepted")
    cache.close.assert_not_called()

    def reject(*args, **kwargs):
        raise ValueError("Unknown RoboCasa task")

    monkeypatch.setattr(r1, "RoboCasaEnvFacade", reject)
    with (
        pytest.raises(ValueError, match="Unknown RoboCasa task"),
        r1.open_episode({"task_name": "MissingTask", "seed": 8}, cache=cache),
    ):
        pytest.fail("invalid task accepted")
    cache.close.assert_not_called()
