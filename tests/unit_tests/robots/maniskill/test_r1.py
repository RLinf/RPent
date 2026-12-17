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

"""ManiSkill worker schemas, seeded cameras, and native action termination."""

import os
from contextlib import contextmanager

import pytest

from components.sim.maniskill.scene import ManiSkillScene, transform
from components.tools.r1.toolkit import episode_tools
from robots.maniskill.r1 import ManiSkillPrimitives
from rpent.r1.scene import SceneCache
from rpent.robots import get_robot_spec


@pytest.mark.parametrize(
    ("profile", "allowed", "rejected"),
    [
        (
            "arm",
            {"action": "set_gripper", "opening": 0},
            {"action": "move_lift", "delta_cm": 2},
        ),
        (
            "stick",
            {"action": "move_to", "xyz": [2, 4, 8]},
            {"action": "set_gripper", "opening": 0},
        ),
        (
            "dual",
            {"action": "set_gripper", "arm": "left", "opening": 0},
            {"action": "set_gripper", "opening": 0},
        ),
    ],
)
def test_schema_follows_active_robot(profile, allowed, rejected):
    perception = object.__new__(ManiSkillPrimitives)
    perception.cameras = ("base", "wrist")
    perception.depth_cameras = ("base",)
    perception._sam3 = None
    perception.has_gripper = profile != "stick"
    perception.dual_arm = profile == "dual"
    assert "declared actions" in perception.action_hint
    tools = {t.name: t for t in episode_tools(None, perception, 4)}
    assert set(tools) == {"view_env", "back_project", "execute_actions"}
    assert tools["view_env"].input_schema["properties"]["camera"]["enum"] == [
        "base",
        "wrist",
        "all",
    ]
    assert tools["back_project"].input_schema["properties"]["camera"]["enum"] == [
        "base",
        None,
    ]
    batch = tools["execute_actions"]
    assert batch.input_schema["properties"]["observe"]["enum"] == [
        "none",
        "all",
        "base",
        "wrist",
    ]
    batch.args_schema.model_validate({"actions": [allowed], "observe": "wrist"})
    with pytest.raises(ValueError):
        batch.args_schema.model_validate({"actions": [rejected]})


def test_combined_joint_controller_uses_action_order(monkeypatch):
    from types import SimpleNamespace as NS

    import numpy as np

    from robots.maniskill.r1 import ManiSkillArm, UnsupportedRobotPolicy

    # Action slots are [wrist, finger, base], while qpos starts with the finger.
    space = NS(shape=(3,), low=np.full(3, -2), high=np.full(3, 2))
    controller = NS(
        config=NS(normalize_action=False, use_delta=False),
        active_joint_indices=[2, 0, 1],
        single_action_space=space,
        qpos=np.array([[1.5, 0, -1]]),
        reset=lambda: None,
    )
    robot = NS(root=None, active_joints=[], create_pinocchio_model=lambda: None)
    agent = NS(
        uid="so100",
        robot=robot,
        arm_joint_names=["base", "wrist"],
        gripper_joint_names=["finger"],
        single_action_space=space,
        controller=controller,
        tcp=object(),
        control_mode="pd_joint_pos",
        supported_control_modes=["pd_joint_pos"],
        set_control_mode=lambda mode: None,
    )

    def calibrate(arm, names):
        arm.finger_index = 0
        arm.closed_position, arm.open_position = 0, 1

    monkeypatch.setattr(ManiSkillArm, "_calibrate_gripper", calibrate)
    monkeypatch.setattr(ManiSkillArm, "_opening", lambda self: 0.5)
    episode = NS(_config=None)
    np.testing.assert_allclose(ManiSkillArm(episode, agent).last, [1.5, 0.5, -1])
    for setting in ("normalize_action", "use_delta"):
        setattr(controller.config, setting, True)
        with pytest.raises(UnsupportedRobotPolicy, match="absolute"):
            ManiSkillArm(episode, agent)
        setattr(controller.config, setting, False)


@pytest.mark.parametrize("distance", [0.0, 0.0059, 0.006, 0.009, 0.011])
def test_five_axis_arm_reports_rotation_but_converges_on_position(distance):
    from types import SimpleNamespace

    import numpy as np

    from components.tools.r1.geometry import Coordinates
    from components.tools.r1.servo import ControlConfig, Measurement
    from robots.maniskill.r1 import ManiSkillArm

    arm = ManiSkillArm.__new__(ManiSkillArm)
    arm.arm_dof = 5
    arm._config = ControlConfig()
    arm.tool_rotation = np.eye(3)
    arm.episode = SimpleNamespace(
        ended=False, coordinates=Coordinates(np.zeros(3), np.eye(3))
    )
    arm._measure_native = lambda: Measurement(np.zeros(3), np.eye(3), 0.5)

    def unreachable(current, target, goal):
        arm._ik_failed = True
        return np.zeros(6), distance, 1.5

    arm._pose_action = unreachable
    result = arm.move_to([distance, 0, 0], [0, 0, 1.5]).data
    assert result["env_steps"] == 0 and result["rotation_error_rad"] == 1.5
    if distance < 0.006:
        assert result["status"] == "reached"
    else:
        assert result["status"] == "partial" and result["reason"] == "ik_failed"


@pytest.mark.parametrize("failed", [False, True])
def test_native_failure_and_local_step_limit_report_distinct_stop_reasons(failed):
    from types import SimpleNamespace

    import numpy as np

    class NativeScene:
        unwrapped = SimpleNamespace(obs_mode="rgbd")

        def step(self, action):
            return {}, 0, failed, False, {"success": False}

    robot = ManiSkillPrimitives.__new__(ManiSkillPrimitives)
    robot.env = SimpleNamespace(scene=NativeScene())
    robot.agent_keys = None
    robot.arms = {"arm": SimpleNamespace(last=np.zeros(7))}
    robot.record_artifacts = robot.terminated = robot.truncated = False
    robot._check_cancelled = lambda: None
    robot._refresh_coordinates = lambda: None
    robot._max_episode_steps = 1
    robot.env_steps = 0
    robot.step_controllers()
    assert robot.ended and robot.terminated is failed and robot.truncated is not failed
    assert robot._ended_reason() == ("terminated" if failed else "truncated")
    with pytest.raises(RuntimeError, match="ended"):
        robot.step_controllers()
    assert robot.env_steps == 1


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a ManiSkill GPU runtime",
)
def test_maniskill_horizon_honors_10000_over_native_gym_spec():

    env = ManiSkillScene("PickCubeSO100-v1", seed=0, max_episode_steps=10000)
    try:
        assert env.max_episode_steps == 10000
        action = env.scene.action_space.sample() * 0.0
        for step_idx in range(60):
            _, _, terminated, truncated, _ = env.scene.step(action)
            if bool(terminated):
                break
            assert not bool(truncated), f"truncated early at step {step_idx + 1}"
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a native GPU renderer",
)
@pytest.mark.parametrize("task", ["PickCubeSO100-v1", "SO100GraspCube-v1"])
def test_so100_jaw_clearance_in_action_receipts(task):
    from components.tools.r1.toolkit import R1Toolkit

    env = ManiSkillScene(task, 0)
    try:
        toolkit = R1Toolkit(
            primitives=ManiSkillPrimitives,
            instructions="",
            runtime_kwargs={"env": env, "max_episode_steps": 50, "sam3_client": None},
            include_jaw_mm=True,
        )
        # Distances between the URDF's inner pad faces at +1.1, 0 and -1.1 rad.
        # The action controller settles slightly short of its target.
        for opening, pad_mm in ((1.0, 134.0), (0.5, 78.8), (0.0, 0.0)):
            receipt = toolkit.execute_tool(
                "execute_actions",
                {"actions": [{"action": "set_gripper", "opening": opening}]},
            ).data
            assert receipt["results"][0]["status"] == "reached"
            assert receipt["final_state"]["opening"] == pytest.approx(opening, abs=0.01)
            assert receipt["final_state"]["jaw_mm"] == pytest.approx(pad_mm, abs=1.5)

        arm = toolkit._primitives.arms["arm"]
        qpos = arm.robot.get_qpos().clone()
        qpos[0, arm.finger_index] = float(arm.closed_position)
        arm.robot.set_qpos(qpos)
        assert toolkit._robot_state()["jaw_mm"] == pytest.approx(0, abs=0.2)
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a native GPU renderer",
)
def test_physx_back_projection_and_grasp_axes(monkeypatch):
    import numpy as np
    from mani_skill.utils.geometry import trimesh_utils

    from components.tools.r1.toolkit import R1Toolkit

    env = ManiSkillScene("PickCube-v1", 0)
    try:
        tk = R1Toolkit(
            runtime_kwargs={"env": env, "max_episode_steps": 50, "sam3_client": None},
            primitives=ManiSkillPrimitives,
            instructions="",
            image_size=512,
        )
        prim = tk._primitives
        arm = prim.arms["arm"]
        mount = transform(arm.mount.pose)
        forward = mount[:3, 0].copy()
        forward[2] = 0
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        axes = np.column_stack([forward, np.cross(up, forward), up])
        np.testing.assert_allclose(prim.coordinates.rotation, axes, atol=1e-6)
        first, second = [transform(link.pose)[:3, 3] for link in arm.fingertips]
        closing = first - second
        wrist = transform(arm.joints[arm.arm_names[-1]].child_link.pose)[:3, 3]
        approach = (first + second) / 2 - wrist
        tool_axes = arm._tcp()[:3, :3] @ arm.tool_rotation
        assert tool_axes[:, 0] @ closing / np.linalg.norm(closing) > 0.99
        assert tool_axes[:, 2] @ approach > 0
        tk.include_jaw_mm = False
        assert "jaw_mm" not in tk._robot_state()
        tk.include_jaw_mm = True
        with monkeypatch.context() as patch:
            patch.setattr(trimesh_utils, "get_component_mesh", lambda *a, **kw: None)
            with pytest.raises(ValueError, match="no collision mesh for fingertip"):
                tk._robot_state()
        assert tk._robot_state()["jaw_mm"] > 0
        robot = arm.robot
        initial = robot.get_qpos().clone()
        closed = initial.clone()
        for name in arm.agent.gripper_joint_names:
            closed[0, robot.active_joints_map[name].active_index.item()] = 0
        robot.set_qpos(closed)
        assert tk._robot_state()["jaw_mm"] == pytest.approx(0, abs=0.5)
        robot.set_qpos(initial)
        native = env.scene.unwrapped
        camera = native._sensors["base_camera"].camera
        pose = transform(camera.get_global_pose())
        intr = np.asarray(camera.get_intrinsic_matrix())[0]
        tk.initial_observation()
        count = 0
        for row in (260, 300, 340):
            # Sample the exposed tabletop on both sides of the robot.
            for col in (160, 350):
                x, y, _ = np.linalg.solve(intr, [col + 0.5, row + 0.5, 1])
                direction = pose[:3, :3] @ [1, -x, -y]
                direction /= np.linalg.norm(direction)
                hit = native.scene.px.raycast(pose[:3, 3], direction, 4.0)
                if hit is None or "table" not in hit.component.entity.name:
                    continue
                answer = tk.execute_tool(
                    "back_project",
                    {"pixel": [row, col], "camera": "base_camera", "step": 0},
                )
                expected = axes.T @ (hit.position - mount[:3, 3])
                assert (
                    np.linalg.norm(np.array(answer.data["world_xyz"]) / 100 - expected)
                    < 0.002
                )
                count += 1
        assert count == 6
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a native GPU renderer",
)
@pytest.mark.parametrize(
    ("task", "reset_gap_mm"),
    [
        ("TwoRobotPickCube-v1", 80.0),
        ("PickCubeSO100-v1", 77.5),
        ("PickCubeWidowXAI-v1", 52.1),
        ("SO100GraspCube-v1", 77.0),
    ],
)
def test_native_tool_axes(task, reset_gap_mm):
    import numpy as np

    from components.tools.r1.toolkit import R1Toolkit

    env = ManiSkillScene(task, 0)
    try:
        toolkit = R1Toolkit(
            primitives=ManiSkillPrimitives,
            instructions="",
            include_jaw_mm=True,
            runtime_kwargs={"env": env, "max_episode_steps": 50, "sam3_client": None},
        )
        prim = toolkit._primitives
        state = toolkit._robot_state()
        gap = prim.jaw_mm()
        if prim.dual_arm:
            assert set(gap) == {"left", "right"}
            for side, width in gap.items():
                assert state[side]["jaw_mm"] == width
                assert width == pytest.approx(reset_gap_mm, abs=1)
        else:
            assert state["jaw_mm"] == gap == pytest.approx(reset_gap_mm, abs=1)
        if task == "SO100GraspCube-v1":
            rgb, depth, _ = prim.capture("base_camera")
            assert rgb.shape == (512, 512, 3) and depth.shape == rgb.shape[:2]
            assert np.isfinite(depth).mean() > 0.1
        for arm in prim.arms.values():
            # The SO100 has a hinged finger. Compare the calibrated open jaws.
            qpos = arm.robot.get_qpos().clone()
            qpos[0, arm.finger_index] = float(arm.open_position)
            for name, relation in (
                getattr(getattr(arm.gripper, "config", None), "mimic", {}) or {}
            ).items():
                index = int(np.asarray(arm.joints[name].active_index).item())
                qpos[0, index] = float(
                    arm.open_position * relation.get("multiplier", 1)
                    + relation.get("offset", 0)
                )
            arm.robot.set_qpos(qpos)
            axes = arm._tcp()[:3, :3] @ arm.tool_rotation
            np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-5)
            first, second = [transform(tip.pose)[:3, 3] for tip in arm.fingertips]
            wrist = arm.joints[arm.arm_names[-1]].child_link
            closing = first - second
            approach = (first + second) / 2 - transform(wrist.pose)[:3, 3]
            assert abs(axes[:, 0] @ closing) / np.linalg.norm(closing) > 0.99
            assert axes[:, 2] @ approach > 0
    finally:
        env.close()


def test_native_reconfiguration_restores_wrist_camera(monkeypatch):
    from types import SimpleNamespace

    from components.sim.maniskill import scene

    env = scene.ManiSkillScene.__new__(scene.ManiSkillScene)
    native = SimpleNamespace(obs_mode="rgbd", _sensors={"base": None})
    env.scene = SimpleNamespace(
        unwrapped=native, reset=lambda **kw: ({}, {"reconfigure": True})
    )
    env.image_size, env._shader_pack = 512, "default"
    monkeypatch.setattr(scene, "_unhide_goal_site", lambda native: None)
    monkeypatch.setattr(
        scene,
        "_attach_missing_wrist_cameras",
        lambda native, **kw: native._sensors.update(hand_camera=None),
    )
    env.reset_episode(seed=1)
    assert env.cameras == ("base", "hand_camera")


def test_scene_reuse_depends_on_task_assets(monkeypatch):
    import robots.maniskill.r1 as module

    events = []

    class Scene:
        def __init__(self, name, seed, *args, **kwargs):
            self.name = name
            events.append(("new", seed))

        def reset_episode(self, *, seed, **kwargs):
            events.append(("reset", seed))

        def close(self):
            events.append(("close", self.name))

    @contextmanager
    def bind(cls, scene, *args, **kwargs):
        yield scene

    monkeypatch.setattr(module, "ManiSkillScene", Scene)
    monkeypatch.setattr(module, "bind_episode", bind)
    cache = SceneCache()
    spec = get_robot_spec("maniskill")
    monkeypatch.setenv("RPENT_RENDER_QUALITY", "bad")
    with pytest.raises(ValueError, match="render_quality"):
        with spec.open_episode({"task_name": "PickCube-v1", "seed": 0}, cache=cache):
            pytest.fail("invalid render quality started the simulator")
    monkeypatch.delenv("RPENT_RENDER_QUALITY")
    try:
        for name, seed in (
            ("PickCube-v1", 1),
            ("PickCube-v1", 2),
            ("PickCube-v1", 7),
            ("DrawSVG-v1", 3),
            ("DrawSVG-v1", 4),
        ):
            with spec.open_episode(
                {"task_name": name, "seed": seed},
                cache=cache,
                max_episode_steps=99 if seed == 7 else 10,
            ) as scene:
                assert scene.name == name
    finally:
        cache.close()
    assert events == [
        ("new", 1),
        ("reset", 2),
        ("close", "PickCube-v1"),
        ("new", 7),
        ("close", "PickCube-v1"),
        ("new", 3),
        ("close", "DrawSVG-v1"),
        ("new", 4),
        ("close", "DrawSVG-v1"),
    ]


def test_so100_calibration_follows_the_native_mount():
    from types import SimpleNamespace

    import numpy as np

    matrix = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]])
    pose = SimpleNamespace(to_transformation_matrix=lambda: matrix[None])
    arm = SimpleNamespace(
        agent=SimpleNamespace(uid="so100"), mount=SimpleNamespace(pose=pose)
    )
    robot = ManiSkillPrimitives.__new__(ManiSkillPrimitives)
    robot.arms = {"arm": arm}
    robot.dual_arm = False
    robot.has_gripper = True
    robot.surface = np.zeros(3)
    robot.surface_kind = "table"
    robot._refresh_coordinates()
    np.testing.assert_allclose(
        robot.coordinates.world_position(np.array([0.1, 0, 0])), [1, 2.1, 0]
    )
