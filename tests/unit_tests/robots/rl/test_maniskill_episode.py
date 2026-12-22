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

import io
import json
import os

import pytest
from PIL import Image

from robots.rl.perception import RecordedPerception
from robots.rl.pool.worker import _WorkerSessionHost
from robots.rl.toolkit import episode_tools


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
    perception = RecordedPerception()
    perception.tool_capabilities = {
        "rgb_cameras": ("base", "wrist"),
        "depth_cameras": ("base",),
        "segment": False,
        "gripper": profile != "stick",
        "dual_arm": profile == "dual",
    }
    tools = {t.name: t for t in episode_tools(None, "maniskill", perception=perception)}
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
    batch.validate_arguments({"actions": [allowed], "observe": "wrist"})
    with pytest.raises(ValueError):
        batch.validate_arguments({"actions": [rejected]})


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a ManiSkill GPU runtime",
)
def test_native_worker_seed_camera_and_timeout(tmp_path, monkeypatch):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 - register native tasks

    monkeypatch.setattr(gym.spec("PickCube-v1"), "max_episode_steps", None)
    host = _WorkerSessionHost("maniskill", None, 120, None, None, 0)
    req = {
        "task": {"task_name": "PickCube-v1", "seed": 0},
        "max_episode_steps": 1,
        "image_size": 256,
        "record_artifacts": True,
        "output_dir": str(tmp_path),
    }
    try:
        opened = host.open(req)
        assert opened["init_state_id"] == 0 and not opened["done"]
        assert len(opened["images"]) == len(opened["image_cameras"]) > 0
        measured = json.loads(opened["initial_observation"])["state"]["pose"]["xyz"]
        rgb = host.execute({"name": "view_env", "arguments": {"camera": "base_camera"}})
        assert Image.open(io.BytesIO(rgb["images"][0])).size == (256, 256)
        target = [*measured[:2], measured[2] + 4]
        move = {"action": "move_to", "xyz": target}
        result = host.execute(
            {"name": "execute_actions", "arguments": {"actions": [move, move]}}
        )
        assert result["done"] and result["truncated"] and not result["success"]
        receipt = json.loads(result["text"])
        assert receipt["executed_count"] == 1
        assert receipt["results"][0]["env_steps"] == 1
        assert len(host._toolkit._primitives.frames) == 2
        reopened = host.open({**req, "record_artifacts": False})
        assert (
            json.loads(reopened["initial_observation"])["state"]["pose"]["xyz"]
            == measured
        )
        prim = host._toolkit._primitives
        prim.step_controllers()
        assert "sensor_data" not in prim._obs
        rgb, points, _ = prim.capture("base_camera")
        assert rgb.shape == points.shape == (1024, 1024, 3)
    finally:
        host.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a ManiSkill GPU runtime",
)
def test_maniskill_horizon_honors_10000_over_native_gym_spec():
    from robots.rl.envs.maniskill import LocalManiSkillEnv

    env = LocalManiSkillEnv("PickCubeSO100-v1", seed=0, max_episode_steps=10000)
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
@pytest.mark.parametrize(
    ("task", "has_goal"),
    [
        ("PickCube-v1", True),
        ("TwoRobotPickCube-v1", True),
        ("StackCube-v1", False),
        ("TwoRobotStackCube-v1", False),
    ],
)
def test_unrecorded_action_respects_visual_goal_visibility(task, has_goal, tmp_path):
    host = _WorkerSessionHost("maniskill", None, 120, None, None, 0)
    try:
        opened = host.open(
            {
                "task": {"task_name": task, "seed": 0},
                "record_artifacts": False,
                "output_dir": str(tmp_path),
            }
        )
        initial = json.loads(opened["initial_observation"])["state"]
        prim = host._toolkit._primitives
        arm = {"arm": "left"} if prim.dual_arm else {}
        x, y, z = (initial["left"] if prim.dual_arm else initial)["pose"]["xyz"]
        move = {"action": "move_to", **arm, "xyz": [x, y, z + 1]}
        result = host.execute(
            {"name": "execute_actions", "arguments": {"actions": [move]}}
        )
        receipt = json.loads(result["text"])
        assert receipt["results"][0]["env_steps"] > 0
        if has_goal:
            site = prim.env.scene.unwrapped.goal_site
            expected_cm = 100 * prim.coordinates.points(site.pose.p[0])
            assert initial["goal"]["xyz"] == pytest.approx(expected_cm, abs=0.01)
            assert receipt["final_state"]["goal"] == initial["goal"]
        else:
            assert "goal" not in initial
            assert "goal" not in receipt["final_state"]
    finally:
        host.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a native GPU renderer",
)
@pytest.mark.parametrize("task", ["DrawSVG-v1", "DrawTriangle-v1", "PushT-v1"])
def test_panda_stick_visual_action(task, tmp_path):
    import numpy as np
    from scipy.spatial.transform import Rotation

    host = _WorkerSessionHost("maniskill", None, 120, None, None, 0)
    try:
        opened = host.open(
            {
                "task": {"task_name": task, "seed": 0},
                "record_artifacts": False,
                "include_jaw_mm": True,
                "output_dir": str(tmp_path),
            }
        )
        assert "base_camera" in opened["image_cameras"]
        Image.open(io.BytesIO(opened["images"][0])).verify()
        initial = json.loads(opened["initial_observation"])["state"]
        prim = host._toolkit._primitives
        agent = prim.env.scene.unwrapped.agent
        tip = np.asarray(agent.tcp.pose.p)[0]
        wrist = np.asarray(agent.robot.links_map["panda_hand"].pose.p)[0]
        shaft = (tip - wrist) @ prim.coordinates.rotation
        pose = initial["pose"]
        assert pose["xyz"] == pytest.approx(
            100 * prim.coordinates.points(tip), abs=0.01
        )
        axis = Rotation.from_euler("xyz", pose["orientation_rpy"]).as_matrix()[:, 2]
        np.testing.assert_allclose(axis, shaft / np.linalg.norm(shaft), atol=1e-3)

        x, y, z = pose["xyz"]
        move = {"action": "move_to", "xyz": [x, y, z + 1]}
        result = host.execute(
            {"name": "execute_actions", "arguments": {"actions": [move]}}
        )
        receipt = json.loads(result["text"])
        assert receipt["results"][0]["env_steps"] > 0
        for state in (initial, receipt["final_state"]):
            assert {"goal", "opening", "jaw_mm"}.isdisjoint(state)
    finally:
        host.close()


@pytest.mark.skipif(
    os.environ.get("RPENT_TEST_MANISKILL") != "1",
    reason="requires a native GPU renderer",
)
@pytest.mark.parametrize("task", ["PickCubeSO100-v1", "SO100GraspCube-v1"])
def test_so100_jaw_clearance_in_action_receipts(task):
    from robots.rl.envs.maniskill import LocalManiSkillEnv
    from robots.rl.toolkit import RLToolkit

    env = LocalManiSkillEnv(task, 0, render_device=0)
    try:
        toolkit = RLToolkit(
            environment="maniskill",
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

    from robots.rl.envs.maniskill import LocalManiSkillEnv, transform
    from robots.rl.toolkit import RLToolkit

    env = LocalManiSkillEnv("PickCube-v1", 0, render_device=0)
    try:
        tk = RLToolkit(
            runtime_kwargs={"env": env, "max_episode_steps": 50, "sam3_client": None},
            environment="maniskill",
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
        count = 0
        for row in (260, 300, 340):
            # Sample the exposed tabletop on both sides of the robot.
            for col in (160, 350):
                x, y, _ = np.linalg.solve(intr, [col * 2 + 1, row * 2 + 1, 1])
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

    from robots.rl.envs.maniskill import LocalManiSkillEnv, transform
    from robots.rl.toolkit import RLToolkit

    env = LocalManiSkillEnv(task, 0, render_device=0)
    try:
        toolkit = RLToolkit(
            environment="maniskill",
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
            rgb, points, _ = prim.capture("base_camera")
            assert rgb.shape == points.shape == (1024, 1024, 3)
            assert np.isfinite(points).all(axis=-1).mean() > 0.1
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
