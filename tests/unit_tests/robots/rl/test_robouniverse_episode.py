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

"""Exercise the RPent episode/tool contract for RoboUniverse."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from robots.rl.envs.registry import get_env_spec
from robots.rl.pool.worker import _WorkerSessionHost


def test_robouniverse_enables_vram_admission():
    minimum, opening_estimate = get_env_spec("robouniverse").default_vram_policy_gb
    assert minimum >= opening_estimate > 0


class FakeRoboUniverse:
    def __init__(self, *, robot="franka", verdict="failure", fail_verifier=False):
        self.robot = robot
        self.joints = 9 if robot == "franka" else 16
        self.q = np.zeros(self.joints)
        self.observation_step = 0
        self.verdict = verdict
        self.fail_verifier = fail_verifier
        self.grades = 0
        self.closed = False

    def get_task_language(self):
        return "Move the object to the bin."

    def get_env_meta(self):
        return {
            "case": "fixture",
            "robot": self.robot,
            "seed": 0,
            "joint_names": [f"joint{i}" for i in range(self.joints)],
            "joint_units": ["rad"] * (self.joints - 2) + ["m", "m"],
            "action_lower": [-1.0] * self.joints,
            "action_upper": [1.0] * self.joints,
        }

    def get_obs(self):
        return {
            "rgb": {
                "external": np.zeros((24, 32, 3), dtype=np.uint8),
                "wrist": np.full((24, 32, 3), 127, dtype=np.uint8),
            },
            "joint_position": self.q.copy(),
            "step": self.observation_step,
        }

    def step_joints(self, target):
        self.q = np.asarray(target, dtype=np.float64)
        self.observation_step += 1
        return self.get_obs()

    def finish(self):
        self.grades += 1
        if self.fail_verifier:
            raise RuntimeError("missing verifier evidence")
        return {"verdict": self.verdict}

    def close(self):
        self.closed = True


def _host(env, *, budget=20, sam3=None, **task_options):
    host = _WorkerSessionHost("robouniverse", None, 120.0, None, None, None)
    host._build_env = lambda *args, **kwargs: env
    host._get_sam3 = lambda: sam3
    opened = host.open(
        {
            "task": {"case": "fixture", "seed": 0, **task_options},
            "max_episode_steps": budget,
            "image_size": 16,
        }
    )
    return host, opened


def _call(host, name, **arguments):
    return host.execute({"name": name, "arguments": arguments})


def _action(joints, value=0.0):
    return {"action": "set_joint_positions", "positions": [value] * joints}


def test_rgb_segmentation_returns_pixels_without_fabricating_depth():
    mask = np.zeros((24, 32), dtype=bool)
    mask[2:12, 4:20] = True
    segmentation = SimpleNamespace(found=True, mask=mask, box=None)
    host, opened = _host(
        FakeRoboUniverse(), sam3=SimpleNamespace(segment=lambda *a, **kw: segmentation)
    )
    try:
        names = {item["function"]["name"] for item in opened["tools"]}
        assert "segment" in names and "back_project" not in names
        reply = json.loads(
            _call(host, "segment", camera="external", prompt="cup")["text"]
        )
        assert reply["box"] == [1, 2, 6, 10]
        assert (
            reply["mask_id"] and reply["geometry_unavailable"] == "RGB-only observation"
        )
        assert "world_xyz" not in reply
    finally:
        host.shutdown()


@pytest.mark.parametrize("robot,joints", [("franka", 9), ("agilex", 16)])
def test_pool_offers_public_views_and_exact_joint_actions(robot, joints):
    env = FakeRoboUniverse(robot=robot)
    host, opened = _host(env)
    try:
        tools = {tool["function"]["name"]: tool["function"] for tool in opened["tools"]}
        assert opened["finalize_on_exit"] is True
        assert set(tools) == {"view_env", "execute_actions"}
        assert "finish" not in tools
        assert "set_joint_positions" in opened["system_prompt"]
        assert "back_project" not in opened["system_prompt"]
        assert not opened["done"]
        assert opened["init_state_id"] == 0
        initial = json.loads(opened["initial_observation"])
        assert initial["coordinates"] == {"control_space": "joint_position_target"}
        assert "position_unit" not in initial
        assert opened["image_cameras"] == ["external", "wrist"]
        assert len(opened["images"]) == 2
        assert host._toolkit._primitives.latest_snapshot.cameras["external"].shape == (
            24,
            32,
        )
        assert initial["images"][0]["size"] == [12, 16]
        assert all(image.startswith(b"\x89PNG") for image in opened["images"])
        schema = tools["execute_actions"]["parameters"]
        positions = schema["$defs"]["JointPositionsAction"]["properties"]["positions"]
        assert positions["minItems"] == positions["maxItems"] == joints
        assert schema["properties"]["observe"]["enum"] == [
            "none",
            "all",
            "external",
            "wrist",
        ]

        images = _call(host, "view_env", camera="all")
        assert [entry["camera"] for entry in json.loads(images["text"])["images"]] == [
            "external",
            "wrist",
        ]
        assert len(images["images"]) == 2
        assert json.loads(images["text"])["images"][0]["size"] == [12, 16]
        assert len(_call(host, "view_env", camera="wrist")["images"]) == 1
        assert env.observation_step == 0

        invalid = _call(
            host, "execute_actions", actions=[_action(joints, 0.1), _action(joints - 1)]
        )
        assert not invalid["done"]
        assert env.observation_step == 0
        assert env.grades == 0

        applied = _call(
            host, "execute_actions", actions=[_action(joints, 0.1)], observe="all"
        )
        assert len(applied["images"]) == 2
        assert not applied["done"]
        feedback = json.loads(applied["text"])
        assert "coordinates" not in feedback and "position_unit" not in feedback
        assert feedback["observation"]["camera"] == "all"
        assert feedback["results"][0]["env_steps_consumed"] == 1
        state = feedback["final_state"]
        assert state["joint_position"] == [0.1] * joints
        assert state["joint_units"][-2:] == ["m", "m"]
        assert env.grades == 0
    finally:
        host.close()
    assert env.closed


@pytest.mark.parametrize("verdict", ["success", "failure", "inconclusive"])
def test_evaluator_finalize_grades_once_without_stepping_or_marking_a_timeout(verdict):
    env = FakeRoboUniverse(verdict=verdict)
    host, _ = _host(env)
    try:
        for _ in range(2):
            result = host.execute({"name": "finish", "arguments": {}, "finalize": True})
            assert result["done"]
            assert result["success"] is (verdict == "success")
            assert not result["truncated"]
            assert json.loads(result["text"])["verdict"] == verdict
        assert env.grades == 1
        assert env.observation_step == 0
        _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert env.observation_step == 0
    finally:
        host.close()


@pytest.mark.parametrize("verdict", ["success", "failure"])
def test_step_budget_grades_once_and_stops_batch(verdict):
    env = FakeRoboUniverse(verdict=verdict)
    host, _ = _host(env, budget=1)
    try:
        result = _call(
            host, "execute_actions", actions=[_action(9, 0.1), _action(9, 0.2)]
        )
        assert result["done"]
        assert result["success"] is (verdict == "success")
        assert result["truncated"] is (verdict != "success")
        assert json.loads(result["text"])["executed_count"] == 1
        assert env.observation_step == 1
        host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert env.grades == 1
    finally:
        host.close()


def test_verifier_failure_is_infrastructure_error():
    env = FakeRoboUniverse(fail_verifier=True)
    host, _ = _host(env)
    try:
        result = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert result["done"]
        assert result["infrastructure_error"] is not None
        assert not result["success"]
        host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert env.grades == 1
    finally:
        host.close()


@pytest.mark.parametrize("blocked", [False, True])
def test_cartesian_move_reports_measured_error_and_consumed_steps(
    monkeypatch, tmp_path, blocked
):
    from robots.rl.geometry import Coordinates
    from robots.rl.robouniverse.kinematics import RoboUniverseKinematics

    class Calibration:
        arms = ("left", "right")
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.21 + q[0], 0.0, 0.05]), np.zeros(3)

        def opening(self, q, arm):
            return 1.0

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            assert arm == "right"
            np.testing.assert_allclose(xyz_m, [0.3, 0.0, 0.05])
            waypoints = []
            for offset in (0.03, 0.06, 0.09):
                target = q.copy()
                target[0] = offset
                waypoints.append(
                    (np.array([0.21 + offset, 0.0, 0.05]), rpy_rad, target)
                )
            return waypoints

    def make_calibration(path, meta):
        assert path.name == "fixture.json"
        assert meta["robot"] == "agilex"
        return Calibration()

    monkeypatch.setattr(
        RoboUniverseKinematics, "from_config", staticmethod(make_calibration)
    )
    monkeypatch.setenv("ROBOUNIVERSE_KINEMATICS_DIR", str(tmp_path))
    (tmp_path / "fixture.json").touch()

    class NativeAgileX(FakeRoboUniverse):
        def step_joints(self, target):
            return super().step_joints(self.q if blocked else target)

    env = NativeAgileX(robot="agilex")
    host, opened = _host(env, budget=40)
    try:
        assert "move_to" in opened["system_prompt"]
        initial = json.loads(opened["initial_observation"])
        assert initial["coordinates"]["units"]["position"] == "centimetres"
        assert initial["state"]["right"]["pose"]["xyz"] == [21.0, 0.0, 5.0]
        assert "left" in initial["state"] and "arms" not in initial["state"]
        for field in (
            "joint_position",
            "joint_names",
            "joint_units",
            "action_lower",
            "action_upper",
        ):
            assert field not in initial["state"]
        command = {"action": "move_to", "arm": "right", "xyz": [30.0, 0.0, 5.0]}
        move = _call(host, "execute_actions", actions=[command, command])
        result = json.loads(move["text"])
        first = result["results"][0]
        assert first["rotation_error_rad"] == 0.0
        if blocked:
            assert result["executed_count"] == 1
            assert first["status"] == "partial"
            assert first["position_error_cm"] == pytest.approx(9.0)
            assert first["env_steps_consumed"] == env.observation_step == 25
        else:
            assert result["executed_count"] == 2
            assert first["status"] == "reached"
            assert first["position_error_cm"] == 0.0
            assert first["env_steps_consumed"] == env.observation_step == 3
            assert result["results"][1]["env_steps_consumed"] == 0
    finally:
        host.close()


def test_invalid_native_observation_fences_off_later_actions_and_scoring():
    class BrokenView(FakeRoboUniverse):
        def step_joints(self, target):
            obs = super().step_joints(target)
            obs["rgb"]["wrist"] = np.empty((0, 32, 3), dtype=np.uint8)
            return obs

    env = BrokenView(verdict="success")
    host, _ = _host(env)
    try:
        failed = _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert failed["done"] and failed["infrastructure_error"] is not None
        _call(host, "execute_actions", actions=[_action(9, 0.2)])
        assert env.observation_step == 1
        finished = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert finished["done"] and not finished["success"]
        assert env.grades == 0
    finally:
        host.close()


def test_cartesian_gripper_holds_other_joints_at_the_native_limit(monkeypatch):
    from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
    from robots.rl.geometry import Coordinates

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.zeros(3), np.zeros(3)

        def opening(self, q, arm):
            return float(q[-2])

        def gripper(self, q, arm, opening):
            target = q.copy()
            target[-2] = opening
            return target

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )
    env = FakeRoboUniverse()
    env.q[-1] = 1.0000001
    host, _ = _host(env)
    try:
        gripped = _call(
            host, "execute_actions", actions=[{"action": "set_gripper", "opening": 0.5}]
        )
        assert gripped["infrastructure_error"] is None
        action = json.loads(gripped["text"])["results"][0]
        assert action["opening_error"] == 0.0
        assert action["env_steps_consumed"] == env.observation_step == 1
        assert env.q[-1] == 1.0
    finally:
        host.close()


def test_native_session_closes_even_if_artifact_finalization_fails():
    env = FakeRoboUniverse()
    host, _ = _host(env)

    def close_artifacts():
        raise OSError("artifact write failure")

    host._toolkit.close = close_artifacts
    with pytest.raises(OSError, match="artifact write failure"):
        host.close()
    assert env.closed


def test_model_cannot_call_finish_while_evaluator_finalize_works_and_auto_probe_terminates(
    monkeypatch,
):
    from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
    from robots.rl.geometry import Coordinates

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.array([0.0, 0.0, 0.5]), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.3 + q[0], 0.0, 0.1]), np.array([np.pi, 0.0, 0.0])

        def opening(self, q, arm):
            return 1.0

        def jaw_mm(self, q, arm):
            return 80.0

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            target = q.copy()
            target[0] = xyz_m[0] - 0.3
            return [(xyz_m, rpy_rad, target)]

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )

    class AutoProbeEnv(FakeRoboUniverse):
        def __init__(self):
            super().__init__(verdict="success")
            self.probes = 0
            self.ready_to_succeed = False

        def get_camera_rgbd(self):
            depth = np.full((24, 32), 1.0, dtype=np.float32)
            K = [[32.0, 0.0, 16.0], [0.0, 32.0, 12.0], [0.0, 0.0, 1.0]]
            # USD camera at (0.3, 0.0, 1.5) looking straight down (-Z_usd = -Z_world):
            # local +X_usd = +X_world, +Y_usd = -Y_world, +Z_usd = +Z_world -> det = -1? No, right-handed:
            # +X_usd = [1, 0, 0], +Y_usd = [0, 1, 0], +Z_usd = [0, 0, 1] -> -Z_usd looks down -Z_world!
            c2w = [
                [1.0, 0.0, 0.0, 0.3],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.5],
                [0.0, 0.0, 0.0, 1.0],
            ]
            return {
                cam: {"depth_m": depth, "intrinsic_K": K, "camera_to_world": c2w}
                for cam in ("external", "wrist")
            }

        def probe_success(self):
            self.probes += 1
            return self.ready_to_succeed

    mask = np.zeros((24, 32), dtype=bool)
    mask[8:16, 12:20] = True
    seg = SimpleNamespace(found=True, mask=mask, box=None, score=0.95, reason=None)
    env = AutoProbeEnv()
    host = _WorkerSessionHost("robouniverse", None, 120.0, None, None, None)
    host._build_env = lambda *args, **kwargs: env
    host._get_sam3 = lambda: SimpleNamespace(segment=lambda *a, **kw: seg)
    opened = host.open(
        {
            "task": {"case": "fixture", "seed": 0},
            "max_episode_steps": 20,
            "image_size": 32,
            "include_jaw_mm": True,
        }
    )
    try:
        tool_names = [item["function"]["name"] for item in opened["tools"]]
        assert tool_names == ["view_env", "segment", "back_project", "execute_actions"]
        init_obs = json.loads(opened["initial_observation"])
        assert init_obs["state"]["jaw_mm"] == 80.0
        # Back-project optical center [12, 16] at depth=1.0m from camera (0.3, 0.0, 1.5) looking -Z:
        # world point = (0.3, 0.0, 0.5) -> general frame (origin [0, 0, 0.5]) = [30.0, 0.0, 0.0] cm!
        bp = json.loads(
            _call(host, "back_project", pixel=[12, 16], camera="external", step=0)[
                "text"
            ]
        )
        np.testing.assert_allclose(bp["world_xyz"], [30.0, 0.0, 0.0], atol=1.6)
        seg_res = json.loads(
            _call(host, "segment", prompt="target", camera="external")["text"]
        )
        assert (
            "world_xyz" in seg_res
            and "top_z_cm" in seg_res
            and "size_xyz_cm" in seg_res
        )
        # First move: probe returns False -> episode continues
        r1 = _call(
            host,
            "execute_actions",
            actions=[{"action": "move_to", "xyz": [35.0, 0.0, 10.0]}],
        )
        assert not r1["done"] and not r1["success"] and env.probes == 1
        # Second move: probe returns True -> episode auto-terminates with success!
        env.ready_to_succeed = True
        r2 = _call(
            host,
            "execute_actions",
            actions=[{"action": "move_to", "xyz": [40.0, 0.0, 10.0]}],
        )
        assert r2["done"] and r2["success"] and not r2["truncated"]
        assert json.loads(r2["text"])["final_state"]["terminated"] is True
        # Evaluator finalization returns cached success without re-running finish()
        forced = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert forced["done"] and forced["success"] and env.grades == 0
    finally:
        host.close()


def test_grasp_settles_then_continues_to_the_next_batch_action(monkeypatch):
    from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
    from robots.rl.geometry import Coordinates

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.012349, -0.002344, 0.12 + q[0]]), np.array(
                [0.12349, 0, 0]
            )

        def opening(self, q, arm):
            return float(q[-2])

        def gripper(self, q, arm, opening):
            target = q.copy()
            target[-2] = opening
            return target

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            target = q.copy()
            target[0] = xyz_m[2] - 0.12
            return [(xyz_m, rpy_rad, target)]

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )

    class Contact(FakeRoboUniverse):
        def step_joints(self, target):
            target = np.asarray(target).copy()
            target[-2] = max(target[-2], 0.34)
            return super().step_joints(target)

    env = Contact()
    env.q[-2] = 0.81234
    host, opened = _host(env)
    try:
        state = json.loads(opened["initial_observation"])["state"]
        assert state["pose"]["xyz"] == [1.23, -0.23, 12.0]
        assert state["pose"]["orientation_rpy"] == [0.123, 0.0, 0.0]
        assert state["opening"] == 0.812
        assert "joint_position" not in state
        reply = _call(
            host,
            "execute_actions",
            actions=[
                {"action": "set_gripper", "opening": 0.0},
                {"action": "move_to", "xyz": [1.23, -0.23, 15.0]},
            ],
        )
        assert reply["infrastructure_error"] is None
        data = json.loads(reply["text"])
        assert data["stop_reason"] is None and data["executed_count"] == 2
        grasp, lift = data["results"]
        assert grasp["status"] == "partial" and grasp["reason"] == "opening_differs"
        assert grasp["env_steps_consumed"] == 5 and grasp["opening"] == 0.34
        assert (
            lift["status"] == "reached"
            and data["final_state"]["pose"]["xyz"][2] == 15.0
        )
    finally:
        host.shutdown()
