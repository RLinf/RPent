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
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

from components.sim.robouniverse.runtime import RoboUniverseSession
from robots.robouniverse.r1 import RoboUniversePrimitives, open_episode
from rpent.r1.server import EpisodeService, ExecuteRequest, OpenRequest
from rpent.r1.wire import unpack_execute_response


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

    def get_camera_rgbd(self):
        return {}

    def probe_success(self):
        return False

    def finish(self):
        self.grades += 1
        if self.fail_verifier:
            raise RuntimeError("missing verifier evidence")
        return {"verdict": self.verdict}

    def close(self):
        self.closed = True


class RGBDRoboUniverse(FakeRoboUniverse):
    def get_camera_rgbd(self):
        pose = np.eye(4)
        pose[:3, 3] = [0.3, 0.0, 1.5]
        return {
            name: {
                "depth_m": np.ones((24, 32), dtype=np.float32),
                "intrinsic_K": [[32, 0, 16], [0, 32, 12], [0, 0, 1]],
                "camera_to_world": pose,
            }
            for name in ("external", "wrist")
        }


def _host(
    env, *, budget=20, sam3=None, image_size=16, include_jaw_mm=False, **task_options
):
    host = EpisodeService(
        "robouniverse", open_episode, timeout_s=120, options={"sam3_client": sam3}
    )
    with patch.object(RoboUniverseSession, "from_environment", return_value=env):
        packet = host.open(
            OpenRequest(
                task={"case": "fixture", "seed": 0, **task_options},
                max_episode_steps=budget,
                image_size=image_size,
                include_jaw_mm=include_jaw_mm,
            ),
            True,
            "test",
        )
    return host, _unpack(packet)


def _unpack(packet):
    meta, images = unpack_execute_response(packet.body)
    return {**meta, "images": images}


def _call(host, name, **arguments):
    return _unpack(
        host.execute("test", ExecuteRequest(name=name, arguments=arguments), True)
    )


def _finish(host):
    return _unpack(
        host.execute("test", ExecuteRequest(name="finish", finalize=True), True)
    )


def _assert_ended(host):
    # A trainer can collect the verdict even after a step already graded it.
    first = _finish(host)
    assert first["done"] and first["verdict"] == json.loads(first["text"])["verdict"]
    assert _finish(host) == first
    with pytest.raises(HTTPException) as exc:
        _call(host, "execute_actions", actions=[_action(9)])
    assert exc.value.status_code == 409


def _action(joints, value=0.0):
    return {"action": "set_joint_positions", "positions": [value] * joints}


@pytest.mark.parametrize(
    ("reason", "graded"),
    [
        ("request_limit", True),
        ("model_output", True),
        ("timeout", True),
        ("cancelled", False),
    ],
)
def test_cli_collects_the_verdict_before_closing(tmp_path, monkeypatch, reason, graded):
    from rpent.cli import main as cli
    from rpent.planner.base import PlannerResult

    env = FakeRoboUniverse(verdict="success")
    planner = SimpleNamespace(
        solve=lambda **kwargs: PlannerResult(
            stop_reason=reason, error="timed out" if reason == "timeout" else None
        )
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "rpent",
            "--planner",
            "api",
            "--model",
            "openai:offline",
            "--robot",
            "robouniverse",
            "--r1-task",
            '{"case":"fixture","seed":0}',
            "--output-dir",
            str(tmp_path),
        ],
    )
    with (
        patch.object(RoboUniverseSession, "from_environment", return_value=env),
        patch.object(cli, "build_planner", return_value=planner),
    ):
        cli.main()
    result = json.loads((tmp_path / "result.json").read_text())
    assert env.closed and env.grades == int(graded)
    assert result["environment_success"] is graded


def test_direct_primitive_preserves_image_and_control_options():
    args = {"env": RGBDRoboUniverse(), "check_cancelled": lambda: None}
    arm = RoboUniversePrimitives(**args, image_size=16)
    arm.record_observation()
    view = arm.view_env(camera="external")
    assert view.data["images"][0]["size"] == [12, 16]
    large = RoboUniversePrimitives(**args, image_size=1024)
    assert large._display_shape((1080, 1920)) == (576, 1024)
    with pytest.raises(ValueError, match="image"):
        RoboUniversePrimitives(**args, image_size=0)
    with pytest.raises(ValueError, match="joint_target_ticks"):
        RoboUniversePrimitives(**args, joint_target_ticks=True)


def test_joint_control_uses_world_metres_without_an_arm_frame():
    env = RGBDRoboUniverse()
    mask = np.zeros((24, 32), dtype=bool)
    mask[10:15, 14:19] = True
    seg = SimpleNamespace(found=True, mask=mask, box=None)
    host, opened = _host(
        env, image_size=32, sam3=SimpleNamespace(segment=lambda *a, **kw: seg)
    )
    try:
        assert "joint_position" in json.loads(opened["initial_observation"])["state"]
        pixel = _call(host, "back_project", pixel=[12, 16], camera="external", step=0)
        surface = _call(host, "segment", prompt="target", camera="external")
        for reply in (pixel, surface):
            result = json.loads(reply["text"])
            assert result["position_unit"] == "m"
            np.testing.assert_allclose(result["world_xyz"], [0.3, 0.0, 0.5])
    finally:
        host.close()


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
        host.close()


def test_live_wrist_camera_identifies_the_arm_before_mount_fallback():
    robot = object.__new__(RoboUniversePrimitives)
    robot.kinematics = SimpleNamespace(arms=("left", "right"))
    meta = {"robot_mounts": {"left": {"wrist_camera_arm": "left"}}}
    robot._rgbd_cache = {"wrist": {"camera_prim_path": "/World/Right/link6/Wrist"}}
    assert robot._resolve_wrist_camera_arm(meta) == "right"
    robot._rgbd_cache = {}
    assert robot._resolve_wrist_camera_arm(meta) == "left"


@pytest.mark.parametrize(
    "robot,joints", [("franka", 9), ("agilex", 14), ("agilex", 16)]
)
def test_episode_offers_public_views_and_exact_joint_actions(robot, joints):
    env = FakeRoboUniverse(robot=robot)
    env.joints = joints
    env.q = np.zeros(joints)
    host, opened = _host(env)
    try:
        tools = {tool["function"]["name"]: tool["function"] for tool in opened["tools"]}
        assert opened["finalize_on_exit"] is True
        assert set(tools) == {"view_env", "execute_actions"}
        assert "finish" not in tools
        assert "set_joint_positions" in opened["system_prompt"]
        assert "declared actions" in opened["argument_hints"]["execute_actions"]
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
        result = _finish(host)
        assert result["done"]
        assert result["success"] is (verdict == "success")
        assert result["verdict"] == verdict
        assert not result["truncated"]
        assert json.loads(result["text"])["verdict"] == verdict
        _assert_ended(host)
        assert env.grades == 1
        assert env.observation_step == 0
    finally:
        host.close()


@pytest.mark.parametrize("verdict", ["success", "failure", "inconclusive"])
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
        _assert_ended(host)
        assert env.grades == 1
    finally:
        host.close()


def test_camera_disconnect_discards_the_episode_without_another_motion():
    from components.sim.robouniverse.runtime import RoboUniverseRuntimeError

    env = RGBDRoboUniverse()
    host, _ = _host(env)
    try:
        _call(host, "execute_actions", actions=[_action(9, 0.1)])
        with patch.object(
            env, "get_camera_rgbd", side_effect=RoboUniverseRuntimeError("closed")
        ):
            with pytest.raises(HTTPException) as error:
                _call(host, "view_env", camera="wrist")
        assert error.value.status_code == 503
        assert env.closed and env.observation_step == 1 and env.grades == 0
        assert host.health()["active_sessions"] == 0
    finally:
        host.close()


def test_probe_disconnect_discards_the_episode_after_the_first_action():
    from components.sim.robouniverse.runtime import RoboUniverseRuntimeError

    class Disconnected(FakeRoboUniverse):
        def probe_success(self):
            raise RoboUniverseRuntimeError("simulator process exited")

    env = Disconnected()
    host, _ = _host(env)
    try:
        with pytest.raises(HTTPException) as error:
            _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert error.value.status_code == 503
        assert env.closed and env.observation_step == 1 and env.grades == 0
    finally:
        host.close()


def test_verifier_failure_is_infrastructure_error():
    env = FakeRoboUniverse(fail_verifier=True)
    host, _ = _host(env)
    try:
        with pytest.raises(HTTPException) as error:
            _finish(host)
        assert error.value.status_code == 503
        assert env.grades == 1 and env.closed
    finally:
        host.close()


@pytest.mark.parametrize("blocked", [False, True])
def test_cartesian_move_reports_measured_error_and_consumed_steps(
    monkeypatch, tmp_path, blocked
):
    from components.tools.r1.geometry import Coordinates
    from robots.robouniverse.kinematics import RoboUniverseKinematics

    class Calibration:
        arms = ("left", "right")
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.21 + q[0], 0.0, 0.05]), np.zeros(3)

        def opening(self, q, arm):
            return 1.0

        def arm_indices(self, arm):
            return [0]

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
        with pytest.raises(HTTPException) as exc:
            _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert exc.value.status_code == 503
        with pytest.raises(HTTPException) as exc:
            _call(host, "execute_actions", actions=[_action(9, 0.2)])
        assert exc.value.status_code == 404
        assert env.observation_step == 1 and env.grades == 0
    finally:
        host.close()


def test_cartesian_gripper_holds_other_joints_at_the_native_limit(monkeypatch):
    from components.tools.r1.geometry import Coordinates
    from robots.robouniverse.r1 import RoboUniversePrimitives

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
        RoboUniversePrimitives,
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
        assert action["env_steps_consumed"] == 1
        # Opening the gripper also holds the command for 0.6 s before a probe.
        assert env.observation_step == 1 + 18
        np.testing.assert_array_equal(env.q, [0.0] * 7 + [0.5, 1.0])
    finally:
        host.close()


@pytest.mark.parametrize(
    "task",
    [
        {"case": "../other"},
        {"case": "fixture", "seed": -1},
        {"case": "fixture", "robot": "other"},
        {"case": "fixture", "robot": []},
    ],
)
def test_invalid_task_preserves_the_warm_interpreter(task):
    env = FakeRoboUniverse()
    host, _ = _host(env, reuse_runtime=True)
    try:
        host.drop_session("test")
        with patch.object(RoboUniverseSession, "from_environment") as launch:
            with pytest.raises(HTTPException) as exc:
                host.open(OpenRequest(task=task), False, "bad")
            assert exc.value.status_code == 422
            launch.assert_not_called()
        assert not env.closed
    finally:
        host.close()
    assert env.closed


def test_native_session_closes_even_if_artifact_finalization_fails():
    env = FakeRoboUniverse()
    host, _ = _host(env)

    def close_artifacts():
        raise OSError("artifact write failure")

    host._toolkit.close = close_artifacts
    with pytest.raises(OSError, match="artifact write failure"):
        host.close()
    assert not host.health()["healthy"]
    with pytest.raises(HTTPException) as error:
        host.open(OpenRequest(task={"case": "fixture"}), False, "next")
    assert error.value.status_code == 503
    assert env.closed


def test_model_cannot_call_finish_while_evaluator_finalize_works_and_auto_probe_terminates(
    monkeypatch,
):
    from components.tools.r1.geometry import Coordinates
    from robots.robouniverse.r1 import RoboUniversePrimitives

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.array([0.0, 0.0, 0.5]), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.3 + q[0], 0.0, 0.1]), np.array([np.pi, 0.0, 0.0])

        def opening(self, q, arm):
            return 1.0

        def jaw_mm(self, q, arm):
            return 80.0

        def arm_indices(self, arm):
            return [0]

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            target = q.copy()
            target[0] = xyz_m[0] - 0.3
            return [(xyz_m, rpy_rad, target)]

    monkeypatch.setattr(
        RoboUniversePrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )

    class AutoProbeEnv(RGBDRoboUniverse):
        def __init__(self):
            super().__init__(verdict="success")
            self.probes = 0
            self.ready_to_succeed = False

        def probe_success(self):
            self.probes += 1
            return self.ready_to_succeed

    mask = np.zeros((24, 32), dtype=bool)
    mask[8:16, 12:20] = True
    seg = SimpleNamespace(found=True, mask=mask, box=None, score=0.95, reason=None)
    env = AutoProbeEnv()

    host, opened = _host(
        env,
        image_size=32,
        include_jaw_mm=True,
        require_rgbd_cartesian=True,
        sam3=SimpleNamespace(segment=lambda *a, **kw: seg),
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

        _assert_ended(host)
        assert env.grades == 0
    finally:
        host.close()


def test_grasp_settles_then_continues_to_the_next_batch_action(monkeypatch):
    from components.tools.r1.geometry import Coordinates
    from robots.robouniverse.r1 import RoboUniversePrimitives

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

        def arm_indices(self, arm):
            return [0]

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            target = q.copy()
            target[0] = xyz_m[2] - 0.12
            return [(xyz_m, rpy_rad, target)]

    monkeypatch.setattr(
        RoboUniversePrimitives,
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
        host.close()


class DampedRobot(FakeRoboUniverse):
    def __init__(self, *, response=0.5, **kwargs):
        super().__init__(**kwargs)
        self.response = response

    def step_joints(self, target):
        return super().step_joints(self.q + self.response * (target - self.q))

    def get_obs(self):
        obs = super().get_obs()
        obs["rgb"]["external"].fill(self.observation_step)
        return obs


def _execute(host, *vectors):
    actions = [{"action": "set_joint_positions", "positions": v} for v in vectors]
    return _call(host, "execute_actions", actions=actions, observe="none")


@pytest.mark.parametrize(
    "ticks,expected_steps,status", [(1, 1, "applied"), (4, 3, "reached")]
)
def test_single_tick_and_tracking_use_measured_readback(ticks, expected_steps, status):
    env = DampedRobot()
    host, _ = _host(env, joint_target_ticks=ticks)
    try:
        target = [0.2] + [0.0] * 6 + [0.015, 0.0]
        result = json.loads(_execute(host, target)["text"])
        item = result["results"][0]
        assert item["status"] == status
        assert item["env_steps_consumed"] == env.observation_step == expected_steps
        assert env.grades == 0
        if ticks == 4:
            error = item["largest_residual"]
            assert (error["joint"], error["unit"]) == ("joint7", "m")
            assert error["tolerance"] == 0.002
            assert error["absolute_error"] == pytest.approx(0.001875)
            assert error["measured"] == pytest.approx(env.q[7])
            assert error["target"] == 0.015
    finally:
        host.close()


def test_joint_tracking_stops_batch_at_unmet_target_with_mixed_units():
    env = DampedRobot(response=0.0)
    host, _ = _host(env, joint_target_ticks=4)
    try:
        target = [0.31] + [0.0] * 6 + [0.02, 0.0]
        result = json.loads(_execute(host, target, [0.0] * 9)["text"])
        assert result["executed_count"] == 1
        assert result["stop_reason"] == "target_unreached"
        item = result["results"][0]
        assert item["status"] == "partial"
        assert item["env_steps_consumed"] == env.observation_step == 4
        assert item["largest_residual"] == {
            "joint": "joint7",
            "unit": "m",
            "absolute_error": 0.02,
            "measured": 0.0,
            "target": 0.02,
            "tolerance": 0.002,
        }
        assert env.grades == 0
    finally:
        host.close()


@pytest.mark.parametrize("route", ["physical_budget", "request_limit"])
def test_evaluator_and_physical_caps_grade_once(route):
    env = DampedRobot(response=0.0)
    host, _ = _host(env, budget=2, joint_target_ticks=4)
    try:
        if route == "physical_budget":
            result = _execute(host, [0.3] * 9, [0.4] * 9)
            item = json.loads(result["text"])["results"][0]
            assert item["env_steps_consumed"] == env.observation_step == 2
            assert result["truncated"]
        else:
            result = _finish(host)
            assert env.observation_step == 0
        assert result["done"]
        assert env.grades == 1
        _assert_ended(host)
        assert env.grades == 1
    finally:
        host.close()


def test_strict_mode_rejects_rgb_only_without_stepping():
    env = FakeRoboUniverse()
    with pytest.raises(RuntimeError, match="missing_depth"):
        _host(env, require_rgbd_cartesian=True)
    assert env.closed and not env.grades and env.observation_step == 0


def test_depth_same_size_needs_exact_rgb_match(tmp_path):
    import hashlib

    from components.sim.robouniverse.backend import _synchronized_depth

    rgb = np.full((4, 8, 3), 100, np.uint8)
    np.savez(
        tmp_path / "external-main.npz",
        rgb_digest=hashlib.sha256(rgb.tobytes()).hexdigest(),
        depth=np.ones((4, 8)),
        camera=json.dumps({"focal": 1.0, "ha": 1.0, "path": "/World/External"}),
        camera_to_world=np.eye(4),
    )
    np.savez(
        tmp_path / "external-viewer.npz",
        rgb_digest=hashlib.sha256(np.zeros_like(rgb).tobytes()).hexdigest(),
    )
    obs = {"rgb": {"external": rgb, "wrist": rgb}}
    pair = _synchronized_depth(obs, {}, tmp_path)
    assert pair.keys() == {"external"}
    assert pair["external"]["camera_prim_path"] == "/World/External"
    assert pair["external"]["intrinsic_K"][0] == [8.0, 0.0, 4.0]
    # Matching bytes from two different camera poses do not identify the depth.
    np.savez(
        tmp_path / "external-viewer.npz",
        rgb_digest=hashlib.sha256(rgb.tobytes()).hexdigest(),
        depth=np.ones((4, 8)),
        camera=json.dumps({"focal": 1.0, "ha": 1.0, "path": "/World/Viewer"}),
        camera_to_world=np.diag([1, -1, -1, 1]),
    )
    assert _synchronized_depth(obs, {}, tmp_path) == {}
    rgb[0, 1, 0] += 1
    assert _synchronized_depth(obs, {}, tmp_path) == {}


def test_isaac_requires_explicit_consent(monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    with pytest.raises(RuntimeError, match="EULA"):
        with open_episode({"case": "example", "sim_python": "from_request", "gpu": 1}):
            pytest.fail("unexpected simulator launch")


def test_task_cannot_choose_interpreter_or_gpu(monkeypatch):
    from unittest.mock import patch

    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "Y")
    monkeypatch.setenv("ROBOUNIVERSE_SIM_PYTHON", "approved-python")
    monkeypatch.setenv("ROBOUNIVERSE_DATA_ROOT", "approved-data")
    monkeypatch.setenv("ROBOUNIVERSE_RLINF_ROOT", "approved-upstream")
    monkeypatch.setenv("EMBODY_SIM_GPU", "2")
    task = {
        "case": "fixture",
        "sim_python": "untrusted",
        "data_root": "untrusted",
        "gpu": 7,
    }
    with patch.object(RoboUniverseSession, "__init__", return_value=None) as init:
        RoboUniverseSession.from_environment(task, 20)
    assert init.call_args.kwargs == {
        "sim_python": "approved-python",
        "data_root": "approved-data",
        "rlinf_root": "approved-upstream",
        "gpu": 2,
        "output_dir": None,
    }
