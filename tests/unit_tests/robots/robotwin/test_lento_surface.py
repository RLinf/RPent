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

"""Native motion, observation and terminal contracts on a CPU-only scene."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.sim.robotwin.lento.motion_sensors import calibrated_frame
from components.sim.robotwin.lento.task_status import read_native_task_status
from components.tools.lento import state_format as sf
from robots.robotwin import get_robot_spec
from robots.robotwin.lento.surface import LentoRoboTwinToolkit
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.tools.toolkit import ToolCancelled, current_tool_operation
from rpent.utils.logging import init_output_dir

ARMS = ("left", "right")
PAIR = [{"arm": arm, "primitive": "move_delta", "dxyz": [0, 0, 0.03]} for arm in ARMS]


class Scene:
    """Linear arm kinematics with a fixed EEF offset and unequal path lengths."""

    def __init__(self):
        self.terminated = self.truncated = self.success = False
        self.steps = []
        self.plans = []
        self.captures = 0
        self.model_reads = 0
        self.fail_plan = None
        self.step_error = None
        self.model = {"arms": {}, "control_steps": 0}
        self.last_info = {"robot_state": {}}
        self.update(np.array([-0.3, 0, 1, 0, 0, 0, 1, 0.3, 0, 1, 0, 0, 0, 1.0]))

    def update(self, action):
        state = self.last_info["robot_state"]
        state["qpos_target14"] = action.copy()
        for i, arm in enumerate(ARMS):
            q = action[i * 7 : i * 7 + 6]
            grip = float(action[i * 7 + 6])
            pose = np.eye(4)
            pose[:3, 3] = q[:3]
            pose[:3, :3] = Rotation.from_rotvec(q[3:]).as_matrix()
            self.model["arms"][arm] = {
                "world_from_native_tcp": pose,
                "q": q,
                "gripper_target": grip,
                "gripper_qpos": [grip * 0.04] * 2,
            }
            quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
            state[arm + "_eef_pose"] = [
                *(q[:3] + pose[:3, :3] @ [0.01 * (1 - 2 * i), 0.02, 0.12]),
                quat[3],
                *quat[:3],
            ]
            state[arm + "_gripper"] = grip
        self.model["control_steps"] = len(self.steps)

    def get_task_language(self):
        return "Pick up both bottles."

    def robot_model_state(self):
        self.model_reads += 1
        return self.model

    def task_status(self):
        return {
            "episode_id": "episode",
            "task_success": self.success,
            "physics_unchanged": True,
        }

    def sensor_snapshot(self):
        self.captures += 1
        return {
            "episode_id": "episode",
            "observation_id": f"obs_{len(self.steps)}",
            "robot": {"model": self.model},
            "cameras": [
                {
                    "camera": cam,
                    "depth_encoding": "metric_top_down",
                    "rgb_top_down": np.full((4, 4, 3), len(self.steps), np.uint8),
                    "depth_meters": np.ones((4, 4), np.float32),
                    "calibration": {
                        "intrinsic_K": np.eye(3),
                        "extrinsic_cam2world": np.eye(4),
                        "height": 4,
                        "width": 4,
                    },
                }
                for cam in ("head", "left_wrist", "right_wrist")
            ],
        }

    def plan_arm_path(self, arm, target):
        self.plans.append((arm, target))
        if arm == self.fail_plan:
            return {"status": "IK failed"}
        q = self.model["arms"][arm]["q"]
        rot = Rotation.from_quat(target[[4, 5, 6, 3]])
        xyz = target[:3] - rot.as_matrix() @ [
            0.01 if arm == "left" else -0.01,
            0.02,
            0.12,
        ]
        goal = np.r_[xyz, rot.as_rotvec()]
        return {
            "status": "Success",
            "position": np.linspace(q, goal, 3 if arm == "left" else 2),
        }

    def step(self, action, *, action_type):
        assert action_type == "qpos"
        self.steps.append(action.copy())
        self.update(action)
        if self.step_error:
            raise self.step_error
        status = {
            "take_action_cnt": len(self.steps),
            "step_lim": 1000,
            "eval_success": self.success,
        }
        info = {"executed_actions": 1, "episode_status": status}
        return {}, 0, self.terminated, self.truncated, info

    def close(self):
        pass


class Grounder:
    found = True

    def ground_surface(self, rgb, query):
        return SimpleNamespace(found=self.found, image_size=(512, 512), point_xy=(0, 0))


@pytest.fixture
def twin(tmp_path):
    scene = Scene()
    toolkit = LentoRoboTwinToolkit(
        runtime_kwargs={"env": scene, "seed": 0, "molmo_client": Grounder()},
        default_arm="right",
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path,
    )
    yield toolkit, scene
    toolkit.close()


def test_joint_stream_holds_short_arm_and_preserves_input(twin):
    tk, scene = twin
    result = tk.execute_tool("parallel", {"actions": PAIR}).data
    receipt = result["result"]
    assert receipt["status"] == "completed"
    assert len(scene.steps) == 3 and scene.captures == 2
    np.testing.assert_array_equal(scene.steps[-2][7:], scene.steps[-1][7:])
    assert [child["held_steps"] for child in receipt["children"]] == [0, 1]
    assert [child["act"] for child in receipt["children"]] == PAIR
    assert all(child["reached"] for child in receipt["children"])
    assert result["state"]["actions_executed"] == 2
    assert "robot" not in result["state"]["step_feedback"][0]["result"]
    assert "robot" in result["state"]["step_feedback"][0]["result"]["children"][0]
    assert result["state"]["robot"]["selected_arm"] == "right"
    np.testing.assert_allclose(scene.plans[0][1], [-0.29, 0.02, 1.15, 1, 0, 0, 0])


def test_held_arm_grounding_and_grip_sign(twin):
    tk, scene = twin
    initial = tk.execute_tool("observe", {}).data["state"]
    result = tk.execute_tool(
        "move_pose",
        {
            "arm": "left",
            "target": {"query": "lid", "offset_xyz": [0, 0, 0.1]},
            "gripper": 1,
        },
    ).data
    assert result["result"]["status"] == "completed"
    np.testing.assert_allclose(
        result["result"]["native_arguments"]["xyz"], [0.5 / 128, 0.5 / 128, 1.1]
    )
    assert scene.steps[-1][6] == 0 and scene.steps[-1][-1] == 1
    assert result["state"]["robot"]["eef_position_world_m"] == [0.3, 0, 1]
    released = tk.execute_tool("set_gripper", {"arm": "left", "gripper": -1}).data
    assert released["result"]["execution"]["executed_steps"] == 5
    assert scene.steps[-1][6] == 1
    token = initial["observation_refs"][0]
    assert not sf.decode_ndarray_wire(
        tk.execute_tool("data_read", {"ref": token}).data
    ).any()
    tk.execute_tool("observe", {})
    assert tk.execute_tool("data_read", {"ref": token}).is_error


def test_rotation_uses_world_frame_and_native_wxyz(twin):
    tk, scene = twin
    result = tk.execute_tool(
        "move_delta", {"rotation_vector_world": [0, 0, np.pi / 2]}
    ).data
    assert result["result"]["status"] == "completed"
    a = np.sqrt(0.5)
    np.testing.assert_allclose(
        scene.plans[0][1], [0.28, -0.01, 1.12, a, 0, 0, a], atol=1e-10
    )
    np.testing.assert_allclose(
        result["state"]["robot"]["eef_quaternion_xyzw"], [0, 0, a, a], atol=1e-10
    )


def test_rejections_do_not_step(twin):
    tk, scene = twin
    for name, params in [
        ("move_pose", {"xyz": [0, 0, 0]}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 0]}),
        ("move_delta", {"dxyz": [1, 2]}),
        ("set_gripper", {"gripper": "closed"}),
        ("parallel", {"actions": [PAIR[1], PAIR[1]]}),
    ]:
        out = tk.execute_tool(name, params)
        assert out.data["result"]["status"] == "argument_error"
    assert not scene.plans
    bad_grip = tk.execute_tool("set_gripper", {"gripper": 2}).data
    assert bad_grip["result"]["status"] == "execution_failed"
    assert bad_grip["result"]["error"] == "gripper must be -1..1 or hold"
    assert bad_grip["result"]["motion_attempted"] and not scene.steps
    assert scene.captures == 2
    scene.fail_plan = "right"
    result = tk.execute_tool("parallel", {"actions": PAIR}).data
    assert result["result"]["stop_reason"] == "preparation_failed"
    assert result["state"]["observation_id"] == "obs_0"
    assert not scene.steps and scene.captures == 2
    reads = scene.model_reads
    single = tk.execute_tool("move_delta", {"dxyz": [0, 0, 0.05]}).data
    execution = single["result"]["execution"]
    assert execution["stop_reason"] == "plan_failed" and not scene.steps
    assert execution["final_dist_m"] == pytest.approx(0.05)
    assert execution["orientation_error_rad"] == 0 and scene.model_reads == reads + 1


@pytest.mark.parametrize(
    "error", [ToolCancelled("during step"), RuntimeError("RPC failed")]
)
@pytest.mark.parametrize("parallel", [True, False])
def test_pending_step_blocks_all_motion(twin, error, parallel):
    tk, scene = twin
    scene.step_error = error
    out = (
        tk.execute_tool("parallel", {"actions": PAIR})
        if parallel
        else tk.execute_tool("move_delta", {"dxyz": [0, 0, 0.01]})
    )
    assert out.execution_uncertain
    assert out.data["result"]["status"] == "infrastructure_error"
    assert out.data["stop_reason"] == "execution_state_unknown"
    if parallel:
        assert all(
            c["status"] == "infrastructure_error"
            for c in out.data["result"]["children"]
        )
    tk.cancel_active_and_wait()
    tk.resume_calls()
    obs = tk.execute_tool("observe", {})
    assert obs.execution_uncertain and obs.data["_finish"]
    assert obs.images == obs.data["images"] == []
    assert not tk.execute_tool(
        "data_read", {"ref": obs.data["state"]["observation_refs"][0]}
    ).is_error
    _assert_locked(tk, scene, "execution_state_unknown")


def _assert_locked(tk, scene, reason):
    count = len(scene.steps)
    before = tk.execute_tool("data_state", {}).data
    for name, params in [
        ("ground", {"query": "lid"}),
        ("finish", {"status": "stuck", "summary": "stop"}),
        ("move_pose", {"target": {"query": "lid"}}),
        ("move_delta", {}),
        ("set_gripper", {"gripper": 1}),
        ("parallel", {"actions": PAIR}),
    ]:
        data = tk.execute_tool(name, params).data
        assert data["_finish"] and data["stop_reason"] == reason
        assert data["result"]["motion_attempted"] is False
    assert len(scene.steps) == count
    assert tk.execute_tool("data_state", {}).data == before
    assert tk.execute_tool("data_state", {}).data["robot"]["selected_arm"] == "right"


def _pause_step(scene):
    entered = threading.Event()
    step = scene.step

    def wait_for_cancel(action, *, action_type):
        result = step(action, action_type=action_type)
        if len(scene.steps) == 1:
            entered.set()
            assert current_tool_operation().cancel_event.wait(10)
        return result

    scene.step = wait_for_cancel
    return entered


@pytest.mark.parametrize("capture_fails", [False, True])
def test_clean_cancel_recaptures_or_becomes_unknown(twin, capture_fails, monkeypatch):
    tk, scene = twin
    entered = _pause_step(scene)
    if capture_fails:
        monkeypatch.setattr(
            scene, "sensor_snapshot", lambda: (_ for _ in ()).throw(OSError("offline"))
        )
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(tk.execute_tool, "parallel", {"actions": PAIR})
        assert entered.wait(5)
        tk.cancel_active_and_wait()
        out = call.result(timeout=5)
    assert out.execution_uncertain == capture_fails
    assert out.data["code"] == "tool_cancelled" and len(scene.steps) == 1
    assert out.data["state"]["observation_id"] == (
        "obs_0" if capture_fails else "obs_1"
    )
    assert bool(out.data.get("_finish")) == capture_fails
    tk.resume_calls()
    if capture_fails:
        _assert_locked(tk, scene, "execution_state_unknown")
    else:
        assert tk.refresh_observation_for_replan() and tk.solved() is False


def test_observer_image_snapshot_does_not_wait_for_motion(twin):
    tk, scene = twin
    before = tk.execute_tool("observe", {}).data["state"]["observation_id"]
    entered = _pause_step(scene)
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(tk.execute_tool, "parallel", {"actions": PAIR})
        assert entered.wait(5)
        metas, pngs = tk.snapshot_observation_images()
        tk.cancel_active_and_wait()
        call.result(timeout=5)
    assert len(pngs) == len(metas) == 3
    assert {m["observation_id"] for m in metas} == {before}


def test_idle_pause_allows_cached_diagnostics(twin):
    tk, scene = twin
    state = tk.execute_tool("observe", {}).data["state"]
    tk.cancel_active_and_wait()
    assert tk.execute_tool("data_state", {}).data == state
    assert tk.execute_tool("data_read", {"ref": state["observation_refs"][0]}).data[
        "__ndarray__"
    ]
    assert len(tk.execute_tool("observe", {}).images) == 3
    assert tk.execute_tool("ground", {"query": "lid"}).data["code"] == "tool_cancelled"
    assert tk.execute_tool("data_state", {}).data == state and scene.captures == 1
    assert tk.solved() is False


def test_observer_replan_continues_with_a_second_cell(twin, tmp_path):
    init_output_dir(tmp_path)
    tk, scene = twin
    entered = _pause_step(scene)
    policy = CodePolicyTools(
        tk,
        output_dir=tmp_path / "code",
        timeout_s=20,
        max_calls=32,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    try:
        with ThreadPoolExecutor(1) as pool:
            cell = pool.submit(
                policy.execute_tool,
                "python",
                {"code": "robo.set_gripper(gripper=1, steps=5)"},
            )
            assert entered.wait(15)
            assert policy.interrupt_cell_for_replan("replan")
            first = cell.result(timeout=10)
        assert first.data["namespace_reset"] and not first.execution_uncertain
        assert not first.data.get("_finish") and policy.refresh_observation_for_replan()
        second = policy.execute_tool(
            "python", {"code": "robo.set_gripper(gripper=-1,steps=2)"}
        )
        assert not second.data.get("_finish") and policy.finish_result is None
        assert len(scene.steps) == 3 and tk.solved() is False
    finally:
        policy.close()


def test_argument_errors_keep_the_student_contract(twin):
    tk, scene = twin
    initial = tk.execute_tool("data_state", {}).data
    for name, args, detail in [
        ("ground", {"query": "", "camera": "invalid_cam"}, "ground.camera"),
        ("finish", {"status": "invalid_status", "summary": "x"}, "finish.status"),
        (
            "move_pose",
            {"quaternion_xyzw": [0, 0, 0, 0]},
            "quaternion_xyzw must be unit length",
        ),
        ("move_delta", {"ori_tol": 0.05}, "ori_tol requires rotation_vector_world"),
        ("set_gripper", {"gripper": 1, "explanation": "x"}, "set_gripper.explanation"),
    ]:
        data = tk.execute_tool(name, args).data
        assert data["state"] == initial and not scene.steps
        result = data["result"]
        assert set(result) == {"status", "motion_attempted", "error"}
        assert result["status"] == "argument_error" and not result["motion_attempted"]
        assert "validation error" in result["error"] and detail in result["error"]
        assert "input_value=" in result["error"]


def test_native_verdict_is_independent_of_finish_and_termination(twin):
    tk, scene = twin
    out = tk.execute_tool("finish", {"status": "success", "summary": "done"}).data
    assert out["result"]["status"] == "task_not_complete" and "_finish" not in out
    scene.terminated = True
    assert tk.solved() is False
    out = tk.execute_tool("ground", {"query": "lid"}).data
    assert out["stop_reason"] == "environment_terminal"
    assert not out["state"]["measurements"]
    tk.resume_calls()
    _assert_locked(tk, scene, "environment_terminal")


def test_native_success_does_not_leak_before_termination(twin):
    tk, scene = twin
    scene.success = True
    assert tk.execute_tool("data_state", {}).data["task_success"] is False
    assert tk.solved() is True
    result = tk.execute_tool("finish", {"status": "success", "summary": "done"}).data
    assert result["_finish"] and result["result"]["task_success"] is True


def test_success_on_final_step_is_native_success(twin):
    tk, scene = twin
    scene.success = scene.terminated = scene.truncated = True
    assert tk.execute_tool("set_gripper", {"gripper": 1}).data["state"]["task_success"]


def test_grounder_failure_matches_move_pose_receipt(twin, monkeypatch):
    tk, scene = twin

    def unavailable(self, rgb, query):
        raise TimeoutError("molmo timed out")

    monkeypatch.setattr(Grounder, "ground_surface", unavailable)
    data = tk.execute_tool("ground", {"query": "lid"}).data
    moved = tk.execute_tool("move_pose", {"target": {"query": "lid"}}).data
    for out in (data, moved):
        result = out["result"]
        assert set(result) == {"status", "error", "motion_attempted", "elapsed_s"}
        assert result["status"] == "infrastructure_error"
        assert result["error"] == "TimeoutError: molmo timed out"
        assert "traceback" not in out and not out["state"]["measurements"]
    assert not scene.steps and not tk.is_state_unknown


def test_map_refresh_follows_commit_and_failures_preserve_boundary(twin, monkeypatch):
    tk, scene = twin
    seen = []

    def refresh(obs):
        seen.append(
            (obs.observation_id, tk.state.latest_record().state["observation_id"])
        )
        raise TimeoutError("segmenter")

    tk._map = SimpleNamespace(refresh=refresh, view=lambda: {"observation_id": "obs_0"})
    out = tk.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert not out.execution_uncertain
    assert seen == [("obs_1", "obs_1")]
    assert out.data["state"]["semantic_map"]["status"] == "historical"
    assert "TimeoutError" in out.data["result"]["map_error"]
    monkeypatch.setattr(tk.state, "save", lambda *a, **kw: None)
    out = tk.execute_tool("set_gripper", {"gripper": 0, "steps": 1})
    assert out.execution_uncertain and len(seen) == 1
    assert out.data["state"]["observation_id"] == "obs_1"
    _assert_locked(tk, scene, "execution_state_unknown")


def test_simulator_guard_and_metric_depth():
    task = SimpleNamespace(
        take_action_cnt=1,
        eval_success=False,
        check_success=lambda: True,
        scene=SimpleNamespace(physx_system=SimpleNamespace(pack=lambda: b"paused")),
    )
    assert read_native_task_status(task, "ep")["task_success"]
    task.check_success = lambda: setattr(task, "take_action_cnt", 2)
    with pytest.raises(RuntimeError, match="changed physical"):
        read_native_task_status(task, "ep")
    camera = SimpleNamespace(
        get_intrinsic_matrix=lambda: np.eye(3), get_model_matrix=lambda: np.eye(4)
    )
    frame = calibrated_frame(
        np.zeros((2, 2, 3), np.uint8), [[1, -1], [np.nan, 2]], camera
    )
    np.testing.assert_array_equal(frame["depth_meters"], [[1, 0], [0, 2]])
    np.testing.assert_array_equal(
        frame["calibration"]["extrinsic_cam2world"], np.diag([1, -1, -1, 1])
    )


def test_lento_releases_only_the_rpc_session(tmp_path):
    from robots.robotwin.env_client import RoboTwinEnvClient

    scene = Scene()

    class Rpc:
        closed = False

        def call(self, method, *, kwargs=None, timeout_s):
            if method == "env.get_env_meta":
                return {"seed": 0}
            if method == "env.reset":
                return {}, {
                    "instruction": scene.get_task_language(),
                    "robot_state": scene.last_info["robot_state"],
                    "episode_status": {
                        "actual_seed": 0,
                        "eval_success": False,
                        "step_lim": 1000,
                        "take_action_cnt": 0,
                    },
                }
            if method == "env.get_task_language":
                return scene.get_task_language()
            if method == "env.robot_model_state":
                return scene.robot_model_state()
            if method == "env.sensor_snapshot":
                assert kwargs["cameras"] == ["head", "left_wrist", "right_wrist"]
                return scene.sensor_snapshot()
            if method == "env.task_status":
                return scene.task_status()
            raise AssertionError(method)

        def close(self):
            self.closed = True

    rpc = Rpc()
    client = RoboTwinEnvClient(rpc, expected_meta={"seed": 0})
    tk = LentoRoboTwinToolkit(
        runtime_kwargs={"env": client, "seed": 0, "molmo_client": Grounder()},
        default_arm="right",
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path,
    )
    try:
        assert not tk.solved()
    finally:
        tk.close()
    assert rpc.closed


@pytest.mark.parametrize("success", [False, True])
def test_final_verdict_requires_clean_stop(twin, tmp_path, success):
    tk, scene = twin
    scene.success = success
    tk.cancel_active_and_wait()
    assert tk.solved() is success
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="robotwin",
        task_desc={"code_api": "lento"},
        environment_success=success,
        environment_metrics=tk.evaluation_metrics(success=success),
        agent_error=None,
        elapsed_s=1.0,
        planner="stateless",
        model="student",
        reasoning_effort="none",
        max_turns=60,
        planner_timeout_s=30,
        finish_result=None,
        stats={},
        stop_info={
            "reason": "cell_budget",
            "category": "budget",
            "execution_certain": True,
            "result_delivery_complete": True,
            "cleanup_complete": True,
            "process_interrupted": False,
        },
    )
    finalize = get_robot_spec().finalize_run
    path = finalize(context)
    assert path == tmp_path / "task_status.json"
    assert json.loads(path.read_text())["task_status"]["task_success"] is success
    for change in (
        {"cancelled_reason": "operator"},
        {"agent_error": "failed"},
        {"environment_metrics": {}},
    ):
        out = json.loads(finalize(replace(context, **change)).read_text())
        assert (
            not out["valid"]
            and out["task_status"] is None
            and out["environment_success"] is None
        )
    assert finalize(replace(context, task_desc={})) is None


def test_native_finger_force_uses_loaded_contact_inside_shape_offsets():
    from components.sim.robotwin.lento.grasp_contacts import finger_contacts

    def link(idx):
        return SimpleNamespace(entity=SimpleNamespace(per_scene_id=idx))

    left, right, other = link(1), link(2), link(3)
    other.get_kinematic = lambda: False
    fingers = [
        (SimpleNamespace(get_child_link=lambda: left),),
        (SimpleNamespace(get_child_link=lambda: right),),
    ]
    robot = SimpleNamespace(
        left_gripper=fingers,
        left_entity=SimpleNamespace(get_links=lambda: [left, right]),
        right_entity=SimpleNamespace(get_links=lambda: []),
    )

    def point(gap, load):
        return SimpleNamespace(
            position=[1.0, 2.0, 3.0],
            normal=[0, 0, 1],
            impulse=[1, 0, load],
            separation=gap,
        )

    contact = SimpleNamespace(
        shapes=[SimpleNamespace(contact_offset=0.002)] * 2,
        bodies=[other, left],
        points=[point(0.003, 0.03), point(0.005, 1), point(-0.001, 0.00001)],
    )
    scene = SimpleNamespace(get_timestep=lambda: 0.01, get_contacts=lambda: [contact])
    measured = finger_contacts(
        SimpleNamespace(robot=robot, scene=scene), "left", "episode"
    )["contacts"]
    assert measured["right"] == []
    assert len(measured["left"]) == 1
    assert measured["left"][0]["normal_force_n"] == pytest.approx(3.0)
    assert measured["left"][0]["world_contact_xyz"] == [1.0, 2.0, 3.0]
