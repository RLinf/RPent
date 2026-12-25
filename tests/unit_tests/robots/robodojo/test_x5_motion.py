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

"""Native X5 motion through the robot toolkit and simulator facade."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from components.sim.robodojo import x5_tcp
from robots.robodojo.toolkit import RoboDojoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import Payload
from rpent.session.env_capture import ToolCallCapture
from rpent.spatial.orientation import quat_to_rotmat
from rpent.utils import logging


@pytest.fixture
def kit(boundary, tmp_path, monkeypatch):
    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    toolkit = RoboDojoToolkit(
        primitives_kwargs={
            "env": boundary.env,
            "vla_backend": None,
            "default_arm": "left",
        },
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
    )
    yield toolkit
    toolkit.close()


def test_view_env_state_uses_both_recorded_link6_poses(kit, boundary, monkeypatch):
    obs = boundary.agent.get_native_obs()
    q = np.sqrt(0.5)
    # Rotate the left arm 90 degrees about world Z, leaving the right arm still.
    obs["state"]["left_ee_pose"] = [1, 2, 3, q, 0, 0, q]
    monkeypatch.setattr(boundary.agent, "get_native_obs", lambda **kwargs: obs)
    current = kit.execute_tool("render", {}).data["state"]
    assert current["eef"]["left"] == obs["state"]["left_ee_pose"]
    np.testing.assert_allclose(current["tcp"]["left"][:3], [1, 2.145, 3])
    np.testing.assert_allclose(
        quat_to_rotmat(current["tcp"]["left"][3:]),
        [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
        atol=1e-12,
    )
    assert current["tcp"]["right"] == pytest.approx([0.145, 0, 1, q, 0, q, 0])

    boundary.calls.clear()
    initial = kit.execute_tool("view_env_state", {"step": 0}).data["state"]
    assert initial["tcp"]["left"] == current["tcp"]["right"]
    assert not boundary.calls


@pytest.mark.parametrize(
    "args,arm,values",
    [
        ({"gripper": -1}, "left", [0.2, 0.4, 0.6, 0.8, 1.0]),
        ({"gripper": 0}, "left", [0.0] * 5),
        ({"gripper": 0, "arm": "right", "steps": 2}, "right", [0.5, 0.5]),
        ({"gripper": 1, "arm": "right", "steps": 2}, "right", [0.25, 0.0]),
        ({"gripper": 0.5, "steps": 2}, "left", [0.125, 0.25]),
        ({"val": 0, "arm": "left", "steps": 2}, "left", [0.25, 0.0]),
    ],
)
def test_gripper_targets_and_feedback(kit, boundary, args, arm, values):
    before = boundary.env.get_motion_state()["targets"]
    result = kit.execute_tool("set_gripper", args)
    assert not result.is_error, result.data
    log = result.data["log"]
    assert log["command"]["arm"] == arm
    data = log["result"]
    assert data["completed"] and data["executed_steps"] == len(values)
    assert data["gripper_val"] == pytest.approx(0.5)
    key = f"{arm}_ee_joint_state"
    if "gripper" in args:
        # The simulated controller keeps the original command in this fixture.
        assert data["gripper_target"] == before[key][0]
    else:
        assert "gripper_target" not in data
    np.testing.assert_allclose([a[key][0] for a in boundary.applied], values)
    for action in boundary.applied:
        for name in before.keys() - {key}:
            np.testing.assert_allclose(action[name], before[name])


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"val": 0},
        {"arm": "left", "val": 0, "gripper": 0},
        {"gripper": "hold"},
        {"gripper": 1.1},
        {"gripper": False},
        {"gripper": 0, "steps": 1001},
        {"gripper": 0, "steps": 0},
    ],
)
def test_bad_gripper_arguments_never_move(kit, boundary, args):
    result = kit.execute_tool("set_gripper", args)
    assert result.is_error and not result.execution_uncertain
    assert not boundary.applied


def test_gripper_rejects_missing_held_target(kit, boundary, monkeypatch):
    state = boundary.env.get_motion_state()
    del state["targets"]["left_ee_joint_state"]
    monkeypatch.setattr(boundary.env, "get_motion_state", lambda: state)
    result = kit.execute_tool("set_gripper", {"gripper": 0})
    assert result.is_error and not result.execution_uncertain
    assert not boundary.applied


@pytest.fixture
def x5(boundary, tmp_path, monkeypatch):
    manager = boundary.native.robot_manager
    for robot in manager.robot_list:
        robot.ee_link_name = "link6"
        robot.robot_file = tmp_path
    # Hash small stand-ins instead of shipping simulator assets in the CPU suite.
    expected = {}
    for name in x5_tcp.CALIBRATION_HASHES:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"X5\r\n" if name.endswith(".urdf") else b"X5\n")
        expected[name] = hashlib.sha256(b"X5\n").hexdigest()
    monkeypatch.setattr(x5_tcp, "CALIBRATION_HASHES", expected)
    boundary.native.step_lim = 100
    return manager


def test_delta_rejects_non_unit_link6_quaternion_before_planning(kit, boundary, x5):
    x5.get_real_endpose = lambda *a, **kw: {0: np.array([1, 2, 3, 2, 0, 0, 0])}
    result = kit.execute_tool("move_delta", {})
    assert result.is_error and not result.execution_uncertain
    assert "env.plan_arm_path" not in boundary.calls
    assert not boundary.applied


@pytest.mark.parametrize("arm", ["left", "right"])
def test_tcp_rotation_holds_finger_center_on_both_arms(kit, boundary, x5, arm):
    plans = []

    def plan(**kwargs):
        plans.append(kwargs)
        return {"status": "Success", "position": np.zeros((2, 6))}

    x5.planner[arm].plan_path = plan
    result = kit.execute_tool(
        "move_delta",
        {
            "arm": arm,
            "rotation_vector_world": [0, 0, np.pi / 2],
            "gripper": "hold",
        },
    )
    data = result.data["log"]["result"]
    # The planner sees an environment-relative link6 pose. Feedback stays in world coordinates.
    target = plans[0]["target_ee_pose"]
    np.testing.assert_allclose(target[:3], [0.145, -0.145, 0], atol=1e-12)
    np.testing.assert_allclose(
        quat_to_rotmat(target[3:]), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
    )
    np.testing.assert_array_equal(plans[0]["curr_joint_pos"], np.zeros(6))
    assert data["pose_reference"] == "robodojo.x5.nominal_tcp.v1"
    assert data["completed"] and not data["reached"]
    assert data["orientation_error_rad"] == pytest.approx(np.pi / 2)
    assert data["final_dist_m"] == pytest.approx(0)
    assert "final_eef_xyz" not in data
    np.testing.assert_allclose(data["final_tcp_xyz"], [1.145, 2, 3])
    other = "left" if arm == "right" else "right"
    previous = boundary.env.get_motion_state()["targets"]
    for action in boundary.applied:
        for key in (
            f"{other}_arm_joint_state",
            "left_ee_joint_state",
            "right_ee_joint_state",
        ):
            np.testing.assert_allclose(action[key], previous[key])


def test_world_rotation_and_translation_from_tilted_pose(kit, x5):
    from scipy.spatial.transform import Rotation

    initial = Rotation.from_euler("x", 0.7)
    delta = Rotation.from_euler("z", 0.2)
    pose = np.r_[1, 2, 3, initial.as_quat()[[3, 0, 1, 2]]]
    x5.get_real_endpose = lambda *a, **kw: {0: pose}
    targets = []

    def plan(target_ee_pose, **kwargs):
        targets.append(target_ee_pose)
        return {"status": "Success", "position": np.zeros((1, 6))}

    x5.planner["left"].plan_path = plan
    result = kit.execute_tool(
        "move_delta",
        {"dxyz": [0.01, -0.02, 0.03], "rotation_vector_world": [0, 0, 0.2]},
    )
    assert not result.is_error, result.data
    target = np.asarray(targets[0])
    actual = Rotation.from_quat(target[[4, 5, 6, 3]])
    np.testing.assert_allclose(
        actual.as_matrix(), (delta * initial).as_matrix(), atol=1e-10
    )
    np.testing.assert_allclose(
        target[:3] + actual.apply([0.145, 0, 0]), [0.155, -0.02, 0.03], atol=1e-12
    )


@pytest.mark.parametrize("budget,count", [(1, 1), (7, 7), (120, 25)])
def test_delta_samples_checked_path_and_sets_signed_grip(
    kit, boundary, x5, budget, count
):
    path = np.linspace(np.zeros(6), np.ones(6), 60)
    x5.planner["left"].plan_path = lambda **kwargs: {
        "status": "Success",
        "position": path,
    }
    result = kit.execute_tool("move_delta", {"max_steps": budget, "gripper": 0.5})
    data = result.data["log"]["result"]
    assert data["executed_steps"] == data["waypoints"] == count
    assert data["reached"]
    indices = [59] if count == 1 else np.linspace(0, 59, count).astype(int)
    np.testing.assert_allclose(
        [a["left_arm_joint_state"] for a in boundary.applied], path[indices]
    )
    np.testing.assert_allclose(
        [a["left_ee_joint_state"][0] for a in boundary.applied], 0.25
    )
    assert boundary.env.history_step == count


@pytest.mark.parametrize(
    "kind,status",
    [
        ("start", "trajectory_start_mismatch"),
        ("limits", "trajectory_outside_joint_limits"),
        ("nan", "invalid_trajectory"),
        ("empty", "invalid_trajectory"),
        ("dimension", "invalid_trajectory"),
        ("asset", "calibration_failed"),
        ("link", "calibration_failed"),
        ("planner", "Fail"),
    ],
)
def test_delta_rejects_bad_plans_before_sampling(
    kit, boundary, x5, tmp_path, kind, status
):
    path = np.zeros((3, 6))
    if kind == "start":
        path[0, 0] = 0.0011
    elif kind == "limits":
        path[1, 1] = 3.15
    elif kind == "nan":
        path[1, 1] = np.nan
    elif kind == "empty":
        path = []
    elif kind == "dimension":
        path = np.zeros((2, 7))
    elif kind == "asset":
        (tmp_path / "meshes/link7.STL").write_bytes(b"replaced")
    elif kind == "link":
        x5.robot_list[1].ee_link_name = "link7"
    x5.planner["left"].plan_path = lambda **kw: {
        "status": "Fail" if kind == "planner" else "Success",
        "position": path,
    }
    result = kit.execute_tool("move_delta", {"max_steps": 1})
    data = result.data["log"]["result"]
    assert data["plan_status"].startswith(status)
    assert not data["completed"] and not data["reached"]
    assert data["executed_steps"] == 0 and not boundary.applied
    assert not result.execution_uncertain


@pytest.mark.parametrize(
    "args",
    [
        {"dxyz": [0, 0]},
        {"rotation_vector_world": [0, 0, float("inf")]},
        {"tol": 0},
        {"ori_tol": -1},
        {"max_steps": True},
        {"max_steps": 1001},
        {"gripper": 1.1},
        {"target": "bottle"},
    ],
)
def test_bad_delta_never_plans(kit, boundary, args):
    result = kit.execute_tool("move_delta", args)
    assert result.is_error and not result.execution_uncertain
    assert "env.plan_arm_path" not in boundary.calls
    assert not boundary.applied


def test_delta_feedback_failure_preserves_receipt(kit, boundary, x5):
    def read_pose(*args, **kwargs):
        if len(boundary.applied) == 3:
            raise RuntimeError("pose unavailable")
        return {0: np.array([1, 2, 3, 1, 0, 0, 0])}

    x5.get_real_endpose = read_pose
    data = kit.execute_tool("move_delta", {}).data["log"]["result"]
    assert data["completed"] and data["executed_steps"] == 3
    assert not data["reached"] and data["feedback_error"] == "pose unavailable"


@pytest.mark.parametrize(
    "name,args",
    [
        ("set_gripper", {"gripper": -1, "steps": 3}),
        ("move_delta", {"dxyz": [0, 0, 0.005]}),
    ],
)
@pytest.mark.parametrize("failure,applied", [("stale_step", 1), ("lost_receipt", 2)])
def test_motion_preserves_confirmed_actions_on_failure(
    kit, boundary, x5, name, args, failure, applied
):
    boundary.native.get_obs = lambda **kwargs: {}
    rpc = boundary.rpc.call
    expected_steps = []

    def call(method, *, kwargs=None, **options):
        if method != "env.step_joint_update":
            return rpc(method, kwargs=kwargs, **options)
        expected_steps.append(kwargs["expected_step"])
        if len(expected_steps) == 2 and failure == "stale_step":
            # Another action advanced the simulator before the second request.
            boundary.native.take_action_cnt[0] += 1
        response = rpc(method, kwargs=kwargs, **options)
        if len(expected_steps) == 2 and failure == "lost_receipt":
            raise TimeoutError("lost action receipt")
        return response

    boundary.rpc.call = call
    state = kit.state
    state.start_task(instruction="Move", config=Payload("json", {}))
    request = state.register_tool_call(
        planner_id=None, name=name, arguments=Payload("json", args)
    )
    with ToolCallCapture(state, request).bind():
        result = kit.execute_tool(name, args)
    assert result.is_error and result.execution_uncertain
    assert result.data["executed_steps"] == 1
    assert result.data["stop_reason"] == "execution_unknown"
    assert expected_steps == [0, 1]
    assert len(boundary.applied) == applied
    (confirmed,) = state.action_records()
    assert confirmed.tool_call_id == request


def test_motion_stops_on_native_budget(kit, boundary, x5):
    boundary.native.step_lim = 2
    data = kit.execute_tool("move_delta", {}).data["log"]["result"]
    assert data["requested_steps"] == 3 and data["executed_steps"] == 2
    assert data["stop_reason"] == "budget_exhausted"
    assert not data["completed"] and not data["reached"]


def test_delta_thresholds_use_final_measured_pose(kit, boundary, x5):
    initial = x5.get_real_endpose

    def measured(*args, **kwargs):
        result = initial(*args, **kwargs)
        if boundary.applied:
            result[0] = np.array([1.01, 2.0, 3.0, 1.0, 0, 0, 0])
        return result

    x5.get_real_endpose = measured
    data = kit.execute_tool("move_delta", {"dxyz": [0.012, 0, 0]}).data["log"]["result"]
    assert data["reached"] and data["final_dist_m"] == pytest.approx(0.002)
    assert data["final_tcp_xyz"] == pytest.approx([1.155, 2, 3])


def test_python_motion_dispatch_and_recipe(kit, boundary, x5, tmp_path, monkeypatch):
    from rpent.code_policy.toolkit import CodePolicyTools

    policy = CodePolicyTools(kit, output_dir=tmp_path)
    try:
        code = (
            "grip = robo.set_gripper(gripper=0, steps=1)\n"
            "assert grip['log']['result']['completed']\n"
            "robo.move_delta(dxyz=[0, 0, 0.004])"
        )
        cell = policy.execute_tool("python", {"code": code}).data
        assert cell["outcome"] == "completed", cell
        assert cell["primitive_call_count"] == 2
        data = cell["last_tool_result"]["log"]["result"]
        assert data["completed"] and not data["reached"]
        assert data["final_dist_m"] == pytest.approx(0.004)
        assert boundary.calls.count("env.step_joint_update") == 4
        monkeypatch.setattr(boundary.agent, "is_success", lambda: True)
        recipe = Path(kit.write_recipe("x5"))
        assert [json.loads(line) for line in recipe.read_text().splitlines()] == [
            {"action": "set_gripper", "gripper": 0, "steps": 1, "arm": "left"},
            {"action": "move_delta", "dxyz": [0, 0, 0.004], "arm": "left"},
        ]
    finally:
        policy.close()
