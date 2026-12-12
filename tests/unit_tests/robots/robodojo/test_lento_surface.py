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

"""Exercise the actual X5 client, tools and semantic map over an offline RPC edge."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from components.sim.robodojo.lento.sensors import LAYOUT
from components.tools.lento.state_format import decode_ndarray_wire
from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.lento.motion import CAMERA_NAMES
from robots.robodojo.lento.prompts import build_robodojo_prompt_bundle
from robots.robodojo.lento.surface import LentoRoboDojoToolkit
from robots.robodojo.lento.tcp_calibration import CALIBRATION_HASHES
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.toolkit import ToolCancelled, current_tool_operation
from rpent.utils.logging import init_output_dir


class Scene:
    def __init__(self):
        self.steps = []
        self.calls = []
        self.plans = []
        self.path = np.zeros((3, 6))
        self.epoch = "episode"
        self.success = self.terminal = self.truncated = self.map_error = False
        self.maps = []
        self.target = [0.1] * 6 + [0.2] * 6 + [0.0, 0.8]
        self.after_step = lambda: None
        self.on_capture = lambda: None
        self.answer = SimpleNamespace(found=True, point_xy=(2, 2), image_size=(4, 4))

    def status(self):
        n = len(self.steps)
        return {
            "episode_id": self.epoch,
            "episode_status": {
                "step": n,
                "step_limit": 100,
                "remaining_steps": 100 - n,
            },
            "terminated": self.terminal,
            "truncated": self.truncated,
            "task_success": self.success,
        }

    def call(self, method, kwargs=None, **options):
        self.calls.append(method)
        if method in {"env.get_env_meta", "env.reset"}:
            return {}
        if method == "env.get_status":
            return self.status()["episode_status"]
        if method == "env.control_spec":
            return {
                "ee_links": {"left": "link6", "right": "link6"},
                "layout": LAYOUT,
                "joint_limits": [[-2, 2]] * 12,
            }
        if method == "env.runtime_versions":
            return {"x5_asset_sha256": CALIBRATION_HASHES}
        if method == "env.get_task_language":
            return "Pick up scissors"
        if method == "env.sensor_snapshot":
            self.on_capture()
            raw = {"qpos_target14": self.target, "arm_qpos_real12": [0.0] * 12}
            for arm, x in (("left", 0.0), ("right", 1.0)):
                raw[arm + "_eef_pose"] = [x, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
                raw[arm + "_finger_positions_m"] = [0.01, 0.02]
                raw[arm + "_gripper"] = 0.4
            return {
                **self.status(),
                "robot": raw,
                "cameras": [
                    {
                        "camera": name,
                        "rgb": np.full((4, 4, 3), len(self.steps), np.uint8),
                        "depth": np.ones((4, 4), np.float32),
                        "intrinsics": np.array([[4, 0, 2], [0, 4, 2], [0, 0, 1]]),
                        "world_from_camera": np.eye(4),
                    }
                    for name in CAMERA_NAMES
                ],
            }
        if method == "env.plan_arm_path":
            self.plans.append(kwargs)
            return {**self.status(), "status": "Success", "position": self.path}
        if method == "env.step_dual_arm":
            self.target = kwargs["action14"]
            self.steps.append(self.target)
            self.after_step()
            return self.status()
        if method == "env.task_status":
            return {**self.status(), "score": 40.0}
        raise AssertionError(method)

    def ground_surface(self, rgb, query):
        self.calls.append("ground")
        return self.answer

    def perceive(self, frames):
        if self.map_error:
            raise RuntimeError("perception offline")
        self.maps.append(frames)
        return [], {}


def make_toolkit(scene, path, map_on=True):
    init_output_dir(path)
    env = RoboDojoEnvClient(scene, expected_meta={}, record_vpp2_history=False)
    return LentoRoboDojoToolkit(
        runtime_kwargs={
            "env": env,
            "molmo_client": scene,
            "semantic_map_frontend": scene if map_on else None,
        },
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=path,
    )


@pytest.fixture
def rig(tmp_path):
    scene = Scene()
    kit = make_toolkit(scene, tmp_path)
    yield kit, scene
    kit.close()


def test_cached_views_grounding_and_default_arm(rig, tmp_path):
    kit, scene = rig
    obs = kit.execute_tool("observe", {})
    assert [m["label"] for m in obs.data["images"]] == [
        f"Current camera: {c}" for c in CAMERA_NAMES
    ]
    assert len(obs.images) == 3 and obs.images[0].startswith(b"\x89PNG")
    state = obs.data["state"]
    assert state["semantic_map"]["status"] == "current"
    assert state["robot"]["selected_arm"] == "right"
    assert state["robot"]["contact"]["available"] is False
    ref = state["observation_refs"][0]
    result = kit.execute_tool("ground", {"query": "scissors"}).data
    np.testing.assert_allclose(result["result"]["world_xyz"], [0.125, 0.125, 1])
    np.testing.assert_allclose(scene.maps[0][0].world_xyz[2, 2], [0.125, 0.125, 1])
    point = result["state"]["measurements"][0]
    assert point["observation_id"] == state["observation_id"]
    scene.answer.found = False
    rejected = kit.execute_tool("move_pose", {"target": {"query": "missing"}}).data
    assert rejected["result"]["status"] == "localization_failed"
    assert not scene.steps and len(scene.maps) == 1
    scene.answer.found = True
    target = {"query": "blade", "offset_xyz": [0.02, -0.125, 0.0]}
    motion = kit.execute_tool("move_pose", {"arm": "left", "target": target}).data
    assert motion["result"]["status"] == "completed"
    assert motion["state"]["robot"]["eef_position_world_m"] == [1.145, 0, 1]
    assert motion["state"]["robot"]["arms"]["left"]["gripper_qpos_m"] == [0.01, 0.02]
    assert len(scene.steps) == 3 and len(scene.maps) == 2
    array = kit.execute_tool("data_read", {"ref": ref}).data
    assert not decode_ndarray_wire(array).any() and not list(tmp_path.rglob("*.npy"))
    assert len(list(tmp_path.glob("*_rgb.png/*.png"))) == 6


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("move_pose", {}),
        ("move_pose", {"xyz": [0, 0, 0]}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 2]}),
        ("move_delta", {"delta_pitch": 0.5}),
        ("move_delta", {"step_clip": 0.3}),
        ("move_delta", {"dxyz": [0, 0, float("nan")]}),
        ("set_gripper", {"gripper": True}),
        ("ground", {"query": "a", "camera": "cam_head"}),
        ("ground", {"query": "a", "explanation": "teacher note"}),
        ("finish", {"status": "invalid", "summary": "x"}),
    ],
)
def test_invalid_arguments_are_non_motion(rig, name, args):
    kit, scene = rig
    result = kit.execute_tool(name, args).data
    assert result["result"]["status"] == "argument_error"
    assert not result["state"]["actions_executed"] and not scene.steps
    assert not result["result"]["motion_attempted"]
    if name in ("ground", "finish"):
        error = result["result"]["error"]
        assert f"{name}." in error and "input_value=" in error


def test_pose_feedback_and_path_failures(rig):
    kit, scene = rig
    scene.path[0, 1] = 0.01
    bad = kit.execute_tool("move_delta", {}).data["result"]
    assert bad["execution"]["stop_reason"] == "trajectory_start_mismatch"
    scene.path[0, 1] = 0
    scene.path[1, 2] = 3
    bad = kit.execute_tool("move_delta", {}).data["result"]
    assert bad["execution"]["stop_reason"] == "trajectory_outside_joint_limits"
    assert not scene.steps and len(scene.maps) == 1
    scene.path[1, 2] = 0
    actual = kit.execute_tool("move_delta", {"dxyz": [0.1, 0, 0]}).data["result"]
    assert actual["status"] == "execution_failed"
    assert actual["execution"]["final_dist_m"] == pytest.approx(0.1)
    assert "task_success" not in actual["execution"]["episode_status"]


def test_failed_commit_preserves_previous_observation_and_map(rig, monkeypatch):
    kit, scene = rig
    before = kit.data_state().data
    monkeypatch.setattr(kit.state, "save", lambda *a, **kw: None)
    res = kit.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert res.execution_uncertain and kit.is_state_unknown
    assert len(scene.maps) == 1 and kit.state.latest_record().step_idx == 0
    assert res.data["state"]["observation_id"] == before["observation_id"]
    assert kit.data_state().data["semantic_map"] == before["semantic_map"]


def test_map_outage_preserves_new_observation(rig):
    kit, scene = rig
    previous = kit.data_state().data["observation_id"]
    scene.map_error = True
    res = kit.execute_tool("set_gripper", {"gripper": 0}).data
    assert res["state"]["semantic_map"]["status"] == "historical"
    assert res["state"]["observation_id"] != previous
    assert kit.ground(query="handle").data["result"]["found"]
    scene.answer = None  # malformed Molmo reply before any control step
    assert kit.ground(query="x").data["result"]["status"] == "infrastructure_error"
    assert not kit.move_pose(target={"query": "x"}).execution_uncertain


def check_locked(kit, scene, unknown, *, idle=False):
    calls = list(scene.calls)
    for name, args in (
        ("parallel", {"actions": []}),
        ("move_pose", {"target": {"query": "x"}}),
        ("move_delta", {}),
        ("set_gripper", {"gripper": 1}),
        ("ground", {"query": "x"}),
        ("finish", {"status": "success", "summary": "done"}),
    ):
        result = kit.execute_tool(name, args)
        assert result.execution_uncertain is unknown
        if unknown:
            assert result.data["stop_reason"] == "execution_state_unknown"
        else:
            assert result.data["code"] == "tool_cancelled"
    state = kit.execute_tool("data_state", {}).data
    ref = state["observation_refs"][0]
    assert "__ndarray__" in kit.execute_tool("data_read", {"ref": ref}).data
    observed = kit.execute_tool("observe", {})
    assert observed.data["state"]["observation_id"] == state["observation_id"]
    assert len(observed.images) == 3 and calls == scene.calls
    assert kit.solved() is (False if idle else None)


def test_idle_pause_preserves_verdict(rig):
    kit, scene = rig
    kit.cancel_active_and_wait()
    for name in ("ground", "finish"):
        assert kit.execute_tool(name, {}).data["code"] == "tool_cancelled"
    check_locked(kit, scene, False, idle=True)


@pytest.mark.parametrize("failure", ["rpc", "cancel", "epoch", "counter"])
def test_pending_step_never_retries(rig, failure):
    kit, scene = rig

    def fail():
        if failure == "rpc":
            raise TimeoutError
        if failure == "cancel":
            raise ToolCancelled("pending")
        if failure == "epoch":
            scene.epoch = "different"
        else:
            scene.steps.append([])

    scene.after_step = fail
    res = kit.execute_tool("set_gripper", {"gripper": -1})
    assert res.execution_uncertain
    assert res.data["result"]["execution"]["pending_step"] == 0
    assert scene.calls.count("env.step_dual_arm") == 1
    assert scene.calls.count("env.sensor_snapshot") == 1
    check_locked(kit, scene, True)
    kit.cancel_active_and_wait()
    check_locked(kit, scene, True)
    assert kit.execute_tool("move_pose", {"xyz": [0, 0, 0]}).execution_uncertain
    kit.resume_calls()
    assert kit.execute_tool("move_delta", {}).execution_uncertain
    kit.close()
    assert kit.execute_tool("move_delta", {}).execution_uncertain
    assert kit.move_delta().execution_uncertain
    assert scene.calls.count("env.step_dual_arm") == 1


@pytest.mark.parametrize("fail_capture", [False, True])
def test_cancel_after_ack_recaptures_once(rig, fail_capture):
    kit, scene = rig

    started = threading.Event()

    def wait_for_cancel():
        started.set()
        assert current_tool_operation().cancel_event.wait(10)

    def capture():
        if fail_capture:
            raise RuntimeError("camera offline")

    scene.after_step = wait_for_cancel
    scene.on_capture = capture
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(kit.execute_tool, "set_gripper", {"gripper": 1})
        assert started.wait(5)
        kit.cancel_active_and_wait()
        res = future.result(timeout=5)
    assert res.execution_uncertain is fail_capture
    assert res.data["code"] == "tool_cancelled" and res.data["interrupted"]
    assert len(scene.steps) == 1 and len(scene.maps) == 1
    assert scene.calls.count("env.sensor_snapshot") == 2
    paused = kit.execute_tool("data_state", {}).data
    check_locked(kit, scene, fail_capture)
    assert kit.execute_tool("data_state", {}).data == paused
    assert len(scene.maps) == 1
    scene.after_step = lambda: None
    kit.resume_calls()
    if fail_capture:
        check_locked(kit, scene, True)
        return
    kit.execute_tool("observe", {})
    assert len(scene.maps) == 2
    assert kit.refresh_observation_for_replan()
    recovered = kit.execute_tool("set_gripper", {"gripper": -1, "steps": 1})
    assert recovered.data["result"]["status"] == "completed"
    assert len(scene.steps) == 2 and kit.solved() is False


def test_verdict_is_native_and_sealed_once(rig):
    kit, scene = rig
    failed = kit.finish(status="success", summary="done").data
    assert failed["result"]["status"] == "task_not_complete" and "_finish" not in failed
    scene.terminal = True
    res = kit.execute_tool("move_delta", {"dxyz": [0.1, 0, 0]}).data
    assert res["stop_reason"] == "environment_terminal"
    execution = res["result"]["execution"]
    assert execution["stop_reason"] == "episode_ended" and not execution["reached"]
    assert not res["state"]["task_success"] and len(scene.steps) == 1
    assert kit.solved() is False
    scene.success = True
    assert kit.solved() is False and kit.evaluation_metrics()["score"] == 40.0
    assert scene.calls.count("env.task_status") == 2


def test_success_on_final_step_is_native_success(rig):
    kit, scene = rig
    scene.success = scene.terminal = scene.truncated = True
    assert kit.set_gripper(gripper=1).data["state"]["task_success"]


def test_oracle_is_private_until_verified(rig):
    kit, scene = rig
    scene.success = True
    assert not kit.data_state().data["task_success"]
    assert kit.finish(status="success", summary="done").data["_finish"]
    assert kit.solved() is True


def test_scoring_refuses_changed_epoch(rig):
    kit, scene = rig
    scene.epoch = "new"
    assert kit.solved() is None
    assert kit.evaluation_metrics()["execution_interrupted"]
    kit.resume_calls()
    assert kit.execute_tool("move_delta", {}).data["code"] == "tool_cancelled"
    assert kit.evaluation_metrics()["unclean_stop_reason"] == "scoring_failed"


def render_prompt(kit, map_on, explanation):
    tools = kit.list_tools()
    return build_robodojo_prompt_bundle().render(
        "system",
        variables={
            "planner": "stateless",
            "policy_mode": "code",
            "code_api": "lento",
            "code_explanation": explanation,
            "semantic_map_enabled": map_on,
            "default_arm": "left",
            "task_language": "Pick up scissors",
            "_stateless_robot_tools": [
                t for t in tools if t.name not in {"observe", "data_read", "data_state"}
            ],
            "_stateless_data_tools": [t for t in tools if t.name.startswith("data_")],
            "_stateless_limits": {"max_cells": 30},
        },
    )


@pytest.mark.parametrize("map_on", [True, False])
def test_x5_prompt_and_schema(rig, map_on):
    kit, _ = rig
    prompt = render_prompt(kit, map_on, None)
    assert (
        prompt == render_prompt(kit, map_on, True) == render_prompt(kit, map_on, False)
    )
    assert "Astra" not in prompt and "explanation" not in prompt
    assert 'camera:"left_wrist"' in prompt and "pose, measured finger" in prompt
    assert ("Semantic map enabled" in prompt) is map_on
    api = json.loads(prompt.split("API REFERENCE: ")[1].split("\nEXECUTION LIMITS:")[0])
    methods = set(api["methods"])
    assert methods == {"move_pose", "move_delta", "set_gripper", "ground", "finish"}
    assert "xyz" not in api["methods"]["move_pose"]["properties"]
    assert api["methods"]["move_delta"]["properties"]["gripper"]["type"] == "number"
    assert api["methods"]["ground"]["properties"]["camera"]["default"] == "head"
    assert "robot.arms[arm]" in api["data"]["state()"]
    assert set(api["composition"]) == {"parallel"}
    options = api["composition"]["parallel"]["properties"]["actions"]["items"]["oneOf"]
    assert all("arm" in option["required"] for option in options)
    assert "advertised Lento interface" in prompt and "120-cell" not in prompt


def group():
    return [
        {"primitive": "set_gripper", "arm": "right", "gripper": 1, "steps": 1},
        {"primitive": "move_delta", "arm": "left"},
    ]


def test_parallel_one_control_stream_and_observation(rig):
    kit, scene = rig
    before = kit.data_state().data
    scene.path[:, 0] = [0, 0.1, 0.2]
    actions = group()
    data = kit.execute_tool("parallel", {"actions": actions}).data
    result = data["result"]
    assert result["schema"] == "rpent.lento.parallel.v1"
    assert result["status"] == "completed" and result["act_count"] == 2
    assert data["state"]["actions_executed"] == 2
    assert "parallel" not in data["state"]["available_primitives"]
    assert result["source_observation_id"] == before["observation_id"]
    assert result["observation_id"] != before["observation_id"]
    assert len(scene.maps) == 2 and len(scene.steps) == 3
    for i, row in enumerate(scene.steps):
        np.testing.assert_allclose(row, [0.1 * i] + [0] * 5 + [0.2] * 6 + [0, 0])
    right, left = result["children"]
    assert [right["act"], left["act"]] == actions
    assert right["held_steps"] == 2 and right["executed_steps"] == 1
    assert left["reached"] and left["executed_steps"] == 3
    assert left["robot"] == data["state"]["robot"]["arms"]["left"]
    assert result["execution"]["episode_status"] == data["state"]["episode_status"]


@pytest.mark.parametrize(
    "bad",
    [{"arm": "right"}, {"arm": None}, {"xyz": [1, 2, 3]}, {"primitive": "finish"}],
)
def test_invalid_parallel_never_plans(rig, bad):
    kit, scene = rig
    actions = group()
    actions[1].update(bad)
    data = kit.execute_tool("parallel", {"actions": actions}).data
    assert data["result"]["status"] == "argument_error"
    assert data["state"]["actions_executed"] == 0
    assert not scene.steps and not scene.plans


@pytest.mark.parametrize("localization", [True, False])
def test_second_arm_failure_prevents_both_actions(rig, localization):
    kit, scene = rig
    actions = group()
    if localization:
        actions[1] = {
            "primitive": "move_pose",
            "arm": "left",
            "target": {"query": "missing"},
        }
        scene.answer.found = False
    else:
        scene.path[0, 0] = 0.01
    res = kit.execute_tool("parallel", {"actions": actions}).data["result"]
    assert res["stop_reason"] == "preparation_failed"
    assert res["children"][0]["status"] == "not_executed"
    assert res["children"][1]["status"] == (
        "localization_failed" if localization else "planning_failed"
    )
    assert res["source_observation_id"] == res["observation_id"]
    assert len(scene.maps) == 1 and not scene.steps


def test_parallel_measured_miss_downgrades_group(rig):
    kit, _ = rig
    actions = group()
    actions[1]["dxyz"] = [0, 0, 0.05]
    result = kit.execute_tool("parallel", {"actions": actions}).data["result"]
    assert result["status"] == result["children"][1]["status"] == "execution_failed"
    assert result["children"][1]["final_dist_m"] == pytest.approx(0.05)


@pytest.mark.parametrize("fault", ["safe", "pending", "capture", "commit", "committed"])
def test_parallel_interruption_retains_progress_or_locks(rig, monkeypatch, fault):
    kit, scene = rig

    def cancel():
        if scene.steps:
            raise ToolCancelled("stop")

    if fault == "pending":
        scene.after_step = cancel
    elif fault == "commit":
        monkeypatch.setattr(kit.state, "save", lambda *a: None)
    elif fault == "committed":
        scene.perceive = lambda frames: scene.__dict__.pop("perceive") and cancel()
    else:
        kit._motion.check_cancelled = cancel
        if fault == "capture":
            scene.on_capture = cancel
    result = kit.execute_tool("parallel", {"actions": group()})
    receipt = result.data.get("result")
    assert result.execution_uncertain is (fault not in ("safe", "committed"))
    assert (result.data.get("code") == "tool_cancelled") is (
        fault in ("safe", "capture", "committed")
    )
    assert len(scene.maps) == 1 and (receipt is None) is (fault == "committed")
    if fault == "safe":
        assert result.data["code"] == "tool_cancelled"
        assert [c["status"] for c in receipt["children"]] == [
            "completed",
            "interrupted",
        ]
        assert receipt["execution"]["executed_actions"] == 1
    elif fault != "committed":
        assert receipt["stop_reason"] == "execution_state_unknown"
        assert all(c["status"] == "infrastructure_error" for c in receipt["children"])
    check_locked(kit, scene, fault not in ("safe", "committed"))


def test_parallel_pose_plans_share_epoch_step_and_camera(rig):
    kit, scene = rig
    actions = [
        {
            "primitive": "move_pose",
            "arm": arm,
            "target": {"query": arm, "offset_xyz": [offset, -0.125, 0.0]},
        }
        for arm, offset in (("left", 0.02), ("right", 1.02))
    ]
    result = kit.parallel(actions=actions).data["result"]
    assert result["status"] == "completed"
    assert [c["grounding"]["observation_id"] for c in result["children"]] == [
        result["source_observation_id"]
    ] * 2
    assert [(plan["episode_id"], plan["expected_step"]) for plan in scene.plans] == [
        (scene.epoch, 0)
    ] * 2
    preparation = scene.calls[: scene.calls.index("env.step_dual_arm")]
    assert preparation.count("env.plan_arm_path") == 2
    assert len(scene.steps) == 3
