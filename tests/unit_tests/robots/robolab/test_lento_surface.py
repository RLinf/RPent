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

"""Exercise Lento through the native client, facade and scheduler on CPU."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from components.tools.lento import state_format as sf
from robots.robolab.env_client import RoboLabEnvClient
from robots.robolab.env_server import RoboLabEnvFacade
from robots.robolab.lento.prompts import PRIMITIVES, build_robolab_prompt_bundle
from robots.robolab.lento.sensors import CAMERAS, SNAPSHOT_VERSION
from robots.robolab.lento.surface import LentoRoboLabToolkit
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.stateless.contracts import StatelessLimits
from rpent.tools.toolkit import current_tool_operation
from rpent.utils.logging import init_output_dir


class Scene:
    """Simple Cartesian plant behind the real single-environment RPC routes."""

    task_descriptions = ["Place the banana in the bowl."]
    action_bounds = {"low": np.full(8, -10.0), "high": np.full(8, 10.0)}

    def __init__(self):
        self.steps = []
        self.plans = []
        self.calls = []
        self.captures = 0
        self.position = [0.0, 0.0, 0.3]
        self.quat = [0.0, 1.0, 0.0, 0.0]
        self.angle = 0.3
        self.success = None
        self.terminated = self.truncated = False
        self.pause = self.fail_capture = self.lose_reply = self.stall = False
        self.entered = threading.Event()
        self.meta = {"max_episode_steps": 6000}
        self.server = RoboLabEnvFacade(self, self.meta)

    def call(self, method, args=(), kwargs=None, **options):
        self.calls.append(method)
        result = self.server._dispatch(method, args, kwargs or {})
        if self.lose_reply and method == "env.apply_joint_target":
            raise TimeoutError("lost reply")
        return result

    def reset(self):
        return {}, {}

    def get_status(self):
        return [
            {
                "success": self.success,
                "terminated": self.terminated,
                "truncated": self.truncated,
            }
        ]

    def call_adapter(self, name, method, kwargs=None):
        handler = {
            ("sensors", "capture"): self.sensor_snapshot,
            ("motion", "state"): self.motion_state,
            ("motion", "solve"): self.solve_ik,
        }[name, method]
        return handler(**(kwargs or {}))

    def motion_state(self):
        return {
            "episode_id": "ep",
            "state_id": f"step-{len(self.steps)}",
            "control_steps": len(self.steps),
            "task_status": self.get_status()[0],
            "arm_limits_rad": np.tile([-5.0, 5.0], (7, 1)),
            "robot": {
                "eef_position_world_m": self.position,
                "eef_quaternion_xyzw": self.quat,
                "arm_joint_positions_rad": [*self.position, *self.quat],
                "gripper_joint_positions_rad": [self.angle],
                "contact": {"available": False},
                "control_steps": len(self.steps),
            },
            "gripper_target_native": int(self.steps[-1][-1]) if self.steps else 0,
        }

    def solve_ik(self, xyz, quaternion_xyzw, expected_state_id):
        self.plans.append(xyz)
        return {
            "ok": True,
            "state_id": expected_state_id,
            "joint_positions_rad": [*xyz, *quaternion_xyzw],
        }

    def step(self, action):
        self.steps.append(action[0])
        if not self.stall:
            self.position = action[0, :3].tolist()
            self.quat = action[0, 3:7].tolist()
        if self.pause and len(self.steps) == 1:
            self.entered.set()
            assert current_tool_operation().cancel_event.wait(15)
        return {}, [0.0], [self.terminated], [self.truncated], {}

    def sensor_snapshot(self):
        if self.fail_capture:
            raise OSError("camera offline")
        self.captures += 1
        frames = []
        for name, f in zip(CAMERAS, (200.0, 266.667), strict=True):
            frames.append(
                {
                    "camera": name,
                    "rgb_top_down": np.zeros((288, 512, 3), np.uint8),
                    "depth_meters": np.ones((288, 512), np.float32),
                    "calibration": {
                        "intrinsic_K": np.array([[f, 0, 256], [0, f, 144], [0, 0, 1]]),
                        "extrinsic_cam2world": np.eye(4),
                        "width": 512,
                        "height": 288,
                    },
                }
            )
        return {
            **self.motion_state(),
            "cameras": frames,
            "schema_version": SNAPSHOT_VERSION,
            "capture_index": self.captures,
            "observation_id": f"obs-{self.captures}",
            "simulation_time_s": len(self.steps) / 30,
        }

    def ground_surface(self, rgb, query):
        assert rgb.shape == (288, 512, 3)
        self.calls.append("molmo")
        return SimpleNamespace(found=True, point_xy=(256, 144), image_size=(512, 288))


def make_kit(path, frontend=None):
    scene = Scene()
    env = RoboLabEnvClient(scene, expected_meta=scene.meta)
    kit = LentoRoboLabToolkit(
        runtime_kwargs={
            "env": env,
            "molmo_client": scene,
            "semantic_map_frontend": frontend,
        },
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=path,
    )
    return kit, scene


@pytest.fixture
def lab(tmp_path):
    init_output_dir(tmp_path)
    kit, scene = make_kit(tmp_path)
    yield kit, scene
    kit.close()


def test_native_images_measurements_and_refs(lab, tmp_path):
    kit, scene = lab
    obs = kit.execute_tool("observe", {})
    assert [(m["width"], m["height"]) for m in obs.data["images"]] == [(512, 288)] * 2
    state = obs.data["state"]
    assert state["task_success"] is None and state["semantic_map"] is None
    assert state["available_primitives"] == list(PRIMITIVES)
    assert state["robot"]["gripper_joint_positions_rad"] == [0.3]
    assert (
        state["robot"]["gripper_qpos_m"] == []
        and not state["robot"]["contact"]["available"]
    )
    for ref in state["observation_refs"]:
        data = sf.decode_ndarray_wire(kit.execute_tool("data_read", {"ref": ref}).data)
        if ref["kind"] == "intrinsics":
            assert data[0, 0] == (200 if ref["camera"] == "agentview" else 266.667)
    point = kit.execute_tool("ground", {"query": "banana"}).data["result"]
    assert point["world_xyz"] == pytest.approx([0.0025, 0.0025, 1])
    move = kit.execute_tool(
        "move_pose", {"target": {"query": "bowl", "offset_xyz": [0, 0, 0.1]}}
    )
    assert move.data["result"]["execution"]["final_eef_pos"] == pytest.approx(
        [0.0025, 0.0025, 1.1]
    )
    assert scene.captures == 2 and not list(tmp_path.rglob("*.npy"))


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("ground", {"query": ""}),
        ("ground", {"query": "rim", "camera": "front"}),
        ("finish", {"status": "bad", "summary": "x"}),
        ("move_pose", {"xyz": [0, 0, 1]}),
        ("move_pose", {"quaternion_xyzw": [0, 0, 0, 0]}),
        ("move_pose", {}),
        ("move_delta", {"arm": "left"}),
        ("move_delta", {"explanation": "x"}),
        ("move_delta", {"dxyz": [0, 0, float("inf")]}),
        ("set_gripper", {"gripper": True}),
        ("set_gripper", {"gripper": 1, "steps": 1001}),
    ],
)
def test_argument_error_is_not_an_action(lab, name, args):
    kit, scene = lab
    state = kit.execute_tool("data_state", {}).data
    before = len(scene.calls)
    out = kit.execute_tool(name, args).data
    assert out["state"] == state and len(scene.calls) == before
    assert (
        out["result"]["status"] == "argument_error"
        and not out["result"]["motion_attempted"]
    )


def check_locked(kit, scene, unknown):
    before = len(scene.calls)
    state = kit.execute_tool("data_state", {}).data
    assert kit.execute_tool("data_read", {"ref": state["observation_refs"][0]}).data[
        "__ndarray__"
    ]
    obs = kit.execute_tool("observe", {})
    assert len(obs.images) == 2 and obs.data["state"] == state
    for name in PRIMITIVES:
        reply = kit.execute_tool(name, {"invalid": True})
        if unknown:
            assert (
                reply.execution_uncertain
                and reply.data["result"]["status"] == "infrastructure_error"
            )
        else:
            assert reply.data["code"] == "tool_cancelled" and not reply.data.get(
                "_finish"
            )
    assert len(scene.calls) == before


def test_idle_pause_reads_cache_without_tainting_verdict(lab):
    kit, scene = lab
    kit.cancel_active_and_wait()
    check_locked(kit, scene, False)
    assert kit.solved() is False
    assert kit.evaluation_metrics()["unclean_stop_reason"] is None


@pytest.mark.parametrize(
    ("capture_fails", "terminal"), [(False, False), (False, True), (True, False)]
)
def test_acknowledged_step_cancel_recaptures_once(lab, capture_fails, terminal):
    kit, scene = lab
    scene.pause = True
    scene.fail_capture = capture_fails
    with ThreadPoolExecutor(1) as pool:
        call = pool.submit(kit.execute_tool, "set_gripper", {"gripper": 1, "steps": 5})
        assert scene.entered.wait(5)
        if terminal:
            scene.terminated = scene.success = True
        kit.cancel_active_and_wait()
        reply = call.result(timeout=5)
    assert reply.execution_uncertain is capture_fails and len(scene.steps) == 1
    assert reply.data["code"] == "tool_cancelled" and reply.data["interrupted"]
    check_locked(kit, scene, capture_fails)
    kit.resume_calls()
    if capture_fails:
        assert reply.data["stop_reason"] == "execution_state_unknown"
        check_locked(kit, scene, True)
    else:
        assert reply.data.get("_finish", False) is terminal
        assert (
            scene.captures == 2 and reply.data["state"]["robot"]["control_steps"] == 1
        )
        if terminal:
            assert reply.data["stop_reason"] == "native_task_success"
            assert kit.execute_tool("observe", {}).data["_finish"] is True
            before = len(scene.calls)
            data = kit.execute_tool(
                "finish", {"status": "success", "summary": "done"}
            ).data
            assert (
                data["_finish"] is True and data["stop_reason"] == "native_task_success"
            )
            assert len(scene.calls) == before
        else:
            assert kit.refresh_observation_for_replan() and kit.solved() is False


@pytest.mark.parametrize("interrupt", ["observer", "timeout"])
def test_second_cell_after_safe_cancellation(lab, tmp_path, interrupt):
    kit, scene = lab
    scene.pause = True
    policy = CodePolicyTools(
        kit,
        output_dir=tmp_path / "code",
        timeout_s=20 if interrupt == "observer" else 3,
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
                {"code": "robo.set_gripper(gripper=1,steps=5)"},
            )
            assert scene.entered.wait(15)
            if interrupt == "observer":
                assert policy.interrupt_cell_for_replan("replan")
            first = cell.result(timeout=15)
        assert first.data["namespace_reset"] and not first.execution_uncertain
        assert not first.data.get("_finish") and policy.refresh_observation_for_replan()
        second = policy.execute_tool(
            "python", {"code": "robo.set_gripper(gripper=-1,steps=2)"}
        )
        assert not second.data.get("_finish") and policy.finish_result is None
        assert len(scene.steps) == 3 and kit.solved() is False
    finally:
        policy.close()


def test_lost_acknowledgement_locks_both_layers(lab):
    kit, scene = lab
    scene.lose_reply = True
    reply = kit.execute_tool("set_gripper", {"gripper": 1})
    assert reply.execution_uncertain and len(scene.steps) == 1
    kit.resume_calls()
    check_locked(kit, scene, True)
    assert kit.solved() is None and not kit.refresh_observation_for_replan()
    with pytest.raises(RuntimeError, match="unknown"):
        kit._env.step([0] * 8)


def test_map_refresh_sees_only_committed_observations(tmp_path, monkeypatch):
    seen = []

    def perceive(frames):
        seen.append(frames[0].observation_id)
        assert frames[0].world_xyz.shape == (288, 512, 3)
        if len(seen) > 1:
            assert kit.state.latest_record().state["observation_id"] == seen[-1]
            raise TimeoutError("offline")
        return [(frame, []) for frame in frames], {}

    kit, scene = make_kit(tmp_path, SimpleNamespace(perceive=perceive))
    assert (
        kit.execute_tool("data_state", {}).data["semantic_map"]["status"] == "current"
    )
    action = {"gripper": 1, "steps": 1}
    reply = kit.execute_tool("set_gripper", action)
    assert (
        not reply.execution_uncertain
        and "TimeoutError" in reply.data["result"]["map_error"]
    )
    assert reply.data["state"]["semantic_map"]["status"] == "historical"
    monkeypatch.setattr(kit.state, "save", lambda *a, **kw: None)
    reply = kit.execute_tool("set_gripper", action)
    assert reply.execution_uncertain and seen == ["obs-1", "obs-2"]
    check_locked(kit, scene, True)
    kit.close()


def test_terminal_failure_and_native_success_are_distinct(lab):
    kit, scene = lab
    rejected = kit.execute_tool("finish", {"status": "success", "summary": "done"}).data
    assert (
        rejected["result"]["status"] == "task_not_complete"
        and "_finish" not in rejected
    )
    scene.terminated = True
    scene.success = False
    assert kit.refresh_observation_for_replan()
    assert kit.execute_tool("data_state", {}).data["task_success"] is False
    assert kit.solved() is False
    before = len(scene.calls)
    for name in PRIMITIVES:
        data = kit.execute_tool(name, {}).data
        assert data["result"]["status"] == "interrupted"
        assert data["_finish"] is True and data["stop_reason"] == "environment_terminal"
    assert len(scene.calls) == before


def test_live_verdict_is_sealed_before_close(lab):
    kit, scene = lab
    scene.success = True
    assert kit.execute_tool("data_state", {}).data["task_success"] is None
    assert kit.execute_tool("finish", {"status": "success", "summary": "done"}).data[
        "_finish"
    ]
    assert kit.solved() is True
    kit.close()
    scene.success = False
    assert kit.solved() is True
    assert kit.evaluation_metrics()["sealed_verdict"]["task_success"] is True


def test_foreign_verdict_cannot_resume(lab):
    kit, scene = lab
    scene.steps.append([0] * 8)
    assert kit.solved() is None
    kit.resume_calls()
    assert kit.evaluation_metrics()["unclean_stop_reason"] == "scoring_failed"
    check_locked(kit, scene, False)


@pytest.mark.parametrize("enabled", [True, False])
def test_public_schema_and_runtime_rules(lab, enabled):
    kit, _ = lab
    text = render_prompt(kit, enabled)
    assert "512x288" in text and "None means not determined" in text
    assert "ik.violated_joints" in text and "[0, 1, 0, 0]" in text
    assert ("Semantic map enabled" in text) is enabled
    assert "explanation" not in text.lower()
    assert "120-cell" not in text and "measured gripper angle" in text
    contract = json.loads(text.split("API REFERENCE: ")[1].splitlines()[0])
    methods = contract["methods"]
    assert set(methods) == set(PRIMITIVES)
    assert "xyz" not in methods["move_pose"]["properties"]
    assert methods["set_gripper"]["properties"]["steps"]["default"] == 25
    assert "gripper_joint_positions_rad" in contract["data"]["state()"]["robot"]


def render_prompt(kit, enabled):
    tools = kit.list_tools()
    return build_robolab_prompt_bundle().render(
        "system",
        variables={
            "planner": "stateless",
            "policy_mode": "code",
            "code_api": "lento",
            "task_language": Scene.task_descriptions[0],
            "code_explanation": True,
            "semantic_map_enabled": enabled,
            "_stateless_limits": StatelessLimits(max_cells=60).to_dict(),
            "_stateless_robot_tools": [t for t in tools if t.name in PRIMITIVES],
            "_stateless_data_tools": [t for t in tools if t.name.startswith("data_")],
        },
    )


def test_carry_raises_before_translation_and_stops_on_stall(lab):
    kit, scene = lab
    scene.angle = 0.15
    scene.stall = True
    result = kit.execute_tool(
        "move_delta", {"dxyz": [0.15, 0, 0.1], "gripper": 1}
    ).data["result"]
    assert result["execution"]["stop_reason"] == "no_progress"
    assert len(scene.steps) == 15 and scene.plans[0] == pytest.approx([0, 0, 0.308])
    assert scene.plans[1] == pytest.approx([0, 0, 0.324])


def test_finger_probe_and_binary_target(lab):
    kit, scene = lab
    scene.angle = 0.06
    result = kit.execute_tool("set_gripper", {"gripper": 1}).data["result"]
    assert len(scene.plans) == 1 and scene.plans[0][2] == pytest.approx(0.303)
    assert 6 <= result["execution"]["steps_used"] < 25
    kit.execute_tool("set_gripper", {"gripper": 0, "steps": 1})
    kit.execute_tool("set_gripper", {"gripper": -0.25, "steps": 1})
    assert [a[-1] for a in scene.steps[-2:]] == [1, 0]


def test_replay_and_stale_motion_cannot_advance(lab):
    kit, scene = lab
    with pytest.raises(ValueError, match="unknown RPC method"):
        scene.call("env.call_adapter", args=("motion", "state"))
    scene.captures = 0
    with pytest.raises(ValueError, match="stale"):
        kit._env.sensor_snapshot()
    state = kit._env.motion_state()
    state["state_id"] = "old"
    rejected = kit._env.apply_joint_target([0] * 8, state=state)
    assert not rejected["accepted"] and rejected["executed_steps"] == 0
    assert not scene.steps


def test_ik_limit_is_zero_step_feedback(lab):
    kit, scene = lab
    entry = {
        "joint": "panda_joint6",
        "current_rad": 1.0,
        "candidate_rad": 1.1,
        "limit_rad": [-1, 1],
        "bound": "upper",
        "excess_rad": 0.1,
    }
    scene.server._rpc["env.solve_ik"] = lambda **kwargs: {
        "ok": False,
        "reason": "ik_joint_limit",
        "violated_joints": [entry],
    }
    result = kit.execute_tool("move_delta", {"dxyz": [0.0, 0.0, 0.05]}).data["result"]
    assert result["status"] == "execution_failed" and not result["motion_attempted"]
    assert result["execution"]["ik"]["violated_joints"] == [entry]
    assert not scene.steps and scene.captures == 1


def test_snapshot_must_cover_last_acknowledgement(lab):
    kit, scene = lab

    def stale():
        frame = scene.sensor_snapshot()
        frame["control_steps"] = frame["robot"]["control_steps"] = 0
        return frame

    scene.server._rpc["env.sensor_snapshot"] = stale
    reply = kit.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
    assert reply.execution_uncertain and kit.solved() is None
    kit.resume_calls()
    check_locked(kit, scene, True)


def test_truncation_keeps_raw_verdict_separate(lab):
    kit, scene = lab
    scene.truncated = True
    assert kit.refresh_observation_for_replan()
    assert kit.execute_tool("data_state", {}).data["task_success"] is False
    assert kit.solved() is False
    assert kit.evaluation_metrics()["sealed_verdict"]["task_success"] is None
