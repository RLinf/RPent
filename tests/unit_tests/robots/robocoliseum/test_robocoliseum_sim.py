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

"""Offline CPU unit tests for components.sim.robocoliseum."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.sim.robocoliseum import env_server, kinematics, motion_sensors

_DOWN = np.diag([1.0, -1.0, -1.0])


def _pose(xyz: tuple[float, float, float], rot: np.ndarray | None = None):
    q = Rotation.from_matrix(np.eye(3) if rot is None else rot).as_quat()
    return (np.array(xyz, float), np.array([q[3], q[0], q[1], q[2]], float))


def _tf4(xyz: list[float], rot: np.ndarray | None = None) -> np.ndarray:
    m = np.eye(4)
    if rot is not None:
        m[:3, :3] = rot
    m[:3, 3] = xyz
    return m


def _make_fake_env(*, max_steps: int = 100) -> tuple[Any, Any]:
    joints = {
        **{f"l{i}": 0.0 for i in range(7)},
        **{f"r{i}": 0.0 for i in range(7)},
        kinematics.G2_GRIPPER_JOINT["left"]: 0.8,
        kinematics.G2_GRIPPER_JOINT["right"]: 0.8,
        kinematics.G2_WAIST_YAW_JOINT: 0.0,
    }
    cam_cal = {
        "available": True,
        "frame": "base_link",
        "units": "m",
        "rgb_depth_aligned": True,
        "pose_checked_against_render": True,
        "depth_kind": "distance_to_image_plane",
        "width": 8,
        "height": 6,
        "fx": 10.0,
        "fy": 10.0,
        "cx": 4.0,
        "cy": 3.0,
        "optical_to_frame": np.eye(4).tolist(),
        "model": "pinhole",
        "distortion": [0.0] * 5,
        "snapshot_id": "snap_1",
    }

    class _Core:
        physics_paused = False
        end_effector_name = {
            "left": "gripper_l_center_link",
            "right": "gripper_r_center_link",
        }

        def resume_physics(self) -> None:
            self.physics_paused = False

        def pause_physics(self) -> None:
            self.physics_paused = True

        def read_terminal_frame(self, fn: Any) -> None:
            fn()

        def _get_obs_bundle(self, *_: Any) -> dict[str, Any]:
            cams = motion_sensors.CAMERAS.values()
            return {
                "simulation_time": 0.5,
                "joint_state": dict(joints),
                "link_poses": {
                    "base_link": _pose((0.0, 0.0, 0.0)),
                    "arm_base_link": _pose((0.0, 0.0, 1.0)),
                    "gripper_l_center_link": _pose((0.4, 0.2, 0.9), _DOWN),
                    "gripper_r_center_link": _pose((0.4, -0.2, 0.9), _DOWN),
                    "arm_l_end_link": _pose((0.4, 0.2, 1.05), _DOWN),
                    "arm_r_end_link": _pose((0.4, -0.2, 1.05), _DOWN),
                },
                "images": {c: np.full((6, 8, 3), 120, dtype=np.uint8) for c in cams},
                "depth": {c: np.full((6, 8), 0.75, dtype=np.float32) for c in cams},
                "calibration": {c: dict(cam_cal) for c in cams},
            }

        def run_on_render_loop(self, fn: Any, *args: Any) -> Any:
            return fn(*args)

    step_out = type("StepOut", (), {"max_step": 300})()
    core = _Core()

    def _step(action: dict[str, Any], *, final_action: bool = False):
        env.current_step += 1
        if "waist" in action:
            joints[kinematics.G2_WAIST_YAW_JOINT] = float(action["waist"][0])
        return None, final_action, False, {}

    env = SimpleNamespace(
        robot_cfg="G2_omnipicker",
        cfg={
            "limit_val": 0.8,
            "left_arm_joints": [f"l{i}" for i in range(7)],
            "right_arm_joints": [f"r{i}" for i in range(7)],
            "gripper_joints": [kinematics.G2_GRIPPER_JOINT[s] for s in kinematics.ARMS],
            "waist_joints": [kinematics.G2_WAIST_YAW_JOINT],
        },
        api_core=core,
        data_courier=SimpleNamespace(get_obs_bundle=lambda **_: core._get_obs_bundle()),
        ikfk_solver=SimpleNamespace(
            frame="arm_base_link",
            arm_dof=7,
            joint_names=[f"l{i}" for i in range(7)] + [f"r{i}" for i in range(7)],
            lower=np.full(14, -3.0),
            upper=np.full(14, 3.0),
            position_tolerance_m=1e-5,
            rotation_tolerance_rad=1e-4,
            compute_eef=lambda _q: {
                "left": np.array([0.4, 0.2, 0.05, 1.0, 0.0, 0.0, 0.0]),
                "right": np.array([0.4, -0.2, 0.05, 1.0, 0.0, 0.0, 0.0]),
            },
        ),
        execute_action=SimpleNamespace(_actions=[step_out]),
        task=SimpleNamespace(
            get_instruction=lambda: ["Pick the red block"],
            task_progress=[],
            action=None,
            step=lambda _e: None,
        ),
        step_out_node=step_out,
        init_arm=np.zeros(14),
        init_waist=np.array([0.0]),
        current_step=0,
        has_done=False,
        exist_eval_action=lambda: False,
        set_current_task=lambda _ep: None,
        set_depth_status=lambda _on: None,
        reset=lambda: None,
        do_eval_action=lambda: None,
        init_gripper_target=lambda: [0.8, 0.8],
        get_camera_gen_config=lambda: {},
        action_update=lambda: setattr(env, "has_done", True),
        step=_step,
    )
    ev = SimpleNamespace(
        result={"scores": {"E2E": 0}},
        episode_finished=False,
        terminal_result=None,
        task_instruction="",
        update_progress=lambda _p: None,
        summarize_scores=lambda: None,
    )
    meta = {
        "task": "g2op_if_pick_block_color",
        "seed": 1,
        "instance": 0,
        "episode": 0,
        "max_episode_steps": max_steps,
        "native_has_stepout": True,
    }
    return env, (ev, meta)


def test_native_status_stepout_and_attachments() -> None:
    st = env_server.native_status(
        SimpleNamespace(result={"scores": {"E2E": 1}}),
        episode_id="e1",
        control_steps=5,
        max_steps=10,
        native_done=False,
    )
    assert st["task_success"] and st["terminated"] and not st["truncated"]
    st_trunc = env_server.native_status(
        SimpleNamespace(result={"scores": {"E2E": 0}}),
        episode_id="e1",
        control_steps=10,
        max_steps=10,
        native_done=True,
        horizon_reached=True,
    )
    assert st_trunc["truncated"] and not st_trunc["terminated"]
    with pytest.raises(ValueError, match="E2E"):
        env_server.native_status(
            SimpleNamespace(result={"scores": {"E2E": 2}}),
            episode_id="e1",
            control_steps=0,
            max_steps=10,
            native_done=False,
        )
    assert env_server._extract_fixed_attachments(
        {"fixed_attachments": ["/World/gripper_r_tool"]}, None
    ) == {"right": "/World/gripper_r_tool"}


def test_facade_reset_step_evaluate_and_sensors() -> None:
    env, (ev, meta) = _make_fake_env(max_steps=10)
    facade = env_server.RoboColiseumEnvFacade(env, ev, meta)
    init = facade.reset()
    assert facade.stage_stepout_overrides and env.step_out_node.max_step == 10
    assert init["control_steps"] == 0 and init["waist_yaw_target"] == 0.0

    snap = facade.sensor_snapshot(cameras=["head", "right_wrist"])
    assert [c["camera"] for c in snap["cameras"]] == ["head", "right_wrist"]
    assert snap["observation_id"] == "snap_1"
    with pytest.raises(ValueError, match="rear.*head"):
        facade.sensor_snapshot(cameras=["head", "rear"])

    reply = facade.apply_joint_target(
        episode_id=init["episode_id"],
        control_steps=0,
        arm_targets={"right": [0.1] * 7},
        gripper_targets={"right": 0.4},
        waist_yaw_target=0.25,
    )
    assert reply["accepted"] and reply["state"]["control_steps"] == 1
    assert reply["state"]["waist_yaw_rad"] == pytest.approx(0.25)

    stale = facade.apply_joint_target(
        episode_id=init["episode_id"], control_steps=0, waist_yaw_target=0.1
    )
    assert not stale["accepted"] and stale["reason"] == "stale_state"

    scored = facade.evaluate_current(
        episode_id=init["episode_id"], control_steps=1, close=True, reason="session_end"
    )
    assert scored["terminated"] and scored["termination"]["reason"] == "session_end"
    facade.finalize()


def test_kinematics_ik_modes_and_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    assert kinematics.joint_gripper_target("hold", 0.8) is None
    assert kinematics.joint_gripper_target(-1, 0.8) == pytest.approx(0.8)
    assert kinematics.joint_gripper_target(1, 0.8) == pytest.approx(0.0)

    env, (ev, meta) = _make_fake_env()
    facade = env_server.RoboColiseumEnvFacade(
        env, ev, meta, robot_cfg={"fixed_attachments": ["/World/gripper_r_pen"]}
    )
    init = facade.reset()

    class _IKFail(RuntimeError):
        pass

    calls: list[float] = []

    def _fake_ik(solver: Any, _l: Any, _r: Any, seed_q: Any, _frame: Any) -> np.ndarray:
        calls.append(float(solver.position_tolerance_m))
        if solver.position_tolerance_m < 1e-3:
            raise _IKFail("strict failed")
        return np.asarray(seed_q, float).reshape(1, 14)

    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.eef_control",
        types.SimpleNamespace(eef_poses_to_joints=_fake_ik),
    )
    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.hard_ik",
        types.SimpleNamespace(IKConvergenceError=_IKFail),
    )
    res = facade.solve_ik(
        episode_id=init["episode_id"],
        control_steps=0,
        targets={"right": [_tf4([0.4, -0.2, 0.9], _DOWN).tolist()]},
    )
    assert res["ok"] and res["diagnostic"]["ik_tolerance_mode"] == "bounded_5mm"
    assert len(calls) == 2

    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.eef_control",
        types.SimpleNamespace(
            eef_poses_to_joints=lambda *_: (_ for _ in ()).throw(_IKFail("no solution"))
        ),
    )
    fail_up = kinematics.solve_native_ik(
        env, {"right": [_tf4([0.4, -0.2, 0.9]).tolist()]}, probe_endpoint=True
    )
    assert not fail_up["ok"] and fail_up["diagnostic"]["tool_z_points_upward"] is True

    fail_far = kinematics.solve_native_ik(
        env, {"right": [_tf4([1.5, -0.2, 0.9], _DOWN).tolist()]}, probe_endpoint=True
    )
    assert not fail_far["ok"] and "shoulder" in fail_far["diagnostic"]["hint"]


def test_validate_selection_and_native_argv(tmp_path: Path) -> None:
    cfg = tmp_path / "config" / "demo_task.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("benchmark:\n  sub_task_name: sub\n", encoding="utf-8")
    layout = tmp_path / "benchmark/config/llm_task/sub/0"
    layout.mkdir(parents=True)
    (layout / "problems.json").write_text('{"StepOut": 100}', encoding="utf-8")
    (layout / "instructions.json").write_text(
        json.dumps({"instructions": [{"instruction": "Pick block"}]}), encoding="utf-8"
    )
    assert env_server._validate_selection(tmp_path, "demo_task", 0, 0) == (cfg, layout)
    assert env_server._problems_has_stepout(layout / "problems.json") is True
    argv = env_server._native_argv(SimpleNamespace(seed=1, instance=0, sim_gpu=2), cfg)
    assert "--/renderer/activeGpu=2" in argv and "--/physics/cudaDevice=2" in argv
    assert "--/telemetry/enableAnonymousData=false" in argv


def test_robocoliseum_recursive_stepout_override_and_idempotency() -> None:
    import logging
    import math

    from components.sim.robocoliseum.env_server import _override_stage_stepout

    class StepOut:
        def __init__(self, max_step: int) -> None:
            self.max_step = max_step

    node = StepOut(200)
    nested_dict = {"type": "StepOut", "max_steps": 150}
    env = SimpleNamespace(
        task=SimpleNamespace(
            nested=[{"checker": node}, nested_dict],
            mod=math,
            log=logging.getLogger("test_stepout"),
            fn=lambda: None,
        ),
        execute_action=None,
        api_core=None,
    )
    overrides = _override_stage_stepout(env, 4000)
    assert len(overrides) == 2
    assert node.max_step == 4000
    assert nested_dict["max_steps"] == 4000

    # Calling again when values already equal max_steps must still locate the StepOut nodes
    # so reset()'s native_has_stepout verification does not raise.
    overrides_again = _override_stage_stepout(env, 4000)
    assert len(overrides_again) == 2
