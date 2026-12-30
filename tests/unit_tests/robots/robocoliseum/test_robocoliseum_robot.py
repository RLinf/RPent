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

"""Offline CPU unit tests for RoboColiseum robot integration and Lento surface."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from components.sim.robocoliseum import env_server
from components.tools.lento import state_format as sf
from components.tools.lento.runtime import evaluate_stop_eligibility
from robots.robocoliseum import get_robot_spec, get_toolkit
from robots.robocoliseum.contracts import (
    ColiseumDelta,
    ColiseumGripper,
    ColiseumMove,
    ColiseumSurface,
    ColiseumTorso,
    ParallelColiseumMove,
)
from robots.robocoliseum.env_client import RoboColiseumEnvClient
from robots.robocoliseum.lento import observation as obs_mod
from robots.robocoliseum.lento.prompts import build_robocoliseum_prompt_bundle
from robots.robocoliseum.lento.surface import LentoRoboColiseumToolkit
from robots.robocoliseum.primitives import RoboColiseumPrimitives, _ArmPath
from robots.robocoliseum.robot_spec import finalize_robocoliseum_result
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.prompt.stateless_code import FULL_FEEDBACK_LAYOUT
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.logging import init_output_dir
from tests.unit_tests.robots.robocoliseum.test_robocoliseum_sim import (
    _DOWN,
    _make_fake_env,
    _tf4,
)


class _InProcessRpc:
    """In-process RPC harness over real RoboColiseumEnvFacade for full-stack CPU UTs."""

    def __init__(self) -> None:
        self.raw_env, (self.ev, self.meta) = _make_fake_env()
        self.facade = env_server.RoboColiseumEnvFacade(self.raw_env, self.ev, self.meta)
        self.fail_next_snapshot = self.fail_next_step = self.closed = False
        self.end_before_step = False
        self.ik_diagnostic: dict[str, Any] = {}

    def call(
        self,
        method: str,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout_s: float = 30,
    ) -> Any:
        del timeout_s
        kw = kwargs or {}
        if method == "env.solve_ik":
            arm = next(iter(kw["targets"]))
            self.waypoints = np.asarray(kw["targets"][arm])
            n = len(self.waypoints)
            return {
                "ok": True,
                "arm_targets": {arm: [[0.0] * 7 for _ in range(n)]},
                "diagnostic": self.ik_diagnostic
                or {"stage": "ik", "plan_mode": "cartesian", "waypoints": n},
            }
        if method == "env.apply_joint_target":
            if self.end_before_step:
                self.facade.native_done = True
            if self.fail_next_step:
                self.fail_next_step = False
                raise TimeoutError("rpc timeout")
            if kw.get("arm_targets") and "right" in kw["arm_targets"]:
                orig_bundle = self.raw_env.api_core._get_obs_bundle

                def _moved(*a: Any) -> dict[str, Any]:
                    b = orig_bundle(*a)
                    pos, quat = b["link_poses"]["gripper_r_center_link"]
                    b["link_poses"]["gripper_r_center_link"] = (
                        np.array([0.41, pos[1], pos[2]], float),
                        quat,
                    )
                    return b

                self.raw_env.api_core._get_obs_bundle = _moved
        if method == "env.sensor_snapshot" and self.fail_next_snapshot:
            self.fail_next_snapshot = False
            raise RuntimeError("snapshot failure")
        return getattr(self.facade, method.split(".")[1])(**kw)

    def close(self) -> None:
        self.closed = True


class _FakeMolmo:
    def ground_surface(self, image: np.ndarray, query: str) -> Any:
        h, w = image.shape[:2]
        if query == "missing":
            return SimpleNamespace(found=False, point_xy=None, image_size=(w, h))
        return SimpleNamespace(found=True, point_xy=(4, 4), image_size=(w, h))


def _make_client() -> tuple[RoboColiseumEnvClient, _InProcessRpc]:
    rpc = _InProcessRpc()
    return RoboColiseumEnvClient(rpc, expected_meta={"episode": 0}), rpc


def _make_toolkit(
    tmp_path: Path, **extra_runtime: Any
) -> tuple[LentoRoboColiseumToolkit, RoboColiseumEnvClient, _InProcessRpc]:
    init_output_dir(tmp_path / "out")
    env, rpc = _make_client()
    tk = LentoRoboColiseumToolkit(
        runtime_kwargs={"env": env, "molmo_client": _FakeMolmo(), **extra_runtime},
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path / "state",
    )
    return tk, env, rpc


_CLEAN_STOP_INFO = {
    "reason": "finish_requested",
    "category": "finish",
    "execution_certain": True,
    "result_delivery_complete": True,
    "cleanup_complete": True,
    "allow_new_session": False,
    "process_interrupted": False,
}


def _finalization_ctx(output_dir: Path, **overrides: Any) -> RunFinalizationContext:
    base: dict[str, Any] = {
        "robot_name": "robocoliseum",
        "output_dir": output_dir,
        "task_desc": {"task": "g2op_if_pick_block_color"},
        "planner": "stateless",
        "model": "m",
        "reasoning_effort": "none",
        "max_turns": 10,
        "planner_timeout_s": 60,
        "elapsed_s": 1.0,
        "environment_success": None,
        "finish_result": None,
        "agent_error": None,
        "stop_reason": "finish_requested",
        "stop_info": dict(_CLEAN_STOP_INFO),
        "stats": {},
    }
    return RunFinalizationContext(**{**base, **overrides})


def _parallel_grippers(left_steps: int, right_steps: int) -> dict[str, Any]:
    return {
        "actions": [
            {"primitive": "set_gripper", "arm": arm, "gripper": grip, "steps": steps}
            for arm, grip, steps in (
                ("left", 1, left_steps),
                ("right", -1, right_steps),
            )
        ]
    }


def test_contracts_env_client_and_stop_eligibility(tmp_path: Path) -> None:
    m = ColiseumMove(
        target=ColiseumSurface(query="red block", offset_xyz=(0.0, 0.0, 0.05)),
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.05],
    )
    assert m.quaternion_xyzw == pytest.approx([0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValidationError):
        ColiseumMove(target=ColiseumSurface(query="x"), quaternion_xyzw=[0, 0, 0, 2])
    with pytest.raises(ValidationError):
        ColiseumTorso()
    pose = ParallelColiseumMove(
        primitive="move_pose", arm="left", target=m.target, explanation="Move left."
    )
    assert pose.explanation == "Move left."

    with pytest.raises(ValueError, match="mismatch"):
        RoboColiseumEnvClient(_InProcessRpc(), expected_meta={"task": "other"})
    client, rpc = _make_client()
    assert client.apply_joint_target(
        episode_id=client.episode_id, control_steps=0, arm_targets={"right": [0.0] * 7}
    )["accepted"]
    rpc.fail_next_step = True
    with pytest.raises(RuntimeError, match="unknown"):
        client.apply_joint_target(
            episode_id=client.episode_id,
            control_steps=1,
            arm_targets={"right": [0.0] * 7},
        )
    with pytest.raises(RuntimeError, match="unknown"):
        client.task_status()

    ctx = _finalization_ctx(
        tmp_path,
        agent_error="response truncated",
        stop_reason="response_truncated",
        stop_info={
            **_CLEAN_STOP_INFO,
            "reason": "response_truncated",
            "category": "budget",
        },
    )
    assert evaluate_stop_eligibility(ctx)[0] is False
    assert evaluate_stop_eligibility(ctx, reject_agent_error=False)[0] is True

    d = np.ones((8, 12))
    k = np.array([[10.0, 0.0, 6.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
    xyz32, _ = sf.backproject_pixel_to_world(d, k, np.eye(4), 4, 4)
    xyz64, _ = sf.backproject_pixel_to_world(
        d, k, np.eye(4), 4, 4, out_dtype=np.float64
    )
    assert xyz64 == [-0.15, 0.05, 1.0] and xyz32 != xyz64


def test_primitives_observation_and_prompts() -> None:
    env, rpc = _make_client()
    prim = RoboColiseumPrimitives(env, "right", 0.8, lambda: None)
    _, _, r_d = prim.execute(
        ColiseumDelta(dxyz=[0.01, 0.0, 0.0], step_clip=0.01, max_steps=10)
    )
    assert r_d["ok"] and r_d["stop_reason"] == "target_reached"
    assert (
        prim.execute(ColiseumTorso(delta_yaw_rad=4.0))[2]["stop_reason"]
        == "waist_limit_exceeded"
    )
    _, _, r_t = prim.execute(ColiseumTorso(delta_yaw_rad=0.05))
    assert r_t["ok"] and r_t["measured_yaw_rad"] == pytest.approx(0.05)

    model = env.model_state()
    for budget, arced in ((10, False), (30, True)):
        move = ColiseumMove(target=ColiseumSurface(query="block"), max_steps=budget)
        prim.prepare_motion(
            move, [0.61, -0.2, 0.8], model, "right", allow_wrist_tilt_fallback=True
        )
        assert (rpc.waypoints[0, 2, 3] == 0.9) == arced
        if arced:
            assert rpc.waypoints[-1, :3, 3] == pytest.approx([0.61, -0.2, 0.8])

    p_l = prim.prepare_gripper(ColiseumGripper(arm="left", gripper=1, steps=6), model)
    p_r = prim.prepare_gripper(ColiseumGripper(arm="right", gripper=-1, steps=4), model)
    assert p_l.gripper_ramp is not None
    prog: dict[str, Any] = {}
    prim.apply_parallel_qpos_updates({"left": p_l, "right": p_r}, progress=prog)
    assert prog["executed_actions"] == 6

    arm_path = _ArmPath(
        {"episode_id": "ep1", "control_steps": 0},
        [[0.0] * 7],
        None,
        20,
        goal=np.eye(4),
        tol=0.01,
        ori_tol=0.05,
    )
    stuck, rec = (
        _tf4([0.5, 0.0, 0.0], _DOWN),
        {"executed_steps": 1, "stop_reason": None},
    )
    for _ in range(12):
        arm_path.update_receipt(rec, stuck)
    assert rec["stop_reason"] == "stalled" and rec["stalled"] is True

    prep = obs_mod.prepare_boundary_capture(env, default_arm="right")
    map_in = obs_mod.build_semantic_map_input(prep["step_state"], prep["arrays"])
    assert np.allclose(map_in.frames[0].world_xyz[0, 0], [-0.2625, -0.1875, 0.75])

    bundle = build_robocoliseum_prompt_bundle()
    base_v = {
        "policy_mode": "code",
        "planner": "stateless",
        "pointing_mode": "molmo",
        "default_arm": "right",
        "semantic_map_enabled": True,
        "task_language": "Pick red block",
    }
    assert bundle.stateless_full_feedback_layout(base_v) == FULL_FEEDBACK_LAYOUT
    p0 = bundle.render("system", variables={**base_v, "code_explanation": False})
    p1 = bundle.render("system", variables={**base_v, "code_explanation": True})
    assert p0 == p1 and "DECISION EXPLANATIONS" not in p0
    assert "Semantic map disabled" in bundle.render(
        "system", variables={**base_v, "semantic_map_enabled": False}
    )


def test_surface_tools_cancel_seal_and_spec(tmp_path: Path) -> None:
    tk, _env, rpc = _make_toolkit(tmp_path / "run1")
    try:
        obs = tk.execute_tool("observe", {})
        assert len(obs.images) == 3
        assert [m["label"] for m in obs.data["images"]] == [
            f"Current camera: {c}" for c in obs_mod.CAMERA_NAMES
        ]
        assert list((tmp_path / "run1" / "state").rglob("*.npy")) == []
        ref = obs.data["state"]["observation_refs"][0]["ref"]
        assert "__ndarray__" in tk.execute_tool("data_read", {"ref": ref}).data

        g_res = tk.execute_tool("ground", {"query": "red block"}).data["result"]
        assert g_res["found"] and g_res["world_xyz"] == [0.0375, 0.1125, 0.75]
        missing = tk.execute_tool("ground", {"query": "missing"})
        assert missing.data["result"]["status"] == "localization_failed"
        delta = {"dxyz": (0.1, 0.0, 0.0)}
        actions = [
            dict(primitive="move_delta", arm=s, **delta) for s in ("left", "right")
        ]
        schemas = {t.name: t.args_schema for t in tk.list_tools()}
        schemas["move_pose"].model_validate(
            {"target": {"query": "x", "offset_xyz": delta["dxyz"]}}, strict=True
        )
        schemas["move_delta"].model_validate(delta, strict=True)
        schemas["parallel"].model_validate({"actions": actions}, strict=True)
        bad = tk.execute_tool("move_pose", {"xyz": [0.1, 0.0, 0.4]})
        assert bad.data["result"]["status"] == "argument_error"
        empty = tk.execute_tool("move_pose", {}).data["result"]
        assert empty["status"] == "argument_error"
        turn_only = tk.execute_tool("move_pose", {"quaternion_xyzw": [0, 0, 0, 1]})
        assert "grounding" not in turn_only.data["result"]
        assert turn_only.data["result"]["status"] != "argument_error"
        turn = tk.execute_tool("move_torso", {"delta_yaw_rad": 0.05})
        assert turn.data["result"]["status"] == "completed"
        group = tk.execute_tool("parallel", _parallel_grippers(2, 3)).data["result"]
        assert group["status"] == "completed"
        assert [c["executed_steps"] for c in group["children"]] == [2, 3]
        assert [c["steps_used"] for c in group["children"]] == [2, 3]

        rpc.ik_diagnostic = {
            "plan_mode": "joint_space",
            "orientation_symmetry_flip_z_pi": True,
        }
        pair = _parallel_grippers(1, 1)
        pair["actions"][0] = {
            "primitive": "move_pose",
            "arm": "left",
            "quaternion_xyzw": [0, 1, 0, 0],
            "target": {"query": "block", "offset_xyz": [0.3625, 0.0875, 0.15]},
        }
        result = tk.execute_tool("parallel", pair).data["result"]
        assert result["status"] == "completed" and result["children"][0]["reached"]

        rej = tk.execute_tool("finish", {"status": "success", "summary": "early"}).data
        assert rej["result"]["status"] == "task_not_complete" and "_finish" not in rej
        rpc.ev.result["scores"]["E2E"] = 1
        ok = tk.execute_tool("finish", {"status": "success", "summary": "done"}).data
        assert ok["result"]["status"] == "completed" and ok["_finish"] is True
        assert tk.solved() is True
        metrics = tk.evaluation_metrics(success=True)
    finally:
        tk.close()
    assert rpc.closed

    res_path = finalize_robocoliseum_result(
        _finalization_ctx(
            tmp_path / "run1" / "out",
            environment_success=True,
            elapsed_s=5.0,
            finish_result={
                "_finish": True,
                "status": "success",
                "stop_reason": "finish_requested",
            },
            environment_metrics=metrics,
        )
    )
    saved = json.loads(res_path.read_text(encoding="utf-8"))
    assert (
        saved["environment_success"] is True
        and "sealed_verdict" not in saved["metrics"]
    )

    tk2, _env2, _rpc2 = _make_toolkit(tmp_path / "run2")
    try:
        tk2._primitives._check_cancelled = lambda: (_ for _ in ()).throw(
            ToolCancelled("observer interrupted motion")
        )
        c1 = tk2.execute_tool(
            "move_delta", {"dxyz": [0.01, 0.0, 0.0], "step_clip": 0.01}
        )
        assert c1.data["code"] == "tool_cancelled" and not c1.execution_uncertain
    finally:
        tk2.close()

    tk3, env3, rpc3 = _make_toolkit(tmp_path / "run3")
    try:

        def _cancel_after_one() -> None:
            if env3.control_steps >= 1:
                rpc3.fail_next_snapshot = True
                raise ToolCancelled("observer interrupted parallel")

        tk3._primitives._check_cancelled = _cancel_after_one
        cp = tk3.execute_tool("parallel", _parallel_grippers(1, 4))
        assert cp.data["code"] == "tool_cancelled" and cp.execution_uncertain
        assert len(cp.data["result"]["children"]) == 2
        child = cp.data["result"]["children"][0]
        assert child["executed_steps"] == 1
    finally:
        tk3.close()

    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(["--env-endpoint", "http://127.0.0.1:9999", "--no-map"])
    args.planner, args.policy_mode, args.ruainfer_url = (
        "stateless",
        "code",
        "http://127.0.0.1:18080",
    )
    cfg = spec.parse_config(args)
    bad = argparse.Namespace(**vars(args))
    bad.pointing_mode = "pixel"
    with pytest.raises(ValueError, match="molmo"):
        spec.validate_args(bad)
    bad = argparse.Namespace(
        **{**vars(args), "env_endpoint": None, "robocoliseum_asset_root": None}
    )
    with pytest.raises(ValueError, match="--robocoliseum-asset-root"):
        spec.validate_args(bad)
    env4, _ = _make_client()
    get_toolkit(
        runtime_kwargs={"env": env4, "molmo_client": _FakeMolmo()},
        dashboard_events=NullDashboardEventSink(),
        config=cfg,
        state_output_dir=tmp_path / "run4",
    ).close()


def test_native_failure_terminal_and_finish_stuck_consistency(tmp_path: Path) -> None:
    """Native terminated with E2E=0 must never fabricate task_success=True."""
    tk, _env, rpc = _make_toolkit(tmp_path / "fail_term")
    with closing(tk):
        rpc.end_before_step = True
        group = tk.execute_tool("parallel", _parallel_grippers(1, 1)).data["result"]
        assert group["status"] == "execution_failed" and not group["completed"]
        assert group["stop_reason"] == "environment_terminal"
        assert not group["motion_attempted"]
        assert len(group["children"]) == 2
        for child in group["children"]:
            assert (
                child["status"] == "execution_failed" and child["executed_steps"] == 0
            )
        ds = tk.execute_tool("data_state", {}).data
        assert ds["task_success"] is False and ds["environment_terminal"] is True
        blocked = tk.execute_tool("move_torso", {"yaw_rad": 0.05}).data
        assert blocked["stop_reason"] == "environment_terminal"
        assert blocked["status"] == "failure"
        assert blocked["state"]["task_success"] is False and tk.solved() is False

    tk, _, _ = _make_toolkit(tmp_path / "stuck")
    with closing(tk):
        res = tk.execute_tool("finish", {"status": "stuck", "summary": "done"}).data
        assert res["result"]["task_success"] is res["state"]["task_success"] is False
        assert tk.solved() is False


def test_execution_state_unknown_blocks_subsequent_acts_and_keeps_diagnostics(
    tmp_path: Path,
) -> None:
    """After cancel + recapture failure, all ACT and arg-error entries are locked."""
    tk, env, rpc = _make_toolkit(tmp_path / "lock")
    with closing(tk):
        rpc.fail_next_snapshot = True
        tk._primitives._check_cancelled = Mock(side_effect=ToolCancelled("interrupted"))
        c = tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]})
        assert c.execution_uncertain and tk.is_state_unknown and tk.solved() is None
        tk._primitives._check_cancelled = tk.raise_if_cancelled
        steps_before = env.control_steps
        for tool, args in (
            ("set_gripper", {"gripper": 1, "steps": 2}),
            ("move_pose", {"xyz": [0.1, 0.0, 0.4]}),
        ):
            nxt = tk.execute_tool(tool, args)
            assert nxt.execution_uncertain and env.control_steps == steps_before
            assert nxt.data["result"]["status"] == "infrastructure_error"
            assert nxt.data["stop_reason"] == "execution_state_unknown"
        assert tk.execute_tool("data_state", {}).data["observation_id"]
        assert tk.execute_tool("observe", {}).execution_uncertain is True


def test_late_finish_preserves_concurrent_ground_failure(tmp_path: Path) -> None:
    tk, env, _ = _make_toolkit(tmp_path)
    tk._molmo_client.ground_surface = Mock(side_effect=TimeoutError("ground timeout"))
    evaluate = env.evaluate_current

    def delayed(**kwargs):
        pool.submit(tk.execute_tool, "ground", {"query": "box"}).result(timeout=5)
        return evaluate(**kwargs)

    env.evaluate_current = delayed
    with closing(tk), ThreadPoolExecutor(1) as pool:
        finish = tk.execute_tool("finish", {"status": "stuck", "summary": "done"})
        for res in (finish, tk.execute_tool("observe", {})):
            assert res.execution_uncertain
            assert res.data["stop_reason"] == "execution_state_unknown"
            assert "ground timeout" in res.data["summary"]


class _FakePerceptionFrontend:
    """Minimal FastPerception frontend returning one valid region mask on head."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def perceive(
        self, frames: Any
    ) -> tuple[list[tuple[Any, list[dict[str, Any]]]], dict[str, float]]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("segmenter timeout")
        rows: list[tuple[Any, list[dict[str, Any]]]] = []
        for f in frames:
            h, w = f.rgb.shape[:2]
            mask = np.ones((h, w), dtype=bool)
            regions = (
                [
                    {
                        "score": 0.9,
                        "valid_mask": mask,
                        "label": {"category": "box", "label_verified": False},
                        "matching": {},
                        "image_sector": {},
                    }
                ]
                if f.camera == "head"
                else []
            )
            rows.append((f, regions))
        return rows, {"total_s": 0.01}


def test_semantic_map_lifecycle_refresh_and_error_degradation(tmp_path: Path) -> None:
    """SemanticMap initializes, refreshes on motion/replan/observe, and degrades on error."""
    from components.tools.lento.semantic_map import SemanticMap

    fe = _FakePerceptionFrontend()
    tk, _env, _rpc = _make_toolkit(
        tmp_path / "map_ok", semantic_map=SemanticMap(fe, min_mask_pixels=4)
    )
    try:
        st0 = tk.execute_tool("data_state", {}).data
        sm0 = st0["semantic_map"]
        assert (
            sm0 is not None
            and sm0["status"] == "current"
            and sm0["observation_id"] == st0["observation_id"]
            and len(sm0["objects"]) == 1
        )
        # Post-motion refresh updates semantic_map to the new observation_id.
        r1 = tk.execute_tool("set_gripper", {"gripper": 1, "steps": 2}).data
        assert (
            r1["result"]["status"] == "completed"
            and "semantic_refresh_s" in r1["result"]
            and r1["state"]["semantic_map"]["status"] == "current"
            and r1["state"]["semantic_map"]["observation_id"]
            == r1["state"]["observation_id"]
        )
        # Segmenter error degrades cleanly to historical without breaking motion.
        fe.fail = True
        r2 = tk.execute_tool("move_torso", {"yaw_rad": 0.05}).data
        sm2 = r2["state"]["semantic_map"]
        assert (
            r2["result"]["status"] == "completed"
            and "segmenter timeout" in r2["result"]["map_error"]
            and sm2["status"] == "historical"
            and "segmenter timeout" in sm2["error"]
            and len(sm2["objects"]) == 1
        )
        # Replan refresh recovers when segmenter returns.
        fe.fail = False
        assert tk.refresh_observation_for_replan() is True
        st3 = tk.execute_tool("data_state", {}).data
        assert (
            st3["semantic_map"]["status"] == "current"
            and "error" not in st3["semantic_map"]
        )
        # Clean cancel defers refresh until observe().
        calls_before = fe.calls
        tk._primitives._check_cancelled = lambda: (_ for _ in ()).throw(
            ToolCancelled("observer interrupted")
        )
        c = tk.execute_tool("move_delta", {"dxyz": [0.01, 0.0, 0.0]})
        assert not c.execution_uncertain and fe.calls == calls_before
        tk._primitives._check_cancelled = tk.raise_if_cancelled
        obs_st = tk.execute_tool("observe", {}).data["state"]
        assert (
            fe.calls == calls_before + 1
            and obs_st["semantic_map"]["status"] == "current"
        )
        # Capacity overflow during commit must keep semantic_map on the last committed frame.
        tk._refs.max_bytes = tk._refs.size
        committed_id, calls_at_cap = obs_st["observation_id"], fe.calls
        ovf = tk.execute_tool("set_gripper", {"gripper": 1, "steps": 1})
        sm_ovf = ovf.data["state"]["semantic_map"]
        assert (
            ovf.execution_uncertain
            and "observation retention limit reached" in ovf.data["result"]["error"]
            and ovf.data["state"]["observation_id"] == committed_id
            and sm_ovf["observation_id"] == committed_id
            and sm_ovf["status"] == "current"
            and fe.calls == calls_at_cap
        )
    finally:
        tk.close()

    # Initial failure via semantic_map_frontend degrades to status="unavailable".
    tk_bad, _, _ = _make_toolkit(
        tmp_path / "map_fail", semantic_map_frontend=_FakePerceptionFrontend(fail=True)
    )
    try:
        sm_bad = tk_bad.execute_tool("data_state", {}).data["semantic_map"]
        assert (
            sm_bad["status"] == "unavailable" and "segmenter timeout" in sm_bad["error"]
        )
    finally:
        tk_bad.close()


def test_init_runtime_connects_semantic_map_segmenter(tmp_path: Path) -> None:
    """_init_runtime connects the perceive segmenter and validates role/capabilities."""
    from components.models.fast_perception.client import FastPerceptionClient
    from rpent.inference import (
        InferenceConfig,
        InferenceContext,
        ModelRole,
        RoleEndpointConfig,
        SegmenterClient,
    )

    class _FakeSeg(SegmenterClient):
        def __init__(self, desc: dict[str, Any]) -> None:
            super().__init__("http://127.0.0.1:9")
            self._desc = desc

        def wait_for_ready(self, timeout_s: float = 30.0) -> None:
            del timeout_s

        def describe(self) -> dict[str, Any]:
            return self._desc

    def _args(caps: list[str]) -> argparse.Namespace:
        ctx = InferenceContext(
            config=InferenceConfig(),
            manifest=None,
            endpoints={},
            named_endpoints={
                "perceive": RoleEndpointConfig(
                    role=ModelRole.SEGMENTER, url="http://127.0.0.1:9"
                )
            },
        )
        ctx._named_clients["perceive"] = _FakeSeg(
            {"role": "segmenter", "capabilities": caps}
        )
        return argparse.Namespace(map=True, inference_context=ctx)

    spec, sink = get_robot_spec(), NullDashboardEventSink()
    daemons, kw = spec.init_runtime(
        _args(["perceive", "segment"]), tmp_path, sink, {"semantic_map"}
    )
    assert daemons == [] and isinstance(
        kw["semantic_map_frontend"], FastPerceptionClient
    )
    with pytest.raises(RuntimeError, match="semantic_map"):
        spec.init_runtime(_args(["segment_only"]), tmp_path, sink, {"semantic_map"})


def test_parallel_raw_result_is_json_serializable(tmp_path: Path) -> None:
    with closing(_make_toolkit(tmp_path / "par_json")[0]) as tk:
        acts = tk._tools["parallel"].args_schema(**_parallel_grippers(1, 1)).actions
        raw, later = tk.parallel(acts), tk.parallel(acts)
        json.dumps(raw.data, allow_nan=False)
        for res in (raw, later):
            done = tk.get_env_state(
                command={"action": "parallel"}, result=res.to_dict()
            )
            assert done.data["result"]["children"][0]["status"] == "completed"


def test_spawn_env_server_command_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robots.robocoliseum.robot_spec import spawn_env_server

    py = tmp_path / "bin/python"
    j = tmp_path / "lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy"
    for d in (py.parent, j / "lib", j / "rclpy"):
        d.mkdir(parents=True)
    for k in ("SIM_REPO_ROOT", "LD_LIBRARY_PATH", "PYTHONPATH"):
        monkeypatch.setenv(k, f"/{k}")
    monkeypatch.delenv("ROBOCOLISEUM_PYTHON", raising=False)
    monkeypatch.setenv("ROS_DISTRO", "humble")
    monkeypatch.setattr("robots.robocoliseum.robot_spec.sys.executable", str(py))
    monkeypatch.setattr("rpent.utils.daemon.ProcessDaemon.start", lambda _: None)
    p = argparse.ArgumentParser()
    get_robot_spec().add_cli_args(p, False)
    args = p.parse_args(["--robocoliseum-asset-root", str(tmp_path)])
    d, _ = spawn_env_server(args, tmp_path / "s")
    assert d and d.cmd[0] == str(py) and "SIM_REPO_ROOT" not in d.subprocess_env
    assert d.subprocess_env["ROS_DISTRO"] == "jazzy"
    assert d.subprocess_env["LD_LIBRARY_PATH"] == f"{j / 'lib'}:/LD_LIBRARY_PATH"
    assert d.subprocess_env["PYTHONPATH"].endswith(f":{j / 'rclpy'}:/PYTHONPATH")


def test_robocoliseum_state_task_success_non_leakage_and_parallel_budget_sanitization(
    tmp_path: Path,
) -> None:
    tk, env, rpc = _make_toolkit(tmp_path / "non_leak")
    try:
        # Oracle task_success while episode is NOT terminated must not leak into state.
        orig_task_status = env.task_status
        env.task_status = lambda: {
            **orig_task_status(),
            "task_success": True,
            "terminated": False,
            "truncated": False,
        }
        ds = tk.execute_tool("data_state", {}).data
        assert ds["task_success"] is False

        # Real Genie Sim E2E=1 terminates the episode cleanly and surfaces task_success=True.
        env.task_status = orig_task_status
        rpc.facade.evaluation.result["scores"]["E2E"] = 1
        rpc.facade.native_done = False
        ds_done = tk.execute_tool("data_state", {}).data
        assert ds_done["task_success"] is True
        assert ds_done["environment_terminal"] is True

        # Parallel execution must never leak task_success inside execution.episode_status.
        rpc.facade.evaluation.result["scores"]["E2E"] = 0
        par = tk.execute_tool(
            "parallel",
            {
                "actions": [
                    {
                        "primitive": "set_gripper",
                        "arm": "left",
                        "gripper": 1.0,
                        "steps": 2,
                    },
                    {
                        "primitive": "set_gripper",
                        "arm": "right",
                        "gripper": 1.0,
                        "steps": 2,
                    },
                ]
            },
        ).data["result"]
        assert "task_success" not in (
            par.get("execution", {}).get("episode_status") or {}
        )

        # Early native_success mid-parallel marks both group and children completed,
        # even when a pose-target child has not yet reached its goal.
        orig_step = rpc.raw_env.step
        step_counter = {"n": 0}

        def _win_after_step_1(*a: Any, **kw: Any) -> Any:
            out = orig_step(*a, **kw)
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                rpc.facade.evaluation.result["scores"]["E2E"] = 1
            return out

        rpc.raw_env.step = _win_after_step_1
        par_win_data = tk.execute_tool(
            "parallel",
            {
                "actions": [
                    {
                        "primitive": "set_gripper",
                        "arm": "left",
                        "gripper": 1.0,
                        "steps": 5,
                    },
                    {
                        "primitive": "move_delta",
                        "arm": "right",
                        "dxyz": [0.05, 0.0, 0.0],
                        "step_clip": 0.01,
                        "max_steps": 5,
                    },
                ]
            },
        ).data
        par_win = par_win_data["result"]
        assert par_win["status"] == "completed"
        assert par_win["stop_reason"] == "native_success"
        assert par_win["executed_steps"] == 1
        assert par_win_data["state"]["task_success"] is True
        assert par_win_data["state"]["environment_terminal"] is True
        assert all(
            c["status"] == "completed" and c["executed_steps"] == 1
            for c in par_win["children"]
        )
        move_child = next(c for c in par_win["children"] if c["act"]["arm"] == "right")
        assert move_child["reached"] is False

        # RoboColiseumPrimitives.completion() must gate native_success on terminated & not truncated.
        from robots.robocoliseum.primitives import RoboColiseumPrimitives

        non_terminal = RoboColiseumPrimitives.completion(
            requested=5,
            executed=5,
            status={"task_success": True, "terminated": False, "truncated": False},
        )
        assert non_terminal["stop_reason"] == "completed"
        non_terminal_short = RoboColiseumPrimitives.completion(
            requested=5,
            executed=2,
            status={"task_success": True, "terminated": False, "truncated": False},
        )
        assert non_terminal_short["stop_reason"] == "execution_rejected"
        truncated_win = RoboColiseumPrimitives.completion(
            requested=5,
            executed=5,
            status={"task_success": True, "terminated": True, "truncated": True},
        )
        assert truncated_win["stop_reason"] == "budget_exhausted"
        terminal_win = RoboColiseumPrimitives.completion(
            requested=5,
            executed=2,
            status={"task_success": True, "terminated": True, "truncated": False},
        )
        assert terminal_win["stop_reason"] == "native_success"
    finally:
        tk.close()


def test_robocoliseum_single_arm_mid_action_native_success(tmp_path: Path) -> None:
    tk, _env, rpc = _make_toolkit(tmp_path / "single_win")
    try:
        orig_step = rpc.raw_env.step
        step_counter = {"n": 0}

        def _win_after_step_1(*a: Any, **kw: Any) -> Any:
            out = orig_step(*a, **kw)
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                rpc.facade.evaluation.result["scores"]["E2E"] = 1
            return out

        rpc.raw_env.step = _win_after_step_1
        res = tk.execute_tool(
            "move_delta",
            {
                "arm": "right",
                "dxyz": [0.05, 0.0, 0.0],
                "step_clip": 0.01,
                "max_steps": 5,
            },
        ).data
        assert res["result"]["status"] == "completed"
        assert res["result"]["execution"]["stop_reason"] == "native_success"
        assert res["result"]["execution"]["executed_steps"] == 1
        assert res["result"]["execution"]["reached"] is False
        assert res["state"]["task_success"] is True
        assert res["state"]["environment_terminal"] is True
    finally:
        tk.close()
