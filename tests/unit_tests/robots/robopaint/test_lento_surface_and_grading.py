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

"""Offline unit tests for RoboPaint motion, capture, CLI/prompts, surface, and grading."""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from components.models.molmo.client import MolmoClient
from components.tools.lento.state_format import backproject_pixel_to_world
from robots.robopaint import env_client
from robots.robopaint import result as result_mod
from robots.robopaint.lento import observation as ro
from robots.robopaint.lento.surface import LentoRoboPaintToolkit
from rpent.cli.inference import add_inference_cli_args
from rpent.cli.policy import planner_policy
from rpent.cli.stateless import add_stateless_cli_args
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.code_policy.worker import _decode_ndarray_markers
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.inference import InferenceConfig, build_inference_context
from rpent.inference.transport import RoleRpcTransport
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    adapt_stateless_system_prompt,
)
from rpent.robots import get_robot_spec
from rpent.stateless.backends import BackendTurnResult
from rpent.stateless.loop import StatelessCodeLoop, _format_camera_label
from rpent.tools.toolkit import ToolCancelled, current_tool_operation
from rpent.utils import logging as run_logging

_CAMS = ro.ROBOPAINT_CAMERAS
_DELTA = {"dxyz": [0.002, 0, 0], "max_steps": 2}
_FIN = {"_finish": True, "stop_reason": "finish_requested", "status": "success"}
_EP, _GURL = "http://127.0.0.1:8000", "http://127.0.0.1:28320"
_E3, _E34 = np.eye(3).tolist(), np.eye(4)[:3].tolist()
_MOLMO = SimpleNamespace(
    ground_surface=lambda img, q: SimpleNamespace(
        found=True, point_xy=(2, 3), image_size=(16, 12)
    )
)
_CLEAN = {
    "reason": "finish_requested",
    "category": "finish",
    "execution_certain": True,
    "result_delivery_complete": True,
    "cleanup_complete": True,
    "process_interrupted": False,
}
_CTX = {
    "robot_name": "robopaint",
    "task_desc": {"task": "paint", "max_cells": 800},
    "environment_success": None,
    "elapsed_s": 2.0,
    "planner": "stateless",
    "model": "m",
    "reasoning_effort": "high",
    "max_turns": 10,
    "planner_timeout_s": 600,
    "stats": {},
    "agent_error": None,
    "finish_result": _FIN,
    "stop_info": _CLEAN,
    "stop_reason": "finish_requested",
}


@pytest.fixture(autouse=True)
def _bind_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_logging, "_output_dir", tmp_path)


class _Stub:
    def __init__(self, proto: str = "eai-standard/2.2") -> None:
        self._proto, self.steps, self.fail_obs, self.depth_val = proto, 0, False, 1.0
        self.pose = [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
        self.actions: list[np.ndarray] = []
        self.submit_exc: BaseException | None = None
        self.cam_meta: dict[str, Any] = {}

    def spec(self) -> dict[str, Any]:
        cam = {"intrinsic_cv": _E3, "extrinsic_cv": _E34}
        return {
            "protocol": self._proto,
            "task_text": "Copy target",
            "action_types": {"ee_pose": {}},
            "proprio_groups": {"tcp_pose": [7, 7], "joint_pos": [0, 7]},
            "static": {"brush": {"kind": "fixed brush"}},
            "cameras": {c: dict(cam) for c in _CAMS},
        }

    def status(self) -> dict[str, Any]:
        return {"done": False, "control_steps": self.steps, "elapsed_s": 1.0}

    def get_obs(self, **kw: Any) -> Any:
        if self.fail_obs:
            raise RuntimeError("get_obs rpc failed")
        m: dict[str, Any] = {
            "proprio": {"now": [0.0] * 7 + self.pose},
            "episode": "paint",
            "control_steps": self.steps,
            "calls": len(self.actions),
        }
        if self.cam_meta:
            m["cameras"] = self.cam_meta
        rgb = {c: np.zeros((12, 16, 3), np.uint8) for c in _CAMS}
        dep = {c: np.full((12, 16), self.depth_val, np.float32) for c in _CAMS}
        return SimpleNamespace(meta=m, last=rgb, last_depth=dep)

    def submit(self, action_type: str, actions: np.ndarray, **kw: Any) -> Any:
        assert action_type == "ee_pose" and kw["dt"] == pytest.approx(0.05)
        if self.submit_exc is not None:
            exc, self.submit_exc = self.submit_exc, None
            raise exc
        self.actions.append(actions.copy())
        self.pose, n = actions[-1].tolist(), len(actions)
        self.steps += n
        meta = {"proprio": {"now": [0.0] * 7 + self.pose}, "executed_rows": n}
        return SimpleNamespace(meta=meta, stopped=None)

    def close(self) -> None:
        return


def _target(tmp: Path) -> Path:
    t = tmp / "target.png"
    if not t.exists():
        Image.new("RGB", (20, 16), color="red").save(t)
    return t


def _mk(
    tmp: Path, name: str, stub: _Stub | None = None, **kw: Any
) -> tuple[LentoRoboPaintToolkit, _Stub]:
    stub, out = stub or _Stub(), tmp / name
    out.mkdir(exist_ok=True)
    cs, dd = kw.pop("collect_script", None), kw.pop("data_dir", None)
    env = env_client.RoboPaintEnvClient(client=stub, collect_script=cs, data_dir=dd)
    tk = LentoRoboPaintToolkit(
        env=env,
        target_image=_target(tmp),
        dashboard_events=NullDashboardEventSink(),
        pointing_mode=kw.pop("pointing_mode", "none"),
        molmo_client=kw.pop("molmo", None),
        state_output_dir=out,
    )
    return tk, stub


def _verdict(ok: bool = True) -> dict[str, Any]:
    return {
        "finalized": True,
        "graded_by": "live",
        "instance_exact": True,
        "success": ok,
        "video_done": True,
    }


def _script(tmp: Path) -> tuple[Path, Path]:
    cnt, sc = tmp / "cnt.txt", tmp / "collect.py"
    code = (
        "import sys; from pathlib import Path\n"
        f"c = Path({str(cnt)!r})\n"
        "c.write_text(str((int(c.read_text()) if c.is_file() else 0) + 1))\n"
        f"(Path(sys.argv[2]) / 'final.json').write_text({json.dumps(_verdict())!r})\n"
    )
    sc.write_text(code, "utf-8")
    return sc, cnt


def _fin(out: Path, metrics: dict[str, Any], **kw: Any) -> dict[str, Any]:
    ctx = RunFinalizationContext(
        output_dir=out, environment_metrics=metrics, **{**_CTX, **kw}
    )
    return json.loads(result_mod.finalize_robopaint_result(ctx).read_text())


def test_motion_depth_validation_and_r1_rounded_extrinsics(tmp_path: Path) -> None:
    q0, z90 = [0, 0, 0, 1], Rotation.from_euler("z", np.pi / 2).as_quat()
    p = ro.build_ee_pose_trajectory(
        start_xyz=[0, 0, 0.1],
        start_quaternion_xyzw=q0,
        primitive="move_pose",
        xyz=[0.4, 0.2, 0.5],
        quaternion_xyzw=z90,
        max_steps=4,
    )
    z45 = Rotation.from_euler("z", np.pi / 4).as_quat(scalar_first=True)
    assert p.shape == (4, 7)
    np.testing.assert_allclose(p[1, 3:], z45, atol=1e-6)


def test_validate_service_cameras_rejects_missing_camera() -> None:
    with pytest.raises(ValueError, match="missing public cameras"):
        ro.validate_service_cameras({"cameras": {"canvas_cam": {}}})


def test_prepare_step_capture_rejects_negative_depth() -> None:
    stub = _Stub()
    stub.depth_val = -1.0
    with pytest.raises(ValueError, match="metric depth"):
        ro.prepare_step_capture(stub, task_id="paint", validate_depth=True)


def test_r1_rounded_extrinsics_survive_capture_and_post_cancel_recapture(
    tmp_path: Path,
) -> None:
    ext = [[0.707, -0.707, 0.0, 0.1], [0.707, 0.707, 0.0, 0.2], [0.0, 0.0, 1.0, 0.5]]
    wfc = np.linalg.inv(np.vstack([ext, [0.0, 0.0, 0.0, 1.0]]))
    dep = np.ones((12, 16), np.float32)
    exp_xyz, err = backproject_pixel_to_world(dep, np.eye(3), wfc, 2, 3)
    assert err is None
    stub2 = _Stub()
    stub2.cam_meta = {c: {"intrinsic_cv": _E3, "extrinsic_cv": ext} for c in _CAMS}
    tk, _ = _mk(tmp_path, "r1", stub2, pointing_mode="molmo", molmo=_MOLMO)
    with closing(tk):
        stub2.submit_exc = ToolCancelled("cancel")
        res = tk.execute_tool("move_delta", _DELTA)
        assert res.data["code"] == "tool_cancelled" and not res.execution_uncertain
        g = tk.execute_tool("ground", {"query": "ink", "camera": "canvas_cam"}).data[
            "result"
        ]
        assert g["found"] and g["world_xyz"] == pytest.approx(exp_xyz, abs=1e-5)
        metas, _ = tk.snapshot_observation_images()
        assert (
            _format_camera_label(metas[0], 0) == ro.CANVAS_CAM_LABEL
            and _format_camera_label(metas[-1], 4) == ro.TARGET_IMAGE_LABEL
        )


def _parse_cli(
    tmp_path: Path, extra: list[str], pl: str = "stateless", pm: str = "code"
) -> argparse.Namespace:
    spec = get_robot_spec("robopaint")
    p = argparse.ArgumentParser()
    add_stateless_cli_args(p)
    add_inference_cli_args(p)
    spec.add_cli_args(p, use_dashboard=False)
    argv = ["--env-endpoint", _EP, "--target-image", str(_target(tmp_path)), *extra]
    a = p.parse_args(argv)
    a.planner, a.policy_mode, a.output_dir = pl, pm, str(tmp_path / "run")
    return a


def test_cli_init_runtime_and_prompt_contract(tmp_path: Path) -> None:
    spec = get_robot_spec("robopaint")
    for extra, pl, pm, msg in (
        (["--grounder-url", _GURL, "--map"], "stateless", "code", "--no-map"),
        (["--pointing-mode", "none"], "api", "code", r"got \('api', 'code'\)"),
        (
            ["--pointing-mode", "none"],
            "stateless",
            "tools",
            r"got \('stateless', 'tools'\)",
        ),
    ):
        with pytest.raises(ValueError, match=msg):
            spec.validate_args(_parse_cli(tmp_path, extra, pl, pm))
    for pl, pm in (("stateless", "code"), ("api", "tools")):
        spec.validate_args(_parse_cli(tmp_path, ["--pointing-mode", "none"], pl, pm))


def test_rejects_pixel_pointing_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported pointing_mode"):
        _mk(tmp_path, "no_pixel", pointing_mode="pixel")


def test_init_runtime_role_check_rollback_and_prompt_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = get_robot_spec("robopaint")
    ns_cfg = _parse_cli(tmp_path, ["--pointing-mode", "none"])
    client = _Stub()
    client.close = Mock(wraps=client.close)
    connect = Mock(return_value=client)
    monkeypatch.setattr(env_client, "_load_robot_class", lambda: connect)
    monkeypatch.setattr(RoleRpcTransport, "wait_for_ready", lambda s, **k: {"ok": True})
    desc: dict[str, Any] = {"role": "segmenter", "capabilities": ["perceive"]}
    monkeypatch.setattr(RoleRpcTransport, "call", lambda s, m, **k: dict(desc))
    ctx = build_inference_context(
        InferenceConfig.from_args(argparse.Namespace(grounder_url=_GURL))
    )
    ns = argparse.Namespace(
        env_endpoint=_EP, pointing_mode="molmo", inference_context=ctx
    )
    try:
        with pytest.raises(RuntimeError, match="reported role 'segmenter'"):
            spec.init_runtime(ns, tmp_path, NullDashboardEventSink(), None)
        client.close.assert_called_once()
        assert not ctx._closed
        connect.return_value, desc = (
            _Stub(),
            {"role": "grounder", "capabilities": ["ground"]},
        )
        daemons, kw = spec.init_runtime(ns, tmp_path, NullDashboardEventSink(), None)
        try:
            assert daemons == [] and not ctx._closed
            assert isinstance(kw["molmo_client"], MolmoClient)
            cfg = spec.parse_config(ns_cfg)
            pv0 = spec.prepare_prompt_vars(
                argparse.Namespace(task_instruction=""), cfg, kw
            )
            assert pv0 == {"task_instruction": "Copy target"}
        finally:
            kw["env"].close()
    finally:
        ctx.close()


def test_robopaint_stateless_prompt_and_api_contract(tmp_path: Path) -> None:
    spec = get_robot_spec("robopaint")
    args = argparse.Namespace(
        policy_mode="code",
        planner="stateless",
        code_timeout_s=600.0,
        code_max_calls=32,
        max_cells=800,
        no_images=False,
    )
    for mode, backend in (("molmo", "codex"), ("none", "api")):
        molmo = _MOLMO if mode == "molmo" else None
        tk, _ = _mk(tmp_path, f"p_{mode}", pointing_mode=mode, molmo=molmo)
        v = {
            "policy_mode": "code",
            "planner": "stateless",
            "pointing_mode": mode,
            "code_explanation": True,
            "stateless_backend": backend,
            "task_instruction": "Copy",
        }
        with (
            closing(tk),
            planner_policy(tk, args, tmp_path / f"pol_{mode}", v) as (_, pv),
        ):
            raw = spec.prompts.render("system", variables=pv)
            txt = adapt_stateless_system_prompt(raw, transport=backend)
            api = json.loads(txt.split("\nAPI: ", 1)[1].split("\n", 1)[0])
            assert "Teacher code convention" not in txt
            assert all(
                "explanation" not in m["properties"] for m in api["methods"].values()
            )
            assert ("ground" in api["methods"]) is (mode != "none")
            assert ("xyz" in api["methods"]["move_pose"]["properties"]) is (
                mode != "molmo"
            )


def test_tools_fault_locking_manifest_and_observer_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="unsupported RoboPaint standard protocol"):
        env_client.RoboPaintEnvClient(client=_Stub("legacy/1.0"))
    fb = _Stub()
    fb.base = "http://localhost:8000"
    fb.close = Mock(wraps=fb.close)
    monkeypatch.setattr(env_client, "_load_robot_class", lambda: Mock(return_value=fb))
    with pytest.raises(RuntimeError, match="fallback endpoint"):
        env_client.RoboPaintEnvClient(base_url="http://127.0.0.1:8123")
    fb.close.assert_called_once()


def test_molmo_tools_target_ref_observer_isolation_and_finish(tmp_path: Path) -> None:
    tk, stub = _mk(tmp_path, "molmo", pointing_mode="molmo", molmo=_MOLMO)
    with closing(tk):
        bad = tk.execute_tool("move_pose", {"xyz": [0.1, 0.2, 0.3], "max_steps": 2})
        assert bad.data["result"]["status"] == "argument_error"
        tgt = {"query": "ink", "camera": "scene_cam", "offset_xyz": [0, 0, 0.02]}
        mv = tk.execute_tool("move_pose", {"target": tgt, "max_steps": 2})
        assert mv.data["result"]["status"] == "completed" and stub.steps == 2
        st = tk.execute_tool("data_state", {}).data
        tref = {(r["camera"], r["kind"]): r for r in st["observation_refs"]}[
            ("target", "rgb")
        ]
        arr = _decode_ndarray_markers(
            tk.execute_tool("data_read", {"ref": tref["ref"]}).data
        )
        assert arr.shape == (16, 20, 3)
        fin = tk.execute_tool("finish", {"status": "success", "summary": "Ready"}).data
        assert fin["_finish"] is True and tk.solved() is None


def test_observer_live_image_snapshot_is_isolated(tmp_path: Path) -> None:
    tk, _ = _mk(tmp_path, "obs")
    with closing(tk):
        m, imgs = tk.capture_live_observation_images()
        m[0].clear()
        imgs.clear()
        assert len(tk.snapshot_observation_images()[1]) == 5


def test_queued_action_rechecks_unknown_state_and_manifest_failure_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk2, stub2 = _mk(tmp_path, "queue")
    with closing(tk2):
        running, queued, acq = (
            threading.Event(),
            threading.Event(),
            tk2._scheduler.acquire,
        )

        def _acq(**kw: Any) -> Any:
            if running.is_set():
                queued.set()
            return acq(**kw)

        def _fail_m(*a: Any, **kw: Any) -> Any:
            running.set()
            queued.wait(5)
            raise OSError("lost")

        monkeypatch.setattr(tk2._scheduler, "acquire", _acq)
        monkeypatch.setattr(ro, "execute_ee_pose_motion", _fail_m)
        with ThreadPoolExecutor(2) as pool:
            f1 = pool.submit(tk2.execute_tool, "move_delta", _DELTA)
            assert running.wait(5)
            f2 = pool.submit(
                tk2.execute_tool, "finish", {"status": "success", "summary": "done"}
            )
            assert f1.result(timeout=10).execution_uncertain
            assert (
                f2.result(timeout=10).data["stop_reason"] == "execution_state_unknown"
            )
            assert not stub2.actions


def test_manifest_write_failure_records_capture_failed_and_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk3, _ = _mk(tmp_path, "disk")
    with closing(tk3):
        orig_w = tk3.state._write_manifest

        def _fail_once() -> None:
            monkeypatch.setattr(tk3.state, "_write_manifest", orig_w)
            raise OSError("full")

        monkeypatch.setattr(tk3.state, "_write_manifest", _fail_once)
        assert tk3.execute_tool("move_delta", _DELTA).execution_uncertain
        steps = json.loads((tmp_path / "disk" / "states.json").read_text())["steps"]
        assert len(steps) == 2 and steps[-1]["extras"]["capture_failed"]


@pytest.mark.parametrize(
    "exc", [json.JSONDecodeError("bad", "", 0), ValueError("malformed reply")]
)
def test_post_submit_value_error_locks_execution_state_unknown(
    tmp_path: Path, exc: Exception
) -> None:
    tk, stub = _mk(tmp_path, "post_val")
    with closing(tk):
        stub.submit_exc = exc
        res = tk.execute_tool("move_delta", _DELTA)
        assert res.execution_uncertain and tk.is_state_unknown
        assert res.data["result"]["status"] == "infrastructure_error"
        assert res.data["stop_reason"] == "execution_state_unknown"
        nxt = tk.execute_tool("move_delta", _DELTA)
        assert (
            nxt.execution_uncertain
            and nxt.data["stop_reason"] == "execution_state_unknown"
        )


def _grader_env(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    data = tmp_path / "efe"
    data.mkdir()
    sc, cnt = _script(tmp_path)
    m = {
        "has_local_grader": True,
        "collect_script": str(sc),
        "data_dir": str(data),
        "collect_timeout": 5,
    }
    return data, sc, cnt, m


def test_deferred_grading_clean_whitelist(tmp_path: Path) -> None:
    _, _, cnt, base_m = _grader_env(tmp_path)
    assert not _fin(tmp_path, base_m, cancelled_reason="op")["valid"]
    assert not cnt.exists()
    bud = {**_CLEAN, "reason": "cell_budget", "category": "budget"}
    ok = _fin(
        tmp_path, base_m, stop_reason="cell_budget", stop_info=bud, finish_result=None
    )
    assert ok["valid"] and int(cnt.read_text()) == 1


@pytest.mark.parametrize("change", ["before", "during", "interrupt", "publish"])
def test_deferred_grading_cross_episode_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    data, sc, _, base_m = _grader_env(tmp_path)
    journal = data / "episode.jsonl"
    journal.write_text('{"ev":"start","episode":"A"}\n')
    tk, _ = _mk(tmp_path, "ctx", collect_script=sc, data_dir=data)
    with closing(tk):
        metrics = tk.evaluation_metrics(success=None)
    out = tmp_path / "result.json"
    out.write_text('{"valid":true,"success":true}')

    def swap() -> None:
        journal.write_text('{"ev":"start","episode":"B"}\n')
        (data / "final.json").write_text(json.dumps(_verdict()))

    if change == "publish":
        orig_w = result_mod.write_json_atomic

        def _int_pub(*a: Any, **kw: Any) -> Any:
            monkeypatch.setattr(result_mod, "write_json_atomic", orig_w)
            raise KeyboardInterrupt

        monkeypatch.setattr(result_mod, "write_json_atomic", _int_pub)

    def run_sub(*a: Any, **kw: Any) -> Any:
        if change == "publish":
            (data / "final.json").write_text(json.dumps(_verdict(False)))
            return SimpleNamespace(returncode=0)
        if change == "interrupt":
            raise KeyboardInterrupt
        swap()
        return SimpleNamespace(returncode=0)

    run_mock = Mock(side_effect=run_sub)
    monkeypatch.setattr(subprocess, "run", run_mock)
    if change in {"interrupt", "publish"}:
        with pytest.raises(KeyboardInterrupt):
            _fin(tmp_path, metrics)
        res = json.loads(out.read_text())
        assert res["termination_reason"] == "cancelled"
        assert res["metrics"]["protocol"] == "eai-standard/2.2"
    else:
        if change == "before":
            swap()
        res = _fin(tmp_path, metrics)
        assert "episode changed" in res["collect_error"]
        if change == "during":
            nxt = _fin(tmp_path, base_m)
            assert not nxt["valid"] and nxt["success"] is None
    assert not res["valid"] and res["success"] is None
    assert run_mock.call_count == (0 if change == "before" else 1)


@pytest.mark.parametrize(
    ("error", "fail_obs", "certain", "valid"),
    [
        (None, False, True, True),
        (ToolCancelled("cancel"), False, True, False),
        (ToolCancelled("cancel"), True, False, False),
        (RuntimeError("502"), False, False, False),
    ],
)
def test_stateless_solve_motion_interruption_and_grading(
    tmp_path: Path,
    error: BaseException | None,
    fail_obs: bool,
    certain: bool,
    valid: bool,
) -> None:
    data = tmp_path / "efe"
    data.mkdir()
    sc, cnt = _script(tmp_path)
    (data / "replay.mp4").write_bytes(b"mp4")
    c1 = "robo.move_delta(dxyz=[0.002, 0.0, 0.0], max_steps=2)\n"
    c2 = 'robo.finish(status="success", summary="Done")\n'
    backend = SimpleNamespace(
        transport_name="api",
        model_name="s",
        cancel=lambda: None,
        close=lambda: None,
        submit_turn=lambda *, turn, **kw: BackendTurnResult(
            code=c1 if turn == 1 else c2
        ),
    )
    tk, stub = _mk(tmp_path, "state", collect_script=sc, data_dir=data)
    stub.fail_obs, stub.submit_exc, entered = fail_obs, error, threading.Event()
    pol = CodePolicyTools(
        tk,
        output_dir=tmp_path / "pol",
        timeout_s=60.0,
        exclude_tools=("observe",),
        data_tool_prefix="data_",
        finish_any_tool=True,
    )
    with closing(tk), closing(pol), ThreadPoolExecutor(1) as pool:
        fut = None
        if error is None:

            def wait_cancel(*a: Any, **kw: Any) -> Any:
                op = current_tool_operation()
                assert op is not None
                entered.set()
                assert op.cancel_event.wait(15)
                tk.raise_if_cancelled()

            stub.submit = wait_cancel
            fut = pool.submit(
                lambda: (
                    entered.wait(20),
                    pol._session._interrupt("timeout", timeout=True, cell=1),
                )
            )
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=tmp_path / "loop",
            max_cells=4,
            full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        )
        res = loop.solve(system_prompt="S", user_message="P", toolkit=pol, max_turns=4)
        if fut:
            fut.result(timeout=20)
        assert res.stop_info["execution_certain"] is certain
        metrics = tk.evaluation_metrics(success=None)
    rec = _fin(
        tmp_path,
        metrics,
        finish_result=res.finish_result,
        stop_info=res.stop_info,
        stop_reason=res.stop_reason or "unknown",
        agent_error=res.error,
    )
    assert rec["valid"] is valid and cnt.exists() is valid
    assert rec["environment_success"] is (True if valid else None)


def test_move_delta_rejects_all_zero_rotation_vector(tmp_path: Path) -> None:
    tk, _ = _mk(tmp_path, "r_zero", _Stub())
    with closing(tk):
        res = tk.execute_tool(
            "move_delta",
            {"dxyz": [0.0, 0.0, 0.0], "rotation_vector_world": [0.0, 0.0, 0.0]},
        )
        assert res.data["result"]["status"] == "argument_error"
        assert res.data["result"]["motion_attempted"] is False
        assert "nonzero" in res.data["result"]["error"]
