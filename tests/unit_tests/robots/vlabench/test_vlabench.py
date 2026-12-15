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

"""Unit tests for VLABench env server, RPC client, RobotSpec, prompts, and Toolkit."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

from components.sim.vlabench.contracts import (
    DEFAULT_TRACK,
    VLABENCH_CAMERA_NAMES,
    VLABENCH_NATIVE_CAMERAS,
    env_identity,
)
from components.sim.vlabench.env_server import VLABenchEnvFacade, make_env
from components.tools.lento.runtime import connect_role_client
from robots.vlabench.env_client import VLABenchEnvClient
from robots.vlabench.lento.prompts import build_vlabench_prompt_bundle
from robots.vlabench.lento.surface import VLABenchToolkit
from robots.vlabench.robot_spec import (
    _prepare_prompt_vars,
    add_cli_args,
    finalize_run,
    init_runtime,
    parse_config,
    resolve_dashboard,
    spawn_env_server,
    validate_args,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.daemon import pick_free_port
from rpent.utils.rpc import wait_for_ready
from rpent.utils.rpc.http_rpc import HttpRpcClient


class PhysicsError(RuntimeError):
    """Fake MuJoCo PhysicsError matching class-name fail-closed check."""


class _RawEnv:
    def __init__(self) -> None:
        self.ee, self.q, self.f = np.array([0.1, 0, 0.4]), np.zeros(7), np.full(2, 0.04)
        self.acts: list[np.ndarray] = []
        self.ok = self.boom = self.fail_render = False
        self.ik_mode, self.drift = "ok", 0.0
        cids = {n: i for i, n in enumerate(VLABENCH_NATIVE_CAMERAS.values())}
        jids = {f"franka/j{i}": i for i in range(7)}
        self.robot = NS(
            n_dof=7,
            joints=[NS(full_identifier=f"franka/j{i}") for i in range(7)],
            mjcf_model=NS(find=lambda _k, n: n),
            get_end_effector_pos=lambda _p: self.ee.copy(),
            get_end_effector_quat=lambda _p: np.array([1.0, 0, 0, 0]),
            get_qpos=lambda _p: self.q.copy(),
            get_qpos_from_ee_pos=self._ik,
        )
        m = NS(
            name2id=lambda n, k: cids.get(n, -1) if k == "camera" else jids.get(n, -1),
            id2name=lambda i, k: (
                ("franka/finger_l" if i == 0 else "obj") if k == "body" else f"g{i}"
            ),
            geom_bodyid=np.array([0, 1]),
            actuator_trnid=np.c_[np.arange(7), np.zeros(7, int)],
            actuator_gainprm=np.full((7, 1), 10.0),
            actuator_biasprm=np.c_[np.zeros(7), np.full(7, -10.0), np.zeros(7)],
            actuator_gear=np.ones((7, 1)),
            actuator_forcelimited=np.ones(7, bool),
            actuator_forcerange=np.tile([-5.0, 5.0], (7, 1)),
            jnt_dofadr=np.arange(7),
        )
        d = NS(
            ncon=1,
            contact=[NS(geom=(0, 1), dist=-0.001)],
            qfrc_bias=np.array([0, 2.0, 0, 0, 0, 0, 0]),
            cam_xmat=np.tile(np.eye(3).reshape(1, 9), (4, 1)),
            cam_xpos=np.tile([0.1, 0, 1.1], (4, 1)),
        )
        self.physics = NS(
            model=m,
            data=d,
            bind=lambda n: NS(qpos=np.array([self.f[0 if n.endswith("1") else 1]])),
            render=self._render,
        )
        self.task = NS(
            get_instruction=lambda: "Select the painting.",
            should_terminate_episode=lambda _p: self.ok,
        )

    def _render(self, height: int, width: int, camera_id: int, depth: bool = False):
        del camera_id
        if self.fail_render:
            raise RuntimeError("snapshot broken")
        shape = (height, width) if depth else (height, width, 3)
        return np.full(shape, 0.7 if depth else 120, np.float32 if depth else np.uint8)

    def _ik(self, **kw: Any):
        pos = kw["pos"]
        if self.ik_mode == "substep" and np.linalg.norm(pos - self.ee) > 0.01:
            return False, None
        self.next_ee = pos.copy()
        return True, self.q + 0.01

    def get_camera_matrix(self, _c: int, w: int, h: int):
        return np.array([[50.0, 0, w / 2], [0, 50.0, h / 2], [0, 0, 1.0]]), np.eye(4)

    def reset(self) -> None:
        self.acts.clear()
        self.ok = self.boom = False

    def step(self, action: np.ndarray):
        if self.boom:
            raise PhysicsError("NaN acceleration")
        self.acts.append(action.copy())
        self.q, self.f = action[:7].copy(), action[7:9].copy()
        if hasattr(self, "next_ee"):
            self.ee = self.next_ee.copy() + np.array([self.drift, 0, 0])
        return NS(last=lambda: False)

    def close(self) -> None:
        return


class _LocalFacade(VLABenchEnvFacade):
    cancel_next = False

    def execute_pose(self, **kw: Any) -> dict[str, Any]:
        if chk := kw.pop("check_cancelled", None):
            chk()
        if self.cancel_next:
            self.cancel_next = False
            raise ToolCancelled("stopped")
        return super().execute_pose(**kw)

    def execute_gripper(self, **kw: Any) -> dict[str, Any]:
        if chk := kw.pop("check_cancelled", None):
            chk()
        return super().execute_gripper(**kw)


def _fac(steps: int = 50) -> tuple[_LocalFacade, _RawEnv]:
    raw = _RawEnv()
    ident = env_identity(
        task_name="select_painting", track=DEFAULT_TRACK, episode_index=0, seed=42
    )
    fac = _LocalFacade(
        raw, metadata={**ident, "max_episode_steps": steps}, max_episode_steps=steps
    )
    fac.reset()
    return fac, raw


def _tk(tmp: Path, mode: str = "molmo", fe: Any = None):
    fac, raw = _fac()
    rt: dict[str, Any] = {"env": fac}
    if mode == "molmo":
        rt["molmo_client"] = NS(
            ground_surface=lambda _rgb, q: NS(
                found="missing" not in q,
                point_xy=None if "missing" in q else [16, 16],
                image_size=(32, 32),
            )
        )
    if fe is not None:
        rt["semantic_map_frontend"] = fe
    tk = VLABenchToolkit(
        runtime_kwargs=rt,
        dashboard_events=NullDashboardEventSink(),
        pointing_mode=mode,  # type: ignore[arg-type]
        image_size=32,
        state_output_dir=tmp,
    )
    return tk, fac, raw


def _args(**ov: Any) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_cli_args(p, use_dashboard=False)
    ns = p.parse_args(["--task-name", "select_painting"])
    ns.policy_mode, ns.planner, ns.explore = "code", "stateless", False
    ns.ruainfer_url = "http://127.0.0.1:18080"
    ns.vlabench_root, ns.vlabench_asset_root = "/tmp/vl", "/tmp/va"
    for k, v in ov.items():
        setattr(ns, k, v)
    return ns


def test_env_server_contacts_budget_and_physics_error() -> None:
    fac, raw = _fac(10)
    snap = fac.sensor_snapshot(cameras=VLABENCH_CAMERA_NAMES, height=32, width=32)
    assert len(snap["cameras"]) == 4
    contacts = snap["robot"]["model"]["contacts"]
    assert contacts["schema_version"] == "rpent.pad_contacts.v1"
    assert set(contacts["contacts"]) == {"left", "right"}
    assert contacts["includes_object_pose_ground_truth"] is False
    assert "other_body" not in str(contacts)
    assert "other_geom" not in str(contacts)
    raw.ok = True
    ts = fac.task_status()
    assert ts["task_success"] and ts["terminated"] and not ts["episode_terminated"]
    raw.ok, raw.boom = False, True
    with pytest.raises(PhysicsError):
        fac.execute_gripper(gripper=1.0, steps=1)
    assert fac.task_status()["truncated"] and "physics_error" in fac.task_status()


def test_env_server_gravity_comp_and_gripper_hold_preload() -> None:
    fac, raw = _fac()
    r1 = fac.execute_gripper(gripper=1.0, steps=2)
    assert r1["ok"] and r1["gravity_compensation"]["steps"] == 2
    assert pytest.approx(raw.acts[0][1], abs=1e-6) == 0.2
    raw.f[:] = 0.02
    r2 = fac.execute_pose(xyz=[0.11, 0, 0.4], quaternion_xyzw=[0, 0, 0, 1], max_steps=4)
    assert r2["ok"] and np.allclose(raw.acts[-1][7:9], [0.0, 0.0])


def test_env_server_ik_substep_and_cancel_tokens() -> None:
    fac, raw = _fac()
    raw.ik_mode = "substep"
    r = fac.execute_pose(xyz=[0.12, 0, 0.4], quaternion_xyzw=[0, 0, 0, 1], max_steps=10)
    assert r["diagnostics"]["ik_substep_recoveries"] >= 1
    mid = fac.begin_motion()
    assert fac.cancel_motion(motion_id=mid)["cancel_requested"] is True
    rc = fac.execute_gripper(gripper=-1.0, steps=3, motion_id=mid)
    assert rc["interrupted"] and rc["stop_reason"] == "cancelled"
    with pytest.raises(ValueError, match="stale or already consumed"):
        fac.execute_gripper(gripper=-1.0, steps=1, motion_id=mid)


def test_env_server_step_limits(tmp_path: Path) -> None:
    fac, _ = _fac()
    for steps in (True, 1.5):
        with pytest.raises(ValueError, match="servo limits"):
            fac.execute_pose(
                xyz=[0.1, 0, 0.4], quaternion_xyzw=[0, 0, 0, 1], max_steps=steps
            )
    for budget in (0, -1):
        with pytest.raises(ValueError, match="max_episode_steps"):
            make_env(
                "select_painting",
                vlabench_root=tmp_path,
                asset_root=tmp_path,
                track=DEFAULT_TRACK,
                episode_index=0,
                seed=42,
                eval_unseen=False,
                max_episode_steps=budget,
            )


def test_make_env_accepts_in_place_and_linked_asset_dirs(tmp_path: Path) -> None:
    root, shared = tmp_path / "VLABench", tmp_path / "shared"
    tracks = root / "configs" / "evaluation" / "tracks"
    tracks.mkdir(parents=True)
    (tracks / f"{DEFAULT_TRACK}.json").write_text("{}")
    for name in ("obj", "scenes"):
        (root / "assets" / name).mkdir(parents=True)
        (shared / name).mkdir(parents=True)
    kw = {"track": DEFAULT_TRACK, "episode_index": 0, "seed": 42, "eval_unseen": False}

    def check(asset_root: Path, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            make_env("select_painting", vlabench_root=root, asset_root=asset_root, **kw)

    check(root / "assets", "not included in")
    check(shared, "must resolve to existing directory")
    for name in ("obj", "scenes"):
        (root / "assets" / name).rmdir()
        (root / "assets" / name).symlink_to(shared / name, target_is_directory=True)
    check(shared, "not included in")


def test_env_client_loopback_identity_and_cancel(tmp_path: Path) -> None:
    fac, raw = _fac(10)
    port = pick_free_port()
    srv = threading.Thread(
        target=fac.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": port},
        daemon=True,
    )
    srv.start()
    rpc = HttpRpcClient(f"http://127.0.0.1:{port}")
    wait_for_ready(rpc, timeout_s=5)
    try:
        kw = {"track": DEFAULT_TRACK, "episode_index": 0, "seed": 42}
        with pytest.raises(ValueError):
            VLABenchEnvClient(rpc, task_name="wrong", **kw)
        with pytest.raises(ValueError, match="eval_unseen"):
            VLABenchEnvClient(rpc, task_name="select_painting", eval_unseen=True, **kw)
        with pytest.raises(ValueError, match="expected 1, got 10"):
            VLABenchEnvClient(
                rpc, task_name="select_painting", max_episode_steps=1, **kw
            )
        cli = VLABenchEnvClient(rpc, task_name="select_painting", **kw)
        ns = _args(max_episode_steps=None)
        cfg = parse_config(ns)
        _prepare_prompt_vars(ns, cfg, {"env": cli})
        assert cfg.task_desc["max_episode_steps"] == 10
        assert cli.execute_gripper(gripper=-1.0, steps=2)["ok"]
        assert cli.task_status()["control_steps"] == 2

        def _boom() -> None:
            raise RuntimeError("cancel")

        with pytest.raises(RuntimeError, match="cancel"):
            cli.execute_gripper(gripper=1.0, steps=2, check_cancelled=_boom)

        maps = []

        def perceive(frames):
            maps.append(frames[0].observation_id)
            return [], {}

        frontend = NS(perceive=perceive)
        tk = VLABenchToolkit(
            runtime_kwargs={"env": cli, "semantic_map_frontend": frontend},
            dashboard_events=NullDashboardEventSink(),
            pointing_mode="none",
            image_size=32,
            state_output_dir=tmp_path,
        )
        started, step = threading.Event(), raw.step

        def pause_step(action: np.ndarray):
            result = step(action)
            started.set()
            assert fac._motion_cancelled.wait(5)
            return result

        raw.step = pause_step
        with ThreadPoolExecutor(1) as pool:
            for fail in (False, True):
                started.clear()
                raw.fail_render = fail
                motion = pool.submit(
                    tk.execute_tool, "move_delta", {"dxyz": [0.05, 0, 0]}
                )
                assert started.wait(5)
                tk.cancel_active_and_wait()
                res = motion.result()
                assert res.data["code"] == "tool_cancelled" and res.data["interrupted"]
                assert res.execution_uncertain is tk.is_state_unknown is fail
                assert tk.evaluation_metrics()["actions_executed"] == 0
                tk.resume_calls()
                if not fail:
                    assert len(maps) == 1
                    state = tk.execute_tool("observe", {}).data["state"]
                    assert state["robot"]["control_steps"] == 3
                    assert len(maps) == 2 and maps[-1] == state["observation_id"]
        tk.close()
    finally:
        rpc.call("shutdown")
        srv.join(5)


@pytest.mark.parametrize(
    ("ov", "match"),
    [
        ({"policy_mode": "tools"}, "policy-mode code"),
        ({"planner": "api"}, "planner stateless"),
        ({"ruainfer_url": None}, "ruainfer-url or --grounder-url"),
        ({"pointing_mode": "none", "grounder_url": "http://127.0.0.1:1"}, "molmo"),
        ({"map": False, "segmenter_perceive_url": "http://127.0.0.1:2"}, "--no-map"),
        ({"vlabench_root": None}, "required to launch"),
        ({"episode_index": -1}, "nonnegative"),
    ],
)
def test_validate_args_rejects_bad_cli(ov: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_args(_args(**ov))


def test_parse_config_dashboard_spawn_and_injected_ctx(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ns = _args(
        output_dir=str(tmp_path),
        pointing_mode="none",
        map=False,
        eval_unseen=True,
        max_episode_steps=50,
    )
    validate_args(ns)
    assert parse_config(ns).task_desc["max_episode_steps"] == 50
    assert "ground" not in resolve_dashboard(ns)["primitives"]
    monkeypatch.setattr(
        "rpent.utils.daemon.ProcessDaemon",
        lambda _n, cmd, **_k: NS(cmd=cmd, start=lambda: None),
    )
    d, _ = spawn_env_server(ns, tmp_path)
    assert d and "--eval-unseen" in d.cmd and "--max-episode-steps" in d.cmd
    sink = NullDashboardEventSink()
    with pytest.raises(ValueError, match="inference_context not configured"):
        init_runtime(_args(output_dir=str(tmp_path)), tmp_path, sink, {"molmo"})


def test_runtime_closes_env_on_role_failure(tmp_path: Path, monkeypatch: Any) -> None:
    fac, _ = _fac()
    closed = threading.Event()
    rpc = NS(call=lambda method, **kw: fac._dispatch(method, (), {}), close=closed.set)
    monkeypatch.setattr("rpent.utils.rpc.make_rpc_client", lambda url: rpc)
    grounder = NS(
        wait_for_ready=lambda timeout_s: None, describe=lambda: {"role": "wrong"}
    )
    ns = _args(env_endpoint="http://127.0.0.1", inference_context=NS(grounder=grounder))
    with pytest.raises(RuntimeError, match="role connect failed"):
        init_runtime(ns, tmp_path, NullDashboardEventSink(), {"env", "molmo"})
    assert closed.is_set()


def test_prompt_bundle_variants_and_no_code_explanation() -> None:
    b = build_vlabench_prompt_bundle()
    v = {"policy_mode": "code", "planner": "stateless", "task_language": "Select."}
    pm = b.render("system", variables={**v, "pointing_mode": "molmo"})
    pn = b.render(
        "system",
        variables={**v, "pointing_mode": "none", "semantic_map_enabled": False},
    )
    assert "In Molmo mode" in pm and "Semantic map enabled" in pm
    assert "Decision explanations" not in pm and "Grounding is disabled" in pn
    for ce in (True, False, None):
        assert b.render("system", variables={**v, "code_explanation": ce}) == pm


def test_finalize_run_clean_vs_unclean(tmp_path: Path) -> None:
    stop = {
        "reason": "native_task_success",
        "category": "finish",
        "execution_certain": True,
        "result_delivery_complete": True,
        "cleanup_complete": True,
        "allow_new_session": True,
        "process_interrupted": False,
    }
    base: dict[str, Any] = {
        "robot_name": "vlabench",
        "output_dir": tmp_path,
        "task_desc": {"task_name": "select_painting"},
        "planner": "stateless",
        "model": "m",
        "reasoning_effort": None,
        "max_turns": 10,
        "planner_timeout_s": 60.0,
        "elapsed_s": 1.2,
        "environment_success": True,
        "agent_error": None,
        "finish_result": {},
        "stats": {},
    }
    c1 = RunFinalizationContext(
        **base,
        environment_metrics={},
        stop_reason="native_task_success",
        stop_info=stop,
    )
    r1 = json.loads(finalize_run(c1).read_text())
    assert r1["valid"] is True and r1["success"] is True
    bad = {**stop, "category": "cancelled", "process_interrupted": True}
    c2 = RunFinalizationContext(
        **base,
        environment_metrics={"execution_interrupted": True},
        stop_reason="cancelled",
        cancelled_reason="cancel",
        stop_info=bad,
    )
    r2 = json.loads(finalize_run(c2).read_text())
    assert r2["valid"] is False and r2["success"] is None
    assert r2["metrics"]["diagnostic_native_task_success"] is True


def test_toolkit_rgb_only_disk_and_data_read(tmp_path: Path) -> None:
    tk, _, _ = _tk(tmp_path)
    assert not list(tmp_path.rglob("*.npy"))
    assert len(list(tmp_path.rglob("*_rgb.png"))) == len(VLABENCH_CAMERA_NAMES)
    st = tk.execute_tool("data_state", {}).data
    assert len(st["observation_refs"]) == 16
    ref = st["observation_refs"][0]["ref"]
    wire = tk.execute_tool("data_read", {"ref": ref}).data
    assert wire["__ndarray__"]["shape"] == [32, 32, 3]


def test_toolkit_molmo_primitives_with_explanation(tmp_path: Path) -> None:
    tk, _, _ = _tk(tmp_path, "molmo")
    r = tk.execute_tool("move_pose", {"xyz": [0.1, 0, 0.4]}).data["result"]
    assert r["status"] == "argument_error"
    g = tk.execute_tool("ground", {"query": "red", "explanation": "find"}).data
    assert g["result"]["found"]
    gm = tk.execute_tool("ground", {"query": "missing"}).data["result"]
    assert gm["status"] == "localization_failed"
    mv = tk.execute_tool("move_pose", {"target": {"query": "red"}, "explanation": "go"})
    assert mv.data["result"]["status"] == "completed"


def test_toolkit_none_primitives(tmp_path: Path) -> None:
    tk, _, _ = _tk(tmp_path, "none")
    bad = tk.execute_tool("move_pose", {"target": {"query": "x"}}).data["result"]
    assert bad["status"] == "argument_error"
    for name, args in (
        ("move_pose", {"xyz": [0.11, 0, 0.4]}),
        ("move_delta", {"dxyz": [0.01, 0, 0]}),
        ("set_gripper", {"gripper": 1.0, "steps": 2}),
    ):
        assert tk.execute_tool(name, args).data["result"]["status"] == "completed"


def test_toolkit_semantic_map_refresh_and_degradation(tmp_path: Path) -> None:
    st = {"fail": False}

    def _perceive(frames: list[Any]):
        if st["fail"]:
            raise RuntimeError("segmenter down")
        reg = {
            "score": 0.9,
            "label": {"category": "painting"},
            "matching": {},
            "image_sector": {},
            "valid_mask": np.ones((32, 32), bool),
        }
        return [(f, [reg]) for f in frames], {}

    tk, _, _ = _tk(tmp_path, "none", NS(perceive=_perceive))
    obs = tk.execute_tool("observe", {}).data["state"]
    assert obs["semantic_map"]["status"] == "current"
    st["fail"] = True
    mv = tk.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]}).data
    assert "map_error" in mv["result"]
    assert mv["state"]["semantic_map"]["status"] == "historical"


def test_toolkit_pose_tol_finish_and_astra_finding1(tmp_path: Path) -> None:
    tk, _, raw = _tk(tmp_path, "none")
    raw.drift = 0.05
    render = raw.physics.render

    def render_rotated(**kw: Any):
        raw.robot.get_end_effector_quat = lambda _p: np.array([0.0, 1, 0, 0])
        return render(**kw)

    raw.physics.render = render_rotated
    r = tk.execute_tool(
        "move_pose", {"xyz": [0.12, 0, 0.4], "tol": 0.01, "max_steps": 3}
    )
    assert r.data["result"]["status"] == "execution_failed"
    assert r.data["result"]["execution"][
        "final_orientation_error_rad"
    ] == pytest.approx(np.pi)
    early = tk.execute_tool("finish", {"status": "success", "summary": "early"}).data
    assert early["result"]["status"] == "task_not_complete"
    raw.ok = True
    obs = tk.execute_tool("observe", {}).data["state"]
    assert obs["task_success"] is False and obs["environment_terminal"] is False
    acc = tk.execute_tool("finish", {"status": "success", "summary": "done"}).data
    assert acc["result"]["status"] == "completed" and acc["_finish"] is True
    assert tk.solved() is True


def test_motion_failure_locks_before_step_publication(tmp_path: Path) -> None:
    fac, raw = _fac()
    published = []
    sink = NS(enabled=True, emit=lambda event: published.append(tk.is_state_unknown))
    tk = VLABenchToolkit(
        runtime_kwargs={"env": fac},
        dashboard_events=sink,
        pointing_mode="none",
        image_size=32,
        state_output_dir=tmp_path,
    )
    raw.boom = True
    res = tk.execute_tool("set_gripper", {"gripper": 1.0})
    assert res.execution_uncertain and published == [True]
    assert tk.solved() is None and not tk.refresh_observation_for_replan()


def test_toolkit_cancel_recapture_and_capture_failure_lock(tmp_path: Path) -> None:
    tk, fac, raw = _tk(tmp_path, "none")
    fac.cancel_next = True
    c1 = tk.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]})
    assert c1.data["code"] == "tool_cancelled" and not c1.execution_uncertain
    fac.cancel_next = raw.fail_render = True
    c2 = tk.execute_tool("move_delta", {"dxyz": [0.01, 0, 0]})
    assert c2.data["code"] == "tool_cancelled" and c2.execution_uncertain
    assert tk.is_state_unknown
    obs = tk.execute_tool("observe", {})
    assert obs.execution_uncertain
    assert obs.data["stop_reason"] == "execution_state_unknown"
    assert tk.solved() is None and tk.evaluation_metrics()["execution_interrupted"]


def test_connect_role_client_validates_role_and_capability() -> None:
    sink = NullDashboardEventSink()
    kw = {"expected_role": "segmenter", "required_capability": "perceive"}
    ok = NS(
        wait_for_ready=lambda timeout_s=30.0: None,
        describe=lambda: {"role": "segmenter", "capabilities": ["segmenter.perceive"]},
    )
    connect_role_client(sink, "semantic_map", ok, **kw)
    for d in (
        {"role": "grounder", "capabilities": ["perceive"]},
        {"role": "segmenter", "capabilities": ["ground"]},
        {"raw": "text"},
        {},
    ):
        bad = NS(wait_for_ready=lambda timeout_s=30.0: None, describe=lambda x=d: x)
        with pytest.raises(RuntimeError, match="wait / role connect failed"):
            connect_role_client(sink, "semantic_map", bad, **kw)


def test_zero_step_cancel_preserves_finger_target() -> None:
    fac, raw = _fac(10)
    raw.f[:] = 0.04
    pose = {"xyz": [0.12, 0, 0.4], "quaternion_xyzw": [0, 0, 0, 1], "max_steps": 3}
    for fn, kw in (
        (fac.execute_gripper, {"gripper": 1.0, "steps": 1}),
        (fac.execute_pose, {**pose, "gripper": 1.0}),
    ):
        mid = fac.begin_motion()
        assert fac.cancel_motion(motion_id=mid)["cancel_requested"]
        r = fn(motion_id=mid, **kw)
        assert r["stop_reason"] == "cancelled" and r["steps_used"] == 0
        assert "gripper_target" not in fac.robot_model_state()
    r_hold = fac.execute_pose(**pose, gripper="hold")
    assert r_hold["ok"] and np.allclose(raw.acts[0][7:9], [0.04, 0.04])


def test_vlabench_closing_ramp_and_physics_recovery() -> None:
    fac, raw = _fac(20)
    raw.f[:] = 0.04
    # Closing ramp interpolates finger width over min(8, steps) steps.
    r_close = fac.execute_gripper(gripper=1.0, steps=10)
    assert r_close["ok"] and len(raw.acts) == 10
    assert raw.acts[0][7] == pytest.approx(0.035, abs=1e-6)
    assert raw.acts[7][7] == pytest.approx(0.0, abs=1e-6)

    # PhysicsError with MuJoCo-like rollback state recovers cleanly into stop_reason="stalled".
    raw.physics.data.qpos = np.zeros(9, dtype=float)
    raw.physics.data.qvel = np.zeros(9, dtype=float)
    raw.physics.data.qacc = np.zeros(9, dtype=float)
    raw.physics.data.time = 0.0
    raw.physics.forward = lambda: None

    calls = {"n": 0}
    orig_step = raw.step

    def _boom_once(action: np.ndarray):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PhysicsError("transient NaN")
        return orig_step(action)

    raw.step = _boom_once
    r_rec = fac.execute_pose(
        xyz=[0.15, 0.0, 0.4], quaternion_xyzw=[0.0, 0.0, 0.0, 1.0], max_steps=10
    )
    assert r_rec["ok"] is False
    assert r_rec["stop_reason"] == "stalled"
    assert r_rec["truncated"] is False
    assert r_rec["diagnostics"]["physics_instability_recovered"] is True


def test_vlabench_symmetry_hd_planner_sizes_and_prompt(tmp_path: Path) -> None:
    tk, fac, raw = _tk(tmp_path, mode="none")
    try:
        # Preserves exact orientation when holding or wrist is centered.
        res_hold = tk.execute_tool(
            "move_pose",
            {
                "xyz": [0.11, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "max_steps": 4,
            },
        ).data["result"]
        assert res_hold["native_arguments"].get("orientation_symmetry_flip_z_pi") is None

        # Near wrist joint limit while open (-1.0) -> flips by local-Z pi.
        raw.q[6] = 2.6
        res = tk.execute_tool(
            "move_pose",
            {
                "xyz": [0.11, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "gripper": -1.0,
                "max_steps": 4,
            },
        ).data["result"]
        assert res["status"] == "completed"
        assert res["native_arguments"].get("orientation_symmetry_flip_z_pi") is True
    finally:
        tk.close()

    # Selective LANCZOS planner PNG downsampling from 960px frames.
    fac_hd, _ = _fac(10)
    tk_hd = VLABenchToolkit(
        runtime_kwargs={"env": fac_hd},
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="none",
        image_size=960,
        state_output_dir=tmp_path / "hd",
    )
    try:
        metas, pngs = tk_hd.snapshot_observation_images()
        sizes = {m["camera"]: (m["width"], m["height"]) for m in metas}
        assert sizes == {
            "agentview": (960, 960),
            "left": (512, 512),
            "right": (512, 512),
            "wrist": (768, 768),
        }
        assert len(pngs) == 4
        assert tk_hd.max_data_bytes >= 512 * 1024 * 1024
    finally:
        tk_hd.close()

    # Prompt includes updated symmetry, stalled, and operating guide rules.
    from robots.vlabench.lento.prompts import build_vlabench_prompt_bundle

    text = build_vlabench_prompt_bundle().render(
        "system",
        variables={
            "policy_mode": "code",
            "planner": "stateless",
            "pointing_mode": "molmo",
            "task_language": "Select the painting.",
        },
    )
    assert "180-degree symmetric" in text
    assert "transparent glassware" in text
    assert "thin upright objects" in text
