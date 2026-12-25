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
from components.sim.vlabench.env_server import (
    VLABenchEnvFacade,
    _vlabench_commit,
    make_env,
)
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
            warning=NS(number=np.zeros(8, int)),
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
    ns.vlabench_asset_root = "/tmp/va"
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


def test_make_env_validates_asset_dirs_and_direct_url_commit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    root, shared = tmp_path / "VLABench", tmp_path / "shared"
    tracks = root / "configs" / "evaluation" / "tracks"
    tracks.mkdir(parents=True)
    (tracks / f"{DEFAULT_TRACK}.json").write_text("{}")
    kw = {"track": DEFAULT_TRACK, "episode_index": 0, "seed": 42, "eval_unseen": False}
    with pytest.raises(ValueError, match="missing VLABench asset directory"):
        make_env("select_painting", vlabench_root=root, asset_root=shared, **kw)
    for name in ("obj", "scenes"):
        (shared / name).mkdir(parents=True)
    with pytest.raises(ValueError, match="not included in"):
        make_env("select_painting", vlabench_root=root, asset_root=shared, **kw)
    url = json.dumps({"vcs_info": {"commit_id": "a" * 40}})
    dist = NS(read_text=lambda _f: url)
    monkeypatch.setattr("importlib.metadata.distribution", lambda _name: dist)
    assert _vlabench_commit(root, installed=True) == "a" * 40
    assert _vlabench_commit(root, installed=False) is None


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
        ({"planner": "api", "policy_mode": "tools"}, "policy-mode code"),
        ({"ruainfer_url": None}, "ruainfer-url or --grounder-url"),
        ({"pointing_mode": "none", "grounder_url": "http://127.0.0.1:1"}, "molmo"),
        ({"map": False, "segmenter_perceive_url": "http://127.0.0.1:2"}, "--no-map"),
        ({"vlabench_asset_root": None}, "required to launch"),
        ({"episode_index": -1}, "nonnegative"),
    ],
)
def test_validate_args_rejects_bad_cli(ov: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_args(_args(**ov))


def test_parse_config_dashboard_spawn_and_injected_ctx(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("VLABENCH_ROOT", "/stale/checkout")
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
    assert "--vlabench-root" not in d.cmd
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
        # Preserves exact orientation for a legal 90-deg move when wrist is centered.
        res_centered = tk.execute_tool(
            "move_pose",
            {
                "xyz": [0.11, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 0.70710678, 0.70710678],
                "max_steps": 4,
            },
        ).data["result"]
        assert (
            res_centered["native_arguments"].get("orientation_symmetry_flip_z_pi")
            is None
        )

        # Preserves exact orientation when closing/holding even near wrist limit.
        raw.q[6] = 2.6
        res_hold = tk.execute_tool(
            "move_pose",
            {
                "xyz": [0.11, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "gripper": 1.0,
                "max_steps": 4,
            },
        ).data["result"]
        assert (
            res_hold["native_arguments"].get("orientation_symmetry_flip_z_pi") is None
        )

        # Near wrist joint limit while open (-1.0) -> flips by local-Z pi.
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

    # A partly closed grip on a wide object keeps the exact goal while holding.
    tk_wide, fac_wide, raw_wide = _tk(tmp_path / "wide", mode="none")
    try:
        tk_wide.execute_tool("set_gripper", {"gripper": 0.2, "steps": 8})
        raw_wide.f[:] = 0.035
        raw_wide.q[6] = 2.6
        res_wide = tk_wide.execute_tool(
            "move_pose",
            {
                "xyz": [0.11, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "max_steps": 4,
            },
        ).data["result"]["native_arguments"]
        assert res_wide.get("orientation_symmetry_flip_z_pi") is None
        assert res_wide["allow_ik_symmetry_flip"] is False

        # An object at one pad also keeps the exact goal, even after an opening.
        tk_wide.execute_tool("set_gripper", {"gripper": -1.0, "steps": 1})
        pads = {"left": [{"token": "t"}], "right": []}
        fac_wide._robot_contacts = lambda: {"contacts": pads, "arm_contacts": []}
        raw_wide.q[6] = 2.6
        res_pad = tk_wide.execute_tool(
            "move_pose",
            {
                "xyz": [0.12, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "max_steps": 4,
            },
        ).data["result"]["native_arguments"]
        assert res_pad.get("orientation_symmetry_flip_z_pi") is None
        assert res_pad["allow_ik_symmetry_flip"] is False
    finally:
        tk_wide.close()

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
        assert tk_hd.max_data_bytes >= 1024 * 1024 * 1024
    finally:
        tk_hd.close()

    # Prompt includes updated symmetry and general operating guide rules without hardcoded heights.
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
    assert "180-degree TCP +Z symmetry" in text
    assert "transparent or hollow objects" in text
    assert "z~0.76" not in text
    assert "0.22-0.28" not in text


def test_vlabench_ik_com_pos_joint_cap_and_post_clip_xy_scale(monkeypatch) -> None:
    import sys
    import types

    from scipy.spatial.transform import Rotation

    fac, _ = _fac(10)

    # 1) Verify _solve_ik_waypoint applies xy_scale AFTER per-axis clipping.
    captured_targets: list[np.ndarray] = []

    def _fake_get_qpos(*, physics, pos, quat, inplace=False, joint_names=None):
        captured_targets.append(np.asarray(pos, dtype=float).copy())
        return True, np.zeros(7, dtype=float)

    fac._env.robot.get_qpos_from_ee_pos = _fake_get_qpos
    c_xyz = np.array([0.0, 0.0, 0.4], dtype=float)
    c_rot = Rotation.identity()
    ok, _, wp_xyz, _, _ = fac._solve_ik_waypoint(
        c_xyz,
        c_rot,
        np.array([0.20, -0.20, 0.10], dtype=float),
        Rotation.identity(),
        clip=0.005,
        jnames=[f"j{i}" for i in range(7)],
        xy_scale=0.25,
    )
    assert ok is True
    assert captured_targets
    delta_cmd = wp_xyz - c_xyz
    assert np.allclose(delta_cmd, [0.00125, -0.00125, 0.005], atol=1e-9)

    # 2) Verify _solve_dls_step calls mj_comPos before mj_jacSite (and on restore)
    # and respects max_joint_step=0.08 per iteration rather than hardcoded 0.16.
    call_order: list[str] = []
    q_state = np.zeros(7, dtype=float)

    class _FakeModel:
        nv = 7
        ptr = object()
        jnt_qposadr = np.arange(7, dtype=int)
        jnt_dofadr = np.arange(7, dtype=int)
        jnt_limited = np.zeros(7, dtype=int)
        jnt_range = np.zeros((7, 2), dtype=float)

        @staticmethod
        def name2id(name: str, kind: str) -> int:
            if kind == "site":
                return 0
            return int(name[1:])

    class _FakeData:
        ptr = object()

        def __init__(self) -> None:
            self.qpos = q_state.copy()
            self.site_xpos = np.zeros((1, 3), dtype=float)
            self.site_xmat = np.eye(3, dtype=float).reshape(1, 9)

    fake_m = _FakeModel()
    fake_d = _FakeData()
    fac._env.physics.model = fake_m
    fac._env.physics.data = fake_d
    fac._env.robot.end_effector_site = types.SimpleNamespace(full_identifier="ee")
    fac._env.robot.joints = [
        types.SimpleNamespace(full_identifier=f"j{i}") for i in range(7)
    ]
    fac._env.robot.n_dof = 7
    fac._env.robot.position_limits = (
        np.full(7, -2.5, dtype=float),
        np.full(7, 2.5, dtype=float),
    )
    fac._env.robot.get_qpos = lambda _phys: q_state.copy()
    fac._gravity_layout_for_arm = lambda: {"dof_addresses": np.arange(7, dtype=int)}

    fake_mujoco = types.ModuleType("mujoco")
    seen_trial_deltas: list[float] = []

    def _mj_kinematics(_m, _d):
        call_order.append("kinematics")
        seen_trial_deltas.append(float(np.max(np.abs(fake_d.qpos - q_state))))
        # Linear FK along XYZ from q[:3]
        fake_d.site_xpos[0] = fake_d.qpos[:3]

    def _mj_com_pos(_m, _d):
        call_order.append("comPos")

    def _mj_jac_site(_m, _d, jp, jr, _sid):
        call_order.append("jacSite")
        jp[:, :] = 0.0
        jr[:, :] = 0.0
        jp[0, 0] = 1.0
        jp[1, 1] = 1.0
        jp[2, 2] = 1.0

    fake_mujoco.mj_kinematics = _mj_kinematics
    fake_mujoco.mj_comPos = _mj_com_pos
    fake_mujoco.mj_jacSite = _mj_jac_site
    monkeypatch.setitem(sys.modules, "mujoco", fake_mujoco)

    dok, best_q = fac._solve_dls_step(
        np.zeros(3, dtype=float),
        Rotation.identity(),
        np.array([0.5, 0.0, 0.0], dtype=float),
        Rotation.identity(),
        max_joint_step=0.08,
        max_iters=2,
    )
    assert dok is True
    assert best_q is not None
    assert float(np.max(np.abs(best_q - q_state))) <= 0.08 + 1e-9
    assert max(seen_trial_deltas) <= 0.08 + 1e-9
    # Every jacSite must be immediately preceded by comPos (after kinematics),
    # and finally block must restore kinematics + comPos.
    jac_indices = [i for i, op in enumerate(call_order) if op == "jacSite"]
    assert jac_indices
    for jac_idx in jac_indices:
        assert call_order[jac_idx - 2 : jac_idx] == ["kinematics", "comPos"]
    assert call_order[-2:] == ["kinematics", "comPos"]


def test_vlabench_held_ik_fallback_never_flips_and_physics_recovery_receipt() -> None:
    from components.sim.vlabench.contracts import validate_motion_receipt
    from components.sim.vlabench.env_server import _PhysicsRecoveredStall

    # When holding an object, IK failure must NOT retry a 180-deg flip.
    fac, raw = _fac(20)
    raw.f[:] = [0.02, 0.02]
    fac._finger_target_cmd = np.array([0.0, 0.0], dtype=float)
    ik_calls = {"n": 0}

    def _always_fail_ik(*_a, **_kw):
        ik_calls["n"] += 1
        return False, None, np.zeros(3), None, "failed"

    fac._solve_ik_waypoint = _always_fail_ik
    r_hold = fac.execute_pose(
        xyz=[0.25, 0.0, 0.4],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper="hold",
        max_steps=5,
    )
    assert r_hold["ik_failed"] is True
    assert ik_calls["n"] == 1  # No flipped retry while holding!
    assert r_hold.get("orientation_symmetry_flip_z_pi") is None

    # Physics recovery inside at-pose gripper loop reports stop_reason="stalled" (not "reached"),
    # and execute_gripper counts the recovery step in steps_used while passing contract validation.
    fac2, raw2 = _fac(20)

    def _boom_step(action, *, allow_physics_recovery=False):
        fac2._control_steps += 1
        raise _PhysicsRecoveredStall("recovered")

    fac2._step = _boom_step
    r_pose = fac2.execute_pose(
        xyz=raw2.ee.tolist(),
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper=1.0,
        max_steps=5,
    )
    assert r_pose["ok"] is False
    assert r_pose["stop_reason"] == "stalled"
    assert r_pose["diagnostics"]["physics_instability_recovered"] is True

    fac3, _ = _fac(20)

    def _boom_grip(action, *, allow_physics_recovery=False):
        fac3._control_steps += 1
        raise _PhysicsRecoveredStall("recovered")

    fac3._step = _boom_grip
    mid = fac3.begin_motion()
    r_grip = fac3.execute_gripper(gripper=1.0, steps=1, motion_id=mid)
    assert r_grip["ok"] is False
    assert r_grip["commands_completed"] is False
    assert r_grip["stop_reason"] == "stalled"
    assert r_grip["steps_used"] == 1
    validate_motion_receipt(
        r_grip,
        method="env.execute_gripper",
        arguments={"gripper": 1.0, "steps": 1},
        motion_id=mid,
    )

    # Contract also accepts physics recovery coinciding with budget_exhausted on the final step.
    fac4, _ = _fac(1)

    def _boom_grip_last(action, *, allow_physics_recovery=False):
        fac4._control_steps += 1
        fac4._truncated = True
        raise _PhysicsRecoveredStall("recovered")

    fac4._step = _boom_grip_last
    mid4 = fac4.begin_motion()
    r_budget = fac4.execute_gripper(gripper=1.0, steps=1, motion_id=mid4)
    assert r_budget["stop_reason"] == "budget_exhausted"
    assert r_budget["diagnostics"]["physics_instability_recovered"] is True
    validate_motion_receipt(
        r_budget,
        method="env.execute_gripper",
        arguments={"gripper": 1.0, "steps": 1},
        motion_id=mid4,
    )


def test_vlabench_no_double_flip_and_physics_rollback_restores_ctrl_and_gravity(
    tmp_path: Path,
) -> None:
    # 1) Surface flips near wrist limit once, sets allow_ik_symmetry_flip=False so server
    # never flips back to the wrist-breaching target on IK failure.
    tk, fac, raw = _tk(tmp_path / "no_dbl", mode="none")
    try:
        raw.q[6] = 2.6
        ik_attempts = {"n": 0}

        def _fail_ik(*_a, **_kw):
            ik_attempts["n"] += 1
            return False, None, np.zeros(3), None, "failed"

        fac._solve_ik_waypoint = _fail_ik
        res = tk.execute_tool(
            "move_pose",
            {
                "xyz": [0.25, 0.0, 0.4],
                "quaternion_xyzw": [0.0, 0.0, 1.0, 0.0],
                "gripper": -1.0,
                "max_steps": 4,
            },
        ).data["result"]
        assert res["native_arguments"].get("orientation_symmetry_flip_z_pi") is True
        assert res["native_arguments"].get("allow_ik_symmetry_flip") is False
        assert ik_attempts["n"] == 1
    finally:
        tk.close()

    # 2) PhysicsError recovery restores corrupted qpos/ctrl/act/qacc_warmstart and
    # keeps gravity_compensation["steps"] aligned with steps_used.
    fac_rec, raw_rec = _fac(20)
    d = raw_rec.physics.data
    d.qpos = np.ones(9, dtype=float)
    d.qvel = np.zeros(9, dtype=float)
    d.qacc = np.zeros(9, dtype=float)
    d.act = np.array([0.25], dtype=float)
    d.ctrl = np.array([0.5] * 9, dtype=float)
    d.qacc_warmstart = np.zeros(9, dtype=float)
    d.time = 1.25
    raw_rec.physics.forward = lambda: None
    orig_step = raw_rec.step
    calls = {"n": 0}

    def _corrupt_once(action):
        calls["n"] += 1
        if calls["n"] == 1:
            d.qpos[:] = np.nan
            d.ctrl[:] = 999.0
            d.qacc_warmstart[:] = np.nan
            raise PhysicsError("simulated divergence")
        return orig_step(action)

    raw_rec.step = _corrupt_once
    r = fac_rec.execute_gripper(gripper=1.0, steps=2)
    assert r["stop_reason"] == "stalled"
    assert r["steps_used"] == 1
    assert r["gravity_compensation"]["steps"] == 1
    assert np.all(np.isfinite(d.qpos))
    assert np.all(np.isfinite(d.qacc_warmstart))
    assert np.allclose(d.ctrl, 0.5)


def test_vlabench_mj_forward_failure_skips_stale_contact_force_and_dls_execute_pose(
    monkeypatch,
) -> None:
    import sys
    import types

    from scipy.spatial.transform import Rotation

    # 1) When mj_forward raises, _robot_contacts must skip mj_contactForce so
    # stale efc_force values are never reported as pad contacts.
    fac_c, _raw_c = _fac(20)
    contact_force_called = {"n": 0}

    class _Contact:
        geom = (0, 1)
        dist = -0.001
        pos = np.array([0.1, 0.0, 0.2], dtype=float)

    class _FakeContactModel:
        ptr = object()
        geom_bodyid = [1, 2]
        body_weldid = [0, 1, 2]

        @staticmethod
        def id2name(idx: int, kind: str) -> str:
            if kind == "body":
                return {1: "franka/left_finger", 2: "mug"}[idx]
            return {0: "franka/finger1_pad_collision", 1: "mug_geom"}[idx]

    class _FakeContactData:
        ptr = object()
        qpos = np.zeros(9, dtype=float)
        qvel = np.zeros(9, dtype=float)
        ncon = 1
        contact = [_Contact()]

    fac_c._env.physics.model = _FakeContactModel()
    fac_c._env.physics.data = _FakeContactData()

    fake_mj_fail = types.ModuleType("mujoco")

    def _fail_forward(_m, _d):
        raise RuntimeError("mj_forward failed")

    def _forbid_contact_force(_m, _d, _idx, _out):
        contact_force_called["n"] += 1

    fake_mj_fail.mj_forward = _fail_forward
    fake_mj_fail.mj_contactForce = _forbid_contact_force
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj_fail)

    contacts = fac_c._robot_contacts()
    assert contact_force_called["n"] == 0
    assert contacts["contacts"] == {"left": [], "right": []}

    # 2) Verify realtime DLS IK labels ("dls" / "dls_substep") and execute_pose
    # holding speed-cap + integral clamp path when has_realtime_dls=True.
    fac_d, raw_d = _fac(30)
    raw_d.f[:] = [0.02, 0.02]
    fac_d._finger_target_cmd = np.array([0.0, 0.0], dtype=float)

    fac_d._env.physics.model.ptr = object()
    fac_d._env.physics.data.ptr = object()
    fac_d._env.robot.end_effector_site = types.SimpleNamespace(full_identifier="ee")
    fac_d._robot_contacts = lambda: {
        "contacts": {"left": [], "right": []},
        "arm_contacts": [],
    }
    fac_d._gravity_compensated_action = lambda action: action

    # Check _solve_ik_waypoint returns "dls" (sc=1.0) and "dls_substep" (sc=0.5).
    dls_calls = {"n": 0}

    def _dls_first_ok(_cx, _cr, _wx, _wr, **_kw):
        dls_calls["n"] += 1
        return True, np.zeros(7, dtype=float)

    fac_d._solve_dls_step = _dls_first_ok
    ok1, _q1, _wx1, _wr1, how1 = fac_d._solve_ik_waypoint(
        np.zeros(3),
        Rotation.identity(),
        np.array([0.01, 0.0, 0.0]),
        Rotation.identity(),
        0.025,
        [],
    )
    assert ok1 is True and how1 == "dls"

    def _dls_half_ok(_cx, _cr, _wx, _wr, **_kw):
        dls_calls["n"] += 1
        return (dls_calls["n"] % 2 == 1), (
            np.zeros(7, dtype=float) if dls_calls["n"] % 2 == 1 else None
        )

    dls_calls["n"] = 0
    fac_d._solve_dls_step = lambda _cx, _cr, wx, _wr, **_kw: (
        (True, np.zeros(7, dtype=float))
        if abs(float(wx[0])) <= 0.006
        else (False, None)
    )
    ok2, _q2, _wx2, _wr2, how2 = fac_d._solve_ik_waypoint(
        np.zeros(3),
        Rotation.identity(),
        np.array([0.01, 0.0, 0.0]),
        Rotation.identity(),
        0.025,
        [],
    )
    assert ok2 is True and how2 == "dls_substep"

    # Now exercise execute_pose with has_realtime_dls=True while holding:
    # verify holding speed-cap (eff_clip<=0.005, eff_max_q=0.08) and i_err clamping.
    seen_solve_kwargs: list[dict[str, float]] = []
    seen_d_xyz: list[np.ndarray] = []

    def _spy_solve_ik(c_xyz, c_rot, d_xyz, d_rot, clip, jnames, **kw):
        seen_solve_kwargs.append(
            {"clip": float(clip), "max_joint_step": float(kw["max_joint_step"])}
        )
        seen_d_xyz.append(d_xyz.copy())
        return True, np.zeros(7, dtype=float), c_xyz, c_rot, "dls"

    fac_d._solve_ik_waypoint = _spy_solve_ik
    # Keep robot slightly below target (<0.025m) and barely moving (<0.004m) to build & clamp i_err.
    orig_step = raw_d.step

    def _tiny_move_step(action):
        out = orig_step(action)
        raw_d.ee[:] = [0.20, 0.0, 0.40]
        return out

    raw_d.ee[:] = [0.20, 0.0, 0.40]
    raw_d.step = _tiny_move_step
    res = fac_d.execute_pose(
        xyz=[0.22, 0.0, 0.40],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        gripper="hold",
        max_steps=8,
        tol=0.002,
    )
    assert seen_solve_kwargs
    # First step while narrow-holding must clamp clip<=0.005 and max_joint_step=0.08.
    assert seen_solve_kwargs[0]["clip"] <= 0.005 + 1e-12
    assert seen_solve_kwargs[0]["max_joint_step"] == 0.08
    # Integral error grows over stalled steps and is clamped to +0.015 (so eff_d_xyz[0] <= 0.02 + 0.015 = 0.035).
    assert seen_d_xyz[-1][0] > seen_d_xyz[0][0] + 0.005
    assert seen_d_xyz[-1][0] <= 0.035 + 1e-9
    # Pure "dls" steps must NOT increment ik_dls_recoveries.
    assert (res.get("diagnostics") or {}).get("ik_dls_recoveries", 0) == 0


def test_vlabench_repeated_close_keeps_grip_on_held_object() -> None:
    fac, raw = _fac(40)
    fac.execute_gripper(gripper=1.0, steps=8)
    raw.f[:] = 0.019  # The object keeps the fingers apart.
    raw.acts.clear()
    fac.execute_gripper(gripper=1.0, steps=8)
    fac.execute_gripper(gripper=0.0, steps=8)
    assert np.allclose([act[7:9] for act in raw.acts], 0.0)


def test_vlabench_repeated_instability_keeps_grip_and_stays_detected() -> None:
    fac, raw = _fac(20)
    fac.execute_gripper(gripper=1.0, steps=8)
    raw.f[:] = 0.019
    d = raw.physics.data
    d.qpos, d.qvel, d.qacc = np.ones(9), np.zeros(9), np.zeros(9)
    d.time = 1.0
    raw.physics.forward = lambda: None
    orig_step, unstable = raw.step, {"next": True}

    def _step(action: np.ndarray):
        # MuJoCo resets its data and counts one warning; dm_control raises only
        # when a counter rises above its value before the step.
        if not unstable["next"]:
            return orig_step(action)
        unstable["next"] = False
        before = d.warning.number.copy()
        d.qpos[:] = 0.0
        d.warning.number[:] = 0
        d.warning.number[4] = 1
        if np.any(d.warning.number > before):
            raise PhysicsError("mjWARN_BADQVEL")
        return NS(last=lambda: False)

    raw.step = _step
    for _ in range(2):
        unstable["next"] = True
        raw.f[:] = 0.019
        rec = fac.execute_pose(
            xyz=[0.15, 0.0, 0.4], quaternion_xyzw=[0.0, 0.0, 0.0, 1.0], max_steps=5
        )
        assert rec["stop_reason"] == "stalled"
        assert rec["diagnostics"]["physics_instability_recovered"] is True
        assert np.allclose(d.qpos, 1.0)
        assert np.allclose(raw.acts[-1][7:9], 0.0)
