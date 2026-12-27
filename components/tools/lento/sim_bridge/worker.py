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

"""Warm Unix-socket simulator worker bridging external benchmark backends to Lento.

Runs inside each external simulator's isolated Python virtualenv (``metaworld``,
``maniskill``, ``robopaint``, ``robouniverse``, or ``robodojo``) and wraps the
external ``robots.rl`` ``_WorkerSessionHost`` + ``RLPrimitives`` stack so physics,
camera calibration, RGB-D back-projection, seeds, and grading remain identical
across evaluated models.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import os
import signal
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .client import recv_msg as _recv_msg
    from .client import send_msg as _send_msg
else:  # pragma: no cover - direct subprocess entrypoint
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from client import recv_msg as _recv_msg  # type: ignore[no-redef]
    from client import send_msg as _send_msg  # type: ignore[no-redef]


def _load_external_rl_modules(external_sim_repo: str = "") -> tuple[Any, Any, Any]:
    """Dynamically load external ``robots.rl`` modules from the simulator runtime."""
    repo = (external_sim_repo or os.environ.get("RPENT_EXTERNAL_SIM_REPO", "")).strip()
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    prefix = ".".join(("robots", "rl"))
    geometry_mod = importlib.import_module(f"{prefix}.geometry")
    worker_mod = importlib.import_module(f"{prefix}.pool.worker")
    isaac_pear_mod = None
    with contextlib.suppress(ModuleNotFoundError):
        isaac_pear_mod = importlib.import_module(f"{prefix}.pool.isaac_pear")
    return geometry_mod, worker_mod, isaac_pear_mod


@contextlib.contextmanager
def _acquire_ru_open_slot(max_slots: int = 4):
    """Bound concurrent RoboUniverse cold Kit opens on one host via file locks."""
    slots = int(os.environ.get("RPENT_RU_MAX_CONCURRENT_OPENS", str(max_slots)))
    fh = None
    while fh is None:
        for idx in range(max(1, slots)):
            lock_path = Path(f"/tmp/rpent_ru_open_slot_{idx}.lock")
            candidate = lock_path.open("a+")
            try:
                fcntl.flock(candidate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fh = candidate
                break
            except BlockingIOError:
                candidate.close()
        if fh is None:
            time.sleep(0.5)
    try:
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


class SimBridgeServer:
    """Stateful RPC bridge hosting one warm simulator session per worker socket."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.env_name = args.env
        self.gpu = args.gpu
        geometry_mod, worker_mod, isaac_pear_mod = _load_external_rl_modules(
            getattr(args, "external_sim_repo", "")
        )
        self._geometry = geometry_mod
        if self.env_name in {"robodojo", "robouniverse"} and isaac_pear_mod is not None:
            isaac_pear_mod.presize_fd_table()
        worker_mod._configure_worker_gpu(self.env_name, self.gpu)
        self.host = worker_mod._WorkerSessionHost(
            environment=self.env_name,
            sam3_endpoint=None,
            sam3_timeout_s=10.0,
            assets_path=args.assets_path or None,
            libero_type=None,
            gpu=self.gpu,
            render_quality="fast",
            slots_per_worker=1,
            port_base=args.port_base,
            port_slot=args.port_slot,
            port_stride=16,
            reward_endpoint=args.reward_endpoint or None,
            reward_timeout_s=60.0,
        )
        worker_mod._preload_simulator(self.env_name, args.assets_path or None)
        self.host.start(
            scratch_dir=Path(tempfile.mkdtemp(prefix=f"simbridge_{self.env_name}_"))
        )
        self.arm_map: dict[str, str | None] = {"single": None}
        self.arms: list[str] = ["single"]
        self.has_depth: bool = self.env_name != "robopaint"
        self.has_gripper: bool = self.env_name != "robopaint"
        self.has_orientation: bool = self.env_name != "metaworld"
        self.step_limit: int = 25000
        self.task: dict[str, Any] = {}
        self.instruction: str = ""

    @property
    def prim(self) -> Any:
        """Return the active episode's underlying ``RLPrimitives`` instance."""
        if self.host._toolkit is None:
            raise RuntimeError("no open episode")
        return self.host._toolkit._primitives

    def _detect_robot_layout(self) -> None:
        prim = self.prim
        if self.env_name == "metaworld":
            self.arms = ["single"]
            self.arm_map = {"single": None}
            self.has_depth = True
            self.has_gripper = True
            self.has_orientation = False
        elif self.env_name == "robopaint":
            self.arms = ["single"]
            self.arm_map = {"single": None}
            self.has_depth = False
            self.has_gripper = False
            self.has_orientation = True
        elif self.env_name == "maniskill":
            if getattr(prim, "dual_arm", False):
                self.arms = ["left", "right"]
                self.arm_map = {"left": "left", "right": "right"}
            else:
                self.arms = ["single"]
                self.arm_map = {"single": "arm"}
            caps = getattr(prim, "tool_capabilities", {}) or {}
            self.has_depth = True
            self.has_gripper = bool(caps.get("gripper", True))
            self.has_orientation = bool(caps.get("orientation", True))
        elif self.env_name == "robodojo":
            self.arms = ["left", "right"]
            self.arm_map = {"left": "left", "right": "right"}
            self.has_depth = True
            self.has_gripper = True
            self.has_orientation = True
        elif self.env_name == "robouniverse":
            kin = getattr(prim, "kinematics", None)
            k_arms = list(kin.arms) if kin is not None else ["arm"]
            if len(k_arms) == 2:
                self.arms = ["left", "right"]
                self.arm_map = {"left": k_arms[0], "right": k_arms[1]}
                for ka in k_arms:
                    if "left" in ka.lower():
                        self.arm_map["left"] = ka
                    elif "right" in ka.lower():
                        self.arm_map["right"] = ka
            else:
                self.arms = ["single"]
                self.arm_map = {"single": k_arms[0]}
            self.has_depth = True
            self.has_gripper = True
            self.has_orientation = True

    def _normalize_state(self) -> dict[str, Any]:
        prim = self.prim
        raw = prim.robot_state()
        arms_state: dict[str, dict[str, Any]] = {}
        if self.env_name == "metaworld":
            pose = raw["pose"]
            xyz = [float(v) for v in pose["xyz"]]
            rpy = [float(v) for v in pose["orientation_rpy"]]
            rot = Rotation.from_euler("xyz", rpy)
            opening = float(raw.get("opening", 1.0))
            arms_state["single"] = {
                "xyz": xyz,
                "rpy": rpy,
                "quat_xyzw": [float(v) for v in rot.as_quat()],
                "rot_mat": rot.as_matrix().tolist(),
                "opening": opening,
                "finger_gap_m": float(raw.get("finger_gap_m", 0.08 * opening)),
            }
        elif self.env_name == "robopaint":
            xyz = [float(v) for v in raw["xyz"]]
            rpy = [float(v) for v in raw["orientation_rpy"]]
            rot = Rotation.from_euler("xyz", rpy)
            arms_state["single"] = {
                "xyz": xyz,
                "rpy": rpy,
                "quat_xyzw": [float(v) for v in rot.as_quat()],
                "rot_mat": rot.as_matrix().tolist(),
                "opening": 0.0,
                "finger_gap_m": 0.0,
            }
        elif self.env_name in {"maniskill", "robodojo", "robouniverse"}:
            if len(self.arms) == 1:
                entry = (
                    raw
                    if "pose" in raw
                    else (
                        raw.get(self.arm_map["single"])
                        or raw.get("arm")
                        or next(
                            v
                            for v in raw.values()
                            if isinstance(v, dict) and "pose" in v
                        )
                    )
                )
                pose = entry["pose"]
                xyz = [float(v) for v in pose["xyz"]]
                rpy = [float(v) for v in pose["orientation_rpy"]]
                rot = Rotation.from_euler("xyz", rpy)
                op = float(entry.get("opening", 1.0)) if self.has_gripper else 0.0
                arms_state["single"] = {
                    "xyz": xyz,
                    "rpy": rpy,
                    "quat_xyzw": [float(v) for v in rot.as_quat()],
                    "rot_mat": rot.as_matrix().tolist(),
                    "opening": op,
                    "finger_gap_m": float(entry.get("finger_gap_m", 0.08 * op)),
                }
            else:
                for side in ("left", "right"):
                    ak = self.arm_map[side]
                    entry = raw.get(side) or raw.get(ak)
                    if entry is None and isinstance(raw.get("arms"), dict):
                        entry = raw["arms"].get(side) or raw["arms"].get(ak)
                    pose = entry["pose"]
                    xyz = [float(v) for v in pose["xyz"]]
                    rpy = [float(v) for v in pose["orientation_rpy"]]
                    rot = Rotation.from_euler("xyz", rpy)
                    op = float(entry.get("opening", 1.0)) if self.has_gripper else 0.0
                    arms_state[side] = {
                        "xyz": xyz,
                        "rpy": rpy,
                        "quat_xyzw": [float(v) for v in rot.as_quat()],
                        "rot_mat": rot.as_matrix().tolist(),
                        "opening": op,
                        "finger_gap_m": float(entry.get("finger_gap_m", 0.08 * op)),
                    }
        return {
            "arms": arms_state,
            "raw": raw,
            "env_steps": int(getattr(prim, "env_steps", raw.get("env_steps", 0))),
            "step_limit": int(raw.get("step_limit", self.step_limit)),
        }

    def _read_status(self) -> dict[str, Any]:
        prim = self.prim
        ended_attr = getattr(prim, "ended", False)
        ended = bool(ended_attr() if callable(ended_attr) else ended_attr)
        try:
            succ = bool(prim.native_success())
        except Exception:
            succ = False
        prog = None
        if callable(getattr(prim, "progress", None)):
            with contextlib.suppress(Exception):
                prog = prim.progress()
        score = None
        if self.env_name == "robopaint":
            tr = getattr(prim, "terminal_result", None)
            if isinstance(tr, dict) and tr.get("reward") is not None:
                score = float(tr["reward"])
        return {
            "step": int(getattr(prim, "env_steps", 0)),
            "step_limit": int(self.step_limit),
            "ended": ended,
            "success": succ,
            "progress": prog,
            "score": score,
            "infrastructure_error": getattr(prim, "infrastructure_error", None),
        }

    def _capture_obs(self, cams: list[str] | None = None) -> dict[str, Any]:
        prim = self.prim
        geometry = self._geometry
        wanted = list(prim.cameras) if not cams else list(cams)
        if hasattr(prim, "capture_all") and (
            cams is None or set(wanted) == set(prim.cameras)
        ):
            raw_caps = prim.capture_all()
        else:
            raw_caps = {cam: prim.capture(cam) for cam in wanted}
        coords = getattr(prim, "coordinates", None)
        rot_base = (
            np.asarray(coords.rotation, dtype=np.float64)
            if coords is not None
            else np.eye(3)
        )
        orig = (
            np.asarray(coords.origin, dtype=np.float64)
            if coords is not None
            else np.zeros(3)
        )

        images: dict[str, np.ndarray] = {}
        depths: dict[str, np.ndarray | None] = {}
        intrinsics: dict[str, np.ndarray | None] = {}
        c2ws: dict[str, np.ndarray | None] = {}
        wxyzs: dict[str, np.ndarray | None] = {}

        for cam in wanted:
            if cam not in raw_caps:
                continue
            rgb, depth_or_world, meta = raw_caps[cam]
            images[cam] = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
            if not self.has_depth or depth_or_world is None:
                depths[cam] = None
                intrinsics[cam] = None
                c2ws[cam] = None
                wxyzs[cam] = None
                continue
            arr = np.asarray(depth_or_world, dtype=np.float32)
            if arr.ndim == 2:
                depth_m = arr
                depths[cam] = depth_m
                intrinsics[cam] = None
                c2ws[cam] = None
                wxyzs[cam] = None
                if meta:
                    with contextlib.suppress(Exception):
                        k_mat, t_sim_cv = geometry.camera_intrinsics_extrinsics(meta)
                        t_rob_cv = np.eye(4, dtype=np.float64)
                        t_rob_cv[:3, :3] = rot_base.T @ t_sim_cv[:3, :3]
                        t_rob_cv[:3, 3] = (t_sim_cv[:3, 3] - orig) @ rot_base
                        sim_world = geometry.world_from_depth(depth_m, meta)
                        rob_world = (
                            coords.points(sim_world).astype(np.float32)
                            if coords is not None
                            else sim_world.astype(np.float32)
                        )
                        intrinsics[cam] = k_mat.astype(np.float64)
                        c2ws[cam] = t_rob_cv
                        wxyzs[cam] = rob_world
            elif arr.ndim == 3 and arr.shape[-1] == 3:
                rob_world = (
                    coords.points(arr).astype(np.float32)
                    if coords is not None
                    else arr.astype(np.float32)
                )
                depths[cam] = None
                intrinsics[cam] = None
                c2ws[cam] = None
                wxyzs[cam] = rob_world
                if meta:
                    with contextlib.suppress(Exception):
                        k_mat, t_sim_cv = geometry.camera_intrinsics_extrinsics(meta)
                        t_rob_cv = np.eye(4, dtype=np.float64)
                        t_rob_cv[:3, :3] = rot_base.T @ t_sim_cv[:3, :3]
                        t_rob_cv[:3, 3] = (t_sim_cv[:3, 3] - orig) @ rot_base
                        intrinsics[cam] = k_mat.astype(np.float64)
                        c2ws[cam] = t_rob_cv
                        cam_pts = (arr - t_sim_cv[:3, 3]) @ t_sim_cv[:3, :3]
                        z_vals = cam_pts[..., 2].astype(np.float32)
                        z_vals[~np.isfinite(z_vals) | (z_vals <= 0)] = np.nan
                        depths[cam] = z_vals
        return {
            "images": images,
            "depths": depths,
            "Ks": intrinsics,
            "c2w_cv": c2ws,
            "world_xyz": wxyzs,
        }

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute one simulator bridge RPC operation."""
        op = req["op"]
        if op == "health":
            return {"ok": True, "env": self.env_name, "gpu": self.gpu}
        if op == "open":
            task = dict(req["task"])
            self.task = task
            max_steps = int(req.get("max_episode_steps", 25000))
            if self.env_name == "robopaint":
                max_steps = int(req.get("robopaint_max_steps", 96))
                task["max_steps_per_attempt"] = max_steps
            self.step_limit = max_steps
            open_ctx = (
                _acquire_ru_open_slot(4)
                if self.env_name == "robouniverse"
                else contextlib.nullcontext()
            )
            with open_ctx:
                self.host.open(
                    {
                        "task": task,
                        "max_episode_steps": max_steps,
                        "record_artifacts": False,
                        "output_dir": req.get("output_dir"),
                        "include_jaw_mm": True,
                        "reasoning": False,
                    }
                )
            self._detect_robot_layout()
            prim = self.prim
            self.instruction = str(
                req.get("prompt")
                or task.get("prompt")
                or task.get("goal")
                or (
                    self.host._env.get_task_language()
                    if hasattr(self.host._env, "get_task_language")
                    else ""
                )
                or task.get("task_name", "")
            )
            ref_png = (
                getattr(self.host._env, "reference", None)
                if self.env_name == "robopaint"
                else None
            )
            coords = getattr(prim, "coordinates", None)
            st = self._normalize_state()
            self.step_limit = st["step_limit"]
            obs = self._capture_obs()
            return {
                "ok": True,
                "facts": {
                    "env": self.env_name,
                    "task_name": task.get("task_name") or task.get("case") or "",
                    "instruction": self.instruction,
                    "cameras": list(prim.cameras),
                    "arms": list(self.arms),
                    "has_depth": self.has_depth,
                    "has_gripper": self.has_gripper,
                    "has_orientation": self.has_orientation,
                    "step_limit": self.step_limit,
                    "coordinates": coords.description() if coords is not None else {},
                    "table_height_m": (
                        getattr(coords, "table_height_m", None)
                        if coords is not None
                        else None
                    ),
                    "reference_png": ref_png,
                },
                "state": st,
                "obs": obs,
                "status": self._read_status(),
            }
        if op == "observe":
            return {
                "ok": True,
                "obs": self._capture_obs(req.get("cams")),
                "state": self._normalize_state(),
                "status": self._read_status(),
            }
        if op == "state":
            return {
                "ok": True,
                "state": self._normalize_state(),
                "status": self._read_status(),
            }
        if op == "move_to":
            prim = self.prim
            arm = req.get("arm") or self.arms[0]
            if arm not in self.arm_map:
                arm = self.arms[0]
            ak = self.arm_map[arm]
            xyz = req.get("xyz")
            rpy = req.get("rpy")
            quat = req.get("quat_xyzw")
            if rpy is None and quat is not None:
                rpy = (
                    Rotation.from_quat(np.asarray(quat, dtype=float))
                    .as_euler("xyz")
                    .tolist()
                )
            grip = req.get("gripper")
            if self.env_name == "metaworld":
                res = prim.move_to(xyz=[float(v) for v in xyz])
            elif self.env_name == "maniskill":
                kw: dict[str, Any] = {"arm": ak}
                if xyz is not None:
                    kw["xyz"] = [float(v) for v in xyz]
                if rpy is not None and self.has_orientation:
                    kw["orientation_rpy"] = [float(v) for v in rpy]
                res = prim.move_to(**kw)
            elif self.env_name == "robodojo":
                res = prim.move_to(
                    arm=ak,
                    xyz=[float(v) for v in xyz] if xyz is not None else None,
                    orientation_rpy=(
                        [float(v) for v in rpy] if rpy is not None else None
                    ),
                )
            elif self.env_name == "robouniverse":
                res = prim.move_to(
                    xyz=[float(v) for v in xyz] if xyz is not None else None,
                    orientation_rpy=(
                        [float(v) for v in rpy] if rpy is not None else None
                    ),
                    arm=ak,
                )
            elif self.env_name == "robopaint":
                dur = req.get("duration_s")
                if dur is None:
                    cur_xyz = self._normalize_state()["arms"][arm]["xyz"]
                    dist = float(
                        np.linalg.norm(
                            np.asarray(xyz, dtype=float)
                            - np.asarray(cur_xyz, dtype=float)
                        )
                    )
                    dur = max(0.35, min(2.2, dist / 0.22))
                else:
                    dur = max(0.15, min(10.0, float(dur)))
                wp = SimpleNamespace(
                    xyz=[float(v) for v in xyz],
                    orientation_rpy=(
                        [float(v) for v in rpy] if rpy is not None else None
                    ),
                    duration_s=float(dur),
                )
                res = prim.execute_waypoints([wp])
            else:
                raise ValueError(f"unsupported env {self.env_name}")
            res_data = (
                dict(res.data)
                if hasattr(res, "data") and isinstance(res.data, dict)
                else {"raw": str(res)}
            )
            if grip is not None and self.has_gripper:
                st_now = self._read_status()
                if not st_now["ended"]:
                    res_data["gripper_result"] = self._exec_gripper(arm, float(grip))
            return {
                "ok": True,
                "result": res_data,
                "state": self._normalize_state(),
                "status": self._read_status(),
            }
        if op == "move_trajectory":
            if self.env_name != "robopaint":
                raise ValueError("move_trajectory is only supported for robopaint")
            prim = self.prim
            raw_wps = req.get("waypoints") or []
            wps = [
                SimpleNamespace(
                    xyz=[float(v) for v in wp["xyz"]],
                    orientation_rpy=(
                        [float(v) for v in wp["rpy"]]
                        if wp.get("rpy") is not None
                        else None
                    ),
                    duration_s=max(0.15, min(10.0, float(wp.get("duration_s", 0.5)))),
                )
                for wp in raw_wps
            ]
            res = prim.execute_waypoints(wps)
            res_data = (
                dict(res.data)
                if hasattr(res, "data") and isinstance(res.data, dict)
                else {"raw": str(res)}
            )
            return {
                "ok": True,
                "result": res_data,
                "state": self._normalize_state(),
                "status": self._read_status(),
            }
        if op == "set_gripper":
            arm = req.get("arm") or self.arms[0]
            if arm not in self.arm_map:
                arm = self.arms[0]
            res_data = self._exec_gripper(arm, float(req["opening"]))
            return {
                "ok": True,
                "result": res_data,
                "state": self._normalize_state(),
                "status": self._read_status(),
            }
        if op == "finalize":
            prim = self.prim
            extra: dict[str, Any] = {}
            if self.env_name == "robopaint":
                if not prim.ended:
                    submit_res = prim.submit_painting()
                    extra["submit_result"] = (
                        dict(submit_res.data) if hasattr(submit_res, "data") else {}
                    )
                extra["terminal_result"] = getattr(prim, "terminal_result", None)
                canvas_bytes = getattr(
                    getattr(self.host, "_env", None), "canvas_bytes", None
                )
                if canvas_bytes is not None:
                    extra["canvas_png"] = canvas_bytes
            elif self.env_name == "robouniverse" and hasattr(prim, "finish_now"):
                fin_res = prim.finish_now()
                extra["finish_result"] = (
                    dict(fin_res.data) if hasattr(fin_res, "data") else {}
                )
            st = self._read_status()
            return {"ok": True, "verdict": {**st, **extra}}
        if op == "close_episode":
            with contextlib.suppress(Exception):
                self.host.close()
            return {"ok": True}
        raise ValueError(f"unknown op {op!r}")

    def _exec_gripper(self, arm: str, opening: float) -> dict[str, Any]:
        prim = self.prim
        if not self.has_gripper:
            return {"status": "ok", "note": "no_gripper"}
        opening = float(max(0.0, min(1.0, opening)))
        ak = self.arm_map[arm]
        if self.env_name == "metaworld":
            res = prim.set_gripper(opening=opening)
        elif self.env_name in {"maniskill", "robouniverse"}:
            res = prim.set_gripper(opening=opening, arm=ak)
        elif self.env_name == "robodojo":
            res = prim.set_gripper(arm=ak, opening=opening)
        else:
            return {"status": "ok"}
        return (
            dict(res.data)
            if hasattr(res, "data") and isinstance(res.data, dict)
            else {"raw": str(res)}
        )

    def shutdown(self) -> None:
        """Tear down the underlying simulator session host."""
        with contextlib.suppress(Exception):
            self.host.shutdown()


def main(argv: list[str] | None = None) -> None:
    """Start the Unix-domain socket simulator bridge worker daemon."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--env",
        required=True,
        choices=["metaworld", "maniskill", "robopaint", "robodojo", "robouniverse"],
    )
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--sock", required=True)
    ap.add_argument("--assets-path", default="")
    ap.add_argument("--reward-endpoint", default="")
    ap.add_argument("--external-sim-repo", default="")
    ap.add_argument("--port-base", type=int, default=29000)
    ap.add_argument("--port-slot", type=int, default=0)
    args = ap.parse_args(argv)

    sock_path = Path(args.sock)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)

    srv = SimBridgeServer(args)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(4)
    sys.stdout.write(
        f"SIM_BRIDGE_READY env={args.env} gpu={args.gpu} sock={sock_path}\n"
    )
    sys.stdout.flush()

    stop = False

    def _sig(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    listener.settimeout(1.0)

    try:
        while not stop:
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(None)
                while not stop:
                    try:
                        req = _recv_msg(conn)
                    except (EOFError, TimeoutError, ConnectionResetError):
                        break
                    try:
                        reply = srv.handle(req)
                    except Exception as exc:
                        reply = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                    try:
                        _send_msg(conn, reply)
                    except BrokenPipeError:
                        break
    finally:
        listener.close()
        sock_path.unlink(missing_ok=True)
        srv.shutdown()


if __name__ == "__main__":
    main()
