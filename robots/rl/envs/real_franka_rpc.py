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

"""RPC and Ray-backed hardware bridges for single-arm and dual-arm real Franka RL-v2.

Bridges ``RealFrankaRLPrimitives`` and ``RealDualFrankaRLPrimitives`` onto the
battle-tested ``robots.franka.env_server`` / ``robots.dual_franka.env_server``
RPC stack (1-node or 2-node Ray ``RealWorldEnv``), supporting:
1. Connecting to an already-running ``env_server`` over HTTP/socket RPC
   (``reset_on_connect=False`` so connecting never triggers an unexpected reset);
2. Auto-spawning ``env_server`` as a child process from an existing
   ``robots/{franka,dual_franka}/config/*.yaml`` (such as ``rig.yaml``);
3. Running single-arm ``real_franka`` against a dual-arm ``dual_franka.env_server``
   via ``active_arm: "right" | "left"`` (mapping General Frame to that arm's own
   ``panda_link0`` base while holding the idle arm parked);
4. Full-resolution uncropped RGB-D snapshot caching per observation step plus
   RealSense initial depth warm-up;
5. Graceful fallback to ``rotate_delta`` + ``move_delta`` + binary ``set_gripper``
   when connected to an older ``env_server`` that lacks ``move_pose`` or
   ``set_gripper_width``.
"""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robots.dual_franka.env_client import DualFrankaEnvClient
from robots.franka.env_client import FrankaEnvClient
from robots.franka.native.waypoint_protocol import waypoint_protocol_error
from robots.rl.envs.real_franka_common import (
    FRANKA_DEFAULT_F_T_EE_RPY_RAD,
    FRANKA_DEFAULT_F_T_EE_XYZ_M,
    matrix_to_pose_xyzw,
    parse_relative_transform,
    pose_xyzw_to_matrix,
    validate_controller,
)
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client

logger = get_logger("real_franka_rpc")

ArmSide = Literal["left", "right"]


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def is_native_rig_config(raw: Mapping[str, Any]) -> bool:
    """Return True if ``raw`` is a ``robots/{franka,dual_franka}/config/*.yaml`` file."""
    return (
        "mode" not in raw
        and isinstance(raw.get("robot"), Mapping)
        and isinstance(raw.get("cameras"), Mapping)
    )


def convert_rig_yaml_to_rl_config(
    rig: Mapping[str, Any],
    *,
    rig_path: Path | None = None,
    mode_override: str | None = None,
    active_arm: ArmSide = "right",
    env_endpoint: str | None = None,
    table_height_m: float = -0.060,
) -> dict[str, Any]:
    """Convert a native ``robots/{franka,dual_franka}/config/*.yaml`` into an RL-v2 config dict."""
    robot = dict(rig.get("robot") or {})
    is_dual_rig = isinstance(robot.get("arms"), Mapping)
    mode = str(mode_override or ("dual" if is_dual_rig else "single")).strip().lower()
    if mode not in {"single", "dual"}:
        raise ValueError(f"mode must be 'single' or 'dual', got {mode!r}")

    perception = dict(rig.get("perception") or {})
    cal_map = dict(perception.get("calibration") or {})
    proj_views = dict(perception.get("projection_views") or {})
    base_frames = dict(perception.get("base_frames") or {})

    def _resolve_cal_path(p: Any) -> str | None:
        if not p:
            return None
        cand = Path(str(p)).expanduser()
        if not cand.is_absolute() and rig_path is not None:
            cand = (rig_path.parent / cand).resolve()
        return str(cand)

    hw_block: dict[str, Any] = {
        "backend": "rpc",
        "server_kind": "dual_franka" if is_dual_rig else "franka",
        "reset_on_connect": False,
    }
    if rig_path is not None:
        hw_block["robot_config"] = str(rig_path.resolve())
    if env_endpoint:
        hw_block["env_endpoint"] = str(env_endpoint)

    # Infer gripper type & closing axis defaults from rig
    if is_dual_rig:
        arms_cfg = dict(robot.get("arms") or {})
        arm_spec = dict(arms_cfg.get(active_arm) or next(iter(arms_cfg.values()), {}))
        grip_type = (
            str((arm_spec.get("gripper") or {}).get("type", "robotiq")).strip().lower()
        )
    else:
        grip_type = (
            str((robot.get("end_effector") or {}).get("type", "franka")).strip().lower()
        )

    max_jaw_mm = 80.0 if grip_type in {"franka", "franky", "franky_gripper"} else 85.0
    # On dual_franka Robotiq rigs with F_T_EE = Franka default (0.1034m, -45 deg),
    # jaws close along panda_link8 +X ([1, 0, 0]).
    robotiq_block: dict[str, Any] = {
        "gripper_mode": "continuous",
        "max_jaw_mm": max_jaw_mm,
        "f_t_ee_xyz_m": list(FRANKA_DEFAULT_F_T_EE_XYZ_M),
        "f_t_ee_rpy_rad": list(FRANKA_DEFAULT_F_T_EE_RPY_RAD),
        "closing_axis_in_flange": [1.0, 0.0, 0.0] if is_dual_rig else [0.0, 1.0, 0.0],
        "approach_axis_in_flange": [0.0, 0.0, 1.0],
        "pad_offset_open_m": (
            [0.0, 0.0, 0.1034]
            if grip_type in {"franka", "franky", "franky_gripper"}
            else [0.0, 0.0, 0.145]
        ),
        "pad_offset_closed_m": (
            [0.0, 0.0, 0.1084]
            if grip_type in {"franka", "franky", "franky_gripper"}
            else [0.0, 0.0, 0.165]
        ),
        "eye_on_hand_frame": "auto",
    }

    def _view_entry(
        view_candidates: tuple[str, ...],
        cal_candidates: tuple[str, ...],
        default_raw_key: str,
    ) -> dict[str, Any]:
        raw_key = default_raw_key
        cal_key: str | None = None
        for vc in view_candidates:
            if isinstance(proj_views.get(vc), Mapping):
                raw_key = str(proj_views[vc].get("raw_key", default_raw_key))
                cal_key = str(proj_views[vc].get("calibration_key") or "") or None
                break
        cal_path: str | None = None
        if cal_key and cal_key in cal_map:
            cal_path = _resolve_cal_path(cal_map[cal_key])
        if cal_path is None:
            for cc in cal_candidates:
                if cc in cal_map:
                    cal_path = _resolve_cal_path(cal_map[cc])
                    break
        entry: dict[str, Any] = {"raw_key": raw_key}
        if cal_path:
            entry["calibration_yaml"] = cal_path
        return entry

    if mode == "dual":
        if not is_dual_rig:
            raise ValueError(
                "Cannot build dual-arm RL config from a single-arm rig YAML"
            )
        t_rl_spec = base_frames.get("T_right_base_left_base") or {
            "xyz": [0.0, 0.575, 0.0],
            "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
        cameras_out = {
            "overview": _view_entry(
                ("d455", "base", "overview"),
                ("d455_camera", "base_camera", "overview"),
                "base_0_rgb",
            ),
            "left_wrist": _view_entry(
                ("left_wrist",),
                ("left_wrist_camera", "left_wrist"),
                "left_wrist_0_rgb",
            ),
            "right_wrist": _view_entry(
                ("right_wrist",),
                ("right_wrist_camera", "right_wrist"),
                "right_wrist_0_rgb",
            ),
        }
        return {
            "mode": "dual",
            "hardware": hw_block,
            "t_right_from_left": copy.deepcopy(t_rl_spec),
            "table_height_in_right_base_m": float(table_height_m),
            "robotiq": robotiq_block,
            "cameras": cameras_out,
            "safety": {
                "workspace_min_m": [0.18, -0.68, float(table_height_m) + 0.008],
                "workspace_max_m": [0.82, 0.68, 0.58],
                "max_step_m": 0.025,
                "max_step_rad": 0.14,
                "position_tolerance_m": 0.012,
                "rotation_tolerance_rad": 0.15,
                "opening_tolerance": 0.06,
                "max_motion_steps": 80,
                "max_force_n": 35.0,
                "max_torque_nm": 8.0,
                "confirm_before_move": True,
            },
            "inference": {
                "model_url": "http://127.0.0.1:30122/v1",
                "model_name": "Qwen3.8-27B-Stage2-Step200",
                "sam3_endpoint": "http://127.0.0.1:44879",
                "image_size": 512,
                "max_actions_per_call": 4,
                "max_parallel_read_calls": 1,
                "max_output_retries": 1,
                "include_jaw_mm": True,
                "max_turns": 100,
                "temperature": 0.6,
                "top_p": 0.90,
                "top_k": 20,
                "seed": None,
                "max_tokens": 8192,
                "context_window": 131072,
                "compaction_max_tokens": 115000,
                "keep_messages": 10,
                "keep_recent_images": 4,
                "keep_recent_thinking": 4,
                "preserve_opening_images": True,
            },
        }

    # mode == "single"
    if is_dual_rig:
        hw_block["active_arm"] = active_arm
        t_rl_spec = base_frames.get("T_right_base_left_base") or {
            "xyz": [0.0, 0.575, 0.0],
            "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
        hw_block["t_right_from_left"] = copy.deepcopy(t_rl_spec)
        t_rl_mat = parse_relative_transform(t_rl_spec)
        table_in_active = (
            float(table_height_m)
            if active_arm == "right"
            else float(table_height_m - t_rl_mat[2, 3])
        )
        wrist_view = "left_wrist" if active_arm == "left" else "right_wrist"
        wrist_cal = (
            "left_wrist_camera" if active_arm == "left" else "right_wrist_camera"
        )
        cameras_out = {
            "third_person": _view_entry(
                ("d455", "base", "overview"),
                ("d455_camera", "base_camera", "external"),
                "base_0_rgb",
            ),
            "wrist": _view_entry(
                (wrist_view,),
                (wrist_cal, wrist_view),
                f"{wrist_view}_0_rgb",
            ),
        }
    else:
        table_in_active = float(table_height_m)
        cameras_out = {
            "third_person": {
                "raw_key": "third_person",
                **(
                    {"calibration_yaml": _resolve_cal_path(cal_map["external"])}
                    if "external" in cal_map
                    else {}
                ),
            },
            "wrist": {
                "raw_key": "wrist_1",
                **(
                    {"calibration_yaml": _resolve_cal_path(cal_map["wrist"])}
                    if "wrist" in cal_map
                    else {}
                ),
            },
        }

    return {
        "mode": "single",
        "hardware": hw_block,
        "table_height_above_base_m": table_in_active,
        "robotiq": robotiq_block,
        "cameras": cameras_out,
        "safety": {
            "workspace_min_m": [0.18, -0.55, table_in_active + 0.008],
            "workspace_max_m": [0.82, 0.55, 0.58],
            "max_step_m": 0.025,
            "max_step_rad": 0.14,
            "position_tolerance_m": 0.012,
            "rotation_tolerance_rad": 0.15,
            "opening_tolerance": 0.06,
            "max_motion_steps": 80,
            "max_force_n": 35.0,
            "max_torque_nm": 8.0,
            "confirm_before_move": True,
        },
        "inference": {
            "model_url": "http://127.0.0.1:30122/v1",
            "model_name": "Qwen3.8-27B-Stage2-Step200",
            "sam3_endpoint": "http://127.0.0.1:44879",
            "image_size": 512,
            "max_actions_per_call": 4,
            "max_parallel_read_calls": 1,
            "max_output_retries": 1,
            "include_jaw_mm": True,
            "max_turns": 100,
            "temperature": 0.6,
            "top_p": 0.90,
            "top_k": 20,
            "seed": None,
            "max_tokens": 8192,
            "context_window": 131072,
            "compaction_max_tokens": 115000,
            "keep_messages": 10,
            "keep_recent_images": 4,
            "keep_recent_thinking": 4,
            "preserve_opening_images": True,
        },
    }


def resolve_rl_franka_config(
    raw_cfg: Mapping[str, Any],
    *,
    config_path: Path | None = None,
    mode_override: str | None = None,
    active_arm_override: str | None = None,
    env_endpoint_override: str | None = None,
) -> dict[str, Any]:
    """Normalize either a native ``rig.yaml`` or an RL-v2 YAML (with optional ``base_rig_yaml``)."""
    cfg = copy.deepcopy(dict(raw_cfg))
    active_arm: ArmSide = (
        "left"
        if str(
            active_arm_override
            or (cfg.get("hardware") or {}).get("active_arm")
            or "right"
        )
        .strip()
        .lower()
        == "left"
        else "right"
    )
    if is_native_rig_config(cfg):
        return convert_rig_yaml_to_rl_config(
            cfg,
            rig_path=config_path,
            mode_override=mode_override,
            active_arm=active_arm,
            env_endpoint=env_endpoint_override,
            table_height_m=float(cfg.get("table_height_m", -0.060)),
        )

    # Support inheriting IPs/calibrations/base_frames from an external rig.yaml
    hw = dict(cfg.get("hardware") or {})
    base_rig = cfg.get("base_rig_yaml") or hw.get("robot_config")
    if base_rig:
        rig_path = Path(str(base_rig)).expanduser()
        if not rig_path.is_absolute() and config_path is not None:
            rig_path = (config_path.parent / rig_path).resolve()
        if rig_path.is_file():
            rig_raw = yaml.safe_load(rig_path.read_text(encoding="utf-8"))
            if isinstance(rig_raw, Mapping) and is_native_rig_config(rig_raw):
                table_h = float(
                    cfg.get(
                        "table_height_in_right_base_m",
                        cfg.get("table_height_above_base_m", -0.060),
                    )
                )
                merged = convert_rig_yaml_to_rl_config(
                    rig_raw,
                    rig_path=rig_path,
                    mode_override=mode_override or str(cfg.get("mode", "dual")),
                    active_arm=active_arm,
                    env_endpoint=env_endpoint_override or hw.get("env_endpoint"),
                    table_height_m=table_h,
                )
                for section in (
                    "hardware",
                    "robotiq",
                    "safety",
                    "inference",
                    "cameras",
                ):
                    if isinstance(cfg.get(section), Mapping):
                        if section == "cameras":
                            for cname, cval in cfg["cameras"].items():
                                if isinstance(cval, Mapping):
                                    merged["cameras"].setdefault(cname, {}).update(cval)
                        else:
                            merged[section].update(cfg[section])
                for scalar_key in (
                    "mode",
                    "t_right_from_left",
                    "table_height_in_right_base_m",
                    "table_height_above_base_m",
                ):
                    if scalar_key in cfg:
                        merged[scalar_key] = copy.deepcopy(cfg[scalar_key])
                cfg = merged

    if mode_override:
        cfg["mode"] = str(mode_override).strip().lower()
    if active_arm_override:
        cfg.setdefault("hardware", {})["active_arm"] = active_arm
    if env_endpoint_override:
        cfg.setdefault("hardware", {})["env_endpoint"] = str(env_endpoint_override)
    return cfg


def _stop_owned_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _spawn_env_server_subprocess(
    *,
    server_kind: Literal["franka", "dual_franka"],
    robot_config: str,
    task: str,
    startup_timeout_s: float = 180.0,
) -> tuple[str, subprocess.Popen[bytes]]:
    """Spawn ``robots.{franka|dual_franka}.env_server`` on a local port and wait until ready."""
    port = _allocate_free_port()
    endpoint = f"http://127.0.0.1:{port}"
    module = (
        "robots.dual_franka.env_server"
        if server_kind == "dual_franka"
        else "robots.franka.env_server"
    )
    cmd = [
        sys.executable,
        "-m",
        module,
        "--robot-config",
        str(Path(robot_config).expanduser().resolve()),
        "--task-description",
        task,
        "--transport",
        "http",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    logger.info("Spawning %s on %s using %s", module, endpoint, robot_config)
    env = os.environ.copy()
    sdk = Path(__file__).resolve().parents[3] / "build" / "waypoint-sdk"
    if sdk.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(sdk), env.get("PYTHONPATH")])
        )
    proc = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.monotonic() + startup_timeout_s
        rpc = make_rpc_client(endpoint)
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{module} exited prematurely with code {proc.returncode}"
                )
            try:
                meta = rpc.call("env.get_env_meta", timeout_s=3.0)
                if isinstance(meta, Mapping) and meta.get("ok"):
                    return endpoint, proc
            except Exception as exc:
                last_err = exc
            time.sleep(0.5)
    except BaseException:
        _stop_owned_server(proc)
        raise
    _stop_owned_server(proc)
    raise TimeoutError(
        f"Timed out after {startup_timeout_s}s waiting for {module} at {endpoint}: {last_err}"
    )


def _depth_valid_ratio(depths: Mapping[str, Any]) -> float:
    if not depths:
        return 1.0
    ratios: list[float] = []
    for arr in depths.values():
        if arr is None or isinstance(arr, Mapping):
            continue
        d = np.asarray(arr, dtype=np.float32)
        if d.size > 0:
            ratios.append(float(np.mean(np.isfinite(d) & (d > 0.01))))
    return min(ratios) if ratios else 1.0


class RPCRealDualFrankaBackend:
    """Dual-arm RPC hardware adapter implementing the ``RealDualFrankaRLPrimitives`` env contract.

    All arm poses and external camera extrinsics returned by ``DualFrankaEnvServer``
    are already expressed in ``right_base`` (``poses_in_right_base = True``), so
    ``RealDualFrankaRLPrimitives`` maps ``right_base`` directly into the dual-arm
    mount-midpoint General Frame without applying ``T_right_from_left`` twice.
    """

    poses_in_right_base = True
    rpc_smooth_chunks = True

    def __init__(
        self,
        client: DualFrankaEnvClient,
        *,
        task: str = "",
        max_jaw_m: float = 0.085,
        owned_process: subprocess.Popen[bytes] | None = None,
        settle_s: float = 0.0,
        warmup_frames: int = 4,
    ) -> None:
        self.client = client
        self.rpc_smooth_chunks = True
        self._task = task
        self._max_jaw_m = float(max_jaw_m)
        self._proc = owned_process
        self.last_info: dict[str, Any] = {"init_state_id": 0}
        self._supports_move_pose = bool(client.meta.get("supports_move_pose", False))
        self._supports_gripper_width = bool(
            client.meta.get("supports_set_gripper_width", False)
        )
        self._cached_state: dict[str, Any] | None = None
        self._cached_snapshot: dict[str, Any] | None = None
        self._cached_cam_meta: dict[str, Any] | None = None
        self._queried_cameras_in_batch: set[str] = set()
        if settle_s > 0.0:
            time.sleep(settle_s)
        self._warmup_cameras(max_attempts=warmup_frames)

    def get_task_language(self) -> str:
        return self._task

    def invalidate_cache(self) -> None:
        self._cached_state = None
        self._cached_snapshot = None
        self._queried_cameras_in_batch.clear()

    def _warmup_cameras(self, max_attempts: int = 4) -> None:
        for attempt in range(max(1, max_attempts)):
            self.invalidate_cache()
            snap = self._ensure_snapshot()
            if (
                _depth_valid_ratio(snap["raw_depths"]) >= 0.15
                or attempt + 1 >= max_attempts
            ):
                break
            time.sleep(0.35)

    def _ensure_robot_state(self) -> dict[str, Any]:
        if self._cached_state is None:
            self._cached_state = self.client.get_robot_state()
        return self._cached_state

    def _ensure_camera_meta(self) -> dict[str, Any]:
        if self._cached_cam_meta is None:
            self._cached_cam_meta = self.client.get_camera_meta() or {}
        return self._cached_cam_meta

    def _ensure_snapshot(self) -> dict[str, Any]:
        if self._cached_snapshot is None:
            obs = self.client.get_observation()
            self._cached_state = self.client.get_robot_state()
            meta = self._ensure_camera_meta()
            raw_frames = dict(obs.get("raw_camera_frames") or {})
            raw_depths = dict(obs.get("raw_camera_depths") or {})
            # Also include any dedicated perception cameras (<alias>_images / <alias>_depths)
            for key, val in obs.items():
                if val is None or isinstance(val, Mapping):
                    continue
                if key.endswith("_images") and key not in {
                    "main_images",
                    "extra_view_images",
                    "raw_camera_images",
                }:
                    alias = key.removesuffix("_images")
                    raw_frames.setdefault(f"{alias}_rgb", np.asarray(val))
                    raw_frames.setdefault(alias, np.asarray(val))
                elif key.endswith("_depths") and key not in {
                    "main_depths",
                    "extra_view_depths",
                    "raw_camera_depths",
                }:
                    alias = key.removesuffix("_depths")
                    raw_depths.setdefault(f"{alias}_rgb", np.asarray(val))
                    raw_depths.setdefault(alias, np.asarray(val))
            cam_meta_map: dict[str, dict[str, Any]] = {}
            for k, v in meta.items():
                if isinstance(v, Mapping) and (
                    "intrinsic_K" in v or "raw_color_intrinsics" in v
                ):
                    entry = dict(v)
                    if "intrinsic_K" not in entry and isinstance(
                        entry.get("raw_color_intrinsics"), Mapping
                    ):
                        intr = entry["raw_color_intrinsics"]
                        entry["intrinsic_K"] = [
                            [intr["fx"], 0.0, intr["ppx"]],
                            [0.0, intr["fy"], intr["ppy"]],
                            [0.0, 0.0, 1.0],
                        ]
                    cam_meta_map[str(k)] = entry
            self._cached_snapshot = {
                "raw_frames": raw_frames,
                "raw_depths": raw_depths,
                "camera_meta": cam_meta_map,
            }
            self._queried_cameras_in_batch.clear()
        return self._cached_snapshot

    def get_raw_camera_snapshot(
        self, requested_key: str | None = None
    ) -> dict[str, Any]:
        if (
            requested_key is not None
            and requested_key in self._queried_cameras_in_batch
        ):
            self.invalidate_cache()
        snap = self._ensure_snapshot()
        if requested_key is not None:
            self._queried_cameras_in_batch.add(requested_key)
        return snap

    def _arm_dict(self, arm: ArmSide) -> dict[str, Any]:
        st = self._ensure_robot_state()
        return dict(st.get(f"{arm}_arm") or {})

    def get_arm_states(self) -> dict[str, dict[str, Any]]:
        return {"left": self._arm_dict("left"), "right": self._arm_dict("right")}

    def get_arm_tcp_pose(self, arm: ArmSide) -> np.ndarray:
        arm_st = self._arm_dict(arm)
        pose = np.asarray(arm_st["tcp_pose"], dtype=np.float64).reshape(7)
        return pose

    def get_arm_raw_local_tcp_pose(self, arm: ArmSide) -> np.ndarray:
        arm_st = self._arm_dict(arm)
        raw = arm_st.get("raw_tcp_pose", arm_st.get("tcp_pose"))
        return np.asarray(raw, dtype=np.float64).reshape(7)

    def get_arm_gripper_feedback(self, arm: ArmSide) -> dict[str, Any] | None:
        """Return the measured hand status from the same sample as the opening."""
        return self._arm_dict(arm).get("gripper_feedback")

    def get_arm_gripper_position(self, arm: ArmSide) -> float:
        arm_st = self._arm_dict(arm)
        feedback = arm_st.get("gripper_feedback")
        if feedback is not None and (
            not feedback.get("ok") or arm_st.get("gripper_position") is None
        ):
            raise RuntimeError(
                feedback.get("error") or f"Missing {arm} gripper feedback"
            )
        pos_m = arm_st.get("gripper_position")
        max_w = float(arm_st.get("gripper_max_width") or self._max_jaw_m or 0.085)
        if pos_m is not None:
            return float(np.clip(float(pos_m) / max(max_w, 1e-4), 0.0, 1.0))
        return 1.0 if bool(arm_st.get("gripper_open", True)) else 0.0

    def get_arm_joint_positions(self, arm: ArmSide) -> np.ndarray | None:
        arm_st = self._arm_dict(arm)
        q = arm_st.get("arm_joint_position")
        if q is None:
            return None
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
        return arr if arr.size >= 7 else None

    def move_native_pose(
        self, request: dict[str, Any], *, arm: ArmSide
    ) -> dict[str, Any]:
        try:
            return self.client.move_native_pose(arm, request)
        finally:
            self.invalidate_cache()

    def move_arm_pose(
        self,
        arm: ArmSide,
        pose_xyzw_right_base: np.ndarray,
        *,
        pos_tolerance_m: float | None = None,
        rot_tolerance_rad: float | None = None,
        timeout_s: float | None = None,
    ) -> None:
        target = np.asarray(pose_xyzw_right_base, dtype=np.float64).reshape(7)
        if self._supports_move_pose:
            res = self.client.move_pose(
                arm,
                target.astype(np.float32),
                pos_tolerance_m=pos_tolerance_m,
                rot_tolerance_rad=rot_tolerance_rad,
                timeout_s=timeout_s,
            )
            self.invalidate_cache()
            if isinstance(res.get("robot_state"), dict):
                self._cached_state = res["robot_state"]
            return

        # Compatible fallback for unmodified DualFrankaEnvServer:
        # 1) Align orientation around O_T_EE via rotate_delta (holds position);
        # 2) Translate O_T_EE in right_base via move_delta.
        cur = self.get_arm_tcp_pose(arm)
        cur_rot = Rotation.from_quat(cur[3:7])
        tgt_rot = Rotation.from_quat(target[3:7])
        rot_err = float((tgt_rot * cur_rot.inv()).magnitude())
        if rot_err > 0.015:
            delta_rpy = (tgt_rot * cur_rot.inv()).as_euler("xyz")
            self.client.rotate_delta(arm, delta_rpy.astype(np.float32))
            self.invalidate_cache()
            cur = self.get_arm_tcp_pose(arm)
        delta_xyz = target[:3] - cur[:3]
        if float(np.linalg.norm(delta_xyz)) > 0.0015:
            self.client.move_delta(arm, delta_xyz.astype(np.float32))
        self.invalidate_cache()

    def set_arm_gripper(self, arm: ArmSide, *, open: bool) -> None:
        res = self.client.set_gripper(arm, open=bool(open))
        self.invalidate_cache()
        if isinstance(res.get("robot_state"), dict):
            self._cached_state = res["robot_state"]

    def set_arm_gripper_width(self, arm: ArmSide, opening: float) -> None:
        op = float(np.clip(opening, 0.0, 1.0))
        if self._supports_gripper_width and 0.04 < op < 0.96:
            arm_st = self._arm_dict(arm)
            max_w = float(arm_st.get("gripper_max_width") or self._max_jaw_m or 0.085)
            res = self.client.set_gripper_width(arm, width_m=op * max_w)
            self.invalidate_cache()
            if isinstance(res.get("robot_state"), dict):
                self._cached_state = res["robot_state"]
            return
        self.set_arm_gripper(arm, open=(op >= 0.5))

    def close(self) -> None:
        _stop_owned_server(self._proc)
        self._proc = None


class RPCRealSingleArmOnDualBackend:
    """Expose one arm of ``DualFrankaEnvServer`` as a single-arm ``panda_link0`` Franka env.

    When ``active_arm == "right"``, ``panda_link0`` is ``right_base``.
    When ``active_arm == "left"``, ``panda_link0`` is ``left_base`` (transforming
    shared ``right_base`` overview extrinsics and target poses via ``T_right_from_left``),
    while keeping the other arm completely uncommanded and stationary.
    """

    def __init__(
        self,
        dual_backend: RPCRealDualFrankaBackend,
        *,
        active_arm: ArmSide = "right",
        t_right_from_left: np.ndarray | None = None,
    ) -> None:
        self._dual = dual_backend
        self.rpc_smooth_chunks = True
        self.active_arm: ArmSide = active_arm
        self.t_right_from_left = (
            np.eye(4, dtype=np.float64)
            if t_right_from_left is None
            else np.asarray(t_right_from_left, dtype=np.float64)
        )
        self.t_left_from_right = np.linalg.inv(self.t_right_from_left)
        self.last_info = dual_backend.last_info

    @property
    def base_from_right_base(self) -> np.ndarray:
        """4x4 transform mapping ``right_base`` coordinates into active ``panda_link0``."""
        if self.active_arm == "left":
            return self.t_left_from_right
        return np.eye(4, dtype=np.float64)

    @property
    def right_base_from_base(self) -> np.ndarray:
        """4x4 transform mapping active ``panda_link0`` coordinates into ``right_base``."""
        if self.active_arm == "left":
            return self.t_right_from_left
        return np.eye(4, dtype=np.float64)

    def get_task_language(self) -> str:
        return self._dual.get_task_language()

    def invalidate_cache(self) -> None:
        self._dual.invalidate_cache()

    def get_tcp_pose(self) -> np.ndarray:
        if self.active_arm == "left":
            return self._dual.get_arm_raw_local_tcp_pose("left")
        return self._dual.get_arm_tcp_pose("right")

    def get_gripper_position(self) -> float:
        return self._dual.get_arm_gripper_position(self.active_arm)

    def get_gripper_feedback(self) -> dict[str, Any] | None:
        """Expose the selected 2F-85 measurement during single-arm evaluation."""
        return self._dual.get_arm_gripper_feedback(self.active_arm)

    def get_gripper_open(self) -> bool:
        return self.get_gripper_position() >= 0.5

    def get_joint_positions(self) -> np.ndarray | None:
        return self._dual.get_arm_joint_positions(self.active_arm)

    def get_wrench(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        arm_st = self._dual.get_arm_states().get(self.active_arm, {})
        f = arm_st.get("tcp_force")
        t = arm_st.get("tcp_torque")
        return (
            None if f is None else np.asarray(f, dtype=np.float64),
            None if t is None else np.asarray(t, dtype=np.float64),
        )

    def move_native_pose(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send local pad coordinates directly to the selected arm owner."""
        return self._dual.move_native_pose(request, arm=self.active_arm)

    def move_to_pose(
        self,
        pose_xyzw_in_active_base: np.ndarray,
        *,
        pos_tolerance_m: float | None = None,
        rot_tolerance_rad: float | None = None,
        timeout_s: float | None = None,
    ) -> None:
        local_mat = pose_xyzw_to_matrix(pose_xyzw_in_active_base)
        right_base_mat = self.right_base_from_base @ local_mat
        self._dual.move_arm_pose(
            self.active_arm,
            matrix_to_pose_xyzw(right_base_mat).astype(np.float32),
            pos_tolerance_m=pos_tolerance_m,
            rot_tolerance_rad=rot_tolerance_rad,
            timeout_s=timeout_s,
        )

    def set_gripper(self, *, open: bool) -> None:
        self._dual.set_arm_gripper(self.active_arm, open=open)

    def set_gripper_width(self, opening: float) -> None:
        self._dual.set_arm_gripper_width(self.active_arm, opening)

    def get_live_camera_observation(
        self, requested_key: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        snap = self._dual.get_raw_camera_snapshot(requested_key=requested_key)
        return snap["raw_frames"], snap["raw_depths"]

    def get_camera_metadata(self) -> dict[str, dict[str, Any]]:
        snap = self._dual._ensure_snapshot()
        return snap["camera_meta"]

    def close(self) -> None:
        self._dual.close()


class RPCRealSingleFrankaBackend:
    """Single-arm RPC hardware adapter backed by ``robots.franka.env_server``."""

    def __init__(
        self,
        client: FrankaEnvClient,
        *,
        task: str = "",
        max_jaw_m: float = 0.080,
        owned_process: subprocess.Popen[bytes] | None = None,
        settle_s: float = 0.0,
        warmup_frames: int = 4,
    ) -> None:
        self.client = client
        self.rpc_smooth_chunks = True
        self._task = task
        self._max_jaw_m = float(max_jaw_m)
        self._proc = owned_process
        self.last_info: dict[str, Any] = {"init_state_id": 0}
        self._supports_move_pose = bool(client.meta.get("supports_move_pose", False))
        self._supports_gripper_width = bool(
            client.meta.get("supports_set_gripper_width", False)
        )
        self._cached_state: dict[str, Any] | None = None
        self._cached_obs: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = (
            None
        )
        self._cached_meta: dict[str, dict[str, Any]] | None = None
        self._queried_cameras_in_batch: set[str] = set()
        if settle_s > 0.0:
            time.sleep(settle_s)
        for attempt in range(max(1, warmup_frames)):
            self.invalidate_cache()
            _, depths = self.get_live_camera_observation()
            if _depth_valid_ratio(depths) >= 0.15 or attempt + 1 >= warmup_frames:
                break
            time.sleep(0.35)

    def get_task_language(self) -> str:
        return self._task

    def invalidate_cache(self) -> None:
        self._cached_state = None
        self._cached_obs = None
        self._queried_cameras_in_batch.clear()

    def _ensure_state(self) -> dict[str, Any]:
        if self._cached_state is None:
            self._cached_state = self.client.get_robot_state()
        return self._cached_state

    def _raw_base_state(self) -> dict[str, Any]:
        st = self._ensure_state()
        raw = st.get("raw_base_state")
        return dict(raw) if isinstance(raw, Mapping) else {}

    def get_tcp_pose(self) -> np.ndarray:
        raw = self._raw_base_state()
        return np.asarray(raw["tcp_pose"], dtype=np.float64).reshape(7)

    def get_gripper_position(self) -> float:
        st = self._ensure_state()
        raw = self._raw_base_state()
        pos_m = st.get("gripper_position", raw.get("gripper_position"))
        max_w = float(st.get("gripper_max_width") or self._max_jaw_m or 0.080)
        if pos_m is not None:
            return float(np.clip(float(pos_m) / max(max_w, 1e-4), 0.0, 1.0))
        is_open = st.get("gripper_open", raw.get("gripper_open", True))
        return 1.0 if bool(is_open) else 0.0

    def get_gripper_open(self) -> bool:
        return self.get_gripper_position() >= 0.5

    def get_joint_positions(self) -> np.ndarray | None:
        raw = self._raw_base_state()
        q = raw.get("arm_joint_position")
        if q is None:
            return None
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
        return arr if arr.size >= 7 else None

    def get_wrench(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        raw = self._raw_base_state()
        f = raw.get("tcp_force")
        t = raw.get("tcp_torque")
        return (
            None if f is None else np.asarray(f, dtype=np.float64),
            None if t is None else np.asarray(t, dtype=np.float64),
        )

    def move_native_pose(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send a pad target in the standalone arm's local base."""
        try:
            return self.client.move_native_pose(request)
        finally:
            self.invalidate_cache()

    def move_to_pose(
        self,
        pose_xyzw: np.ndarray,
        *,
        pos_tolerance_m: float | None = None,
        rot_tolerance_rad: float | None = None,
        timeout_s: float | None = None,
    ) -> None:
        target = np.asarray(pose_xyzw, dtype=np.float64).reshape(7)
        if self._supports_move_pose:
            res = self.client.move_pose(
                target.astype(np.float32),
                pos_tolerance_m=pos_tolerance_m,
                rot_tolerance_rad=rot_tolerance_rad,
                timeout_s=timeout_s,
            )
            self.invalidate_cache()
            if isinstance(res.get("robot_state"), dict):
                self._cached_state = res["robot_state"]
            return
        cur = self.get_tcp_pose()
        cur_rot = Rotation.from_quat(cur[3:7])
        tgt_rot = Rotation.from_quat(target[3:7])
        if float((tgt_rot * cur_rot.inv()).magnitude()) > 0.015:
            delta_rpy = (tgt_rot * cur_rot.inv()).as_euler("xyz")
            self.client.rotate_delta(delta_rpy.astype(np.float32))
            self.invalidate_cache()
            cur = self.get_tcp_pose()
        delta_xyz = target[:3] - cur[:3]
        if float(np.linalg.norm(delta_xyz)) > 0.0015:
            self.client.move_delta(delta_xyz.astype(np.float32))
        self.invalidate_cache()

    def set_gripper(self, *, open: bool) -> None:
        res = self.client.set_gripper(open=bool(open))
        self.invalidate_cache()
        if isinstance(res.get("robot_state"), dict):
            self._cached_state = res["robot_state"]

    def set_gripper_width(self, opening: float) -> None:
        op = float(np.clip(opening, 0.0, 1.0))
        if self._supports_gripper_width and 0.04 < op < 0.96:
            st = self._ensure_state()
            max_w = float(st.get("gripper_max_width") or self._max_jaw_m or 0.080)
            res = self.client.set_gripper_width(width_m=op * max_w)
            self.invalidate_cache()
            if isinstance(res.get("robot_state"), dict):
                self._cached_state = res["robot_state"]
            return
        self.set_gripper(open=(op >= 0.5))

    def get_live_camera_observation(
        self, requested_key: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if (
            requested_key is not None
            and requested_key in self._queried_cameras_in_batch
        ):
            self.invalidate_cache()
        if self._cached_obs is None:
            obs = self.client.get_observation()
            self._cached_state = self.client.get_robot_state()
            meta = self.client.get_camera_meta() or {}
            raw_frames = dict(obs.get("raw_camera_frames") or {})
            raw_depths = dict(obs.get("raw_camera_depths") or {})
            if raw_frames and isinstance(meta.get("raw_cameras"), Mapping):
                self._cached_meta = {
                    str(k): dict(v) for k, v in meta["raw_cameras"].items()
                }
                self._cached_obs = (
                    {str(k): np.asarray(v) for k, v in raw_frames.items()},
                    {str(k): np.asarray(v) for k, v in raw_depths.items()},
                )
            else:
                # Fallback to cropped observation keys on older FrankaEnvServer
                obs_map = dict(meta.get("observation_camera_map") or {})
                cams = dict(meta.get("cameras") or {})
                frames_out: dict[str, np.ndarray] = {}
                depths_out: dict[str, np.ndarray] = {}
                if "main" in obs_map and "main_images" in obs:
                    mname = str(obs_map["main"])
                    frames_out[mname] = np.asarray(obs["main_images"])
                    if "main_depths" in obs:
                        depths_out[mname] = np.asarray(obs["main_depths"])
                extras_img = obs.get("extra_view_images")
                extras_dep = obs.get("extra_view_depths")
                idx = 0
                while f"extra_{idx}" in obs_map:
                    ename = str(obs_map[f"extra_{idx}"])
                    if extras_img is not None and idx < len(extras_img):
                        frames_out[ename] = np.asarray(extras_img[idx])
                    if extras_dep is not None and idx < len(extras_dep):
                        depths_out[ename] = np.asarray(extras_dep[idx])
                    idx += 1
                self._cached_meta = {str(k): dict(v) for k, v in cams.items()}
                self._cached_obs = (frames_out, depths_out)
            self._queried_cameras_in_batch.clear()
        if requested_key is not None:
            self._queried_cameras_in_batch.add(requested_key)
        return self._cached_obs

    def get_camera_metadata(self) -> dict[str, dict[str, Any]]:
        if self._cached_meta is None:
            self.get_live_camera_observation()
        return self._cached_meta or {}

    def close(self) -> None:
        _stop_owned_server(self._proc)
        self._proc = None


def build_rpc_franka_backend(
    cfg: Mapping[str, Any], *, task: str
) -> (
    RPCRealDualFrankaBackend
    | RPCRealSingleArmOnDualBackend
    | RPCRealSingleFrankaBackend
):
    """Connect to or spawn the Franka/Dual-Franka RPC server and return the matching RL backend."""
    mode = str(cfg.get("mode", "single")).strip().lower()
    hw = dict(cfg.get("hardware") or {})
    validate_controller(hw.get("controller", "impedance"))
    robotiq_raw = dict(cfg.get("robotiq") or {})
    max_jaw_m = float(robotiq_raw.get("max_jaw_mm", 85.0)) / 1000.0
    endpoint = hw.get("env_endpoint")
    robot_config = hw.get("robot_config") or cfg.get("base_rig_yaml")
    reset_on_connect = bool(hw.get("reset_on_connect", False))
    settle_s = float(hw.get("settle_s", 0.0) or 0.0)
    warmup_frames = int(hw.get("warmup_frames", 4))

    server_kind = str(hw.get("server_kind") or "").strip().lower()
    if not server_kind:
        if mode == "dual" or hw.get("active_arm") or hw.get("left_robot_ip"):
            server_kind = "dual_franka"
        elif robot_config and Path(str(robot_config)).expanduser().is_file():
            raw_rc = yaml.safe_load(
                Path(str(robot_config)).expanduser().read_text(encoding="utf-8")
            )
            is_dual = isinstance((raw_rc or {}).get("robot", {}).get("arms"), Mapping)
            server_kind = "dual_franka" if is_dual else "franka"
        else:
            server_kind = "franka"

    owned_proc: subprocess.Popen[bytes] | None = None
    if not endpoint:
        if not robot_config:
            raise ValueError(
                "Real Franka hardware block requires either 'hardware.env_endpoint' "
                "(e.g. 'http://127.0.0.1:18081') or 'hardware.robot_config' "
                "(path to robots/{franka,dual_franka}/config/*.yaml)."
            )
        endpoint, owned_proc = _spawn_env_server_subprocess(
            server_kind=server_kind,  # type: ignore[arg-type]
            robot_config=str(robot_config),
            task=task,
            startup_timeout_s=float(hw.get("startup_timeout_s", 180.0)),
        )

    try:
        rpc_client = make_rpc_client(str(endpoint))
        # Auto-detect whether the remote RPC server is dual-arm or single-arm from get_env_meta
        meta = rpc_client.call("env.get_env_meta", timeout_s=10.0)
        is_dual_server = (
            meta.get("arms") == ["left", "right"]
            if "arms" in meta
            else server_kind == "dual_franka"
        )

        if hw.get("controller") == "waypoint" and (
            error := waypoint_protocol_error(
                meta, "dual" if mode == "dual" else hw.get("active_arm", "right")
            )
        ):
            raise RuntimeError(error)

        if is_dual_server:
            dual_client = DualFrankaEnvClient(
                rpc_client, reset_on_connect=reset_on_connect
            )
            dual_backend = RPCRealDualFrankaBackend(
                dual_client,
                task=task,
                max_jaw_m=max_jaw_m,
                owned_process=owned_proc,
                settle_s=settle_s,
                warmup_frames=warmup_frames,
            )
            if mode == "dual":
                return dual_backend
            active_arm: ArmSide = (
                "left"
                if str(hw.get("active_arm", "right")).strip().lower() == "left"
                else "right"
            )
            t_rl_spec = hw.get("t_right_from_left") or cfg.get("t_right_from_left")
            t_rl = (
                parse_relative_transform(t_rl_spec)
                if t_rl_spec is not None
                else np.eye(4, dtype=np.float64)
            )
            return RPCRealSingleArmOnDualBackend(
                dual_backend, active_arm=active_arm, t_right_from_left=t_rl
            )

        if mode == "dual":
            raise RuntimeError(
                f"Config mode='dual' cannot run against a single-arm Franka RPC server ({endpoint})."
            )
        single_client = FrankaEnvClient(rpc_client, reset_on_connect=reset_on_connect)
        return RPCRealSingleFrankaBackend(
            single_client,
            task=task,
            max_jaw_m=max_jaw_m,
            owned_process=owned_proc,
            settle_s=settle_s,
            warmup_frames=warmup_frames,
        )
    except BaseException:
        _stop_owned_server(owned_proc)
        raise
