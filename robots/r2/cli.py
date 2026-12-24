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

"""Unified real-R2 Rubik's cube CLI: recovery, calibration, atomic eval, and full solve.

All real-robot operations share ONE script and differ only by ``--stage``
(or its alias ``--action``) and configuration flags, listening directly to the
live ROS 2 ``/robot_description`` topic by default.

Stages:
  * ``recover``       : Re-enable drive power, clear faults, enable all 21 body
                        EtherCAT slaves, and restore ServoJ (zero arm motion by default).
  * ``check``         : Read-only TCP / FK / start-pose diagnostic table.
  * ``gripper``       : Sweep gripper opening ``1.00 -> 0.00`` to calibrate ``--hold-opening``.
  * ``start``         : Two-stage collision-free move to start pose (arms open, no closing).
  * ``handoff``       : Move to start -> human places cube -> grip (auto-retry on miss) -> sense.
  * ``vision_static`` : Multi-camera RGB-D + FoundationPose static stability evaluation.
  * ``recenter``      : Visual closed-loop pad-slip recentering evaluation.
  * ``twist_top``     : Top layer ``U`` 90-deg twist evaluation.
  * ``twist_side``    : Outer side layer ``R``/``L`` 90-deg twist evaluation.
  * ``switch_holder`` : Dual-arm in-place handoff evaluation.
  * ``reorient_y``    : Whole-cube 90-deg ``+Y`` reorient + handoff evaluation.
  * ``reorient_x``    : Whole-cube 90-deg ``±X`` reorient + handoff evaluation.
  * ``pickup``        : Four-stage autonomous tabletop visual pickup.
  * ``solve``         : Full scramble + LLM/inverse planning + DP compilation + closed-loop solve.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import datetime as dt
import json
import math
import os
import signal
import sys
import time
import types
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from scipy.spatial.transform import Rotation

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

from robots.r2.cube import (  # noqa: E402
    R2CubeFault,
    R2CubeReal,
    R2CubeRealConfig,
)
from robots.r2.cube_state import (  # noqa: E402
    CubeState,
    invert_moves,
    parse_moves,
)
from robots.r2.llm_planner import (  # noqa: E402
    CloudLLMConfig,
    LLMCubePlanner,
    PlanResult,
    resolve_chat_completions_url,
)
from robots.r2.move_compiler import MoveToArmCompiler  # noqa: E402
from robots.r2.vision import (  # noqa: E402
    DEFAULT_FOUNDATIONPOSE_DIR,
    R2VisionConfig,
)

ALL_STAGES: tuple[str, ...] = (
    "recover",
    "check",
    "gripper",
    "start",
    "handoff",
    "vision_static",
    "recenter",
    "twist_top",
    "twist_side",
    "switch_holder",
    "reorient_y",
    "reorient_x",
    "pickup",
    "solve",
)

ATOMIC_ACTIONS: tuple[str, ...] = (
    "handoff",
    "vision_static",
    "recenter",
    "twist_top",
    "twist_side",
    "switch_holder",
    "reorient_y",
    "reorient_x",
)

_STAGE_ALIASES: dict[str, str] = {
    "full": "solve",
    "vision-check": "vision_static",
    "vision_check": "vision_static",
    "twist-top": "twist_top",
    "twist-side": "twist_side",
    "switch": "switch_holder",
    "switch-holder": "switch_holder",
    "reorient": "reorient_y",
    "reorient-y": "reorient_y",
    "reorient-x": "reorient_x",
    "grip": "handoff",
}

_MODE_NAMES = {0: "AUTO", 1: "REMOTE", 2: "SERVOJ", 4: "MANUAL_DRAG"}


def _r2_ros2_typesupport_ready() -> bool:
    """Return True when rframe and r2_motion_msgs C typesupport load cleanly."""
    try:
        import rframe  # noqa: F401
        from r2_motion_msgs.msg import TCP

        TCP.__import_type_support__()
        return True
    except Exception:
        return False


def _ensure_r2_ros2_runtime(
    argv: Optional[list[str]] = None,
    *,
    entry_script: Optional[str] = None,
) -> None:
    """Auto-source ROS 2 Humble + /opt/robby/r-types and re-exec once if needed."""
    if os.environ.get("_RPENT_R2_BOOTSTRAPPED") == "1":
        return
    args_list = list(sys.argv[1:] if argv is None else argv)
    offline_only = any(
        flag in ("-h", "--help", "--dry-run", "--list-tools", "--tool-schema")
        for flag in args_list
    )
    if offline_only or _r2_ros2_typesupport_ready():
        return
    if not (
        os.path.isfile("/opt/robby/r-types/setup.bash")
        or os.path.isfile("/opt/ros/humble/setup.bash")
    ):
        return
    venv_r2_py = os.path.join(_REPO_ROOT, ".venv-r2", "bin", "python")
    py_bin = (
        sys.executable
        if sys.version_info[:2] == (3, 10) or not os.path.isfile(venv_r2_py)
        else venv_r2_py
    )
    target_script = entry_script or str(Path(__file__).resolve())
    bootstrap = (
        "set +u\n"
        "[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash\n"
        "for f in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do\n"
        '    [ -f "$f" ] && source "$f"\n'
        "done\n"
        'export LD_LIBRARY_PATH="/opt/boost_py310/lib:/opt/py310/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"\n'
        'VENV_SP="$(PYTHONPATH="" "$1" -c \'import os, sys; print(os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages"))\')"\n'
        'CLEAN_PP="$(PYTHONPATH="${PYTHONPATH:-}" "$1" -S -c \'import os; parts = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p and p != "/opt/py310/lib/python3.10/site-packages"]; print(":".join(parts))\')"\n'
        "unset PYTHONNOUSERSITE RMW_IMPLEMENTATION ROS_DOMAIN_ID\n"
        'export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/robbyant/dynamic_participant.xml}"\n'
        f'export PYTHONPATH="{_REPO_ROOT}:${{VENV_SP}}${{CLEAN_PP:+:${{CLEAN_PP}}}}:/opt/py310/lib/python3.10/site-packages"\n'
        "export _RPENT_R2_BOOTSTRAPPED=1\n"
        'exec "$1" "$2" "${@:3}"\n'
    )
    os.execvp(
        "bash",
        [
            "bash",
            "-c",
            bootstrap,
            "r2_ros2_bootstrap",
            py_bin,
            target_script,
            *args_list,
        ],
    )


def normalize_stage(raw: str) -> str:
    """Normalize hyphens/aliases onto one canonical stage name in :data:`ALL_STAGES`."""
    key = raw.strip().lower()
    key = _STAGE_ALIASES.get(key, key.replace("-", "_"))
    key = _STAGE_ALIASES.get(key, key)
    if key not in ALL_STAGES:
        raise argparse.ArgumentTypeError(
            f"Unsupported stage {raw!r}; choose from {', '.join(ALL_STAGES)}."
        )
    return key


# ---------------------------------------------------------------------------
# Media & report helpers
# ---------------------------------------------------------------------------


def _save_image(frame: np.ndarray, path: Path) -> str:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    return str(path)


def _save_video(frames: list[np.ndarray], path: Path, fps: int = 4) -> Optional[str]:
    if not frames:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps)
    except ImportError:
        import cv2

        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
    return str(path)


def _pose_dict(pos: np.ndarray, rot: np.ndarray) -> dict[str, Any]:
    rpy = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return {
        "pos_m": [round(float(v), 5) for v in np.asarray(pos).reshape(3)],
        "rpy_deg": [round(float(v), 2) for v in rpy],
    }


def _pose_delta(
    pos0: np.ndarray, rot0: np.ndarray, pos1: np.ndarray, rot1: np.ndarray
) -> dict[str, float]:
    d_pos_mm = float(np.linalg.norm(pos1 - pos0) * 1000.0)
    d_rot_deg = math.degrees(
        float(np.linalg.norm(Rotation.from_matrix(rot1 @ rot0.T).as_rotvec()))
    )
    return {
        "delta_pos_mm": round(d_pos_mm, 3),
        "delta_rot_deg": round(d_rot_deg, 3),
    }


def _snapshot_hud(vision: Any, out_path: Path) -> Optional[str]:
    if vision is None:
        return None
    try:
        hud = vision.render_multiview_hud(use_cached=True, panel_size=(640, 480))
        return _save_image(hud, out_path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Stage: recover (direct ROS 2 service client; works even when drives are off)
# ---------------------------------------------------------------------------


class _R2RecoveryClient:
    """Direct rclpy service client that never blocks on /robotic/joint_states."""

    def __init__(self) -> None:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self._node = rclpy.create_node(f"r2_fault_recovery_{os.getpid()}")
        self._clients: dict[str, tuple[Any, Any]] = {}
        self._latest_js: Any = None
        self._latest_sys: Any = None
        self._latest_diag: Any = None

        qos_be = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for topic, mod, cls_name, attr in (
            ("/robotic/joint_states", "sensor_msgs.msg", "JointState", "_latest_js"),
            ("/system_state", "state_machine_msgs.msg", "SystemState", "_latest_sys"),
            ("/diagnostic", "rdiagnostic_msgs.msg", "HealthState", "_latest_diag"),
        ):
            try:
                msg_cls = getattr(import_module(mod), cls_name)
                self._node.create_subscription(
                    msg_cls,
                    topic,
                    lambda msg, a=attr: setattr(self, a, msg),
                    qos_be,
                )
            except Exception:
                pass

        for mod, cls_name, srv_name in (
            ("r2_motion_msgs.srv", "GetSystemState", "/robotic/get_system_state_cmd"),
            ("r2_motion_msgs.srv", "SwitchMode", "/robotic/switch_mode_cmd"),
            ("std_srvs.srv", "Trigger", "/robotic/release_stop"),
            ("r2_motion_msgs.srv", "SetAxisEnable", "/robotic/set_axis_enable_cmd"),
            ("r2_motion_msgs.srv", "SetGripperParam", "/robotic/set_gripper_param_cmd"),
            ("rdiagnostic_msgs.srv", "ClearFaults", "/clear_faults"),
            ("system_msgs.srv", "PowerCtrl", "/power_ctrl"),
            ("r2_sensor_msgs.srv", "SetLEDMode", "/head/set_led_mode"),
            ("r2_sensor_msgs.srv", "SetLEDColor", "/head/set_led_color"),
        ):
            try:
                srv_cls = getattr(import_module(mod), cls_name)
                self._clients[srv_name] = (
                    self._node.create_client(srv_cls, srv_name),
                    srv_cls,
                )
            except Exception:
                pass

    def spin_brief(self, seconds: float = 0.8) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._rclpy.spin_once(self._node, timeout_sec=0.05)

    def call(
        self,
        service_name: str,
        fill: Optional[Callable[[Any], None]] = None,
        timeout: float = 5.0,
    ) -> Any:
        entry = self._clients.get(service_name)
        if entry is None:
            print(f"  [SKIP] 服务不可用或缺少消息类型: {service_name}", flush=True)
            return None
        client, srv_cls = entry
        if not client.wait_for_service(timeout_sec=min(timeout, 5.0)):
            print(f"  [WARN] 等待服务超时: {service_name}", flush=True)
            return None
        req = getattr(srv_cls, "Request", srv_cls)()
        if fill is not None:
            fill(req)
        future = client.call_async(req)
        self._rclpy.spin_until_future_complete(self._node, future, timeout_sec=timeout)
        return future.result() if future.done() else None

    def snapshot(self, tag: str) -> dict[str, Any]:
        from robots.r2.hardware.r2 import (
            R2_ERROR_CODES,
            R2_LEFT_ARM_JOINTS,
            R2_NECK_JOINTS,
            R2_RIGHT_ARM_JOINTS,
            R2_STATUS_CODES,
            R2_SYSTEM_STATE_EMERGENCY_STOP,
            R2_WAIST_JOINTS,
        )

        self.spin_brief(0.6)
        resp = self.call("/robotic/get_system_state_cmd", timeout=2.5)
        sys_state = int(getattr(resp, "state", -1)) if resp is not None else -1
        sys_msg = (
            str(getattr(resp, "message", "")) if resp is not None else "NO_RESPONSE"
        )
        run_mode = int(getattr(resp, "run_mode", -1)) if resp is not None else -1
        err_obj = getattr(resp, "error_code", None) if resp is not None else None
        err_code = (
            int(getattr(err_obj, "error_code", 0) or 0) if err_obj is not None else -1
        )
        err_msg = str(getattr(err_obj, "message", "")) if err_obj is not None else ""
        main_state = (
            int(getattr(self._latest_sys, "current_main_state", -1))
            if self._latest_sys is not None
            else None
        )
        motion_faults: list[str] = []
        if self._latest_diag is not None:
            for e in list(getattr(self._latest_diag, "errors", []) or []):
                sev = int(getattr(e, "severity_level", 0))
                code_str = str(getattr(e, "code_str", ""))
                if sev >= 4 and code_str.startswith(("M.", "EC", "C.MC")):
                    motion_faults.append(
                        f"{code_str} (sev={sev}): {getattr(e, 'message', '')}"
                    )

        is_estop = main_state == R2_SYSTEM_STATE_EMERGENCY_STOP or (
            sys_state == 4 and err_code == 401
        )
        # GetSystemState retains historical cleared codes when state != 4;
        # treat error_code as an active fault only when state == 4 (and not a status code).
        active_rpc_fault = sys_state == 4 and err_code not in R2_STATUS_CODES
        healthy = (
            resp is not None
            and sys_state >= 0
            and sys_state != 4
            and not active_rpc_fault
            and not is_estop
            and not motion_faults
        )
        mode_name = _MODE_NAMES.get(run_mode, str(run_mode))
        err_desc = R2_ERROR_CODES.get(err_code, "")
        print(
            f"\n[{tag}] healthy={healthy} state={sys_state}({sys_msg}) "
            f"run_mode={run_mode}({mode_name}) main_state={main_state} "
            f"error_code={err_code}({err_desc or err_msg})",
            flush=True,
        )
        if motion_faults:
            for mf in motion_faults[:6]:
                print(f"  fault: {mf}", flush=True)
        if self._latest_js is not None:
            jmap = dict(zip(self._latest_js.name, self._latest_js.position))
            la = [round(float(jmap.get(n, 0.0)), 3) for n in R2_LEFT_ARM_JOINTS]
            ra = [round(float(jmap.get(n, 0.0)), 3) for n in R2_RIGHT_ARM_JOINTS]
            wa = [round(float(jmap.get(n, 0.0)), 3) for n in R2_WAIST_JOINTS]
            nk = [round(float(jmap.get(n, 0.0)), 3) for n in R2_NECK_JOINTS]
            gl = 1.0 - float(jmap.get("GripperL", jmap.get("J_LeftGripper", 0.0)))
            gr = 1.0 - float(jmap.get("GripperR", jmap.get("J_RightGripper", 0.0)))
            print(f"  left_arm : {la}  grip_open={gl:.3f}", flush=True)
            print(f"  right_arm: {ra}  grip_open={gr:.3f}", flush=True)
            print(f"  waist    : {wa}  neck={nk}", flush=True)
        else:
            print(
                "  joint_states: (未收到 /robotic/joint_states，驱动可能处于掉电状态)",
                flush=True,
            )
        return {
            "healthy": healthy,
            "is_estop": is_estop,
            "state": sys_state,
            "run_mode": run_mode,
            "error_code": err_code,
            "error_msg": err_msg,
            "motion_faults": motion_faults,
        }

    def run_recovery_once(
        self, target_mode: int, *, fault_clear_timeout: float = 15.0
    ) -> bool:
        from robots.r2.hardware.r2 import (
            R2_BODY_SLAVE_ADDRS,
            R2_MODE_AUTO,
            R2_MODE_SERVOJ,
        )

        print("  [1/8] 切换 AUTO 模式 (/robotic/switch_mode_cmd mode=0)...", flush=True)
        self.call(
            "/robotic/switch_mode_cmd",
            lambda r: setattr(r, "mode", R2_MODE_AUTO),
            timeout=3.0,
        )
        time.sleep(0.2)

        print(
            "  [2/8] 开启驱动电源 (/power_ctrl CMD_ENABLE_DRV_PWR, wait=5s)...",
            flush=True,
        )
        r_pwr = self.call(
            "/power_ctrl",
            lambda r: setattr(r, "cmd", int(getattr(r, "CMD_ENABLE_DRV_PWR", 4))),
            timeout=5.0,
        )
        print(f"        -> {r_pwr}", flush=True)

        print("  [3/8] 清除诊断故障 (/clear_faults, wait=10s)...", flush=True)
        r_clr = self.call("/clear_faults", timeout=10.0)
        print(f"        -> {r_clr}", flush=True)

        print(
            f"  [4/8] 轮询等待控制器退出 FAULT(state=4)（最长 {fault_clear_timeout:.1f}s）...",
            flush=True,
        )
        deadline = time.monotonic() + max(0.0, float(fault_clear_timeout))
        r_state = None
        while True:
            r_state = self.call("/robotic/get_system_state_cmd", timeout=3.0)
            cur_state = int(getattr(r_state, "state", 4)) if r_state is not None else 4
            if cur_state != 4:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.5)
        cur_state = int(getattr(r_state, "state", 4)) if r_state is not None else 4
        cur_msg = (
            str(getattr(r_state, "message", ""))
            if r_state is not None
            else "NO_RESPONSE"
        )
        print(f"        -> state={cur_state} ({cur_msg})", flush=True)
        if cur_state == 4:
            print(
                "  [WARN] 控制器仍处于 FAULT(state=4)，请检查急停按钮、充电器连接与驱动电源！",
                flush=True,
            )
            return False

        print(
            f"  [5/8] 重新使能全部 {len(R2_BODY_SLAVE_ADDRS)} 个身体 EtherCAT 轴 "
            "(/robotic/set_axis_enable_cmd, wait=25s)...",
            flush=True,
        )

        def _fill_enable(req: Any) -> None:
            req.slave_addrs = list(R2_BODY_SLAVE_ADDRS)
            req.enable = True

        r_en = self.call("/robotic/set_axis_enable_cmd", _fill_enable, timeout=25.0)
        print(f"        -> {r_en}", flush=True)
        if r_en is not None and not bool(getattr(r_en, "success", True)):
            return False
        time.sleep(0.3)

        print("  [6/8] 重配平行夹爪电流/速度参数 & 复位头部白灯...", flush=True)

        def _fill_grip(req: Any) -> None:
            req.gripper_l_current = req.gripper_r_current = 0.5
            req.gripper_l_vel = req.gripper_r_vel = 150.0
            req.gripper_l_acc = req.gripper_r_acc = 100.0

        self.call("/robotic/set_gripper_param_cmd", _fill_grip, timeout=2.0)
        self.call(
            "/head/set_led_mode",
            lambda r: (
                setattr(r, "device_id", 0),
                setattr(r, "mode", 1),
                setattr(r, "r", 255),
                setattr(r, "g", 255),
                setattr(r, "b", 255),
                setattr(r, "period_ms", 0),
                setattr(r, "percentage", 100),
                setattr(r, "duration_ms", 0),
            ),
            timeout=1.0,
        )
        self.call(
            "/head/set_led_color",
            lambda r: (
                setattr(r, "device_id", 0),
                setattr(r, "led_indices", []),
                setattr(r, "r", 255),
                setattr(r, "g", 255),
                setattr(r, "b", 255),
            ),
            timeout=1.0,
        )

        print("  [7/8] 释放软件停止锁 (/robotic/release_stop)...", flush=True)
        r_rel = self.call("/robotic/release_stop", timeout=2.5)
        print(f"        -> {r_rel}", flush=True)
        time.sleep(0.2)

        mode_label = _MODE_NAMES.get(target_mode, str(target_mode))
        print(
            f"  [8/8] 切换目标控制模式 -> {mode_label} ({target_mode})...", flush=True
        )
        if target_mode == R2_MODE_SERVOJ:
            self.call(
                "/robotic/switch_mode_cmd",
                lambda r: setattr(r, "mode", R2_MODE_AUTO),
                timeout=3.0,
            )
            time.sleep(0.2)
        r_mode = self.call(
            "/robotic/switch_mode_cmd",
            lambda r: setattr(r, "mode", int(target_mode)),
            timeout=3.0,
        )
        print(f"        -> {r_mode}", flush=True)
        time.sleep(0.4)
        return True

    def close(self) -> None:
        try:
            self._node.destroy_node()
        except Exception:
            pass


def _run_recover_stage(args: argparse.Namespace) -> None:
    from robots.r2.hardware.r2 import R2_MODE_AUTO, R2_MODE_SERVOJ, R2Connection

    target_mode = R2_MODE_SERVOJ if args.mode == "servoj" else R2_MODE_AUTO
    client = _R2RecoveryClient()
    try:
        before = client.snapshot("BEFORE")
        if args.status_only:
            raise SystemExit(0 if before["healthy"] else 1)

        if before["is_estop"] and not args.force:
            print(
                "\n[ABORT] 检测到急停状态（EMERGENCY_STOP / error_code=401）。\n"
                "        请先确认安全并物理旋开急停按钮，再加 --force 重新运行。",
                flush=True,
            )
            raise SystemExit(2)

        recovered = before["healthy"] and (before["run_mode"] == target_mode)
        for attempt in range(1, max(1, int(args.retries)) + 1):
            if recovered:
                break
            print(
                f"\n[RECOVER {attempt}/{args.retries}] 开始执行 R2 上电与故障恢复...",
                flush=True,
            )
            client.run_recovery_once(target_mode)
            after_try = client.snapshot(f"AFTER #{attempt}")
            if after_try["healthy"] and after_try["run_mode"] == target_mode:
                recovered = True
                break
            if attempt < args.retries:
                print(
                    f"[RECOVER] 第 {attempt} 次尚未完全就绪，{args.retry_delay:.1f}s 后重试...",
                    flush=True,
                )
                time.sleep(float(args.retry_delay))

        final = client.snapshot("FINAL")
        if not final["healthy"]:
            print(
                f"\n[FAIL] 经过 {args.retries} 次尝试后 R2 仍未恢复："
                f"state={final['state']}, error_code={final['error_code']} ({final['error_msg']}).",
                flush=True,
            )
            raise SystemExit(1)
    finally:
        client.close()

    if args.open_left_gripper or args.open_right_gripper or args.park_free is not None:
        conn = R2Connection(
            end_effector_type="gripper",
            enable_base=False,
            cameras=(),
            controller_mode=target_mode,
        )
        conn.connect()
        try:
            if args.open_left_gripper or args.open_right_gripper:
                cmd: dict[str, Any] = {}
                if args.open_left_gripper:
                    cmd["left_gripper"] = 1.0
                if args.open_right_gripper:
                    cmd["right_gripper"] = 1.0
                print(f"\n[ACTION] 原位张开夹爪: {list(cmd.keys())}", flush=True)
                conn.move_body_smooth(duration=0.6, **cmd)
            if args.park_free is not None:
                cube = R2CubeReal(conn, R2CubeRealConfig(verify_grip=False))
                cube.holder = "right" if args.park_free == "left" else "left"
                print(
                    f"\n[ACTION] 移动空闲臂 {args.park_free} 至上方安全停泊位（持握臂 {cube.holder} 不动）...",
                    flush=True,
                )
                cube._place_free(
                    args.park_free,
                    "top",
                    cube.config.open_opening,
                    cube.config.park_max_delta,
                )
        finally:
            conn.disconnect()

    print(
        "\n[OK] R2 故障恢复完成：驱动已上电、全部身体轴已使能、控制器处于健康状态。",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Human handoff & atomic action evaluation harness
# ---------------------------------------------------------------------------


def perform_human_handoff(
    cube: R2CubeReal,
    *,
    vision: Any = None,
    no_prompt: bool = False,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Move arms to start pose, let human place cube in left pads (with retry on miss), grip, and sense."""
    t0 = time.monotonic()
    print(
        "\n[HANDOFF] 正在移动双臂到起始就位姿态（右臂上方安全位、左臂标称持握位，两爪张开）...",
        flush=True,
    )
    cube.move_to_start()
    report = cube.pose_report()
    l_err_mm = float(
        np.linalg.norm(report["left"]["fk_position"] - report["left"]["start_target"])
        * 1000.0
    )
    r_err_mm = float(
        np.linalg.norm(report["right"]["fk_position"] - report["right"]["start_target"])
        * 1000.0
    )
    print(
        f"[HANDOFF] 双臂已就位并完成实测到位校验（左TCP误差={l_err_mm:.1f}mm, "
        f"右TCP误差={r_err_mm:.1f}mm；左爪张开处于标称持握位，右爪悬停在上方安全位）。\n"
        "          请将魔方放入左手两指垫之间（白面朝上 U、绿面朝向机器人 F）。",
        flush=True,
    )

    while True:
        if not no_prompt:
            input("[HANDOFF] 放稳后按 Enter 键闭合左爪夹持魔方...")
        try:
            opening = cube.grip_cube()
            break
        except R2CubeFault as err:
            if no_prompt or "without meeting the cube" not in str(err):
                raise
            print(
                f"\n[HANDOFF] 未检测到魔方夹持（{err}）。\n"
                "          正在自动重新张开左爪，请将魔方放稳在两指垫正中后按 Enter 重试（或 Ctrl-C 退出）...",
                flush=True,
            )
            cube._move(
                cube.holder,
                cube._q(cube.holder),
                gripper=cube.config.open_opening,
                duration=0.6,
            )

    print(
        f"[HANDOFF] 左爪已夹紧魔方，实测停靠开合度={opening:.3f}，"
        f"夹紧保持指令={cube.active_hold_command(cube.holder):.3f}",
        flush=True,
    )
    if vision is not None and not no_prompt:
        print(
            "[HANDOFF] 请松手并撤回双手，2.5 秒后开始 FoundationPose 视觉定位...",
            flush=True,
        )
        time.sleep(2.5)

    if vision is not None:
        pos, rot = cube.sense_cube_pose("in_hand")
        source = "foundationpose"
    else:
        pos = cube.rebase_to_holder()
        _, rot = cube.cube_pose()
        source = "encoder"

    hud_path = (
        _snapshot_hud(vision, out_dir / "00_handoff_in_hand_hud.png")
        if out_dir is not None
        else None
    )
    shift_mm = float(np.linalg.norm(pos - cube.nominal_position) * 1000.0)
    info = {
        "holder": cube.holder,
        "grip_opening": round(float(opening), 4),
        "pose_source": source,
        "in_hand_pose": _pose_dict(pos, rot),
        "shift_from_nominal_mm": round(shift_mm, 2),
        "wall_duration_s": round(time.monotonic() - t0, 3),
        "hud_image": hud_path,
    }
    print(
        f"[HANDOFF] 初始位姿 ({source}): pos={info['in_hand_pose']['pos_m']} "
        f"(距标称中心 {shift_mm:.1f} mm)",
        flush=True,
    )
    return info


def _build_summary(
    action: str, trials: list[dict[str, Any]], vision: Any
) -> dict[str, Any]:
    n_total = len(trials)
    n_ok = sum(1 for r in trials if r.get("success"))
    durations = [float(r["wall_duration_s"]) for r in trials if "wall_duration_s" in r]
    return {
        "action": action,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        ),
        "trials_run": n_total,
        "trials_succeeded": n_ok,
        "success_rate": round(n_ok / n_total, 4) if n_total else 0.0,
        "mean_wall_duration_s": (
            round(float(np.mean(durations)), 3) if durations else 0.0
        ),
        "perception_metrics": vision.summary_metrics() if vision is not None else None,
        "trials": trials,
    }


def evaluate_atomic_action(
    action: str,
    cube: R2CubeReal,
    *,
    vision: Any = None,
    trials: int = 1,
    direction: str = "cw",
    roundtrip: bool = False,
    vision_samples: int = 5,
    out_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run ``trials`` standalone evaluations of one atomic action and collect metrics."""
    if action not in ATOMIC_ACTIONS:
        raise ValueError(f"Unsupported atomic action {action!r}.")

    trial_records: list[dict[str, Any]] = []

    if action == "handoff":
        pos, rot = cube.sense_cube_pose("eval_handoff_check")
        hud = (
            _snapshot_hud(vision, out_dir / "trial_01_after.png")
            if out_dir is not None
            else None
        )
        trial_records.append(
            {
                "trial": 1,
                "action": "handoff",
                "success": True,
                "holder_after": cube.holder,
                "grip_opening": round(float(cube.stats.last_grip_opening), 4),
                "pose_after": _pose_dict(pos, rot),
                "hud_after": hud,
            }
        )
        return _build_summary(action, trial_records, vision)

    if action == "vision_static":
        if vision is None:
            raise R2CubeFault("vision_static requires --pose-source foundationpose.")
        fk_center = np.asarray(cube.holder_centre(), dtype=np.float64).reshape(3)
        if hasattr(vision, "roi_center_hint"):
            vision.roi_center_hint = fk_center.copy()
        positions: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        latencies: list[float] = []
        residuals: list[float] = []
        inter_cam_spreads: list[float] = []
        latest_hud_jpg: Optional[str] = None
        total_samples = max(1, int(vision_samples))
        for idx in range(1, total_samples + 1):
            t0 = time.monotonic()
            fused = vision.estimate_pose(
                stage="vision_check" if idx == 1 else "control",
                force_register=(idx == 1),
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            positions.append(fused.pos_world.copy())
            rotations.append(fused.rot_world.copy())
            latencies.append(dt_ms)
            cam_positions: list[np.ndarray] = []
            for ce in fused.camera_estimates:
                residuals.append(float(ce.depth_residual_mm))
                if hasattr(ce, "pos_world"):
                    cam_positions.append(
                        np.asarray(ce.pos_world, dtype=np.float64).reshape(3)
                    )
            spread_mm = 0.0
            if len(cam_positions) >= 2:
                spread_mm = float(
                    max(
                        np.linalg.norm(cam_positions[i] - cam_positions[j]) * 1000.0
                        for i in range(len(cam_positions))
                        for j in range(i + 1, len(cam_positions))
                    )
                )
            inter_cam_spreads.append(spread_mm)
            fk_err_mm = float(np.linalg.norm(fused.pos_world - fk_center) * 1000.0)
            hud = (
                _snapshot_hud(vision, out_dir / f"vision_sample_{idx:02d}.png")
                if out_dir is not None
                else None
            )
            if out_dir is not None and idx == total_samples:
                latest_hud_jpg = _snapshot_hud(vision, out_dir / "vision_hud.jpg")
            print(
                f"[VISION #{idx}/{total_samples}] cams={list(fused.active_cameras)} "
                f"pos={np.round(fused.pos_world, 4).tolist()} "
                f"fk_diff={fk_err_mm:.2f}mm cam_spread={spread_mm:.2f}mm "
                f"dt={dt_ms:.1f}ms",
                flush=True,
            )
            trial_records.append(
                {
                    "trial": idx,
                    "action": "vision_static",
                    "success": True,
                    "wall_duration_s": round(dt_ms / 1000.0, 3),
                    "active_cameras": list(fused.active_cameras),
                    "pose": _pose_dict(fused.pos_world, fused.rot_world),
                    "fk_err_mm": round(fk_err_mm, 3),
                    "inter_camera_spread_mm": round(spread_mm, 3),
                    "latency_ms": round(dt_ms, 1),
                    "per_camera": [
                        {
                            "camera": ce.camera_name,
                            "mode": ce.mode,
                            "mask_pixels": int(ce.mask_pixels),
                            "depth_residual_mm": round(float(ce.depth_residual_mm), 2),
                            "range_m": round(float(ce.range_m), 3),
                            "weight": round(float(ce.weight), 2),
                            "pos_m": (
                                [
                                    round(float(v), 5)
                                    for v in np.asarray(ce.pos_world).reshape(3)
                                ]
                                if hasattr(ce, "pos_world")
                                else None
                            ),
                        }
                        for ce in fused.camera_estimates
                    ],
                    "hud_after": hud,
                }
            )
        pos_arr = np.stack(positions, axis=0)
        mean_pos = pos_arr.mean(axis=0)
        jitter_mm = np.linalg.norm(pos_arr - mean_pos, axis=1) * 1000.0
        fk_delta_mm = (mean_pos - fk_center) * 1000.0
        fk_norm_mm = float(np.linalg.norm(fk_delta_mm))
        nom_norm_mm = float(np.linalg.norm(mean_pos - cube.nominal_position) * 1000.0)
        rot_ref = rotations[0]
        rot_jitter_deg = [
            math.degrees(
                float(np.linalg.norm(Rotation.from_matrix(r @ rot_ref.T).as_rotvec()))
            )
            for r in rotations
        ]
        summary = _build_summary(action, trial_records, vision)
        summary["vision_stability"] = {
            "samples": len(positions),
            "holder": cube.holder,
            "holder_fk_center_m": [round(float(v), 5) for v in fk_center],
            "nominal_center_m": [round(float(v), 5) for v in cube.nominal_position],
            "mean_pos_m": [round(float(v), 5) for v in mean_pos],
            "fk_vs_vision_delta_mm": [round(float(v), 2) for v in fk_delta_mm],
            "fk_vs_vision_norm_mm": round(fk_norm_mm, 2),
            "nominal_vs_vision_norm_mm": round(nom_norm_mm, 2),
            "mean_inter_camera_spread_mm": (
                round(float(np.mean(inter_cam_spreads)), 2)
                if inter_cam_spreads
                else 0.0
            ),
            "pos_jitter_std_mm": round(float(np.std(jitter_mm)), 3),
            "pos_jitter_max_mm": round(float(np.max(jitter_mm)), 3),
            "rot_jitter_max_deg": round(float(np.max(rot_jitter_deg)), 3),
            "mean_latency_ms": round(float(np.mean(latencies)), 1),
            "median_depth_residual_mm": (
                round(float(np.median(residuals)), 2) if residuals else None
            ),
            "latest_hud_jpg": latest_hud_jpg,
        }
        return summary

    q_turn = -1 if direction == "cw" else +1
    for t_idx in range(1, max(1, int(trials)) + 1):
        steps_before = cube.stats.control_steps
        queries_before = cube.stats.vision_queries
        holder_before = cube.holder
        park_before = cube.free_park
        pos_before, rot_before = cube.sense_cube_pose(f"eval_{action}_before")
        hud_before = (
            _snapshot_hud(vision, out_dir / f"trial_{t_idx:02d}_before.png")
            if out_dir is not None
            else None
        )

        t0 = time.monotonic()
        error_msg: Optional[str] = None
        sub_ops: list[str] = []
        try:
            if action == "recenter":
                sub_ops.append("_recenter_cube_to_nominal_hold()")
                cube._recenter_cube_to_nominal_hold()
            elif action == "twist_top":
                sub_ops.append(f"twist_top({q_turn:+d})")
                cube.twist_top(q_turn)
                if roundtrip:
                    sub_ops.append(f"twist_top({-q_turn:+d})")
                    cube.twist_top(-q_turn)
            elif action == "twist_side":
                sub_ops.append(f"twist_side({q_turn:+d})")
                cube.twist_side(q_turn)
                if roundtrip:
                    sub_ops.append(f"twist_side({-q_turn:+d})")
                    cube.twist_side(-q_turn)
            elif action == "switch_holder":
                sub_ops.append("switch_holder()")
                cube.switch_holder()
                if roundtrip:
                    sub_ops.append("switch_holder()")
                    cube.switch_holder()
            elif action == "reorient_y":
                sub_ops.append("reorient_handoff('y', +1)")
                cube.reorient_handoff("y", 1)
                if roundtrip:
                    sub_ops.append("reorient_handoff('y', +1)")
                    cube.reorient_handoff("y", 1)
            elif action == "reorient_x":
                qt_x = 1 if cube.holder == "left" else -1
                sub_ops.append(f"reorient_handoff('x', {qt_x:+d})")
                cube.reorient_handoff("x", qt_x)
                if roundtrip:
                    qt_back = -qt_x
                    sub_ops.append(f"reorient_handoff('x', {qt_back:+d})")
                    cube.reorient_handoff("x", qt_back)
        except Exception as exc:
            error_msg = str(exc)

        wall_s = time.monotonic() - t0
        try:
            pos_after, rot_after = cube.sense_cube_pose(f"eval_{action}_after")
        except Exception:
            pos_after, rot_after = cube.cube_pose()
        hud_after = (
            _snapshot_hud(vision, out_dir / f"trial_{t_idx:02d}_after.png")
            if out_dir is not None
            else None
        )

        rec: dict[str, Any] = {
            "trial": t_idx,
            "action": action,
            "sub_ops": sub_ops,
            "success": error_msg is None,
            "error": error_msg,
            "holder_before": holder_before,
            "holder_after": cube.holder,
            "park_before": park_before,
            "park_after": cube.free_park,
            "wall_duration_s": round(wall_s, 3),
            "control_steps": cube.stats.control_steps - steps_before,
            "vision_queries": cube.stats.vision_queries - queries_before,
            "last_grip_opening": round(float(cube.stats.last_grip_opening), 4),
            "pose_before": _pose_dict(pos_before, rot_before),
            "pose_after": _pose_dict(pos_after, rot_after),
            "pose_delta": _pose_delta(pos_before, rot_before, pos_after, rot_after),
            "dist_to_nominal_before_mm": round(
                float(np.linalg.norm(pos_before - cube.nominal_position) * 1000.0), 2
            ),
            "dist_to_nominal_after_mm": round(
                float(np.linalg.norm(pos_after - cube.nominal_position) * 1000.0), 2
            ),
            "cube_solved_flag": cube.cube.is_solved(),
            "hud_before": hud_before,
            "hud_after": hud_after,
        }
        trial_records.append(rec)
        print(
            f"[EVAL {action} #{t_idx}/{trials}] success={rec['success']} "
            f"dt={rec['wall_duration_s']:.2f}s holder={holder_before}->{cube.holder} "
            f"grip={rec['last_grip_opening']:.3f} "
            f"nom_err={rec['dist_to_nominal_before_mm']:.1f}->{rec['dist_to_nominal_after_mm']:.1f}mm"
            + (f" ERROR={error_msg}" if error_msg else ""),
            flush=True,
        )
        if error_msg is not None:
            break

    return _build_summary(action, trial_records, vision)


def write_eval_report(
    out_dir: Path,
    report: dict[str, Any],
    *,
    handoff_info: Optional[dict[str, Any]] = None,
    video_path: Optional[str] = None,
) -> tuple[str, str]:
    """Write human-readable Markdown and machine-readable JSON evaluation reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    action = report["action"]
    md_path = out_dir / f"eval_{action}.md"
    json_path = out_dir / f"eval_{action}.json"

    lines = [
        f"# R2 真机原子动作评测报告：`{action}`",
        "",
        f"- **评测时间**：`{report['timestamp_utc']}`",
        f"- **成功率**：**`{report['trials_succeeded']}/{report['trials_run']} ({report['success_rate'] * 100:.1f}%)`**",
        f"- **单次平均耗时**：`{report['mean_wall_duration_s']:.3f} s`",
    ]
    if video_path:
        lines.append(f"- **2×2 6D 视觉录像**：`{video_path}`")
    if handoff_info:
        lines.extend(
            [
                "",
                "## 一、人递魔方初始交接记录",
                "",
                "```json",
                json.dumps(handoff_info, ensure_ascii=False, indent=2),
                "```",
            ]
        )

    lines.extend(["", "## 二、逐次评测明细", ""])
    if action == "vision_static":
        lines.append(
            "| 序号 | 激活相机 | 估计位置 `[x, y, z]` (m) | 姿态 RPY (deg) | 耗时 (ms) |"
        )
        lines.append("| :---: | :--- | :--- | :--- | :---: |")
        for r in report["trials"]:
            lines.append(
                f"| {r['trial']} | `{', '.join(r.get('active_cameras', []))}` | "
                f"`{r['pose']['pos_m']}` | `{r['pose']['rpy_deg']}` | `{r['latency_ms']}` |"
            )
    elif action == "handoff":
        r = report["trials"][0]
        lines.append(
            f"- 持握手：`{r['holder_after']}`，夹爪停靠开合度：`{r['grip_opening']}`，位置：`{r['pose_after']}`"
        )
    else:
        lines.append(
            "| 序号 | 执行动作 | 成功 | 持手变化 | 耗时(s) | 控制步 | 视觉查询 | 夹爪开合 | 距标称中心前→后(mm) | 备注 |"
        )
        lines.append(
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        )
        for r in report["trials"]:
            lines.append(
                f"| {r['trial']} | `{', '.join(r.get('sub_ops', []))}` | "
                f"`{'PASS' if r['success'] else 'FAIL'}` | "
                f"`{r['holder_before']} -> {r['holder_after']}` | "
                f"`{r['wall_duration_s']:.2f}` | `{r['control_steps']}` | "
                f"`{r['vision_queries']}` | `{r['last_grip_opening']:.3f}` | "
                f"`{r['dist_to_nominal_before_mm']} -> {r['dist_to_nominal_after_mm']}` | "
                f"`{r['error'] or 'ok'}` |"
            )

    lines.extend(
        [
            "",
            "## 三、完整汇总指标 (JSON)",
            "",
            "```json",
            json.dumps(report, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "handoff_info": handoff_info,
                "video_path": video_path,
                "report": report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(md_path), str(json_path)


# ---------------------------------------------------------------------------
# Full solve helpers (LLM / inverse planning + DP move compilation + trace)
# ---------------------------------------------------------------------------


def _print_poses(cube: R2CubeReal) -> None:
    report = cube.pose_report()
    print(
        f"{'arm':5s} {'start target':>28s} {'measured (FK)':>28s} "
        f"{'controller TCP':>28s} {'|FK-ctrl|':>9s} {'|target|':>8s}",
        flush=True,
    )
    for side in ("left", "right"):
        row = report[side]
        fk = row["fk_position"]
        reported = row["reported_position"]
        target = row["start_target"]
        print(
            f"{side:5s} "
            f"{np.array2string(target, precision=3, floatmode='fixed'):>28s} "
            f"{np.array2string(fk, precision=3, floatmode='fixed'):>28s} "
            f"{np.array2string(reported, precision=3, floatmode='fixed'):>28s} "
            f"{np.linalg.norm(fk - reported):9.3f} "
            f"{np.linalg.norm(target - fk):8.3f}",
            flush=True,
        )
    centre = cube.holder_centre()
    print(
        f"cube centre from {cube.holder} TCP: {np.round(centre, 3).tolist()} "
        f"(configured {np.round(cube.cube_position, 3).tolist()}, "
        f"shift {np.linalg.norm(centre - cube.cube_position):.3f} m)",
        flush=True,
    )


def _scramble(args: argparse.Namespace) -> tuple[CubeState, list[str]]:
    if args.scramble_moves:
        moves = parse_moves(args.scramble_moves)
        state = CubeState()
        state.apply_moves(moves)
        return state, moves
    return CubeState.random_scramble(
        args.scramble_steps, seed=args.seed, allow_half_turns=True
    )


def _plan_solution(
    args: argparse.Namespace, scrambled: CubeState, scramble: list[str]
) -> tuple[list[str], Optional[PlanResult], str, str]:
    if args.planner_mode == "inverse_oracle":
        return (
            invert_moves(scramble),
            None,
            "offline://inverse_oracle",
            "inverse_oracle",
        )
    step_depth = (
        args.stepwise_depth
        if args.stepwise_depth is not None
        else max(8, 2 * len(scramble))
    )
    config = CloudLLMConfig(
        max_retries=args.max_retries,
        strict_single_shot=args.strict_single_shot,
        use_multimodal=not args.no_multimodal,
        stepwise=args.stepwise,
        stepwise_branch_depth=step_depth,
        max_stepwise_calls=args.max_stepwise_calls,
    )
    if args.api_base:
        config.api_base = args.api_base
    if args.api_key:
        config.api_key = args.api_key
    if args.model:
        config.model = args.model
    if args.temperature is not None:
        config.temperature = args.temperature
    endpoint = resolve_chat_completions_url(config.api_base, config.endpoint_path)
    result = LLMCubePlanner(config).plan(scrambled)
    model_used = (
        result.attempt_traces[-1].model_returned
        if result.attempt_traces and result.attempt_traces[-1].model_returned
        else config.model
    )
    if not result.solved:
        raise SystemExit(
            "The LLM planner found no verified solution; nothing was sent to the robot."
        )
    return result.moves, result, endpoint, model_used


class _DryRunPrimitives:
    def __init__(self) -> None:
        self.holder = "left"
        self.free_park = "top"
        self.stats = types.SimpleNamespace(control_steps=0, retries=0)
        self.env = types.SimpleNamespace(
            cube_pose=lambda: (
                np.asarray(R2CubeRealConfig().cube_position),
                np.eye(3),
            ),
            visual_sync=types.SimpleNamespace(state=CubeState()),
        )

    def control_period_s(self) -> float:
        return 1.0 / R2CubeRealConfig().control_hz

    def twist_top(self, quarter_turns: int) -> None:
        del quarter_turns
        self.free_park = "top"

    def twist_side(self, quarter_turns: int) -> None:
        del quarter_turns
        self.free_park = "side"

    def switch_holder(self) -> None:
        self.holder = "right" if self.holder == "left" else "left"
        self.free_park = "side"

    def reorient_handoff(self, axis: str, quarter_turns: int) -> None:
        del axis, quarter_turns
        self.holder = "right" if self.holder == "left" else "left"
        self.free_park = "top"


def _write_solve_trace(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    endpoint_url: str,
    llm_model: str,
    scrambled: CubeState,
    scramble: list[str],
    solution: list[str],
    plan_result: Optional[PlanResult],
    ops: list[Any],
    exec_trace: list[dict[str, Any]],
    vision_history: Optional[list[dict[str, Any]]],
    pickup_info: Optional[dict[str, Any]],
    summary: dict[str, Any],
) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "solve_trace.md"
    json_path = out_dir / "solve_trace.json"
    saved_img = ""
    if (
        plan_result
        and plan_result.attempt_traces
        and plan_result.attempt_traces[0].image_png_b64
    ):
        img_file = out_dir / "solve_prompt_input.png"
        img_file.write_bytes(
            base64.b64decode(plan_result.attempt_traces[0].image_png_b64)
        )
        saved_img = str(img_file)

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# R2 真机三路 RGB-D + FoundationPose 魔方还原记录",
        "",
        f"- **时间**：`{ts}`",
        f"- **规划模式**：`{args.planner_mode}`（模型：`{llm_model}`，接口：`{endpoint_url}`）",
        f"- **位姿来源**：`{args.pose_source}`",
        f"- **打乱（{len(scramble)} 步）**：`{' '.join(scramble)}`",
        f"- **还原（{len(solution)} 步）**：`{' '.join(solution)}`",
        f"- **最终还原 (`solved`)**：**`{summary.get('solved')}`**",
    ]
    if saved_img:
        lines.append(f"- **多模态展开图**：`{saved_img}`")
    lines.extend(
        [
            "",
            "```text",
            scrambled.to_pretty_net(),
            "```",
            "",
            "## 执行原语明细",
            "",
            "| 序号 | 原语 | 来源公式 | 持手变化 | 耗时 (s) | 魔方估计位置 `[x, y, z]` (m) |",
            "| :---: | :--- | :---: | :--- | :---: | :--- |",
        ]
    )
    for row in exec_trace:
        lines.append(
            f"| {row['op_index']} | "
            f"`[{row.get('phase', '-')}] {row['kind']}({row['axis']},{row['quarter_turns']})` | "
            f"`{row['source_move'] or '-'}` | "
            f"`{row['holder_before']} -> {row['holder_after']}` | "
            f"`{row['wall_duration_s']:.3f}` | `{row.get('cube_pos_after')}` |"
        )
    lines += [
        "",
        "## 汇总",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "endpoint_url": endpoint_url,
                "llm_model": llm_model,
                "scramble": scramble,
                "solution": solution,
                "pickup_info": pickup_info,
                "ops": [
                    {
                        "kind": op.kind,
                        "axis": op.axis,
                        "quarter_turns": op.quarter_turns,
                        "source_move": op.source_move,
                    }
                    for op in ops
                ],
                "execution": exec_trace,
                "foundationpose_history": vision_history or [],
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(md), str(json_path)


# ---------------------------------------------------------------------------
# Unified CLI argument parser & dispatcher
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified real-R2 Rubik's cube CLI (recover / calibrate / atomic eval / full solve)."
    )
    parser.add_argument(
        "--stage",
        "--action",
        dest="stage",
        type=normalize_stage,
        default="handoff",
        help=f"Stage to execute: {', '.join(ALL_STAGES)} (default: handoff).",
    )

    # Common robot & vision options
    parser.add_argument(
        "--pose-source",
        choices=("foundationpose", "encoder"),
        default="foundationpose",
        help="6D cube pose source (default: foundationpose).",
    )
    parser.add_argument(
        "--urdf",
        type=str,
        default=None,
        help="Optional local URDF path; defaults to live ROS 2 /robot_description topic.",
    )
    parser.add_argument(
        "--foundationpose-dir",
        type=str,
        default=DEFAULT_FOUNDATIONPOSE_DIR,
    )
    parser.add_argument(
        "--table-height", type=float, default=R2VisionConfig().table_height
    )
    parser.add_argument(
        "--lingbot-depth",
        action="store_true",
        help="Refine head-camera depth with LingBot-Depth before cube segmentation/pose.",
    )
    parser.add_argument(
        "--lingbot-depth-cameras",
        type=str,
        default=",".join(R2VisionConfig().lingbot_depth_cameras),
        help="Comma-separated cameras to refine with LingBot-Depth (default: head_camera).",
    )
    parser.add_argument("--cube-pos", type=float, nargs=3, default=None)
    parser.add_argument("--cube-yaw", type=float, default=0.0)
    parser.add_argument(
        "--body-grasp-offset-y",
        type=float,
        default=R2CubeRealConfig().body_grasp_offset_y,
    )
    parser.add_argument(
        "--hold-opening",
        type=float,
        default=R2CubeRealConfig().hold_opening,
        help="Closed gripping command in [0, 1] (default 0.0 = full closure under R2 rated 0.5 current limit).",
    )
    parser.add_argument(
        "--handoff-opening", type=float, default=R2CubeRealConfig().handoff_opening
    )
    parser.add_argument("--pad-depth", type=float, default=R2CubeRealConfig().pad_depth)
    parser.add_argument(
        "--park-hover",
        type=float,
        default=None,
        help=(
            "Hover above the grasp point in metres (0.055 for check, start and "
            "handoff without --already-holding, 0.10 otherwise)."
        ),
    )
    parser.add_argument(
        "--park-side-clearance",
        type=float,
        default=R2CubeRealConfig().park_side_clearance,
    )
    parser.add_argument(
        "--park-side-lift", type=float, default=R2CubeRealConfig().park_side_lift
    )
    parser.add_argument(
        "--start-back-off", type=float, default=R2CubeRealConfig().start_back_off
    )
    parser.add_argument(
        "--speed-scale",
        type=float,
        default=R2CubeRealConfig().speed_scale,
        help="Global arm speed multiplier (default 1.0; use e.g. 0.5 for conservative slow verification or 1.2 for faster execution).",
    )
    parser.add_argument(
        "--control-hz", type=float, default=R2CubeRealConfig().control_hz
    )
    parser.add_argument(
        "--move-velocity", type=float, default=R2CubeRealConfig().move_velocity
    )
    parser.add_argument(
        "--twist-velocity", type=float, default=R2CubeRealConfig().twist_velocity
    )
    parser.add_argument(
        "--ik-restarts",
        type=int,
        default=R2CubeRealConfig().ik_restarts,
        help="Multi-seed IK restarts per Cartesian target (default: 64).",
    )
    parser.add_argument("--settle-s", type=float, default=R2CubeRealConfig().settle_s)
    parser.add_argument(
        "--no-stream-arcs",
        action="store_true",
        help="Disable continuous JointStream.track arc streaming and fall back to per-waypoint stop-start moves.",
    )
    parser.add_argument(
        "--no-fast-vision-skip",
        action="store_true",
        help="Always run head_camera inference even when a close-range wrist view already has >=8000 px and <=2.5 mm residual.",
    )
    parser.add_argument(
        "--verify-grip",
        action="store_true",
        help="Opt-in stall check rejecting grips where measured - commanded < contact_tolerance (disabled by default so clamped grippers never auto-release).",
    )
    parser.add_argument(
        "--no-grip-check",
        action="store_true",
        help="Disable stall rejection (already default).",
    )
    parser.add_argument("--skip-neck-align", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Skip interactive Enter prompts (human handoff and post-scramble confirmation before solve).",
    )

    # Handoff & atomic evaluation options
    parser.add_argument(
        "--already-holding",
        "--skip-start",
        dest="already_holding",
        action="store_true",
        help="Skip move_to_start + human handoff prompt (robot already holds cube).",
    )
    parser.add_argument("--holder", choices=("left", "right"), default="left")
    parser.add_argument("--direction", choices=("cw", "ccw"), default="cw")
    parser.add_argument("--roundtrip", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--vision-samples", type=int, default=5)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for HUD images, videos, and reports (default: <repo>/logs/r2_<stage>_<timestamp>).",
    )
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List RPent R2Toolkit tool names and exit without connecting hardware.",
    )
    parser.add_argument(
        "--tool-schema",
        default=None,
        help="Print JSON input schema for one RPent R2Toolkit tool and exit.",
    )

    # Recovery options (for --stage recover and pre-connect --unlock)
    parser.add_argument(
        "--unlock",
        action="store_true",
        help=(
            "Before connecting, release a faulted R2 (enable drive power, "
            "clear faults, wait for state != 4, and enable all 21 body axes)."
        ),
    )
    parser.add_argument("--mode", choices=("servoj", "auto"), default="servoj")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=1.5)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--open-left-gripper", action="store_true")
    parser.add_argument("--open-right-gripper", action="store_true")
    parser.add_argument("--park-free", choices=("left", "right"), default=None)

    # Full solve / LLM planner options (for --stage solve)
    parser.add_argument(
        "--initial-mode",
        choices=("handoff", "table", "already_holding"),
        default="handoff",
        help="Initial cube acquisition mode for --stage solve (default: handoff).",
    )
    parser.add_argument("--scramble-steps", type=int, default=4)
    parser.add_argument("--scramble-moves", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-scramble", action="store_true")
    parser.add_argument(
        "--planner-mode",
        choices=("inverse_oracle", "llm"),
        default="inverse_oracle",
    )
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--no-multimodal", action="store_true")
    parser.add_argument("--stepwise", action="store_true")
    parser.add_argument("--stepwise-depth", type=int, default=None)
    parser.add_argument("--max-stepwise-calls", type=int, default=12)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--strict-single-shot", action="store_true")

    args = parser.parse_args(argv)
    if args.park_hover is None:
        # Match the SFT pregrasp only for the standalone handoff and its pose checks.
        use_start_pose = args.stage in {"check", "start"} or (
            args.stage == "handoff" and not args.already_holding
        )
        args.park_hover = 0.055 if use_start_pose else R2CubeRealConfig().park_hover
    return args


def main(argv: Optional[list[str]] = None) -> None:
    if argv is None:
        _ensure_r2_ros2_runtime(
            sys.argv[1:], entry_script=str(Path(__file__).resolve())
        )
    args = _parse_args(argv)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (Path(_REPO_ROOT) / "logs" / f"r2_{args.stage}_{ts}")
    )

    if args.list_tools or args.tool_schema:
        try:
            from robots.r2.toolkit import R2Toolkit
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"Inspecting RPent R2Toolkit schemas requires the RPent planner "
                f"dependencies ({exc}). Activate an RPent robot-r2/infra-dev venv."
            ) from exc
        if args.list_tools:
            for spec in R2Toolkit.declared_tools():
                first_line = spec.description.strip().splitlines()[0]
                print(f"{spec.name:20s} {first_line}", flush=True)
            return
        by_name = {spec.name: spec for spec in R2Toolkit.declared_tools()}
        if args.tool_schema not in by_name:
            raise SystemExit(
                f"Unknown R2 tool {args.tool_schema!r}; available: {sorted(by_name)}"
            )
        spec = by_name[args.tool_schema]
        print(
            json.dumps(
                {
                    "name": spec.name,
                    "readonly": spec.readonly,
                    "description": spec.description,
                    "input_schema": spec.input_schema,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    if args.stage == "recover":
        _run_recover_stage(args)
        return

    if args.dry_run:
        if args.stage == "solve":
            scrambled, scramble = _scramble(args)
            solution, _, endpoint, model = _plan_solution(args, scrambled, scramble)
            compiler = MoveToArmCompiler()
            scratch = _DryRunPrimitives()
            if not args.no_scramble and scramble:
                compiler.execute_moves(scratch, scramble)
            ops = compiler.execute_moves(scratch, solution)
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "stage": "solve",
                        "unlock": bool(args.unlock),
                        "planner": model,
                        "endpoint": endpoint,
                        "scramble": scramble,
                        "solution": solution,
                        "compiled_ops": len(ops),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
            return
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "stage": args.stage,
                    "unlock": bool(args.unlock),
                    "pose_source": args.pose_source,
                    "holder": args.holder,
                    "already_holding": args.already_holding,
                    "direction": args.direction,
                    "roundtrip": args.roundtrip,
                    "trials": args.trials,
                    "pad_depth": args.pad_depth,
                    "park_hover": args.park_hover,
                    "hold_opening": args.hold_opening,
                    "speed_scale": args.speed_scale,
                    "move_velocity": args.move_velocity,
                    "twist_velocity": args.twist_velocity,
                    "stream_arcs": not bool(args.no_stream_arcs),
                    "verify_grip": bool(args.verify_grip)
                    and not bool(args.no_grip_check),
                    "out_dir": str(out_dir),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    from robots.r2.hardware.r2 import (
        R2_MODE_SERVOJ,
        R2Connection,
        deferred_interrupts,
        unlock_r2_robot,
    )

    if args.unlock:
        print("[UNLOCK] 连接前执行 R2 驱动上电、清错与 21 轴使能解锁...", flush=True)
        if not unlock_r2_robot(target_mode=R2_MODE_SERVOJ):
            raise SystemExit("R2 在 --unlock 后仍处于 FAULT 状态，放弃连接。")

    # Stages that do NOT need cameras / FoundationPose at all
    no_vision_stages = {"check", "gripper", "start"}
    use_vision = (args.pose_source == "foundationpose") and (
        args.stage not in no_vision_stages
    )

    urdf_path = args.urdf if args.urdf and os.path.isfile(args.urdf) else None
    if urdf_path:
        os.environ["R2_URDF_PATH"] = urdf_path
        print(f"[INIT] URDF source: {urdf_path}", flush=True)
    else:
        os.environ.pop("R2_URDF_PATH", None)
        print("[INIT] URDF source: /robot_description (live ROS2 topic)", flush=True)

    config = R2CubeRealConfig(
        cube_position=(
            tuple(args.cube_pos)
            if args.cube_pos is not None
            else R2CubeRealConfig().cube_position
        ),
        cube_yaw_deg=args.cube_yaw,
        body_grasp_offset_y=args.body_grasp_offset_y,
        hold_opening=args.hold_opening,
        handoff_opening=args.handoff_opening,
        pad_depth=args.pad_depth,
        park_hover=args.park_hover,
        park_side_clearance=args.park_side_clearance,
        park_side_lift=args.park_side_lift,
        start_back_off=args.start_back_off,
        speed_scale=args.speed_scale,
        control_hz=args.control_hz,
        move_velocity=args.move_velocity,
        twist_velocity=args.twist_velocity,
        ik_restarts=args.ik_restarts,
        settle_s=args.settle_s,
        stream_arcs=not bool(args.no_stream_arcs),
        verify_grip=bool(args.verify_grip) and not bool(args.no_grip_check),
    )

    motion_profile_cfg = {
        "effector_settle_s": min(0.15, max(0.05, float(args.settle_s)))
    }
    vision = None
    if use_vision:
        from robots.r2.vision import R2EnvFoundationPose

        connection = R2Connection(
            end_effector_type="gripper",
            enable_base=False,
            cameras=("head", "wrist_left", "wrist_right"),
            enable_depth=True,
            use_compressed_camera=False,
            controller_mode=R2_MODE_SERVOJ,
            motion_profile=motion_profile_cfg,
        )
        connection.connect()
        try:
            vision = R2EnvFoundationPose(
                connection,
                urdf_path,
                foundationpose_dir=args.foundationpose_dir,
                config=R2VisionConfig(
                    table_height=args.table_height,
                    lingbot_depth=bool(args.lingbot_depth),
                    lingbot_depth_cameras=tuple(
                        c.strip()
                        for c in str(args.lingbot_depth_cameras).split(",")
                        if c.strip()
                    ),
                    fast_close_camera_skip=not bool(args.no_fast_vision_skip),
                ),
            )
            vision.record_hud = bool(args.save_video)
        except Exception:
            connection.disconnect()
            raise
        if not args.skip_neck_align and args.stage != "vision_static":
            before_n, after_n = vision.align_head_to_model()
            print(f"[INIT] neck pitch {before_n:.3f} -> {after_n:.3f} rad", flush=True)
    else:
        connection = R2Connection(
            end_effector_type="gripper",
            enable_base=False,
            cameras=(),
            controller_mode=R2_MODE_SERVOJ,
            motion_profile=motion_profile_cfg,
        )
        connection.connect()

    with contextlib.suppress(Exception):
        init_diag = connection.diagnose()
        if not init_diag.healthy and init_diag.level.name != "UNRECOVERABLE_FAULT":
            print(
                f"[INIT] 检测到残留可恢复故障 ({init_diag.error_message})，正在自动清除...",
                flush=True,
            )
            connection.clear_errors()

    def _on_sigint(_signum: int, _frame: Any) -> None:
        connection.hold()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _on_sigint)

    cube = R2CubeReal(
        connection,
        config,
        pose_provider=vision.sense if vision is not None else None,
        on_discrete_reorient=vision.reset_tracking if vision is not None else None,
    )
    cube.holder = args.holder
    print(
        f"[INIT] holder={cube.holder}, hold_opening={config.hold_opening:.2f}, "
        f"verify_grip={config.verify_grip}, pad_depth={config.pad_depth:.3f}, "
        f"park_hover={config.park_hover:.3f}, "
        f"speed_scale={config.speed_scale:.2f}, move_vel={cube._scaled_vel(config.move_velocity):.2f}, "
        f"twist_vel={cube._scaled_vel(config.twist_velocity):.2f}, stream_arcs={config.stream_arcs}",
        flush=True,
    )
    if vision is not None:
        vision.roi_center_hint = cube.nominal_position.copy()
    if args.confirm:
        cube.before_primitive = lambda name: input(f"[{name}] 按 Enter 继续执行: ")

    try:
        # 1) Diagnostic / calibration / start-only stages
        if args.stage == "check":
            diag = connection.diagnose()
            print(
                f"[CHECK] healthy={diag.healthy} level={diag.level.name} {diag.error_message}",
                flush=True,
            )
            _print_poses(cube)
            return

        if args.stage == "gripper":
            print(
                f"[GRIPPER] 扫描 {cube.holder} 爪开合度（1.00 -> 0.00，每档 0.05），"
                "请将魔方放在两指垫间观察停靠读数：",
                flush=True,
            )
            openings = [round(1.0 - 0.05 * i, 2) for i in range(21)]
            for commanded, measured in cube.sweep_gripper(openings):
                diff = measured - commanded
                mark = "  <-- CONTACT" if diff >= 0.015 else ""
                print(
                    f"  commanded={commanded:.2f} -> measured={measured:.3f} (diff={diff:+.3f}){mark}",
                    flush=True,
                )
            return

        if args.stage == "start":
            print(
                "[START] 正在从当前姿态直接安全移动双臂到起始就位姿态（两爪张开，不夹持）...",
                flush=True,
            )
            cube.move_to_start()
            _print_poses(cube)
            print("[START] 双臂已实测校验就位。", flush=True)
            return

        if args.stage == "pickup":
            out_dir.mkdir(parents=True, exist_ok=True)
            pickup = cube.pickup_from_table()
            print(json.dumps(pickup, ensure_ascii=False, indent=2), flush=True)
            if args.save_video and vision is not None and vision.hud_frames:
                vp = _save_video(vision.hud_frames, out_dir / "pickup_hud.mp4")
                print(f"[REPORT] Video: {vp}", flush=True)
            return

        # 2) Atomic action evaluation stages
        if args.stage in ATOMIC_ACTIONS:
            out_dir.mkdir(parents=True, exist_ok=True)
            handoff_info: Optional[dict[str, Any]] = None
            need_handoff = (not args.already_holding) and (
                args.stage != "vision_static"
            )
            if need_handoff:
                handoff_info = perform_human_handoff(
                    cube,
                    vision=vision,
                    no_prompt=args.no_prompt,
                    out_dir=out_dir,
                )
            elif args.stage != "vision_static":
                if cube.normalize_holding_posture():
                    print(
                        "[INIT] 检测到持握臂处于非水平翻转姿态，已平滑归正回标准水平持握位。",
                        flush=True,
                    )
                cube.sync_free_park_from_fk()
                hold_meas = cube.ensure_holder_grip(verify=False)
                if vision is not None:
                    vision.roi_center_hint = cube.holder_centre()
                    pos, _ = cube.sense_cube_pose("in_hand")
                else:
                    pos = cube.rebase_to_holder()
                print(
                    f"[INIT] 跳过人递魔方，沿用当前 {cube.holder} 手持握状态 "
                    f"(free_park={cube.free_park}, 夹紧指令={cube.active_hold_command(cube.holder):.3f}, 实测={hold_meas:.3f})，"
                    f"魔方位置={np.round(pos, 4).tolist()}",
                    flush=True,
                )

            report = evaluate_atomic_action(
                args.stage,
                cube,
                vision=vision,
                trials=args.trials,
                direction=args.direction,
                roundtrip=args.roundtrip,
                vision_samples=args.vision_samples,
                out_dir=out_dir,
            )
            video_path: Optional[str] = None
            if args.save_video and vision is not None and vision.hud_frames:
                video_path = _save_video(
                    vision.hud_frames, out_dir / f"eval_{args.stage}_hud.mp4"
                )
            md_path, json_path = write_eval_report(
                out_dir, report, handoff_info=handoff_info, video_path=video_path
            )
            print(f"\n[REPORT] Markdown: {md_path}", flush=True)
            print(f"[REPORT] JSON    : {json_path}", flush=True)
            if video_path:
                print(f"[REPORT] Video   : {video_path}", flush=True)
            if report["trials_succeeded"] < report["trials_run"]:
                raise SystemExit(1)
            return

        # 3) Full closed-loop solve stage
        if args.stage == "solve":
            out_dir.mkdir(parents=True, exist_ok=True)
            scrambled, scramble = _scramble(args)
            solution, plan_result, endpoint_url, llm_model = _plan_solution(
                args, scrambled, scramble
            )
            print(
                f"[SOLVE] scramble ({len(scramble)}): {' '.join(scramble)}", flush=True
            )
            print(
                f"[SOLVE] solution ({len(solution)}): {' '.join(solution)}", flush=True
            )

            pickup_info: Optional[dict[str, Any]] = None
            init_mode = "already_holding" if args.already_holding else args.initial_mode
            if init_mode == "table":
                pickup_info = cube.pickup_from_table()
            elif init_mode == "handoff":
                pickup_info = perform_human_handoff(
                    cube, vision=vision, no_prompt=args.no_prompt, out_dir=out_dir
                )
            else:
                if cube.normalize_holding_posture():
                    print(
                        "[SOLVE] 检测到持握臂处于非水平翻转姿态，已平滑归正回标准水平持握位。",
                        flush=True,
                    )
                cube.sync_free_park_from_fk()
                hold_meas = cube.ensure_holder_grip(verify=False)
                if vision is not None:
                    vision.roi_center_hint = cube.holder_centre()
                    pos, _ = cube.sense_cube_pose("in_hand")
                else:
                    pos = cube.rebase_to_holder()
                print(
                    f"[SOLVE] 沿用当前 {cube.holder} 手持握状态 "
                    f"(free_park={cube.free_park}, 夹紧指令={cube.active_hold_command(cube.holder):.3f}, 实测={hold_meas:.3f})，"
                    f"魔方位置={np.round(pos, 4).tolist()}",
                    flush=True,
                )

            compiler = MoveToArmCompiler(holder=cube.holder, free_park=cube.free_park)
            exec_trace: list[dict[str, Any]] = []
            all_ops: list[Any] = []
            t_start = time.monotonic()

            def _exec_seq(label: str, moves: list[str]) -> None:
                if not moves:
                    return
                print(
                    f"[SOLVE] 执行 {label} ({len(moves)} 步): {' '.join(moves)}",
                    flush=True,
                )
                ops = compiler.execute_moves(cube, moves, verbose=True)
                all_ops.extend(ops)
                for row in compiler.last_execution_trace:
                    tagged = dict(row)
                    tagged["op_index"] = len(exec_trace) + 1
                    tagged["phase"] = label
                    exec_trace.append(tagged)

            if args.no_scramble:
                cube.cube.apply_moves(scramble)
            else:
                _exec_seq("scramble", scramble)
                if scramble and solution and not args.no_prompt:
                    print(
                        f"\n[SOLVE] 打乱阶段已完成 ({len(scramble)} 步: {' '.join(scramble)})，"
                        f"当前持握手={cube.holder} (free_park={cube.free_park})。",
                        flush=True,
                    )
                    print(
                        f"[SOLVE] 即将执行还原序列 ({len(solution)} 步): {' '.join(solution)}",
                        flush=True,
                    )
                    t_wait0 = time.monotonic()
                    input(
                        "[SOLVE] 请检查魔方状态，确认无误后按 Enter 开始还原（或 Ctrl-C 退出）..."
                    )
                    t_start += time.monotonic() - t_wait0
            _exec_seq("solve", solution)

            summary = {
                "solved": cube.cube.is_solved(),
                "total_wall_s": round(time.monotonic() - t_start, 2),
                "ops_executed": len(exec_trace),
                "control_steps": cube.stats.control_steps,
                "vision_queries": cube.stats.vision_queries,
                "twists": cube.stats.twists_executed,
                "handoffs": cube.stats.handoffs_executed,
                "reorients": cube.stats.reorients_executed,
                "perception_metrics": vision.summary_metrics()
                if vision is not None
                else None,
            }
            video_path = None
            if args.save_video and vision is not None and vision.hud_frames:
                video_path = _save_video(vision.hud_frames, out_dir / "solve_hud.mp4")
            md_p, js_p = _write_solve_trace(
                out_dir,
                args=args,
                endpoint_url=endpoint_url,
                llm_model=llm_model,
                scrambled=scrambled,
                scramble=scramble,
                solution=solution,
                plan_result=plan_result,
                ops=all_ops,
                exec_trace=exec_trace,
                vision_history=vision.history if vision is not None else None,
                pickup_info=pickup_info,
                summary=summary,
            )
            print(f"\n[REPORT] Markdown: {md_p}", flush=True)
            print(f"[REPORT] JSON    : {js_p}", flush=True)
            if video_path:
                print(f"[REPORT] Video   : {video_path}", flush=True)
            return

    except KeyboardInterrupt:
        with deferred_interrupts():
            print(
                "\n[INTERRUPT] 收到 Ctrl-C，正在安全刹停并保持当前关节姿态...",
                flush=True,
            )
            with contextlib.suppress(Exception):
                connection.hold()
        raise SystemExit(130)
    except R2CubeFault as err:
        with deferred_interrupts():
            print(f"\n[ERROR] R2CubeFault: {err}", file=sys.stderr, flush=True)
            with contextlib.suppress(Exception):
                connection.hold()
        raise SystemExit(1) from err
    except Exception as err:
        with deferred_interrupts():
            import traceback

            print(f"\n[ERROR] 未预期异常: {err}", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()
            with contextlib.suppress(Exception):
                connection.hold()
        raise
    finally:
        with deferred_interrupts():
            sys.stdout.flush()
            sys.stderr.flush()
            if vision is not None:
                with contextlib.suppress(Exception):
                    vision.close()
            with contextlib.suppress(Exception):
                connection.disconnect()


if __name__ == "__main__":
    _exit_code = 0
    try:
        main()
    except SystemExit as _exc:
        if isinstance(_exc.code, int):
            _exit_code = _exc.code
        elif _exc.code is not None:
            print(_exc.code, file=sys.stderr, flush=True)
            _exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_exit_code)
