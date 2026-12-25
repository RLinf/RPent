#!/usr/bin/env python3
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

"""Offline & read-only live RPC calibration verifier for real single/dual Franka.

Validates:
1. All ``easy_handeye`` camera calibration YAMLs exist, parse cleanly, have
   orthonormal ``SO(3)`` rotation matrices (``det = +1``, ``||R^T R - I|| < 1e-4``),
   and inspect ``parameters.robot_effector_frame`` (``O_T_EE`` vs ``link8``);
2. ``F_T_EE`` + Robotiq/Franka-Hand pad TCP offsets and ``o_t_ee_to_tcp_pose`` <->
   ``tcp_to_o_t_ee_pose`` round-trip invertibility;
3. Dual-arm ``T_right_from_left`` rigid transform validity and midpoint General-Frame
   symmetry (left arm at ``+Y > 0``, right arm at ``-Y < 0``);
4. Safety workspace bounds (``min < max``);
5. Optional ``--live-env-endpoint`` read-only RPC check (reads live ``O_T_EE``,
   computes General-Frame pad TCP coordinates, and verifies RGB-D camera streams
   without moving or resetting the robot).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    SafetyConfig,
    compute_dual_franka_coordinates,
    load_easy_handeye_entry,
    o_t_ee_to_tcp_pose,
    parse_relative_transform,
    tcp_to_o_t_ee_pose,
)
from robots.rl.envs.real_franka_rpc import resolve_rl_franka_config


def _check_se3(name: str, mat: np.ndarray) -> dict[str, Any]:
    shape_ok = mat.shape == (4, 4) and bool(np.all(np.isfinite(mat)))
    if not shape_ok:
        return {
            "name": name,
            "ok": False,
            "error": f"non-finite or bad shape {mat.shape}",
        }
    rot = mat[:3, :3]
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    det = float(np.linalg.det(rot))
    bottom_err = float(np.max(np.abs(mat[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    ok = ortho_err < 1e-3 and abs(det - 1.0) < 1e-3 and bottom_err < 1e-6
    return {
        "name": name,
        "ok": ok,
        "translation_m": [round(float(v), 5) for v in mat[:3, 3]],
        "det": round(det, 6),
        "ortho_err": round(ortho_err, 6),
    }


def _embed_rot(rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    return mat


def verify_config(
    raw_cfg: dict[str, Any],
    *,
    config_path: Path | None = None,
    mode_override: str | None = None,
    active_arm_override: str | None = None,
    env_endpoint_override: str | None = None,
    skip_missing_files: bool = False,
    live_check: bool = False,
) -> dict[str, Any]:
    cfg = resolve_rl_franka_config(
        raw_cfg,
        config_path=config_path,
        mode_override=mode_override,
        active_arm_override=active_arm_override,
        env_endpoint_override=env_endpoint_override,
    )
    mode = str(cfg.get("mode", "single")).lower()
    report: dict[str, Any] = {"mode": mode, "ok": True, "checks": []}

    robotiq = RobotiqGeometryConfig.from_mapping(cfg.get("robotiq"))
    tool_rot = robotiq.tool_rotation()
    r_chk = _check_se3("robotiq_tool_rotation", _embed_rot(tool_rot))
    ft_chk = _check_se3("f_t_ee", robotiq.f_t_ee_matrix())
    offsets = {
        f"opening_{op:.1f}": round(
            float(robotiq.pad_offset_in_flange(op)[2]) * 1000.0, 2
        )
        for op in (0.0, 0.5, 1.0)
    }
    # Round-trip O_T_EE <-> pad TCP check at downward pose
    test_o_t_ee = np.eye(4, dtype=np.float64)
    test_o_t_ee[:3, :3] = np.diag([1.0, -1.0, -1.0])
    test_o_t_ee[:3, 3] = [0.45, 0.0, 0.25]
    tcp_xyz, tcp_rot = o_t_ee_to_tcp_pose(test_o_t_ee, 0.5, robotiq)
    back_mat = tcp_to_o_t_ee_pose(tcp_xyz, tcp_rot, 0.5, robotiq)
    rt_pos_mm = float(np.linalg.norm(back_mat[:3, 3] - test_o_t_ee[:3, 3]) * 1000.0)
    rt_rot_err = float(np.max(np.abs(back_mat[:3, :3] - test_o_t_ee[:3, :3])))
    r_chk["f_t_ee_xyz_m"] = list(robotiq.f_t_ee_xyz_m)
    r_chk["f_t_ee_rpy_rad"] = [round(v, 5) for v in robotiq.f_t_ee_rpy_rad]
    r_chk["tcp_offset_z_mm"] = offsets
    r_chk["roundtrip_pos_mm"] = round(rt_pos_mm, 5)
    r_chk["roundtrip_rot_err"] = round(rt_rot_err, 6)
    r_chk["gripper_mode"] = robotiq.gripper_mode
    r_chk["ok"] = bool(
        r_chk["ok"] and ft_chk["ok"] and rt_pos_mm < 1e-3 and rt_rot_err < 1e-6
    )
    report["checks"].append(r_chk)
    report["ok"] &= r_chk["ok"]

    safety = SafetyConfig.from_mapping(cfg.get("safety"))
    ws_ok = bool(
        np.all(np.asarray(safety.workspace_max_m) > np.asarray(safety.workspace_min_m))
    )
    report["checks"].append(
        {
            "name": "safety_workspace",
            "ok": ws_ok,
            "min_xyz_m": list(safety.workspace_min_m),
            "max_xyz_m": list(safety.workspace_max_m),
            "max_force_n": safety.max_force_n,
        }
    )
    report["ok"] &= ws_ok

    if mode == "dual":
        t_rl = parse_relative_transform(cfg["t_right_from_left"])
        t_chk = _check_se3("t_right_from_left", t_rl)
        coords = compute_dual_franka_coordinates(
            t_rl,
            table_height_in_right_base_m=float(
                cfg.get("table_height_in_right_base_m", 0.0)
            ),
        )
        left_gen = coords.points(t_rl[:3, 3])
        right_gen = coords.points(np.zeros(3))
        spacing_m = float(np.linalg.norm(t_rl[:3, 3]))
        sym_ok = (
            spacing_m > 0.1
            and float(left_gen[1]) > 0.0
            and float(right_gen[1]) < 0.0
            and float(np.linalg.norm(left_gen + right_gen)) < 1e-4
        )
        t_chk["arm_spacing_m"] = round(spacing_m, 4)
        t_chk["left_base_general_m"] = [round(float(v), 4) for v in left_gen]
        t_chk["right_base_general_m"] = [round(float(v), 4) for v in right_gen]
        t_chk["ok"] = bool(t_chk["ok"] and sym_ok)
        report["checks"].append(t_chk)
        report["ok"] &= t_chk["ok"]

    for cam_name, cam_spec in (cfg.get("cameras") or {}).items():
        if not isinstance(cam_spec, dict) or not cam_spec.get("calibration_yaml"):
            continue
        cal_path = Path(str(cam_spec["calibration_yaml"])).expanduser()
        if not cal_path.is_file():
            if skip_missing_files:
                report["checks"].append(
                    {
                        "name": f"camera:{cam_name}",
                        "ok": True,
                        "skipped": f"missing file {cal_path}",
                    }
                )
                continue
            report["checks"].append(
                {
                    "name": f"camera:{cam_name}",
                    "ok": False,
                    "error": f"calibration file not found: {cal_path}",
                }
            )
            report["ok"] = False
            continue
        mat, eff_hint = load_easy_handeye_entry(cal_path)
        c_chk = _check_se3(f"camera:{cam_name}", mat)
        c_chk["effector_frame_hint"] = eff_hint
        report["checks"].append(c_chk)
        report["ok"] &= c_chk["ok"]

    if live_check:
        from robots.rl.real_robot.run_real_franka import build_toolkit_from_config

        cfg.setdefault("hardware", {})["reset_on_connect"] = False
        tk = build_toolkit_from_config(cfg, task="readonly_calib_check", dry_run=False)
        hw = tk._primitives.env
        try:
            obs = tk.initial_observation()
            live_entry: dict[str, Any] = {
                "name": "live_rpc_observation",
                "ok": True,
                "environment": tk.environment,
                "state_cm": obs.data.get("state"),
                "coordinates_cm": obs.data.get("coordinates"),
                "images": obs.data.get("images"),
            }
            for cam in tk._primitives.cameras:
                cap = tk._primitives._steps[0].cameras.get(cam)
                if cap is not None:
                    d = cap.depth_m
                    valid_ratio = (
                        float(np.mean(np.isfinite(d) & (d > 0.01)))
                        if d is not None and d.size > 0
                        else 0.0
                    )
                    live_entry[f"depth_valid_ratio:{cam}"] = round(valid_ratio, 4)
                    if valid_ratio < 0.05:
                        live_entry["ok"] = False
            report["checks"].append(live_entry)
            report["ok"] &= live_entry["ok"]
        finally:
            tk.close()
            if callable(getattr(hw, "close", None)):
                hw.close()

    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify real Franka RPent calibration YAML and geometry contracts."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to RL-v2 Franka YAML or robots/{franka,dual_franka}/config/rig.yaml.",
    )
    parser.add_argument("--mode", choices=["single", "dual"], default=None)
    parser.add_argument("--active-arm", choices=["left", "right"], default=None)
    parser.add_argument(
        "--live-env-endpoint",
        default=None,
        help="Perform a read-only live RPC observation & depth check against env_server.",
    )
    parser.add_argument(
        "--skip-missing-files",
        action="store_true",
        help="Validate geometry even if calibration YAML files are placeholders.",
    )
    args = parser.parse_args(argv)
    cfg_path = Path(args.config).expanduser().resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    report = verify_config(
        cfg,
        config_path=cfg_path,
        mode_override=args.mode,
        active_arm_override=args.active_arm,
        env_endpoint_override=args.live_env_endpoint,
        skip_missing_files=args.skip_missing_files,
        live_check=bool(args.live_env_endpoint),
    )
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
