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

"""Translate G2 gripper-center TCP waypoints to native HardIK joint targets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robocoliseum.motion_sensors import (
    resolve_tool_links,
    world_from_link,
)

ARMS = ("left", "right")
IK_END = {"left": "arm_l_end_link", "right": "arm_r_end_link"}
G2_GRIPPER_JOINT = {
    "left": "idx41_gripper_l_outer_joint1",
    "right": "idx81_gripper_r_outer_joint1",
}
G2_WAIST_YAW_JOINT = "idx05_body_joint5"
G2_WAIST_YAW_LIMITS = (-3.05, 3.05)

_JOINT_STEP_RAD = 0.15
_BOUNDED_POS_TOL_M = 5e-3
_MAX_BOUNDED_POS_TOL_M = 10e-3
_BOUNDED_ROT_TOL_RAD = 0.05
_TOOL_Z_FLIP_PI = np.diag([-1.0, -1.0, 1.0, 1.0])
_G2_SHOULDER = {
    "left": np.array([0.0, 0.0, 0.2435]),
    "right": np.array([0.0, 0.0, -0.2435]),
}
_WRIST_TO_TCP_M = 0.236450
_MAX_TCP_REACH_M = 0.838529
_MAX_WRIST_REACH_M = 0.602079
_WRIST_TRIGGER_M = 0.598
_WRIST_SAFE_M = 0.597
_MAX_AUTO_TILT_RAD = math.radians(35.0)
_WRIST_TILT_JUMP_RAD = 0.5
_CORRIDOR_DEV_M = (0.04, 0.065)
_CORRIDOR_DQ_RAD = (1.8, 2.2)
_CORRIDOR_Z_DIP_M = 0.015
_CORRIDOR_ROT_THRESH_RAD = 0.25


def joint_gripper_target(command: Any, open_angle: float) -> float | None:
    """Convert public gripper command to native joint angle; hold/0 preserves target."""
    if command == "hold" or command == 0:
        return None
    return (1.0 - command) * open_angle / 2


def _valid_row(row: np.ndarray | None) -> bool:
    return row is not None and row.shape == (1, 14) and bool(np.isfinite(row).all())


def _solver_limits(solver: Any) -> np.ndarray:
    return np.column_stack(
        [np.asarray(solver.lower, float), np.asarray(solver.upper, float)]
    )


def _seed_limit_summary(solver: Any, q: Any, sides: Any) -> dict[str, Any]:
    limits = _solver_limits(solver)
    names, q_arr = list(solver.joint_names), np.asarray(q, float)
    best: dict[str, Any] | None = None
    for side_idx, side in enumerate(ARMS):
        if side not in sides:
            continue
        for off in range(7):
            idx = side_idx * 7 + off
            lo_m = float(q_arr[idx] - limits[idx, 0])
            hi_m = float(limits[idx, 1] - q_arr[idx])
            margin, bound = (lo_m, "lower") if lo_m <= hi_m else (hi_m, "upper")
            if best is None or margin < best["seed_joint_margin_rad"]:
                best = {
                    "seed_nearest_joint": names[idx],
                    "seed_joint_bound": bound,
                    "seed_joint_margin_rad": margin,
                }
    return best or {}


def _candidate_seeds(
    env: Any, solver: Any, q_start: Any, active_sides: Any
) -> list[tuple[str, np.ndarray]]:
    limits = _solver_limits(solver)
    bases = [i * 7 for i, s in enumerate(ARMS) if s in active_sides]
    q0 = np.asarray(q_start, float)

    def clip(vec: Any) -> np.ndarray:
        return np.clip(np.asarray(vec, float), limits[:, 0] + 1e-3, limits[:, 1] - 1e-3)

    seeds: list[tuple[str, np.ndarray]] = [("measured", clip(q0))]
    if (init_arm := getattr(env, "init_arm", None)) is not None:
        arr = np.asarray(init_arm, float)
        if arr.shape == (14,) and np.isfinite(arr).all():
            seeds.append(("init_arm", clip(arr)))
    for label, j7 in (
        ("wrist_centered", None),
        ("wrist_flip_pos", math.pi),
        ("wrist_flip_neg", -math.pi),
    ):
        c = q0.copy()
        for b in bases:
            if j7 is None:
                c[b + 4 : b + 7] = 0.0
            else:
                c[b + 4 : b + 6] = 0.0
                c[b + 6] += j7
        seeds.append((label, clip(c)))
    for label, elb, roll in (
        ("elbow_bent", -1.1, 0.0),
        ("elbow_mid_roll_pos", -0.85, 0.5),
        ("elbow_mid_roll_neg", -0.85, -0.5),
    ):
        c = q0.copy()
        for b in bases:
            c[b + 3] = min(c[b + 3] - 0.4, elb)
            c[b + 2] += roll
        seeds.append((label, clip(c)))
    return seeds


def _bisect_waist_yaw(
    side: str, pt: Any, max_reach_m: float
) -> tuple[float, float, float | None]:
    sign = 1.0 if side == "left" else -1.0
    sh_z = 0.2435 * sign
    px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
    delta_opt = math.atan2(-sign * px, sign * pz)

    def dist_at(d: float) -> float:
        return math.sqrt(
            (px + sh_z * math.sin(d)) ** 2 + py * py + (pz - sh_z * math.cos(d)) ** 2
        )

    d_cur, d_opt = dist_at(0.0), dist_at(delta_opt)
    if d_opt > max_reach_m:
        return d_cur, d_opt, None
    lo, hi, target_r = 0.0, delta_opt, max_reach_m - 0.005
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if dist_at(mid) <= target_r:
            hi = mid
        else:
            lo = mid
    return d_cur, d_opt, (None if abs(hi) < 0.02 else hi)


def _waist_in_limits(current_yaw: float | None, delta: float) -> bool:
    if current_yaw is None:
        return True
    lo, hi = G2_WAIST_YAW_LIMITS
    return lo <= float(current_yaw) + delta <= hi


def _wrist_geom(side: str, w_goal: np.ndarray, m_from_w: np.ndarray):
    goal_arm = m_from_w @ w_goal
    p_tcp, z_hat = goal_arm[:3, 3], goal_arm[:3, 2]
    p_sh = _G2_SHOULDER[side]
    vec = p_tcp - p_sh
    p_wrist = p_tcp - _WRIST_TO_TCP_M * z_hat
    return (
        goal_arm,
        p_tcp,
        z_hat,
        vec,
        p_wrist,
        float(np.linalg.norm(vec)),
        float(np.linalg.norm(p_wrist - p_sh)),
    )


def _project_wrist_reach(
    side: str,
    w_goal: np.ndarray,
    m_from_w: np.ndarray,
    w_from_m: np.ndarray,
    *,
    max_tilt_rad: float = _MAX_AUTO_TILT_RAD,
    max_tcp_m: float = 0.835,
) -> tuple[np.ndarray, float, float, float] | None:
    goal_arm, _, z_hat, vec, _, d_tcp, d_wrist = _wrist_geom(side, w_goal, m_from_w)
    if not (
        1e-6 < d_tcp <= max_tcp_m
        and d_wrist > _WRIST_TRIGGER_M
        and float(w_goal[2, 2]) <= 0.3
    ):
        return None
    v_hat = vec / d_tcp
    r = _WRIST_SAFE_M
    if d_tcp > _WRIST_TO_TCP_M + r:
        r = min(_MAX_WRIST_REACH_M - 0.001, d_tcp - _WRIST_TO_TCP_M + 5e-4)
    cos_req = (d_tcp**2 + _WRIST_TO_TCP_M**2 - r**2) / (2.0 * d_tcp * _WRIST_TO_TCP_M)
    if not (-1.0 <= cos_req <= 1.0):
        return None
    delta_theta = math.acos(
        float(np.clip(np.dot(z_hat, v_hat), -1.0, 1.0))
    ) - math.acos(cos_req)
    if not (0.0 < delta_theta <= max_tilt_rad):
        return None
    axis = np.cross(z_hat, v_hat)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-6:
        for ref in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
            axis = np.cross(v_hat, ref)
            if (norm := float(np.linalg.norm(axis))) > 1e-6:
                break
        if norm <= 1e-6:
            return None
    r_cand = (
        w_from_m[:3, :3]
        @ Rotation.from_rotvec((delta_theta / norm) * axis).as_matrix()
        @ goal_arm[:3, :3]
    )
    if float(r_cand[2, 2]) > 0.3:
        return None
    return r_cand, math.degrees(delta_theta), d_tcp, d_wrist


def _wrist_reach_diagnostic(
    side: str,
    w_goal: np.ndarray,
    m_from_w: np.ndarray,
    w_from_m: np.ndarray,
    *,
    current_yaw: float | None = None,
) -> dict[str, Any]:
    _, p_tcp, _, _, p_wrist, d_tcp, d_wrist = _wrist_geom(side, w_goal, m_from_w)
    info: dict[str, Any] = {
        "shoulder_to_tcp_m": round(d_tcp, 4),
        "shoulder_to_wrist_m": round(d_wrist, 4),
    }
    if d_tcp > _MAX_TCP_REACH_M:
        d_cur, d_opt, delta = _bisect_waist_yaw(side, p_tcp, _MAX_TCP_REACH_M)
        if d_opt > _MAX_TCP_REACH_M:
            info["hint"] = (
                f"Target TCP is {d_cur:.3f}m from {side} shoulder (max {_MAX_TCP_REACH_M:.3f}m; "
                f"min {d_opt:.3f}m even after rotating waist); choose a closer grasp point."
            )
        elif delta is not None:
            if not _waist_in_limits(current_yaw, delta):
                info["hint"] = (
                    f"Target TCP is {d_cur:.3f}m from {side} shoulder (max {_MAX_TCP_REACH_M:.3f}m); "
                    f"needed waist turn ({delta:+.2f} rad) exceeds waist limits {list(G2_WAIST_YAW_LIMITS)}; "
                    f"try switching arm."
                )
            else:
                direction = "left" if delta > 0 else "right"
                info["hint"] = (
                    f"Target TCP is {d_cur:.3f}m from {side} shoulder (max {_MAX_TCP_REACH_M:.3f}m); "
                    f"rotate waist {direction} by ~{delta:+.2f} rad via move_torso(delta_yaw_rad={delta:+.2f})."
                )
        return info

    _, _, dw_raw = _bisect_waist_yaw(side, p_wrist, _MAX_WRIST_REACH_M)
    dw = (
        dw_raw
        if (dw_raw is not None and _waist_in_limits(current_yaw, dw_raw))
        else None
    )
    proj = _project_wrist_reach(
        side,
        w_goal,
        m_from_w,
        w_from_m,
        max_tilt_rad=math.pi,
        max_tcp_m=_MAX_TCP_REACH_M,
    )
    if proj is not None:
        r_cand, deg, d_tcp, d_wrist = proj
        quat = [round(float(x), 4) for x in Rotation.from_matrix(r_cand).as_quat()]
        info.update(suggested_quaternion_xyzw=quat, suggested_tilt_deg=round(deg, 1))
        hint = (
            f"Wrist center exceeds {_MAX_WRIST_REACH_M:.3f}m reach by {(d_wrist - _MAX_WRIST_REACH_M) * 1000:.1f}mm "
            f"while TCP ({d_tcp:.3f}m) is reachable; closest reachable WORLD quaternion_xyzw={quat} "
            f"({deg:.1f} deg tilt) at this position."
        )
        if deg > 20.0 and dw is not None:
            hint += f" Or rotate waist {'left' if dw > 0 else 'right'} via move_torso(delta_yaw_rad={dw:+.2f})."
        info["hint"] = hint
    elif d_wrist > _MAX_WRIST_REACH_M:
        if dw is not None:
            info["hint"] = (
                f"Wrist center is {d_wrist:.3f}m from {side} shoulder (max {_MAX_WRIST_REACH_M:.3f}m); "
                f"rotate waist {'left' if dw > 0 else 'right'} by ~{dw:+.2f} rad via "
                f"move_torso(delta_yaw_rad={dw:+.2f}), or tilt approach / switch arm."
            )
        else:
            info["hint"] = (
                f"Wrist center is {d_wrist:.3f}m from {side} shoulder (max {_MAX_WRIST_REACH_M:.3f}m) "
                f"while TCP is {d_tcp:.3f}m; tilt tool orientation toward the shoulder (e.g., from "
                f"robot.base.reference_grasp_orientations_xyzw), rotate waist, or switch arm."
            )
    elif d_wrist < 0.28:
        info["hint"] = (
            f"Wrist center is very close to {side} shoulder ({d_wrist:.3f}m); "
            f"elbow/shoulder fold limit may block retract—move slightly away from torso."
        )
    return info


def _end_chunks(
    mat: np.ndarray, m_from_w: np.ndarray, tcp_from_end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    def _pack(g: np.ndarray) -> np.ndarray:
        return np.c_[g[:, :3, 3], Rotation.from_matrix(g[:, :3, :3]).as_quat()]

    return (
        _pack(m_from_w @ mat @ tcp_from_end),
        _pack(m_from_w @ mat @ _TOOL_Z_FLIP_PI @ tcp_from_end),
    )


def _max_dq(q_a: Any, q_b: Any, targets: Any) -> float:
    a, b = np.asarray(q_a, float), np.asarray(q_b, float)
    return max(
        float(np.max(np.abs(a[i * 7 : (i + 1) * 7] - b[i * 7 : (i + 1) * 7])))
        for i, s in enumerate(ARMS)
        if s in targets
    )


def _pack_arm_targets(arr: np.ndarray, targets: Any) -> dict[str, list[list[float]]]:
    return {
        s: arr[:, i * 7 : (i + 1) * 7].tolist()
        for i, s in enumerate(ARMS)
        if s in targets
    }


def _corridor_safe(
    solver: Any,
    q0: np.ndarray,
    ep_q: np.ndarray,
    chunks: dict[str, list[list[float]]],
    targets: dict[str, Any],
    start_poses: dict[str, np.ndarray],
    matrices: dict[str, np.ndarray],
    w_from_m: np.ndarray,
    end_from_tcps: dict[str, np.ndarray],
    *,
    max_dev: float,
    max_dq: float,
) -> bool:
    if _max_dq(ep_q, q0, targets) > max_dq:
        return False
    for idx in range(len(next(iter(chunks.values())))):
        qr = q0.copy()
        for i, s in enumerate(ARMS):
            if s in chunks:
                qr[i * 7 : (i + 1) * 7] = chunks[s][idx]
        try:
            fk = solver.compute_eef(qr)
        except Exception:
            return False
        for s in targets:
            p7 = np.asarray(fk[s], float)
            if p7.shape != (7,) or not np.isfinite(p7).all():
                return False
            m_end = np.eye(4)
            m_end[:3, 3] = p7[:3]
            m_end[:3, :3] = Rotation.from_quat(p7[[4, 5, 6, 3]]).as_matrix()
            tcp = (w_from_m @ m_end @ end_from_tcps[s])[:3, 3]
            p0, p1 = start_poses[s][:3, 3], matrices[s][-1, :3, 3]
            if float(tcp[2]) < min(float(p0[2]), float(p1[2])) - _CORRIDOR_Z_DIP_M:
                return False
            seg = p1 - p0
            l2 = float(np.dot(seg, seg))
            t = (
                float(np.clip(np.dot(tcp - p0, seg) / l2, 0.0, 1.0))
                if l2 > 1e-12
                else 0.0
            )
            if float(np.linalg.norm(tcp - (p0 + t * seg))) > max_dev:
                return False
    return True


def _validate_targets(
    targets: dict[str, Any], max_steps: int | None
) -> tuple[dict[str, np.ndarray], int]:
    if not targets or set(targets) - set(ARMS):
        raise ValueError("expected left or right arm targets")
    horizon = len(next(iter(targets.values())))
    if not 1 <= horizon <= 1000:
        raise ValueError("IK requires 1 to 1000 waypoints")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    mats: dict[str, np.ndarray] = {}
    for side, path in targets.items():
        mat = np.asarray(path, float)
        if mat.shape != (horizon, 4, 4) or not np.isfinite(mat).all():
            raise ValueError("paired paths must contain equally many finite 4x4 poses")
        rot = mat[:, :3, :3]
        if (
            not np.allclose(mat[:, 3], [0, 0, 0, 1])
            or not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rot), 1.0, atol=1e-5)
        ):
            raise ValueError("IK targets must be rigid transforms")
        mats[side] = mat
    return mats, horizon


def solve_native_ik(
    env: Any,
    targets: dict[str, Any],
    *,
    allow_joint_interpolation: bool = False,
    allow_corridor_joint_interpolation: bool = False,
    allow_symmetry_flip: bool = True,
    allow_wrist_tilt: bool = False,
    max_wrist_tilt_rad: float | None = None,
    bounded_pos_tol_m: float | None = None,
    joint_step_rad: float | None = None,
    probe_endpoint: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Plan world TCP waypoints from one paused control boundary without stepping."""
    from geniesim_benchmark.utils.eef_control import eef_poses_to_joints
    from geniesim_benchmark.utils.hard_ik import IKConvergenceError

    if not env.api_core.physics_paused:
        raise RuntimeError("IK requires a paused environment")
    matrices, horizon = _validate_targets(targets, max_steps)
    core, solver = env.api_core, env.ikfk_solver
    if solver.frame != "arm_base_link" or solver.arm_dof != 7:
        raise ValueError("unsupported G2 solver frame or joint layout")
    tools = resolve_tool_links(env)
    bundle = core.run_on_render_loop(
        core._get_obs_bundle,
        None,
        None,
        [solver.frame, *IK_END.values(), *tools.values()],
        True,
    )
    poses = bundle["link_poses"]
    w_from_m = world_from_link(poses[solver.frame])
    m_from_w = np.linalg.inv(w_from_m)
    q_start = np.array(
        [float(bundle["joint_state"][k]) for k in solver.joint_names], float
    )
    fk = solver.compute_eef(q_start.tolist())

    chunks: dict[str, np.ndarray] = {}
    flipped: dict[str, np.ndarray] = {}
    start_poses: dict[str, np.ndarray] = {}
    end_from_tcps: dict[str, np.ndarray] = {}
    tcp_from_ends: dict[str, np.ndarray] = {}
    for side in ARMS:
        if side in matrices:
            w_tcp = world_from_link(poses[tools[side]])
            w_end = world_from_link(poses[IK_END[side]])
            tcp_from_end = np.linalg.solve(w_tcp, w_end)
            tcp_from_ends[side] = tcp_from_end
            end_from_tcps[side] = np.linalg.inv(tcp_from_end)
            start_poses[side] = w_tcp
            chunks[side], flipped[side] = _end_chunks(
                matrices[side], m_from_w, tcp_from_end
            )
        else:
            seed = np.asarray(fk[side], float)
            chunks[side] = flipped[side] = np.repeat(
                seed[[0, 1, 2, 4, 5, 6, 3]][None], horizon, axis=0
            )

    pos_tol = (
        _BOUNDED_POS_TOL_M
        if bounded_pos_tol_m is None
        else max(
            _BOUNDED_POS_TOL_M, min(_MAX_BOUNDED_POS_TOL_M, float(bounded_pos_tol_m))
        )
    )
    tol_label = f"bounded_{int(round(pos_tol * 1000))}mm"
    step_limit = _JOINT_STEP_RAD if joint_step_rad is None else float(joint_step_rad)

    def _call_ik(
        lr: np.ndarray, rr: np.ndarray, seed: Any, tol: float | None = None
    ) -> np.ndarray:
        if tol is None:
            return eef_poses_to_joints(solver, lr, rr, seed, solver.frame)
        op, orot = solver.position_tolerance_m, solver.rotation_tolerance_rad
        try:
            solver.position_tolerance_m = max(float(op), float(tol))
            solver.rotation_tolerance_rad = max(float(orot), _BOUNDED_ROT_TOL_RAD)
            return eef_poses_to_joints(solver, lr, rr, seed, solver.frame)
        finally:
            solver.position_tolerance_m, solver.rotation_tolerance_rad = op, orot

    def _solve_step(
        lr: np.ndarray, rr: np.ndarray, seed: Any
    ) -> tuple[np.ndarray | None, bool, BaseException | None]:
        try:
            return _call_ik(lr, rr, seed), False, None
        except IKConvergenceError:
            try:
                return _call_ik(lr, rr, seed, pos_tol), True, None
            except IKConvergenceError as bexc:
                return None, False, bexc

    def _solve_cartesian(
        ch: dict[str, np.ndarray],
        *,
        try_alt_seeds: bool = False,
        max_jump: float | None = None,
    ) -> tuple[np.ndarray, int | None, str | None, bool, Any]:
        out, q_cur = np.empty((horizon, 14), float), q_start.tolist()
        used_b = False
        for idx in range(horizon):
            lr, rr = ch["left"][idx : idx + 1], ch["right"][idx : idx + 1]
            row, step_b, exc = _solve_step(lr, rr, q_cur)
            used_b = used_b or step_b
            if (
                row is None
                and try_alt_seeds
                and all(
                    _wrist_geom(s, matrices[s][idx], m_from_w)[6] <= _MAX_WRIST_REACH_M
                    for s in targets
                )
            ):
                for _, alt in _candidate_seeds(env, solver, q_cur, targets)[2:5]:
                    cand, _, _ = _solve_step(lr, rr, alt)
                    if (
                        _valid_row(cand)
                        and _max_dq(cand[0], q_cur, targets) <= step_limit
                    ):  # type: ignore[index]
                        row = cand
                        break
            if row is None or (
                max_jump is not None
                and (not _valid_row(row) or _max_dq(row[0], q_cur, targets) > max_jump)  # type: ignore[index]
            ):
                return out, idx, str(exc), used_b, q_cur
            if not _valid_row(row):
                raise RuntimeError("native IK returned an invalid joint target")
            out[idx] = q_cur = row[0]
        return out, None, None, used_b, q_cur

    result, failed_idx, failed_reason, used_bounded, q = _solve_cartesian(
        chunks, try_alt_seeds=not allow_joint_interpolation
    )

    if failed_idx is None:
        diag: dict[str, Any] = {
            "stage": "ik",
            "plan_mode": "cartesian",
            "waypoints": horizon,
        }
        if used_bounded:
            diag["ik_tolerance_mode"] = tol_label
        return {
            "ok": True,
            "arm_targets": _pack_arm_targets(result, targets),
            "diagnostic": diag,
        }

    large_rot = (
        max(
            (
                float(
                    np.linalg.norm(
                        Rotation.from_matrix(
                            matrices[s][-1, :3, :3] @ start_poses[s][:3, :3].T
                        ).as_rotvec()
                    )
                )
                for s in targets
            ),
            default=0.0,
        )
        >= _CORRIDOR_ROT_THRESH_RAD
    )
    corridor_dev, corridor_dq = (
        _CORRIDOR_DEV_M[int(large_rot)],
        _CORRIDOR_DQ_RAD[int(large_rot)],
    )

    def _find_endpoint(
        c_in: dict[str, np.ndarray], f_in: dict[str, np.ndarray]
    ) -> tuple[np.ndarray | None, str | None, bool, str | None, str | None]:
        seeds = _candidate_seeds(env, solver, q_start, targets)
        variants = [(False, c_in), *([(True, f_in)] if allow_symmetry_flip else [])]
        ep_err: str | None = None
        for m_label, m_tol in (("strict", None), (tol_label, pos_tol)):
            for fl, ch in variants:
                lg, rg = ch["left"][-1:], ch["right"][-1:]
                for s_name, s_q in seeds:
                    try:
                        row = _call_ik(lg, rg, s_q, m_tol)
                    except IKConvergenceError as exc:
                        ep_err = str(exc)
                        continue
                    if not _valid_row(row):
                        raise RuntimeError("native IK returned an invalid joint target")
                    return row[0], s_name, fl, m_label, None
        return None, None, False, None, ep_err

    def _try_joint_space(
        c_in: dict[str, np.ndarray],
        f_in: dict[str, np.ndarray],
        *,
        tilt_deg: float | None = None,
        r_cand: np.ndarray | None = None,
    ) -> tuple[dict[str, Any] | None, np.ndarray | None, str | None, bool]:
        ep_q, ep_seed, ep_flip, ep_tol, ep_err = _find_endpoint(c_in, f_in)
        if ep_q is None:
            return None, None, ep_err, False
        needed = max(1, math.ceil(_max_dq(ep_q, q_start, targets) / step_limit))
        steps = needed if max_steps is None else min(needed, max_steps)
        interp = (
            q_start[None, :]
            + (np.arange(1, steps + 1)[:, None] / float(needed))
            * (ep_q - q_start)[None, :]
        )
        js_chunks = _pack_arm_targets(interp, targets)
        if not allow_joint_interpolation and not _corridor_safe(
            solver,
            q_start,
            ep_q,
            js_chunks,
            targets,
            start_poses,
            matrices,
            w_from_m,
            end_from_tcps,
            max_dev=corridor_dev,
            max_dq=corridor_dq,
        ):
            return None, ep_q, ep_err, True
        js_diag: dict[str, Any] = {
            "stage": "ik",
            "plan_mode": "joint_space",
            "waypoints": steps,
            "cartesian_failed_waypoint_1based": failed_idx + 1,
            "cartesian_waypoint_count": horizon,
            "endpoint_seed": ep_seed,
        }
        if tilt_deg is not None and r_cand is not None:
            r_eff = r_cand @ _TOOL_Z_FLIP_PI[:3, :3] if ep_flip else r_cand
            js_diag.update(
                ik_tolerance_mode="wrist_reach_tilt_relaxed",
                wrist_tilt_deg=round(tilt_deg, 1),
                effective_goal_quaternion_xyzw=[
                    float(x) for x in Rotation.from_matrix(r_eff).as_quat()
                ],
            )
        if not allow_joint_interpolation:
            js_diag["corridor_checked"] = True
        if ep_flip:
            js_diag["orientation_symmetry_flip_z_pi"] = True
        if tilt_deg is None and ep_tol and ep_tol != "strict":
            js_diag["ik_tolerance_mode"] = ep_tol
        return (
            {"ok": True, "arm_targets": js_chunks, "diagnostic": js_diag},
            ep_q,
            None,
            False,
        )

    allow_js = allow_joint_interpolation or allow_corridor_joint_interpolation
    ep_q, ep_reason, corridor_rejected = None, None, False
    if allow_js:
        js_plan, ep_q, ep_reason, corridor_rejected = _try_joint_space(chunks, flipped)
        if js_plan is not None:
            return js_plan
    elif probe_endpoint and failed_idx + 1 < horizon:
        probe, _, p_exc = _solve_step(
            chunks["left"][-1:], chunks["right"][-1:], q_start
        )
        if _valid_row(probe):
            ep_q = probe[0]  # type: ignore[index]
        elif p_exc is not None:
            ep_reason = str(p_exc)
    elif probe_endpoint:
        ep_reason = failed_reason

    if allow_wrist_tilt and len(targets) == 1:
        side = next(iter(targets))
        max_tilt = (
            _MAX_AUTO_TILT_RAD
            if max_wrist_tilt_rad is None
            else max(0.0, min(_MAX_AUTO_TILT_RAD, float(max_wrist_tilt_rad)))
        )
        proj = _project_wrist_reach(
            side,
            matrices[side][-1],
            m_from_w,
            w_from_m,
            max_tilt_rad=max_tilt,
            max_tcp_m=_MAX_TCP_REACH_M - 0.001,
        )
        if proj is not None:
            r_cand, tilt_deg, _, _ = proj
            r_start = start_poses[side][:3, :3]
            rotvec = Rotation.from_matrix(r_cand @ r_start.T).as_rotvec()
            fracs = np.arange(1, horizon + 1, dtype=float) / float(horizon)
            p_mat = np.repeat(np.eye(4)[None], horizon, axis=0)
            p_mat[:, :3, 3] = matrices[side][:, :3, 3]
            p_mat[:, :3, :3] = (
                Rotation.from_rotvec(fracs[:, None] * rotvec).as_matrix() @ r_start
            )
            p_ch, p_fl = dict(chunks), dict(flipped)
            p_ch[side], p_fl[side] = _end_chunks(p_mat, m_from_w, tcp_from_ends[side])
            p_res, p_fail, _, _, _ = _solve_cartesian(
                p_ch, max_jump=_WRIST_TILT_JUMP_RAD
            )
            if p_fail is None:
                return {
                    "ok": True,
                    "arm_targets": _pack_arm_targets(p_res, targets),
                    "diagnostic": {
                        "stage": "ik",
                        "plan_mode": "cartesian",
                        "waypoints": horizon,
                        "ik_tolerance_mode": "wrist_reach_tilt_relaxed",
                        "wrist_tilt_deg": round(tilt_deg, 1),
                        "effective_goal_quaternion_xyzw": [
                            float(x) for x in Rotation.from_matrix(r_cand).as_quat()
                        ],
                    },
                }
            if allow_js:
                proj_js, _, _, _ = _try_joint_space(
                    p_ch, p_fl, tilt_deg=tilt_deg, r_cand=r_cand
                )
                if proj_js is not None:
                    return proj_js

    diagnostic: dict[str, Any] = {
        "stage": "ik",
        "reason": failed_reason,
        "failed_waypoint_1based": failed_idx + 1,
        "waypoint_count": horizon,
        "steps_dispatched": 0,
    }
    want_probe = allow_js or probe_endpoint
    if want_probe:
        diagnostic["endpoint_reachable"] = ep_q is not None
        if ep_reason is not None and ep_q is None:
            diagnostic["endpoint_reason"] = ep_reason
        if any(float(matrices[s][-1, 2, 2]) > 0.3 for s in targets):
            diagnostic["tool_z_points_upward"] = True
            diagnostic["hint"] = (
                "requested tool +Z points upward; start from "
                "robot.base.reference_grasp_orientations_xyzw or the measured tool pose"
            )
        elif len(targets) == 1:
            side = next(iter(targets))
            js = bundle.get("joint_state") or {}
            cur_yaw = (
                float(js[G2_WAIST_YAW_JOINT]) if G2_WAIST_YAW_JOINT in js else None
            )
            diagnostic.update(
                _wrist_reach_diagnostic(
                    side, matrices[side][-1], m_from_w, w_from_m, current_yaw=cur_yaw
                )
            )
    diagnostic.update(_seed_limit_summary(solver, q, targets))
    if want_probe and "hint" not in diagnostic:
        if diagnostic.get("endpoint_reachable") is True:
            tail = (
                "failed IK and joint-space fallback exceeded the safe Cartesian corridor; "
                "use move_pose in free space or split into shorter waypoints."
                if corridor_rejected
                else "failed IK; use move_pose (joint-space planning) or split into shorter waypoints."
            )
            diagnostic["hint"] = (
                f"Endpoint is reachable, but straight-line waypoint {failed_idx + 1}/{horizon} {tail}"
            )
        elif (
            diagnostic.get("seed_joint_margin_rad") is not None
            and float(diagnostic["seed_joint_margin_rad"]) <= 0.02
        ):
            diagnostic["hint"] = (
                f"Joint {diagnostic['seed_nearest_joint']} is pinned near its {diagnostic['seed_joint_bound']} limit "
                f"(margin {float(diagnostic['seed_joint_margin_rad']):.3f} rad); change target orientation "
                "(e.g., rotate jaw yaw or use a reference orientation) or retract slightly before rotating."
            )
        else:
            diagnostic["hint"] = (
                "Target pose failed IK at this position/orientation (joint or kinematic limit); "
                "adjust orientation, shorten step, rotate waist, or switch arm."
            )
    return {"ok": False, "arm_targets": {}, "diagnostic": diagnostic}
