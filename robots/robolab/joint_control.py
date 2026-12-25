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

"""Measure the DROID TCP and solve single-step IK under soft joint limits."""

from typing import Any

import numpy as np

from rpent.spatial.orientation import to_wxyz, to_xyzw

from .tcp_calibration import (
    POSE_CONTRACT,
    native_from_tcp,
    tcp_from_native,
    validate_asset,
)

DEFAULT_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
_MAX_PROACTIVE_NULLSPACE_RAD = 0.03
_MAX_BARRIER_NULLSPACE_RAD = 0.05
_MAX_ESCAPE_NULLSPACE_RAD = 0.15
_WEIGHTED_DLS_LAMBDA = 0.05
_MIN_PROGRESS_RATIO = 0.95
_MIN_PROGRESS_STEP_RAD = 1e-4


def _host_array(tensor: Any) -> np.ndarray:
    return tensor.detach().cpu().numpy().copy()


def _has_task_progress(jacobian, dq, dx_target, *, max_step_rad):
    """Verify a joint step is bounded and strictly reduces first-order Cartesian error."""
    step_inf = float(np.max(np.abs(dq)))
    if step_inf < _MIN_PROGRESS_STEP_RAD or step_inf > max_step_rad:
        return False
    err_before = float(np.linalg.norm(dx_target))
    if err_before <= 1e-9:
        return False
    dx_actual = jacobian @ dq
    if float(np.dot(dx_actual, dx_target)) <= 0.0:
        return False
    err_after = float(np.linalg.norm(dx_target - dx_actual))
    return err_after < err_before * _MIN_PROGRESS_RATIO


def _weighted_dls_step(jacobian, dx_target, weights, damping=_WEIGHTED_DLS_LAMBDA):
    """Compute dq = W J^T (J W J^T + lambda^2 I)^-1 dx_target."""
    jac_w = jacobian * weights[None, :]
    gram = jac_w @ jac_w.T + (damping**2) * np.eye(jacobian.shape[0])
    return jac_w.T @ np.linalg.solve(gram, dx_target)


def _violated_joints(joints, candidate, limits):
    low, high = limits[:, 0], limits[:, 1]
    violations = []
    for index, (q, target, lo, hi) in enumerate(zip(joints, candidate, low, high)):
        if target < lo or target > hi:
            bound = "lower" if target < lo else "upper"
            excess = float(lo - target) if target < lo else float(target - hi)
            name = DEFAULT_JOINT_NAMES[index]
            violations.append(
                {
                    "joint": name,
                    "current_rad": float(q),
                    "candidate_rad": float(target),
                    "limit_rad": [float(lo), float(hi)],
                    "bound": bound,
                    "excess_rad": excess,
                }
            )
    return violations


def _feasible_alpha_interval(base, direction, low, high):
    """Exact scalar interval [lo, hi] keeping base + alpha * direction in [low, high]."""
    alpha_lo, alpha_hi = -np.inf, np.inf
    for value, step, lo, hi in zip(base, direction, low, high):
        if abs(step) <= 1e-12:
            if value < lo or value > hi:
                return None
            continue
        bound_a = (lo - value) / step
        bound_b = (hi - value) / step
        alpha_lo = max(alpha_lo, min(bound_a, bound_b))
        alpha_hi = min(alpha_hi, max(bound_a, bound_b))
        if alpha_lo > alpha_hi:
            return None
    return float(alpha_lo), float(alpha_hi)


def _nullspace_projector(jacobian, rcond=1e-4):
    """Exact orthogonal nullspace projector N = V_null V_null^T via SVD (J @ N == 0)."""
    jac = np.asarray(jacobian, dtype=np.float64)
    _, singular_values, vh = np.linalg.svd(jac, full_matrices=True)
    if singular_values.size == 0 or singular_values[0] <= 0.0:
        return np.eye(jac.shape[1])
    tol = max(jac.shape) * rcond * singular_values[0]
    rank = int(np.sum(singular_values > tol))
    null_basis = vh[rank:]
    if null_basis.size == 0:
        return np.zeros((jac.shape[1], jac.shape[1]))
    return null_basis.T @ null_basis


def resolve_ik_candidate(
    joints: np.ndarray,
    candidate: np.ndarray,
    jacobian: np.ndarray,
    limits: np.ndarray,
) -> tuple[np.ndarray | None, dict]:
    """Resolve a 7-DOF DLS candidate inside soft joint limits using nullspace redundancy.

    Returns (resolved_joints, info). When no legal target exists inside `limits`,
    returns (None, {"violated_joints": [...]}).
    """
    q = np.asarray(joints, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    lim = np.asarray(limits, dtype=np.float64)
    low, high = lim[:, 0], lim[:, 1]
    mid = 0.5 * (low + high)
    half_span = np.maximum(0.5 * (high - low), 1e-6)
    null_proj = _nullspace_projector(jacobian)
    dq_task = cand - q

    def in_limits(vec):
        return bool(np.all(vec >= low) and np.all(vec <= high))

    # Center redundant joints gently, with a stronger barrier near soft limits.
    if in_limits(cand):
        normalized = (cand - mid) / half_span
        margin_frac = np.minimum((cand - low) / half_span, (high - cand) / half_span)
        barrier = 1.0 + 3.0 * np.maximum(0.0, 0.25 - margin_frac) / 0.25
        gradient = -(normalized / half_span) * barrier
        null_dir = null_proj @ gradient
        max_abs = float(np.max(np.abs(null_dir)))
        if max_abs > 1e-9:
            max_proactive = (
                _MAX_BARRIER_NULLSPACE_RAD
                if np.any(margin_frac < 0.15)
                else _MAX_PROACTIVE_NULLSPACE_RAD
            )
            step = null_dir * min(1.0, max_proactive / max_abs)
            # Scale down if the gentle centering step would touch any boundary.
            interval = _feasible_alpha_interval(cand, step, low, high)
            if interval is not None:
                alpha_lo, alpha_hi = interval
                alpha = min(1.0, alpha_hi)
                if alpha > 0.0 and alpha >= alpha_lo:
                    adjusted = cand + alpha * step
                    if in_limits(adjusted):
                        return adjusted, {
                            "adjusted": True,
                            "mode": "proactive_nullspace",
                        }
        return cand.copy(), {"adjusted": False, "mode": "direct"}

    # Try a nullspace correction before shortening the task step.
    margin = np.minimum(0.02, 0.05 * half_span)
    for scale in (1.0, 0.5, 0.25):
        base = q + scale * dq_task
        if in_limits(base):
            return base, {"adjusted": True, "mode": f"scaled_{scale}"}
        pull = np.clip(base, low + margin, high - margin) - base
        gradient = pull + 0.05 * ((mid - base) / half_span)
        null_dir = null_proj @ gradient
        max_abs = float(np.max(np.abs(null_dir)))
        if max_abs <= 1e-9:
            continue
        unit_dir = null_dir / max_abs
        interval = _feasible_alpha_interval(base, unit_dir, low, high)
        if interval is None:
            continue
        alpha_lo, alpha_hi = interval
        # Bound nullspace joint jump to keep single-step motion smooth and safe.
        clamped_lo = max(alpha_lo, -_MAX_ESCAPE_NULLSPACE_RAD)
        clamped_hi = min(alpha_hi, _MAX_ESCAPE_NULLSPACE_RAD)
        if clamped_lo > clamped_hi:
            continue
        # Pick smallest-magnitude feasible alpha, nudged slightly into the interior.
        if clamped_lo <= 0.0 <= clamped_hi:
            alpha = 0.0
        elif clamped_lo > 0.0:
            nudge = min(0.01, 0.25 * (clamped_hi - clamped_lo))
            alpha = clamped_lo + nudge
        else:
            nudge = min(0.01, 0.25 * (clamped_hi - clamped_lo))
            alpha = clamped_hi - nudge
        resolved = base + alpha * unit_dir
        if in_limits(resolved):
            return resolved, {
                "adjusted": True,
                "mode": f"nullspace_escape_s{scale}",
            }

    # Allow recovery from small physics drift only when moving inward.
    out_low = q < low
    out_high = q > high
    if np.any(out_low | out_high):
        inward_ok = np.all(~out_low | (cand >= q)) and np.all(~out_high | (cand <= q))
        if inward_ok:
            recovered = np.where(
                out_low,
                np.maximum(cand, low),
                np.where(out_high, np.minimum(cand, high), cand),
            )
            if in_limits(recovered):
                return recovered, {"adjusted": True, "mode": "inward_recovery"}

    return _resolve_blocked(q, cand, jacobian, lim)


def _resolve_blocked(q, cand, jacobian, lim):
    """Freeze outward joints, then accept boundary sliding only with task progress."""
    low, high = lim[:, 0], lim[:, 1]
    dq_task = cand - q
    jac = np.asarray(jacobian, dtype=np.float64)
    dx_target = jac @ dq_task
    max_step_rad = max(0.25, 1.5 * float(np.max(np.abs(dq_task))))
    weighted_trials = []
    if float(np.linalg.norm(dx_target)) > 1e-9:
        blocked = (cand < low) | (cand > high)
        for _ in range(3):
            if np.all(blocked):
                break
            weights = np.where(blocked, 0.0, 1.0)
            try:
                dq_free = _weighted_dls_step(jac, dx_target, weights)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(dq_free).all():
                break
            free_inf = float(np.max(np.abs(dq_free)))
            if free_inf > max_step_rad:
                dq_free = dq_free * (max_step_rad / free_inf)
            weighted_trials.append(q + dq_free)
            for scale in (1.0, 0.5, 0.25):
                cand_w = q + scale * dq_free
                if np.all((cand_w >= low) & (cand_w <= high)) and _has_task_progress(
                    jac, cand_w - q, dx_target, max_step_rad=max_step_rad
                ):
                    return cand_w, {
                        "adjusted": True,
                        "mode": f"weighted_dls_s{scale}",
                    }
            new_blocked = blocked | ((q + dq_free) < low) | ((q + dq_free) > high)
            if np.array_equal(new_blocked, blocked):
                break
            blocked = new_blocked

        # Accept boundary sliding only if it reduces Cartesian error.
        for trial in (*weighted_trials, cand):
            q_proj = np.clip(trial, low, high)
            if _has_task_progress(
                jac, q_proj - q, dx_target, max_step_rad=max_step_rad
            ):
                return q_proj, {
                    "adjusted": True,
                    "mode": "box_projected_progress",
                }

    return None, {"violated_joints": _violated_joints(q, cand, lim)}


class RoboLabJointControl:
    """Solve world TCP goals against the measured fixed-base articulation."""

    def __init__(self, env: Any) -> None:
        from isaaclab.controllers import DifferentialIKController
        from robolab.robots.droid import DroidIKActionCfg

        if env.num_envs != 1:
            raise ValueError("RoboLab motion requires one environment per worker")
        self.env, self.robot = env, env.scene["robot"]
        if not self.robot.is_fixed_base:
            raise ValueError("DROID IK bridge requires the fixed-base asset")

        validate_asset(self.robot.cfg.spawn.usd_path)
        self.joints = [
            self.robot.joint_names.index(name) for name in DEFAULT_JOINT_NAMES
        ]
        self.body = self.robot.body_names.index("base_link")
        self.finger = self.robot.joint_names.index("finger_joint")
        cfg = DroidIKActionCfg().arm_action
        if (
            cfg.body_name != "base_link"
            or cfg.scale != 1.0
            or cfg.controller.command_type != "pose"
            or cfg.controller.use_relative_mode
            or cfg.controller.ik_method != "dls"
            or not np.allclose(cfg.body_offset.pos, 0)
            or not np.allclose(cfg.body_offset.rot, [1, 0, 0, 0])
        ):
            raise ValueError("upstream DROID IK frame/configuration changed")
        self.controller = DifferentialIKController(
            cfg.controller, num_envs=1, device=env.device
        )

    def state(self, *, context: dict[str, Any]) -> dict:
        """Read pose, soft limits and the commanded binary finger target."""
        episode_id = context["episode_id"]
        if episode_id is None:
            raise RuntimeError("reset RoboLab before reading motion state")
        control_steps = context["control_steps"]
        data = self.robot.data
        joints = _host_array(data.joint_pos[0])
        if not np.isfinite(joints).all():
            raise ValueError("Expected finite DROID joint positions")
        position, quaternion = tcp_from_native(
            _host_array(data.body_pos_w[0, self.body]),
            to_xyzw(_host_array(data.body_quat_w[0, self.body])),
        )
        robot = {
            "pose_contract": POSE_CONTRACT,
            "eef_position_world_m": position.tolist(),
            "eef_quaternion_xyzw": quaternion.tolist(),
            "arm_joint_positions_rad": joints[self.joints].tolist(),
            "gripper_joint_positions_rad": [float(joints[self.finger])],
        }
        target = float(data.joint_pos_target[0, self.finger].item())
        # Authoritative controller target, not measured aperture or a second cache.
        native_grip = (
            0
            if np.isclose(target, 0.0, atol=1e-5)
            else 1
            if np.isclose(target, np.pi / 4, atol=1e-5)
            else None
        )
        clock = float(self.env.sim.current_time)
        return {
            "episode_id": episode_id,
            "control_steps": control_steps,
            "state_id": f"{episode_id}:{control_steps}:{clock:.12f}",
            "robot": robot,
            "arm_limits_rad": _host_array(
                self.robot.data.soft_joint_pos_limits[0, self.joints]
            ),
            "gripper_target_native": native_grip,
            "task_status": context["task_status"],
        }

    def solve(
        self,
        *,
        xyz: list,
        quaternion_xyzw: list,
        expected_state_id: str,
        context: dict[str, Any],
    ) -> dict:
        """Return a joint target for this state or a zero-step rejection."""
        state = self.state(context=context)

        def reject(reason, **extra):
            return {
                "ok": False,
                "reason": reason,
                "state_id": state["state_id"],
                "motion_attempted": False,
                **extra,
            }

        if state["state_id"] != expected_state_id:
            return reject("stale_state")
        if state["task_status"]["terminated"] or state["task_status"]["truncated"]:
            return reject("episode_ended")
        try:
            position, quaternion = native_from_tcp(xyz, quaternion_xyzw)
        except (ValueError, TypeError):
            return reject("invalid_pose")
        import torch
        from isaaclab.utils.math import (
            matrix_from_quat,
            quat_inv,
            subtract_frame_transforms,
        )

        robot = self.robot
        root_p, root_q = robot.data.root_pos_w, robot.data.root_quat_w
        target_p = torch.as_tensor(
            position, device=self.env.device, dtype=root_p.dtype
        )[None]
        target_q = torch.as_tensor(
            to_wxyz(quaternion, "xyzw"), device=self.env.device, dtype=root_q.dtype
        )[None]
        target_p, target_q = subtract_frame_transforms(
            root_p, root_q, target_p, target_q
        )
        current_p, current_q = subtract_frame_transforms(
            root_p,
            root_q,
            robot.data.body_pos_w[:, self.body],
            robot.data.body_quat_w[:, self.body],
        )
        # Fixed-base Jacobian omits the root body. Both rows and pose errors are
        # expressed in robot-root axes, matching Isaac Lab's native action term.
        jacobian = robot.root_physx_view.get_jacobians()[:, self.body - 1, :, :][
            :, :, self.joints
        ].clone()
        root_rotation = matrix_from_quat(quat_inv(root_q))
        jacobian[:, :3] = torch.bmm(root_rotation, jacobian[:, :3])
        jacobian[:, 3:] = torch.bmm(root_rotation, jacobian[:, 3:])
        joints = robot.data.joint_pos[:, self.joints]
        if not all(
            bool(torch.isfinite(x).all())
            for x in (target_p, target_q, current_p, current_q, jacobian, joints)
        ):
            return reject("invalid_ik_input")
        self.controller.set_command(torch.cat((target_p, target_q), dim=-1))
        try:
            candidate = _host_array(
                self.controller.compute(current_p, current_q, jacobian, joints)[0]
            )
        except torch.linalg.LinAlgError:
            return reject("ik_numerical_failure")
        limits = np.asarray(state["arm_limits_rad"])
        if not np.isfinite(candidate).all():
            return reject("ik_nonfinite_target")
        try:
            resolved, info = resolve_ik_candidate(
                _host_array(joints[0]), candidate, _host_array(jacobian[0]), limits
            )
        except np.linalg.LinAlgError:
            return reject("ik_numerical_failure")
        if resolved is None:
            return reject(
                "ik_joint_limit",
                violated_joints=info["violated_joints"],
                solver="isaaclab.DifferentialIKController/dls+nullspace",
            )
        return {
            "ok": True,
            "joint_positions_rad": resolved,
            "state_id": state["state_id"],
            "motion_attempted": False,
            "solver": "isaaclab.DifferentialIKController/dls+nullspace",
            **({"nullspace_mode": info["mode"]} if info.get("adjusted") else {}),
        }
