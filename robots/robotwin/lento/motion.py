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

"""Plan measured native-TCP goals and execute RoboTwin joint targets."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.tools.lento import PreparedMotion
from components.tools.lento.gripper_symmetry import (
    flip_goal_local_z_pi,
    min_parallel_jaw_orientation_error_rad,
)
from robots.robotwin.primitives import RoboTwinPrimitives


def _grip(command: float | str, current: float) -> float:
    return float(current) if command in (0, "hold") else (1 - float(command)) / 2


class NativeMotion:
    """One measured start and one TCP-to-EEF calibration per episode."""

    def __init__(self, primitives: RoboTwinPrimitives, default_arm: str) -> None:
        self.primitives = primitives
        self.env = primitives.env
        self.default_arm = default_arm
        self.tcp_from_ee = {}
        state = self.env.last_info["robot_state"]
        for arm, measured in self.env.robot_model_state()["arms"].items():
            native = np.asarray(state[arm + "_eef_pose"])
            ee = np.eye(4)
            ee[:3, 3] = native[:3]
            ee[:3, :3] = Rotation.from_quat(native[[4, 5, 6, 3]]).as_matrix()
            self.tcp_from_ee[arm] = (
                np.linalg.inv(measured["world_from_native_tcp"]) @ ee
            )

    def group_state(self) -> dict[str, Any]:
        """Seed holds from measured joints, including the uncommanded arm."""
        model = self.env.robot_model_state()
        state = dict(self.env.last_info["robot_state"])
        target = np.asarray(state["qpos_target14"], dtype=float).copy()
        for arm, measured in model["arms"].items():
            offset = 0 if arm == "left" else 7
            target[offset : offset + 6] = measured["q"]
            target[offset + 6] = measured["gripper_target"]
            state[arm + "_gripper"] = measured["gripper_target"]
        state["qpos_target14"] = target
        self.env.last_info = {**self.env.last_info, "robot_state": state}
        return model

    def prepare_gripper(
        self, act: SimpleNamespace, model: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Interpolate the native target from the current actuator setting."""
        arm = act.arm or self.default_arm
        start = model["arms"][arm]["gripper_target"]
        target = _grip(act.gripper, start)
        return [
            {"arm": arm, "gripper": start + (target - start) * i / act.steps}
            for i in range(1, act.steps + 1)
        ]

    def prepare_motion(
        self,
        act: SimpleNamespace,
        xyz: np.ndarray | None,
        model: dict[str, Any],
        arm: str,
    ) -> PreparedMotion:
        """Resolve an absolute or relative TCP goal and validate the native path."""
        measured = model["arms"][arm]
        start_pose = np.array(measured["world_from_native_tcp"])
        goal = start_pose.copy()
        start_rot = Rotation.from_matrix(start_pose[:3, :3])
        if act.primitive == "move_delta":
            goal[:3, 3] += act.dxyz
            if act.rotation_vector_world is not None:
                raw_goal_rot = (
                    Rotation.from_rotvec(
                        np.asarray(act.rotation_vector_world, dtype=float)
                    )
                    * start_rot
                )
            else:
                raw_goal_rot = start_rot
        else:
            if xyz is not None:
                goal[:3, 3] = xyz
            raw_goal_rot = (
                Rotation.from_quat(act.quaternion_xyzw)
                if act.quaternion_xyzw is not None
                else start_rot
            )
        goal[:3, :3] = raw_goal_rot.as_matrix()
        sym_flipped = False

        def _plan_for(rot_mat: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            cand = goal.copy()
            cand[:3, :3] = rot_mat
            ee = cand @ self.tcp_from_ee[arm]
            q_xyzw = Rotation.from_matrix(ee[:3, :3]).as_quat()
            tgt = np.r_[ee[:3, 3], q_xyzw[[3, 0, 1, 2]]]
            return cand, self.env.plan_arm_path(arm, tgt)

        goal, planned = _plan_for(raw_goal_rot.as_matrix())
        allow_sym = (
            isinstance(act.gripper, (int, float)) and float(act.gripper) < 0.0
        )
        if (
            (planned["status"] != "Success" or planned.get("position") is None)
            and allow_sym
        ):
            alt_rot = flip_goal_local_z_pi(raw_goal_rot)
            alt_goal, alt_planned = _plan_for(alt_rot.as_matrix())
            if (
                alt_planned["status"] == "Success"
                and alt_planned.get("position") is not None
            ):
                goal, planned = alt_goal, alt_planned
                raw_goal_rot = alt_rot
                sym_flipped = True

        args: dict[str, Any] = {
            "arm": arm,
            "xyz": goal[:3, 3].tolist(),
            "quaternion_xyzw": raw_goal_rot.as_quat().tolist(),
            "gripper": act.gripper,
            "max_steps": act.max_steps or 150,
            "tol": act.tol,
            "ori_tol": act.ori_tol or 0.05,
        }
        if sym_flipped:
            args["orientation_symmetry_flip_z_pi"] = True
        if planned["status"] != "Success" or planned.get("position") is None:
            return PreparedMotion(
                goal,
                args,
                {
                    "completed": False,
                    "requested_steps": 0,
                    "executed_steps": 0,
                    "stop_reason": "plan_failed",
                    "success": False,
                    "plan_status": planned["status"],
                    "hint": "target may be unreachable or in collision",
                },
                [],
            )
        path = np.asarray(planned["position"], float)
        if (
            path.ndim != 2
            or path.shape[1] != 6
            or not len(path)
            or not np.isfinite(path).all()
        ):
            raise ValueError(
                "planned path must be nonempty finite (N,6) joint positions"
            )
        start = np.asarray(measured["q"], float)
        error = float(np.max(np.abs(path[0] - start)))
        if error > 1e-3:
            return PreparedMotion(
                goal,
                args,
                {
                    "success": False,
                    "plan_status": "invalid_start",
                    "stop_reason": "plan_start_mismatch",
                    "start_error_rad": error,
                    "expected_start_qpos": start.tolist(),
                    "planned_start_qpos": path[0].tolist(),
                },
                [],
            )
        steps = min(25, args["max_steps"])
        if steps == 1:
            path = path[-1:]
        elif len(path) > steps:
            path = path[np.linspace(0, len(path) - 1, steps).astype(int)]
        grip = _grip(act.gripper, measured["gripper_target"])
        return PreparedMotion(
            goal,
            args,
            {"plan_status": "Success", "waypoints": len(path)},
            [{"arm": arm, "arm_qpos": q, "gripper": grip} for q in path],
        )

    def execute(
        self, act: SimpleNamespace, xyz: np.ndarray | None, progress: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one path and verify TCP completion against the measured pose."""
        arm = act.arm or self.default_arm
        model = self.group_state()
        plan = None
        if act.primitive == "set_gripper":
            updates = self.prepare_gripper(act, model)
            args = {"arm": arm, "gripper": act.gripper, "steps": act.steps}
        else:
            plan = self.prepare_motion(act, xyz, model, arm)
            args, updates = plan.native_arguments, plan.updates
        if updates:
            self.primitives.execute_qpos_updates({arm: updates}, progress)
            raw = {
                **progress,
                **self.primitives.completion_fields(
                    len(updates),
                    progress["executed_actions"],
                    progress["episode_status"],
                ),
                "success": True,
            }
            state = self.env.last_info["robot_state"]
            if plan is None:
                raw.update(
                    gripper_val=float(state[arm + "_gripper"]), ok=raw["completed"]
                )
                return args, raw
            raw.update(
                plan.planning_result,
                final_eef_xyz=np.asarray(state[arm + "_eef_pose"])[:3].tolist(),
            )
        else:
            raw = plan.planning_result
        goal = plan.goal_world_from_tcp
        # Without simulator steps the start measurement is still current.
        measured = self.env.robot_model_state() if updates else model
        actual = np.asarray(measured["arms"][arm]["world_from_native_tcp"])
        dist = float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
        angle = min_parallel_jaw_orientation_error_rad(
            Rotation.from_matrix(actual[:3, :3]),
            Rotation.from_matrix(goal[:3, :3]),
            symmetry_flipped=bool(args.get("orientation_symmetry_flip_z_pi")),
        )
        if args.get("orientation_symmetry_flip_z_pi"):
            raw["orientation_symmetry_flip_z_pi"] = True
        raw.update(
            ok=bool(
                raw.get("completed", raw["success"])
                and dist <= act.tol
                and angle <= args["ori_tol"]
            ),
            final_dist_m=dist,
            orientation_error_rad=angle,
        )
        return args, raw
