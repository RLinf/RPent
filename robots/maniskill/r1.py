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

"""Measured ManiSkill manipulation tools for the active robot."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from components.sim.maniskill.scene import (
    _DYNAMIC_ASSET_TASKS,
    TASK_DESCRIPTIONS,
    ManiSkillScene,
    transform,
    unbatch,
)
from components.tools.r1.actions import ActionBatch, DualArmBatch, MoveAction
from components.tools.r1.geometry import (
    Coordinates,
    grasp_axes,
    mounting_calibration,
)
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
    _stalled,
)
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from rpent.r1.scene import SceneCache
from rpent.tools import ToolResult, tool


class ToolTipBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MoveAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to commands for the fixed tool tip in order.

        Validates every item before moving, stops on partial/error/success/truncation,
        and returns ``results``, ``executed_count``, ``stopped_at``, ``stop_reason``,
        and ``final_state``.

        Args:
            actions: Ordered target poses. Omitted components keep their measured values.
            observe: Request none, all, or a declared camera after the batch.
        """
        return self._execute_actions(actions, observe=observe)


def _index(link):
    return int(np.asarray(link.index).item())


def _so100_pad_edge(mesh, tip_in_jaw):
    """Slice the fingertip's inner contact face in the SO100 hinge plane."""
    from trimesh.intersections import mesh_plane
    from trimesh.proximity import closest_point_naive

    # Both URDF tip markers sit just inside their distal pad faces.
    _, _, (face,) = closest_point_naive(mesh, tip_in_jaw[None])
    pad = next(facet for facet in mesh.facets if face in facet)
    hinge_axis = [0, 0, 1]  # SO100's gripper joint in each jaw's local frame
    edge = mesh_plane(mesh, hinge_axis, tip_in_jaw, local_faces=pad).reshape(-1, 3)
    along = edge @ np.cross(mesh.face_normals[face], hinge_axis)
    return edge[[along.argmin(), along.argmax()]]


def _normalize_target(controller, target):
    space = controller._original_single_action_space
    return 2 * (target - space.low) / (space.high - space.low) - 1


class UnsupportedRobotPolicy(ValueError):
    """The registered robot lacks a public RPent action for this embodiment."""


class ManiSkillArm(CartesianServoMixin):
    def __init__(self, episode, agent):
        self.episode = episode
        self.agent = agent
        self._config = episode._config
        self.robot = agent.robot
        arm_names = getattr(agent, "arm_joint_names", ())
        if not arm_names:
            raise UnsupportedRobotPolicy(
                f"{episode.env_id}: {agent.uid} has no mapped arm for move_to"
            )
        gripper_names = getattr(agent, "gripper_joint_names", ())
        self.has_gripper = bool(gripper_names)
        if not self.has_gripper and agent.uid != "panda_stick":
            raise UnsupportedRobotPolicy(
                f"{episode.env_id}: {agent.uid} needs a gripper for set_gripper"
            )
        modes = agent.supported_control_modes
        mode = next(
            (m for m in ("pd_ee_pose", "pd_joint_pos") if m in modes),
            agent.control_mode,
        )
        agent.set_control_mode(mode)
        agent.controller.reset()
        ctrl = agent.controller
        self.parts = getattr(ctrl, "controllers", {"arm": ctrl})
        self.arm = self.parts["arm"]
        self.slices = {
            key: slice(*indices)
            for key, indices in getattr(
                ctrl, "action_mapping", {"arm": (0, agent.single_action_space.shape[0])}
            ).items()
        }
        self.joints = {j.name: j for j in self.robot.active_joints}
        self.arm_names = [n for n in arm_names if n not in gripper_names]
        self.arm_dof = len(self.arm_names)
        self._ik_failed = False
        self.mount = self.robot.root
        self.ee = getattr(self.arm, "ee_link", None)
        self.arm_slots = self.slices["arm"]
        self.arm_indices = None
        if self.ee is None:
            self.ee = getattr(agent, "tcp", None) or agent.finger1_link
            self.arm_indices = np.asarray(self.arm.active_joint_indices)
            space = self.arm.single_action_space
            self.arm_bounds = (space.low, space.high)
        if self.has_gripper or self.arm_indices is not None:
            self.pin = self.robot.create_pinocchio_model()
        self.arm_mask = np.array(
            [j.name in self.arm_names for j in self.robot.active_joints]
        )
        self.gripper = self.parts.get("gripper")
        if self.has_gripper:
            self._calibrate_gripper(gripper_names)
        else:
            self.tool_rotation = np.eye(3)
        self.opening_target = self._opening()
        self.last = self._hold_command()

    def _calibrate_gripper(self, names):
        """Compare fingertip separation at both physical limits using native FK."""
        gripper = self.gripper
        fingers = [
            getattr(self.agent, f"finger{i}_tip", None)
            or getattr(self.agent, f"finger{i}_link")
            for i in (1, 2)
        ]
        self.fingertips = fingers
        drive = names[0]
        if gripper is not None:
            controlled = np.asarray(
                getattr(gripper, "control_joint_indices", [0])
            ).reshape(-1)
            if len(controlled) != 1 or gripper.single_action_space.shape != (1,):
                raise UnsupportedRobotPolicy(
                    f"{self.agent.uid} needs independent finger actions"
                )
            drive = gripper.joints[int(controlled[0])].name
        self.finger_index = int(np.asarray(self.joints[drive].active_index).item())
        ends = np.asarray(self.robot.get_qlimits())[0, self.finger_index]
        if gripper is not None:
            space = getattr(
                gripper, "_original_single_action_space", gripper.single_action_space
            )
            ends = np.clip(ends, space.low, space.high)
        qpos = np.asarray(self.robot.get_qpos())[0].copy()
        gaps, axes = [], []
        for target in ends:
            qpos[self.finger_index] = target
            for name, relation in (
                getattr(getattr(gripper, "config", None), "mimic", {}) or {}
            ).items():
                idx = int(np.asarray(self.joints[name].active_index).item())
                qpos[idx] = target * relation.get("multiplier", 1) + relation.get(
                    "offset", 0
                )
            self.pin.compute_forward_kinematics(qpos)
            first, second = (self.pin.get_link_pose(_index(link)).p for link in fingers)
            tcp = self.pin.get_link_pose(_index(self.ee)).to_transformation_matrix()
            wrist = self.pin.get_link_pose(
                _index(self.joints[self.arm_names[-1]].child_link)
            ).p
            jaw = first - second
            gaps.append(np.linalg.norm(jaw))
            approach = (first + second) / 2 - wrist
            axes.append((tcp[:3, :3].T @ jaw, tcp[:3, :3].T @ approach))
        if ends[0] >= ends[1] or abs(gaps[1] - gaps[0]) < 1e-5:
            raise UnsupportedRobotPolicy(
                f"{self.agent.uid}: cannot calibrate parallel jaw travel"
            )
        opened = int(np.argmax(gaps))
        self.closed_position, self.open_position = ends[1 - opened], ends[opened]
        jaw, approach = axes[opened]
        jaw = jaw / np.linalg.norm(jaw)
        approach = approach - jaw * (jaw @ approach)
        self.tool_rotation = grasp_axes(jaw, approach)

    def jaw_mm(self):
        """Measure inner clearance between the opposing fingertip collision pads."""
        from mani_skill.utils.geometry.trimesh_utils import get_component_mesh

        if not hasattr(self, "_pad_meshes"):
            pad_meshes = []
            for tip in self.fingertips:
                link = tip
                mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                while mesh is None:
                    link = getattr(link.joint, "parent_link", None)
                    if link is None:
                        raise UnsupportedRobotPolicy(
                            f"{self.agent.uid}: no collision mesh for fingertip {tip.name}"
                        )
                    mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                vertices = mesh.vertices
                if self.agent.uid == "so100":
                    marker = transform(link.pose.inv() * tip.pose)[:3, 3]
                    vertices = _so100_pad_edge(mesh, marker)
                pad_meshes.append((link, vertices))
            self._pad_meshes = pad_meshes
        points = []
        for link, vertices in self._pad_meshes:
            pose = transform(link.pose)
            points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
        if self.agent.uid == "so100":
            from scipy.optimize import lsq_linear

            # The pads rotate about a common hinge. Their physical gap is the
            # shortest distance between the two finite edges in its mid-plane.
            (a, b), (c, d) = points
            fit = lsq_linear(
                np.column_stack((b - a, c - d)), c - a, bounds=(0, 1), method="bvls"
            )
            return round(float(np.linalg.norm(fit.fun)) * 1000, 1)
        axis = self._tcp()[:3, :3] @ self.tool_rotation[:, 0]
        first, second = (v @ axis for v in points)
        gap = max(first.min() - second.max(), second.min() - first.max(), 0.0)
        return round(float(gap) * 1000, 1)

    def _opening(self):
        if not self.has_gripper:
            return None
        q = np.asarray(self.robot.get_qpos())[0, self.finger_index]
        travel = self.open_position - self.closed_position
        return float(np.clip((q - self.closed_position) / travel, 0, 1))

    def _tcp(self):
        pose = getattr(self.agent, "tcp_pose", None)
        return transform(self.ee.pose if pose is None else pose)

    def _measure_native(self):
        tcp = self._tcp()
        return Measurement(tcp[:3, 3], tcp[:3, :3], self._opening())

    @property
    def coordinates(self):
        return self.episode.coordinates

    @property
    def ended(self):
        return self.episode.ended

    def _ended_reason(self):
        return "terminated" if self.episode.terminated else "truncated"

    def _hold_command(self):
        command = np.zeros(self.agent.single_action_space.shape, dtype=np.float32)
        for name, component in self.parts.items():
            if (
                name not in {"arm", "gripper", "base"}
                and not component.config.use_delta
            ):
                command[self.slices[name]] = np.asarray(component.qpos)[0]
        if self.arm_indices is not None:
            command[self.arm_slots] = np.asarray(self.arm.qpos)[0]
        else:
            command[self.arm_slots] = self._cartesian_input(transform(self.ee.pose))
        self._command_gripper(command, self.opening_target)
        return command

    def _cartesian_input(self, world):
        ctrl = self.arm
        relative = np.linalg.solve(transform(ctrl.root_link.pose), world)
        if ctrl.config.use_delta:
            reference = transform(
                ctrl._target_pose if ctrl.config.use_target else ctrl.ee_pose_at_base
            )
            relative[:3, 3] -= reference[:3, 3]
            relative[:3, :3] = relative[:3, :3] @ reference[:3, :3].T
        if (
            ctrl.config.frame != "root_translation:root_aligned_body_rotation"
            or ctrl.config.normalize_action
        ):
            raise UnsupportedRobotPolicy(
                f"Unsupported native Cartesian convention for {self.agent.uid}"
            )
        return np.r_[
            relative[:3, 3], Rotation.from_matrix(relative[:3, :3]).as_euler("XYZ")
        ]

    def _bounded_pose_step(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ):
        """World-frame translation and rotation increments, plus unclipped errors."""
        position = xyz - current.xyz
        angle = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        return (
            _clip_norm(position, self._config.position_step_m),
            _clip_norm(angle, self._config.rotation_step_rad),
            float(np.linalg.norm(position)),
            float(np.linalg.norm(angle)),
        )

    def _pose_action(self, current, xyz, rotation):
        position, rotation_step, distance, angle = self._bounded_pose_step(
            current, xyz, rotation
        )
        target = np.eye(4)
        target[:3, 3] = current.xyz + position
        target[:3, :3] = (
            Rotation.from_rotvec(rotation_step).as_matrix() @ current.rotation
        )
        # SO100's grasp centre follows the moving jaw. Re-measure the link offset each step.
        link_target = target @ np.linalg.solve(self._tcp(), transform(self.ee.pose))
        command = self.last.copy()
        if self.arm_indices is None:
            command[self.arm_slots] = self._cartesian_input(link_target)
        else:
            command[self.arm_slots] = self._joint_target(link_target)
        self._command_gripper(command, self.opening_target)
        return command, distance, angle

    def _joint_target(self, link_target):
        import sapien

        root_mat = transform(self.robot.root.pose)
        goal = np.linalg.solve(root_mat, link_target)
        init_qpos = np.asarray(self.robot.get_qpos())[0].copy()
        ee_idx = _index(self.ee)

        def _solve_pose(target_mat: np.ndarray, q0: np.ndarray):
            sol, ok, _err = self.pin.compute_inverse_kinematics(
                ee_idx,
                sapien.Pose(target_mat),
                initial_qpos=q0,
                active_qmask=self.arm_mask,
                max_iterations=100,
            )
            clipped = q0.copy()
            clipped[self.arm_indices] = np.clip(sol[self.arm_indices], *self.arm_bounds)
            self.pin.compute_forward_kinematics(clipped)
            fk = self.pin.get_link_pose(ee_idx).to_transformation_matrix()
            pos_err = float(np.linalg.norm(fk[:3, 3] - target_mat[:3, 3]))
            return clipped, bool(ok), pos_err

        best_q, best_ok, best_pos_err = _solve_pose(goal, init_qpos)
        # Underactuated (<6-DoF, e.g. 5-DoF SO-100) arms cannot achieve arbitrary
        # world-Z yaw independently of (x, y) azimuth. When exact 6-DoF IK fails,
        # project the requested orientation onto the reachable base azimuth plane
        # and prioritize accurate 3D TCP position.
        if self.arm_dof < 6 and (not best_ok or best_pos_err > 0.006):
            target_xy = goal[:2, 3]
            if float(np.linalg.norm(target_xy)) > 0.015:
                az = float(np.arctan2(target_xy[1], target_xy[0]))
                curr_fk_q = init_qpos.copy()
                self.pin.compute_forward_kinematics(curr_fk_q)
                curr_mat = self.pin.get_link_pose(ee_idx).to_transformation_matrix()
                curr_az = (
                    float(np.arctan2(curr_mat[1, 3], curr_mat[0, 3]))
                    if float(np.linalg.norm(curr_mat[:2, 3])) > 0.015
                    else az
                )
                candidates = [
                    Rotation.from_euler("z", az - curr_az).as_matrix()
                    @ curr_mat[:3, :3],
                    Rotation.from_euler("z", az).as_matrix()
                    @ Rotation.from_euler("z", -curr_az).as_matrix()
                    @ goal[:3, :3],
                ]
                # Try fine yaw offsets around the natural base azimuth to find
                # the closest reachable orientation achieving exact position.
                for delta_yaw in (
                    0.0,
                    np.pi / 2,
                    -np.pi / 2,
                    np.pi,
                    np.pi / 4,
                    -np.pi / 4,
                ):
                    candidates.append(
                        Rotation.from_euler("z", delta_yaw).as_matrix() @ goal[:3, :3]
                    )
                for cand_rot in candidates:
                    cand = goal.copy()
                    cand[:3, :3] = cand_rot
                    q_try, ok_try, err_try = _solve_pose(cand, init_qpos)
                    if err_try < best_pos_err:
                        best_q, best_ok, best_pos_err = q_try, ok_try, err_try
                        if best_pos_err <= 0.004:
                            break
            # Final fallback: damped position-only Jacobian iterations on 5-DoF arm.
            if best_pos_err > 0.006 and hasattr(
                self.pin, "compute_single_link_local_jacobian"
            ):
                q_iter = best_q.copy()
                for _ in range(40):
                    self.pin.compute_forward_kinematics(q_iter)
                    fk = self.pin.get_link_pose(ee_idx).to_transformation_matrix()
                    dp = goal[:3, 3] - fk[:3, 3]
                    err_now = float(np.linalg.norm(dp))
                    if err_now < best_pos_err:
                        best_q, best_pos_err = q_iter.copy(), err_now
                    if err_now <= 0.003:
                        break
                    jac_local = self.pin.compute_single_link_local_jacobian(
                        q_iter, ee_idx
                    )
                    j_pos = (fk[:3, :3] @ jac_local[:3, :])[:, self.arm_indices]
                    jjt = j_pos @ j_pos.T + 1e-3 * np.eye(3)
                    dq = j_pos.T @ np.linalg.solve(jjt, dp)
                    q_iter[self.arm_indices] = np.clip(
                        q_iter[self.arm_indices] + 0.5 * dq, *self.arm_bounds
                    )

        self._ik_failed = best_pos_err > 0.015 and not best_ok
        target_q = best_q[self.arm_indices]
        if getattr(getattr(self.arm, "config", None), "use_delta", False):
            target_q = target_q - np.asarray(self.arm.qpos)[0]
        if getattr(getattr(self.arm, "config", None), "normalize_action", False):
            target_q = _normalize_target(self.arm, target_q)
        return target_q

    def _command_gripper(self, action, opening):
        if opening is None:
            return
        self.opening_target = opening
        q = self.closed_position + opening * (self.open_position - self.closed_position)
        if self.gripper is None:
            # SO100 uses one combined joint-position controller.
            if getattr(getattr(self.arm, "config", None), "use_delta", False):
                q = q - float(np.asarray(self.robot.get_qpos())[0, self.finger_index])
            action[self.finger_index] = q
        else:
            ctrl = self.gripper
            if ctrl.config.normalize_action:
                q = _normalize_target(ctrl, q)
            action[self.slices["gripper"]] = q

    def _step(self, action):
        self.last = action
        self.episode.step_controllers()

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the native TCP, keeping omitted components at their measured values."""
        if self.arm_dof >= 6:
            return self._run_move_to(xyz=xyz, orientation_rpy=orientation_rpy)
        # Underactuated (<6-DoF, e.g. 5-DoF SO-100) motion loop:
        # 1) When orientation_rpy is omitted, rotate start.rotation by the base
        #    azimuth delta so translating to a new (x, y) stays on the 5-DoF manifold.
        # 2) Converge primarily on TCP position within position_tolerance_m and
        #    fail fast with reason="ik_failed" if the target xyz is unreachable.
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        start = self.measure()
        target_gen = start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        target = self.coordinates.world_position(target_gen)
        if orientation_rpy is None:
            start_xy, goal_xy = start.xyz[:2], target_gen[:2]
            rot_gen = start.rotation
            if (
                float(np.linalg.norm(start_xy)) > 0.02
                and float(np.linalg.norm(goal_xy)) > 0.02
            ):
                d_az = float(
                    np.arctan2(goal_xy[1], goal_xy[0])
                    - np.arctan2(start_xy[1], start_xy[0])
                )
                rot_gen = Rotation.from_euler("z", d_az).as_matrix() @ start.rotation
            goal = self.coordinates.world_orientation(rot_gen) @ self.tool_rotation.T
        else:
            goal = (
                self.coordinates.world_orientation(
                    Rotation.from_euler("xyz", orientation_rpy).as_matrix()
                )
                @ self.tool_rotation.T
            )
        config = self._config
        from collections import deque

        errors: deque[tuple[float, float]] = deque(maxlen=config.stall_steps + 1)
        previous = self._measure_native()
        reason: str | None = None
        distance = 0.0
        angle = 0.0
        steps = 0
        self._ik_failed = False
        import itertools

        pos_tol = max(config.position_tolerance_m, 0.010)
        for steps in itertools.count():
            current = self._measure_native()
            action, distance, angle = self._pose_action(current, target, goal)
            errors.append((distance, 0.0))
            settled = np.linalg.norm(current.xyz - previous.xyz) < config.settle_speed_m
            previous = current
            within = distance < pos_tol
            stalled = _stalled(errors, config)
            if within and (settled or stalled or steps >= config.max_motion_steps):
                break
            if self.ended:
                reason = self._ended_reason()
            elif self._ik_failed and distance >= pos_tol:
                reason = "ik_failed"
            elif steps >= config.max_motion_steps:
                reason = "max_steps"
            elif stalled:
                reason = "stalled"
            if reason is not None:
                break
            self._step(action)
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "position_error_m": round(distance, 4),
                "rotation_error_rad": round(angle, 3),
            }
        )

    def set_gripper(self, opening: float) -> ToolResult:
        """Change the jaw opening while holding the measured TCP pose."""
        if not self.has_gripper:
            raise UnsupportedRobotPolicy(f"{self.agent.uid} has no gripper")

        def _apply(
            action: np.ndarray, target_opening: float, _error: float, _within: bool
        ) -> None:
            self._command_gripper(action, target_opening)

        return self._run_set_gripper(opening, apply_gripper=_apply)


class ManiSkillPrimitives(RecordedPerception):
    """Drive the native arm through its pose controller."""

    defer_unrecorded_capture = True

    @staticmethod
    def tool_profile(toolkit, perception):
        """Select the shared action batch and cameras supported by this robot."""
        capabilities = perception.tool_capabilities
        batch_type = DualArmBatch if capabilities["dual_arm"] else ActionBatch
        if not capabilities["gripper"]:
            batch_type = ToolTipBatch
        batch = batch_type(toolkit).execute_actions
        rgb = capabilities["rgb_cameras"]
        return batch, (
            rgb,
            rgb if capabilities["segment"] else (),
            capabilities["depth_cameras"],
        )

    def __init__(
        self,
        *,
        env: ManiSkillScene,
        max_episode_steps: int | None = None,
        expose_privileged_goal: bool = False,
        **kwargs,
    ):
        resolved_steps = (
            int(env.max_episode_steps)
            if max_episode_steps is None
            else min(int(max_episode_steps), int(env.max_episode_steps))
        )
        self._init_perception(
            env=env,
            max_episode_steps=resolved_steps,
            **kwargs,
        )
        self._expose_privileged_goal = bool(expose_privileged_goal)
        self._config = ControlConfig(position_step_m=0.07)
        self.env_id = env.env_id
        self._obs, self._info = env.obs, env.info
        sensors = self._obs.get("sensor_data", {})
        params = self._obs.get("sensor_param", {})
        self.cameras = tuple(name for name, data in sensors.items() if "rgb" in data)
        self.depth_cameras = tuple(
            name
            for name in self.cameras
            if {"intrinsic_cv", "extrinsic_cv"} <= params.get(name, {}).keys()
        )
        # Drop placeholder or heavy initial RGB-D buffers when not recording artifacts.
        if not self.record_artifacts or any(
            data.get("rgb") is None for data in sensors.values()
        ):
            self._obs = {}
        self.terminated = self.truncated = False
        native = self.env.scene.unwrapped
        group = getattr(native.agent, "agents_dict", None)
        self.agent_keys = None
        if group is not None:
            agents = {
                side: getattr(native, f"{side}_agent", None)
                for side in ("left", "right")
            }
            if len(group) != 2 or any(agent is None for agent in agents.values()):
                raise UnsupportedRobotPolicy(
                    f"{self.env_id} needs a physical arm mapping"
                )
            self.arms = {
                side: ManiSkillArm(self, agent) for side, agent in agents.items()
            }
            self.agent_keys = {
                side: next(key for key, member in group.items() if member is agent)
                for side, agent in agents.items()
            }
        else:
            self.arms = {"arm": ManiSkillArm(self, native.agent)}
        self.dual_arm = len(self.arms) == 2
        self.tool_capabilities = {
            "rgb_cameras": list(self.cameras),
            "depth_cameras": list(self.depth_cameras),
            "segment": bool(self.cameras) and self._sam3 is not None,
            "dual_arm": self.dual_arm,
            "gripper": all(arm.has_gripper for arm in self.arms.values()),
        }
        table = getattr(getattr(native, "table_scene", None), "table", None)
        mesh = table.get_first_collision_mesh() if table is not None else None
        self.surface_kind = "table" if mesh is not None else "floor"
        if mesh is None:
            ground = getattr(native, "ground", None)
            if ground is None:
                ground = native.scene.actors.get("ground")
            if ground is None:
                raise ValueError(f"Missing support surface in {self.env_id}")
            # SAPIEN represents infinite floors with a plane collision.
            body = ground._objs[0].find_component_by_type(
                __import__("sapien").physx.PhysxRigidStaticComponent
            )
            plane = next(
                shape
                for shape in body.collision_shapes
                if type(shape).__name__ == "PhysxCollisionShapePlane"
            )
            self.surface = (ground._objs[0].pose * plane.local_pose).p
        else:
            self.surface = mesh.bounds[1]
        self._refresh_coordinates()
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    @property
    def ended(self) -> bool:
        return self.terminated or self.truncated

    def native_success(self) -> bool:
        success = self._info.get("success")
        if success is None:
            raise ValueError(f"{self.env_id} did not report its native success flag")
        return bool(success)

    def jaw_mm(self):
        if not self.tool_capabilities["gripper"]:
            return None
        widths = {side: arm.jaw_mm() for side, arm in self.arms.items()}
        return widths if self.dual_arm else widths["arm"]

    def robot_state(self) -> dict:
        states = {name: arm.measure().state() for name, arm in self.arms.items()}
        state = states if self.dual_arm else states["arm"]
        state["env_steps"] = self.env_steps
        if self._expose_privileged_goal:
            native = self.env.scene.unwrapped
            if "extra" not in self._obs:
                self._obs["extra"] = unbatch(native._get_obs_extra(self._info))
            goal = self._obs["extra"].get("goal_pos")
            if goal is None:
                site = getattr(native, "goal_site", None)
                if site is not None and site in getattr(native, "_hidden_objects", ()):
                    goal = unbatch(site.pose.p)
            if goal is not None:
                state["goal"] = {
                    "xyz": self.coordinates.points(np.asarray(goal)).round(4).tolist()
                }
        return state

    def _refresh_coordinates(self):
        if self.dual_arm:
            calibration = mounting_calibration(
                transform(self.arms["left"].mount.pose)[:3, 3],
                transform(self.arms["right"].mount.pose)[:3, 3],
                self.surface,
                support_surface=self.surface_kind,
            )
        else:
            arm_obj = self.arms["arm"]
            mount = transform(arm_obj.mount.pose)
            base_rotation = mount[:3, :3]
            agent_uid = str(
                getattr(getattr(arm_obj, "agent", None), "uid", "")
                or getattr(
                    getattr(
                        getattr(
                            getattr(getattr(self, "env", None), "scene", None),
                            "unwrapped",
                            None,
                        ),
                        "agent",
                        None,
                    ),
                    "uid",
                    "",
                )
                or getattr(
                    getattr(
                        getattr(getattr(self, "scene", None), "unwrapped", None),
                        "agent",
                        None,
                    ),
                    "uid",
                    "",
                )
            ).lower()
            if agent_uid.startswith("so100"):
                base_rotation = (
                    base_rotation @ Rotation.from_euler("z", -np.pi / 2).as_matrix()
                )
            calibration = {
                "base_xyz": mount[:3, 3],
                "base_rotation": base_rotation,
                f"{self.surface_kind}_top_xyz": self.surface,
            }
        calibration["tcp"] = (
            "native_grasp_tcp"
            if self.tool_capabilities["gripper"]
            else "native_tool_tip"
        )
        coords = Coordinates.from_control({"coordinate_calibration": calibration})
        self.coordinates = (
            coords.after(self.coordinates) if hasattr(self, "coordinates") else coords
        )

    def move_to(self, *, arm="arm", **target):
        result = self.arms[arm].move_to(**target)
        if self.dual_arm and isinstance(result.data, dict):
            result.data.setdefault("arm", arm)
        return result

    def set_gripper(self, *, opening, arm="arm"):
        result = self.arms[arm].set_gripper(opening=opening)
        if self.dual_arm and isinstance(result.data, dict):
            result.data.setdefault("arm", arm)
        return result

    def step_controllers(self, *, check_cancelled=True) -> None:
        if check_cancelled:
            self._check_cancelled()
        if self.ended:
            raise RuntimeError("ManiSkill episode has ended")
        # Explicit batch dimensions remain valid after an official control-mode switch.
        if self.agent_keys is not None:
            action = {
                self.agent_keys[k]: arm.last[None, :] for k, arm in self.arms.items()
            }
        else:
            action = next(iter(self.arms.values())).last[None, :]
        native = self.env.scene.unwrapped
        # ManiSkill drawing tasks (DrawSVG-v1 / DrawTriangle-v1) pre-allocate fixed
        # `dots` / `dots_dist` ink buffers and raise IndexError if `draw_step`
        # exceeds them under an extended max_episode_steps budget.
        draw_step = getattr(native, "draw_step", None)
        if draw_step is not None:
            dots = getattr(native, "dots", None)
            cap = len(dots) if dots is not None else None
            dots_dist = getattr(native, "dots_dist", None)
            if dots_dist is not None and getattr(dots_dist, "ndim", 0) >= 2:
                dist_cap = int(dots_dist.shape[1])
                cap = min(cap, dist_cap) if cap is not None else dist_cap
            if cap is not None and int(draw_step) >= cap:
                self.truncated = not self.terminated
                if self._steps:
                    self._steps[-1].truncated = self.truncated
                return
        mode = native.obs_mode
        try:
            if not self.record_artifacts:
                native._obs_mode = "state_dict"
            obs, _, terminated, truncated, self._info = self.env.scene.step(action)
        finally:
            native._obs_mode = mode
        self.terminated, self.truncated = (
            bool(terminated),
            bool(truncated) and not bool(terminated),
        )
        self._obs = unbatch(obs) if self.record_artifacts else {}
        self.env_steps += 1

        if self.record_artifacts and self.cameras:
            self.frames.append(self._obs["sensor_data"][self.cameras[0]]["rgb"].copy())
        self._refresh_coordinates()

    def record_observation(self, **kwargs):
        # The control loop already captured the last native frame for this observation.
        has_native_frame = bool(self.frames)
        record = super().record_observation(**kwargs)
        if self.record_artifacts and has_native_frame:
            self.frames.pop()
        return record

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {"terminated": self.terminated, "truncated": self.truncated}

    def _capture_single_sensor(self, camera: str) -> tuple[dict, dict] | None:
        """Render and read only the requested SAPIEN camera when no cached obs exists."""
        native = self.env.scene.unwrapped
        sensors = getattr(native, "_sensors", None)
        if not isinstance(sensors, dict) or camera not in sensors:
            return None
        sensor = sensors[camera]
        if not (
            callable(getattr(sensor, "capture", None))
            and callable(getattr(sensor, "get_obs", None))
        ):
            return None
        native.scene.update_render()
        sensor.capture()
        raw = unbatch(
            sensor.get_obs(rgb=True, depth=True, position=False, segmentation=False)
        )
        params = unbatch(sensor.get_params())
        return raw, params

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict]:
        sensor_data = self._obs.get("sensor_data", {})
        if camera in sensor_data and sensor_data[camera].get("rgb") is not None:
            data = sensor_data[camera]
            params = self._obs["sensor_param"][camera]
        else:
            single = self._capture_single_sensor(camera)
            if single is not None:
                data, params = single
            else:
                scene = self.env.scene
                self._obs = unbatch(scene.unwrapped.get_obs())
                data = self._obs["sensor_data"][camera]
                params = self._obs["sensor_param"][camera]
        rgb = np.asarray(data["rgb"])
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=float)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))
        elif extrinsic.shape != (4, 4):
            raise ValueError("camera extrinsic must be a 3x4 or 4x4 transform")
        calibration = {
            "intrinsic_K": np.asarray(params["intrinsic_cv"]).tolist(),
            "extrinsic_cam2world": np.linalg.inv(extrinsic).tolist(),
        }
        # ManiSkill reports axial depth in millimetres, zero marks missing pixels.
        depth = data.get("depth")
        if depth is None:
            # Some native observation modes omit the calibrated sensor's depth channel.
            sensor = self.env.scene.unwrapped._sensors[camera]
            depth = unbatch(
                sensor.get_obs(rgb=False, position=False, segmentation=False)["depth"]
            )
        depth_m = np.asarray(depth, dtype=np.float32) / np.float32(1000.0)
        if depth_m.ndim == 3:
            depth_m = depth_m.squeeze(axis=-1)
        depth_m[depth_m <= 0] = np.nan
        return rgb, depth_m, calibration


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    cache: SceneCache | None = None,
    max_episode_steps: int = 10000,
    render_quality: str = "fast",
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Preserve task-specific assets on reset only for static ManiSkill scenes."""
    name = task["task_name"]
    if name == "pick_cube":
        name = "PickCube-v1"
    seed = task["seed"]
    if name not in TASK_DESCRIPTIONS or type(seed) is not int or seed < 0:
        raise ValueError("Invalid ManiSkill task name or seed")

    def create():
        return ManiSkillScene(
            name, seed, max_episode_steps, render_quality=render_quality
        )

    def reset(scene):
        scene.reset_episode(seed=seed, max_episode_steps=max_episode_steps)

    if name in _DYNAMIC_ASSET_TASKS and cache is not None:
        cache.close()
        cache = None
    key = (name, render_quality)
    with (
        cache.use(key, create, reset=reset)
        if cache is not None
        else closing(create()) as scene
    ):
        with bind_episode(
            ManiSkillPrimitives,
            scene,
            Path(__file__).with_name("r1.md"),
            init_state_id=seed,
            max_episode_steps=max_episode_steps,
            cache=cache,
            **options,
        ) as kit:
            yield kit
