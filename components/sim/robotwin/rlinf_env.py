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

"""RPent/agent runtime extension over the RLinf training ``RoboTwinEnv``."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Literal

import numpy as np
import torch
from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

from components.sim.robotwin.contracts import RoboTwinActionType
from rpent.components.env.action_spec import box_action_spec

__all__ = ["RoboTwinAgentEnv"]


def _apply_task_camera_optimizations(task: Any, *, render_quality: str) -> None:
    """Apply RoboTwin camera safeguards without altering ``load_camera()`` RNG.

    1. Retain only ``head_camera`` in ``cameras.static_camera_list`` after
       ``load_camera()`` has finished consuming its RNG so ``update_picture()``,
       ``get_rgba()``, ``get_config()``, and ``get_obs()`` never touch un-rendered
       auxiliary cameras (e.g. ``front_camera``, which otherwise raises SAPIEN
       ``IndexError: _Map_base::at`` when ``check_success()`` triggers ``get_obs()``).
    2. In ``fast`` (SAPIEN ``default`` rasterization) mode, lower wrist camera
       ``near`` from 0.10 m to 0.01 m so gripper fingers and close objects are
       never near-plane clipped.
    """
    cameras = getattr(task, "cameras", None)
    if cameras is None:
        return
    if render_quality == "fast":
        for attr in ("left_camera", "right_camera"):
            cam = getattr(cameras, attr, None)
            if cam is not None and hasattr(cam, "near"):
                cam.near = 0.01

    static_cams = getattr(cameras, "static_camera_list", None)
    static_names = getattr(cameras, "static_camera_name", None)
    static_cfgs = getattr(cameras, "static_camera_config", None)
    if isinstance(static_cams, list) and isinstance(static_names, list):
        kept = [
            (idx, cam, name)
            for idx, (cam, name) in enumerate(zip(static_cams, static_names))
            if name == "head_camera"
        ]
        cameras.static_camera_list = [cam for _, cam, _ in kept]
        cameras.static_camera_name = [name for _, _, name in kept]
        if isinstance(static_cfgs, list):
            cameras.static_camera_config = [
                static_cfgs[idx] for idx, _, _ in kept if idx < len(static_cfgs)
            ]
        cameras.head_camera_id = 0 if kept else None


def _camera_depth(camera: Any) -> np.ndarray:
    position = camera.get_picture("Position")
    invalid = position[..., 3] >= 1
    depth = (-position[..., 2]).astype(np.float32)
    depth[invalid] = np.nan
    return depth


def _camera_meta(camera: Any) -> dict[str, Any]:
    return {
        "intrinsic_K": np.asarray(camera.get_intrinsic_matrix()),
        "extrinsic_cv": np.asarray(camera.get_extrinsic_matrix()),
        "cam2world_gl": np.asarray(camera.get_model_matrix()),
        "width": int(camera.get_width()),
        "height": int(camera.get_height()),
    }


def _validate_actions(actions: Any, *, action_type: RoboTwinActionType) -> np.ndarray:
    if action_type not in ("qpos", "ee"):
        raise ValueError("action_type must be 'qpos' or 'ee'")
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    expected_dim = 14 if action_type == "qpos" else 16
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != expected_dim:
        raise ValueError(
            f"{action_type} actions must have shape [N,{expected_dim}], N >= 1"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{action_type} actions must contain only finite values")
    return array


@contextmanager
def _deferred_task_render(task: Any, *, enabled: bool):
    """Skip per-physics-step Vulkan scene updates and unused mid-step get_obs() calls."""
    if (
        not enabled
        or getattr(task, "eval_video_path", None) is not None
        or getattr(task, "render_freq", 0)
    ):
        yield
        return
    orig_update = task._update_render
    orig_get_obs = task.get_obs
    if not getattr(task, "crazy_random_light", False):
        task._update_render = lambda: None
    task.get_obs = lambda: None
    try:
        yield
    finally:
        task._update_render = orig_update
        task.get_obs = orig_get_obs


def _execution_should_stop(status: dict[str, Any]) -> bool:
    step_limit = status["step_lim"]
    return status["eval_success"] or (
        step_limit is not None and status["take_action_cnt"] >= step_limit
    )


class RoboTwinAgentEnv(RoboTwinEnv):
    """RPent/agent runtime extension; preserves training RoboTwinEnv unchanged."""

    @property
    def device(self) -> torch.device:
        """Keep tiny wrapper bookkeeping tensors on CPU so workers never init a PyTorch CUDA context."""
        return torch.device("cpu")

    def _init_reset_state_ids(self) -> None:
        """Use requested seeds for the native vector env's language prewalk.

        RoboTwin generates task language while constructing ``VectorEnv``, before
        the facade performs its explicit reset.  Both stages must use the same seed.
        """
        initial_env_seeds = self.cfg.get("initial_env_seeds", None)
        if initial_env_seeds is None:
            super()._init_reset_state_ids()
            return

        seeds = [int(seed) for seed in initial_env_seeds]
        if len(seeds) != self.num_envs:
            raise ValueError(
                "initial_env_seeds must contain one seed per RoboTwin environment: "
                f"expected {self.num_envs}, got {len(seeds)}"
            )

        self.success_seeds = None
        self._current_seed_index = 0
        self._generator = torch.Generator()
        self._generator.manual_seed(self.seed)
        self.reset_state_ids = torch.as_tensor(seeds, dtype=torch.long)

    @staticmethod
    def _initialize_native_evaluator_state(task: Any) -> None:
        """Initialize private state required by native success checkers."""
        task_name = type(task).__name__
        if task_name == "open_laptop":
            from robotwin.envs.utils import get_face_prod

            face_prod = get_face_prod(task.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            task.arm_tag = "left" if face_prod > 0 else "right"
        elif task_name == "place_object_scale":
            task.arm_tag = "right" if task.object.get_pose().p[0] > 0 else "left"
        elif task_name == "put_object_cabinet":
            object_position = task.object.get_pose().p
            task.arm_tag = "right" if object_position[0] > 0 else "left"
            task.origin_z = float(object_position[2])

    def _sub_env(self, env_id: int) -> Any:
        if not 0 <= env_id < len(self.venv.envs):
            raise IndexError(f"invalid RoboTwin env_id: {env_id}")
        return self.venv.envs[env_id]

    def _episode_status(self, sub_env: Any) -> dict[str, Any]:
        """Read native status; the caller must hold ``sub_env.lock``."""
        task = sub_env.task
        step_limit = getattr(task, "step_lim", None)
        if step_limit is None:
            task_args = getattr(sub_env, "args", None)
            if isinstance(task_args, dict):
                step_limit = task_args.get("step_lim")
            elif task_args is not None:
                step_limit = getattr(task_args, "step_lim", None)
        if step_limit is None:
            cfg_get = getattr(self.cfg, "get", None)
            step_limit = (
                cfg_get("max_episode_steps", None)
                if callable(cfg_get)
                else getattr(self.cfg, "max_episode_steps", None)
            )
        actual_seed = getattr(task, "ep_num", None)
        if actual_seed is None:
            actual_seed = getattr(sub_env, "env_seed", None)
        return {
            "eval_success": bool(getattr(task, "eval_success", False)),
            "take_action_cnt": int(getattr(task, "take_action_cnt", 0)),
            "step_lim": int(step_limit) if step_limit is not None else None,
            "actual_seed": int(actual_seed),
        }

    def _snapshot_observation(self, sub_env: Any, native: dict) -> dict[str, Any]:
        """Snapshot native cameras and robot state while holding ``sub_env.lock``."""
        return deepcopy(
            {
                "observation": native["observation"],
                "robot_state": self._robot_state(sub_env),
                "task_language": str(sub_env.task.get_instruction()),
            }
        )

    def chunk_step(
        self,
        actions: Any,
        *,
        action_type: RoboTwinActionType = "qpos",
        env_id: int = 0,
        return_all_frames: bool = False,
        render_obs: bool = True,
    ) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Execute a chunk of native actions, returning a gym-style 5-tuple batched as ``[1, executed]``."""
        array = _validate_actions(actions, action_type=action_type)
        sub_env = self._sub_env(env_id)
        rewards: list[float] = []
        terminations: list[bool] = []
        truncations: list[bool] = []
        per_step: list[dict[str, Any]] = []
        frames: list[dict[str, Any]] = []
        executed = 0
        with sub_env.lock:
            if return_all_frames:
                before_observation = self._snapshot_observation(
                    sub_env, sub_env.task.get_obs()
                )
            for action in array:
                status = self._episode_status(sub_env)
                if _execution_should_stop(status):
                    break
                before = status["take_action_cnt"]
                with _deferred_task_render(
                    sub_env.task, enabled=not render_obs and not return_all_frames
                ):
                    sub_env.task.take_action(action, action_type=action_type)
                after = int(getattr(sub_env.task, "take_action_cnt", 0))
                if after <= before:
                    break
                executed += 1
                step_status = self._episode_status(sub_env)
                step_lim = step_status["step_lim"]
                budget = (
                    step_lim is not None and step_status["take_action_cnt"] >= step_lim
                )
                rewards.append(float(step_status["eval_success"]))
                terminations.append(bool(step_status["eval_success"]))
                truncations.append(bool(budget))
                per_step.append(
                    {
                        "episode_status": step_status,
                        "qpos_target14": self._qpos_target14(sub_env),
                    }
                )
                if return_all_frames:
                    frames.append(
                        self._snapshot_observation(sub_env, sub_env.task.get_obs())
                    )
            episode_status = self._episode_status(sub_env)
            robot_state = self._robot_state(sub_env)
            if self.record_metrics:
                self._elapsed_steps[env_id] = int(episode_status["take_action_cnt"])
        # venv.get_obs() re-acquires sub_env.lock; read it outside the lock.
        observation = (
            self._extract_obs_image(self.venv.get_obs())
            if render_obs or return_all_frames
            else None
        )
        if return_all_frames:
            observation = {"frames": frames, "final": observation}
        info = {
            "action_type": action_type,
            "requested_actions": int(len(array)),
            "executed_actions": executed,
            "robot_state": robot_state,
            "episode_status": episode_status,
            "per_step": per_step,
        }
        if return_all_frames:
            info["before_observation"] = before_observation
        return (
            [observation],
            np.asarray(rewards, dtype=np.float32).reshape(1, -1),
            np.asarray(terminations, dtype=bool).reshape(1, -1),
            np.asarray(truncations, dtype=bool).reshape(1, -1),
            [info],
        )

    def step_dense_arm(
        self,
        arm: Literal["left", "right"],
        position: Any,
        velocity: Any,
        env_id: int = 0,
    ) -> dict[str, Any]:
        """Play a bounded planned-arm chunk and return measured state."""
        pos = np.asarray(position, dtype=np.float64)
        vel = np.asarray(velocity, dtype=np.float64)
        if (
            arm not in ("left", "right")
            or pos.ndim != 2
            or not 1 <= len(pos) <= 64
            or pos.shape[1] != 6
            or pos.shape != vel.shape
            or not np.isfinite(pos).all()
            or not np.isfinite(vel).all()
        ):
            raise ValueError(
                "Expected left/right with 1 to 64 finite [N,6] positions and velocities"
            )
        sub_env = self._sub_env(env_id)
        path = {"position": pos[:1], "velocity": vel[:1]}
        controls = dict.fromkeys(
            ("left_arm", "right_arm", "left_gripper", "right_gripper")
        )
        controls[f"{arm}_arm"] = path
        per_step = []
        with sub_env.lock:
            task = sub_env.task
            for index in range(len(pos)):
                if _execution_should_stop(self._episode_status(sub_env)):
                    break
                path["position"] = pos[index : index + 1]
                path["velocity"] = vel[index : index + 1]
                task.take_dense_action(controls, save_freq=None)
                task.take_action_cnt += 1
                if task.check_success():
                    task.eval_success = True
                per_step.append(
                    {
                        "episode_status": self._episode_status(sub_env),
                        "qpos_target14": self._qpos_target14(sub_env),
                    }
                )
            status = self._episode_status(sub_env)
            if self.record_metrics:
                self._elapsed_steps[env_id] = status["take_action_cnt"]
            return {
                "executed_actions": len(per_step),
                "episode_status": status,
                "robot_state": self._robot_state(sub_env),
                "per_step": per_step,
            }

    def step(
        self,
        action: Any,
        *,
        action_type: RoboTwinActionType = "qpos",
        auto_reset: bool = False,
        env_id: int = 0,
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Execute a single native action; the N=1 case of ``chunk_step``."""
        if auto_reset:
            raise NotImplementedError("RoboTwinAgentEnv does not support auto-reset")
        array = _validate_actions(action, action_type=action_type)
        if array.shape[0] != 1:
            raise ValueError("RoboTwinAgentEnv.step expects a single action")
        observation_list, rewards, terminated, truncated, info_list = self.chunk_step(
            array, action_type=action_type, env_id=env_id
        )
        return (
            observation_list[0],
            np.asarray(rewards).reshape(-1),
            np.asarray(terminated).reshape(-1),
            np.asarray(truncated).reshape(-1),
            info_list[0],
        )

    def reset(
        self,
        env_idx=None,
        env_seeds=None,
        *,
        render_obs: bool = True,
        render_quality: str | None = None,
    ):
        """Reset and seed ``info`` with the initial robot state + episode status."""
        if render_obs:
            observation, info = super().reset(env_idx=env_idx, env_seeds=env_seeds)
        else:
            if self._is_start:
                self._is_start = False
            seeds = self.reset_state_ids.tolist() if env_seeds is None else env_seeds
            self.venv.reset(env_idx=env_idx, env_seeds=seeds)
            self._reset_metrics(env_idx)
            observation, info = None, {}
        quality = (render_quality or getattr(self, "_render_quality", "fast")).lower()
        sub_env = self._sub_env(0)
        with sub_env.lock:
            cfg_limit = getattr(self.cfg, "max_episode_steps", None)
            if cfg_limit is not None:
                sub_env.task.step_lim = int(cfg_limit)
            _apply_task_camera_optimizations(sub_env.task, render_quality=quality)
            self._initialize_native_evaluator_state(sub_env.task)
            info["robot_state"] = self._robot_state(sub_env)
            info["episode_status"] = self._episode_status(sub_env)
        return observation, info

    def _get_camera(self, sub_env: Any, camera_name: str) -> Any:
        """Resolve a native camera; the caller must hold ``sub_env.lock``."""
        cameras = sub_env.task.cameras
        result: dict[str, Any] = {}
        for camera, name in zip(cameras.static_camera_list, cameras.static_camera_name):
            if name == "head_camera":
                result["head"] = camera
                break
        if bool(getattr(cameras, "collect_wrist_camera", False)):
            result["left_wrist"] = cameras.left_camera
            result["right_wrist"] = cameras.right_camera
        try:
            return result[camera_name]
        except KeyError as error:
            available = sorted(result)
            raise ValueError(
                f"unknown RoboTwin camera {camera_name!r}; available={available}"
            ) from error

    def render_cameras(
        self,
        camera_names: Sequence[str],
        *,
        depth: bool = False,
        env_id: int = 0,
    ) -> dict[str, tuple[Any, dict[str, Any]]]:
        """Update SAPIEN rendering once and capture ONLY the requested cameras + metadata."""
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            task = sub_env.task
            task._update_render()
            resolved = [
                (name, self._get_camera(sub_env, name)) for name in camera_names
            ]
            for _name, camera in resolved:
                camera.take_picture()
            captured: dict[str, tuple[Any, dict[str, Any]]] = {}
            for name, camera in resolved:
                rgba = (camera.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)
                rgb = rgba[:, :, :3]
                frame = (rgb, _camera_depth(camera)) if depth else rgb
                captured[name] = (frame, _camera_meta(camera))
            return captured

    def render_camera(
        self,
        camera_name: str,
        *,
        depth: bool = False,
        env_id: int = 0,
    ) -> Any:
        frame, _meta = self.render_cameras((camera_name,), depth=depth, env_id=env_id)[
            camera_name
        ]
        return frame

    def get_camera_meta(self, camera_name: str, env_id: int = 0) -> dict[str, Any]:
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            return _camera_meta(self._get_camera(sub_env, camera_name))

    def get_task_language(self, env_id: int = 0) -> str:
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            return str(sub_env.task.get_instruction())

    def set_task_language(self, instruction: str, env_id: int = 0) -> None:
        """Bind an externally verified instruction to the current native scene."""
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("RoboTwin task instruction must be a non-empty string")
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            # VectorEnv creates language metadata in a separate expert-prewalk
            # scene. Keep every native instruction store aligned with the
            # published language after the exact evaluation scene is reset.
            sub_env.instruction = instruction
            sub_env.args["instruction"] = instruction
            sub_env.task.set_instruction(instruction)

    def get_action_spec(self, env_id: int = 0) -> dict[str, Any]:
        """Describe native waypoints from the configured robot's live layout."""
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            robot = sub_env.task.robot
            joint_targets = [
                robot.get_left_arm_jointState(),
                robot.get_right_arm_jointState(),
            ]
            poses = [robot.get_left_ee_pose(), robot.get_right_ee_pose()]
        qpos_low, qpos_high, ee_low, ee_high = [], [], [], []
        for targets, pose in zip(joint_targets, poses):
            qpos_low.extend([-np.inf] * (len(targets) - 1) + [0.0])
            qpos_high.extend([np.inf] * (len(targets) - 1) + [1.0])
            ee_low.extend([-np.inf] * len(pose) + [0.0])
            ee_high.extend([np.inf] * len(pose) + [1.0])
        return {
            "qpos": box_action_spec(
                qpos_low,
                qpos_high,
                "Native waypoint: left joint targets (radians), left gripper, "
                "right joint targets (radians), right gripper. Grippers: 0 closed, 1 open. "
                f"Joint counts: {[len(target) - 1 for target in joint_targets]}.",
            ),
            "ee": box_action_spec(
                ee_low,
                ee_high,
                "Native waypoint: left absolute world xyz (metres), quaternion wxyz, gripper, "
                "then the same for right. Grippers: 0 closed, 1 open.",
            ),
        }

    @staticmethod
    def _qpos_target14(sub_env: Any) -> np.ndarray:
        """Read the native joint_action.vector layout while holding the env lock."""
        robot = sub_env.task.robot
        return np.asarray(
            robot.get_left_arm_jointState() + robot.get_right_arm_jointState(),
            dtype=np.float64,
        )

    def _robot_state(self, sub_env: Any) -> dict[str, Any]:
        """Read the native robot state; the caller must hold ``sub_env.lock``."""
        robot = sub_env.task.robot
        left_real = robot.get_left_arm_real_jointState()
        right_real = robot.get_right_arm_real_jointState()
        return {
            "left_eef_pose": np.asarray(robot.get_left_ee_pose(), dtype=np.float64),
            "right_eef_pose": np.asarray(robot.get_right_ee_pose(), dtype=np.float64),
            "left_tcp_pose": np.asarray(robot.get_left_tcp_pose(), dtype=np.float64),
            "right_tcp_pose": np.asarray(robot.get_right_tcp_pose(), dtype=np.float64),
            "left_gripper": float(robot.get_left_gripper_val()),
            "right_gripper": float(robot.get_right_gripper_val()),
            "qpos_target14": self._qpos_target14(sub_env),
            "arm_qpos_real12": np.asarray(
                left_real[:-1] + right_real[:-1], dtype=np.float64
            ),
        }

    def plan_arm_path(
        self,
        env_id: int,
        arm: Literal["left", "right"],
        target_pose: Any,
    ) -> dict[str, Any]:
        if arm not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        target = np.asarray(target_pose, dtype=np.float64)
        if target.shape != (7,):
            raise ValueError("target_pose must have shape (7,)")
        if not np.isfinite(target).all():
            raise ValueError("target_pose must contain only finite values")
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            planner = (
                sub_env.task.robot.left_plan_path
                if arm == "left"
                else sub_env.task.robot.right_plan_path
            )
            result = planner(target.tolist())
            return {
                "status": result.get("status", "Unknown"),
                "position": (
                    np.asarray(result["position"], dtype=np.float64)
                    if result.get("position") is not None
                    else None
                ),
                "velocity": (
                    np.asarray(result["velocity"], dtype=np.float64)
                    if result.get("velocity") is not None
                    else None
                ),
            }
