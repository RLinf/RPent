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

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from copy import deepcopy
from typing import Any, Literal

import numpy as np
import torch
from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

from components.sim.robotwin.contracts import (
    RoboTwinActionType,
    at_step_limit,
    valid_arm_path,
    validate_actions,
)
from rpent.components.env.action_spec import box_action_spec

__all__ = ["RoboTwinAgentEnv"]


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


@contextmanager
def _task_methods(task: Any, **methods: Any) -> Iterator[None]:
    """Override methods on one task only, preserving instance and class bindings."""
    with ExitStack() as restore:
        for name, method in methods.items():
            if name in vars(task):
                restore.callback(setattr, task, name, vars(task)[name])
            else:
                restore.callback(delattr, task, name)
            setattr(task, name, method)
        yield


def _defer_task_render(task: Any, *, enabled: bool) -> AbstractContextManager:
    """Skip unused frames under the task lock, preserving video and lighting RNG."""
    if (
        not enabled
        or getattr(task, "render_freq", 0)
        or getattr(task, "eval_video_path", None) is not None
    ):
        return nullcontext()
    methods = {"get_obs": lambda: None}
    if not getattr(task, "crazy_random_light", False):
        methods["_update_render"] = lambda: None
    return _task_methods(task, **methods)


class RoboTwinAgentEnv(RoboTwinEnv):
    """RPent/agent runtime extension; preserves training RoboTwinEnv unchanged."""

    @property
    def device(self) -> torch.device:
        """Keep local counters off the simulator GPU when requested."""
        if self.cfg.get("cpu_bookkeeping", False):
            return torch.device("cpu")
        return super().device

    def close(self, *, clear_cache: bool = False) -> None:
        """Release a local scene without invalidating other scenes' Vulkan caches."""
        if hasattr(self, "offload"):
            self.offload(clear_cache=clear_cache)
        else:
            super().close(clear_cache=clear_cache)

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

    @contextmanager
    def locked_task(self, env_id: int = 0) -> Iterator[Any]:
        """Access simulator-local state without leaking the vector worker or its lock."""
        slot = self._sub_env(env_id)
        with slot.lock:
            yield slot.task

    def episode_cameras(self, *, fast: bool) -> AbstractContextManager:
        """Scope the camera settings to one reset of the local, single-task scene."""
        from sapien import render

        task = self._sub_env(0).task
        load = task.load_camera

        def load_camera(**kwargs):
            # RoboTwin selects RT at scene setup. SAPIEN binds the shader at creation.
            previous = render.get_camera_shader_dir()
            try:
                if fast:
                    render.set_camera_shader_dir("default")
                load(**kwargs)
            finally:
                if fast:
                    render.set_camera_shader_dir(previous)

            cameras = task.cameras
            if fast:
                for camera in (cameras.left_camera, cameras.right_camera):
                    camera.near = 0.01  # Keep fingers visible within 10 cm.
            # Drop unused static views after construction to preserve the scene RNG.
            index = cameras.static_camera_name.index("head_camera")
            cameras.static_camera_list = [cameras.static_camera_list[index]]
            cameras.static_camera_config = [cameras.static_camera_config[index]]
            cameras.static_camera_name = ["head_camera"]
            cameras.head_camera_id = 0

        return _task_methods(task, load_camera=load_camera)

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

    def _step_info(self, sub_env: Any) -> dict[str, Any]:
        return {
            "episode_status": self._episode_status(sub_env),
            "qpos_target14": self._qpos_target14(sub_env),
        }

    def _motion_info(
        self, sub_env: Any, env_id: int, per_step: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Snapshot acknowledged motion under the task lock, including empty chunks."""
        status = self._episode_status(sub_env)
        if self.record_metrics:
            self._elapsed_steps[env_id] = status["take_action_cnt"]
        return {
            "executed_actions": len(per_step),
            "episode_status": status,
            "robot_state": self._robot_state(sub_env),
            "per_step": per_step,
        }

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
        array = validate_actions(actions, action_type=action_type)
        sub_env = self._sub_env(env_id)
        per_step: list[dict[str, Any]] = []
        frames: list[dict[str, Any]] = []
        with (
            sub_env.lock,
            _defer_task_render(
                sub_env.task, enabled=not render_obs and not return_all_frames
            ),
        ):
            if return_all_frames:
                before_observation = self._snapshot_observation(
                    sub_env, sub_env.task.get_obs()
                )
            for action in array:
                status = self._episode_status(sub_env)
                if status["eval_success"] or at_step_limit(status):
                    break
                before = status["take_action_cnt"]
                sub_env.task.take_action(action, action_type=action_type)
                after = int(getattr(sub_env.task, "take_action_cnt", 0))
                if after <= before:
                    break
                per_step.append(self._step_info(sub_env))
                if return_all_frames:
                    frames.append(
                        self._snapshot_observation(sub_env, sub_env.task.get_obs())
                    )
            info = self._motion_info(sub_env, env_id, per_step)
        # venv.get_obs() re-acquires sub_env.lock; read it outside the lock.
        observation = (
            self._extract_obs_image(self.venv.get_obs())
            if return_all_frames or render_obs
            else {}
        )
        info.update(action_type=action_type, requested_actions=len(array))
        if return_all_frames:
            observation = {"frames": frames, "final": observation}
            info["before_observation"] = before_observation
        statuses = [step["episode_status"] for step in per_step]
        terminated = np.array([[s["eval_success"] for s in statuses]], dtype=bool)
        truncated = np.array([[at_step_limit(s) for s in statuses]], dtype=bool)
        return (
            [observation],
            terminated.astype(np.float32),
            terminated,
            truncated,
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
            or not valid_arm_path(pos, vel)
            or len(pos) > 64
        ):
            raise ValueError(
                "Expected left/right with 1 to 64 finite [N,6] positions and velocities"
            )
        sub_env = self._sub_env(env_id)
        controls = dict.fromkeys(
            ("left_arm", "right_arm", "left_gripper", "right_gripper")
        )
        per_step = []
        with sub_env.lock:
            task = sub_env.task
            status = self._episode_status(sub_env)
            for index in range(len(pos)):
                if status["eval_success"] or at_step_limit(status):
                    break
                controls[f"{arm}_arm"] = {
                    "position": pos[index : index + 1],
                    "velocity": vel[index : index + 1],
                }
                task.take_dense_action(controls, save_freq=None)
                task.take_action_cnt += 1
                if task.check_success():
                    task.eval_success = True
                per_step.append(self._step_info(sub_env))
                status = per_step[-1]["episode_status"]
            return self._motion_info(sub_env, env_id, per_step)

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
        array = validate_actions(action, action_type=action_type)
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

    def reset(self, env_idx=None, env_seeds=None, *, render_obs: bool = True):
        """Reset and seed ``info`` with the initial robot state + episode status."""
        if not render_obs and env_seeds is not None:
            # RLinf's reset always fetches all cameras. Keep its seeded reset and metrics.
            self._is_start = False
            self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
            self._reset_metrics(env_idx)
            self._reset_count += 1
            observation, info = {}, {}
        else:
            observation, info = super().reset(env_idx=env_idx, env_seeds=env_seeds)
        sub_env = self._sub_env(0)
        with sub_env.lock:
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
        """Read the requested cameras from one SAPIEN render update."""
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
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            native_observation = sub_env.task.get_obs()["observation"]
            camera_keys = {
                "head": "head_camera",
                "left_wrist": "left_camera",
                "right_wrist": "right_camera",
            }
            camera = self._get_camera(sub_env, camera_name)
            rgb = native_observation[camera_keys[camera_name]]["rgb"]
            if not depth:
                return rgb
            return rgb, _camera_depth(camera)

    def get_camera_meta(self, camera_name: str, env_id: int = 0) -> dict[str, Any]:
        sub_env = self._sub_env(env_id)
        with sub_env.lock:
            return _camera_meta(self._get_camera(sub_env, camera_name))

    def get_task_language(self, env_id: int = 0) -> str:
        with self.locked_task(env_id) as task:
            return str(task.get_instruction())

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
        left_joints = len(joint_targets[0]) - 1
        right_joints = len(joint_targets[1]) - 1
        left_pose_dim = len(poses[0])
        right_pose_dim = len(poses[1])
        qpos_segments = [
            {
                "name": "left_arm",
                "kind": "joints",
                "start": 0,
                "end": left_joints,
                "control_mode": "target",
                "units": "rad",
            },
            {
                "name": "left_gripper",
                "kind": "gripper",
                "start": left_joints,
                "end": left_joints + 1,
                "open": 1,
                "close": 0,
            },
            {
                "name": "right_arm",
                "kind": "joints",
                "start": left_joints + 1,
                "end": left_joints + 1 + right_joints,
                "control_mode": "target",
                "units": "rad",
            },
            {
                "name": "right_gripper",
                "kind": "gripper",
                "start": left_joints + 1 + right_joints,
                "end": left_joints + right_joints + 2,
                "open": 1,
                "close": 0,
            },
        ]
        ee_segments = [
            {
                "name": "left_ee",
                "kind": "pose",
                "start": 0,
                "end": left_pose_dim,
                "axes": ["x", "y", "z", "qw", "qx", "qy", "qz"],
                "frame": "world",
                "control_mode": "absolute",
                "rotation": "quaternion_wxyz",
                "units": {"position": "m"},
            },
            {
                "name": "left_gripper",
                "kind": "gripper",
                "start": left_pose_dim,
                "end": left_pose_dim + 1,
                "open": 1,
                "close": 0,
            },
            {
                "name": "right_ee",
                "kind": "pose",
                "start": left_pose_dim + 1,
                "end": left_pose_dim + 1 + right_pose_dim,
                "axes": ["x", "y", "z", "qw", "qx", "qy", "qz"],
                "frame": "world",
                "control_mode": "absolute",
                "rotation": "quaternion_wxyz",
                "units": {"position": "m"},
            },
            {
                "name": "right_gripper",
                "kind": "gripper",
                "start": left_pose_dim + 1 + right_pose_dim,
                "end": left_pose_dim + right_pose_dim + 2,
                "open": 1,
                "close": 0,
            },
        ]
        return {
            "qpos": box_action_spec(
                qpos_low,
                qpos_high,
                controller="joint_waypoint",
                segments=qpos_segments,
            ),
            "ee": box_action_spec(
                ee_low,
                ee_high,
                controller="ee_waypoint",
                segments=ee_segments,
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
            status = result.get("status", "Unknown")
            plan = {"status": status, "position": None, "velocity": None}
            if status == "Success":
                for key in ("position", "velocity"):
                    if result.get(key) is not None:
                        plan[key] = np.asarray(result[key], dtype=np.float64)
            return plan
