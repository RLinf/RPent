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

"""RoboTwin dual-arm general-frame adapter and in-process warm host."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robotwin.contracts import (
    ROBOTWIN_CAMERA_NAMES,
    ROBOTWIN_TASK_CONFIGS,
    env_runtime_contract,
)
from components.tools.r1 import geometry
from components.tools.r1.actions import DualArmBatch
from components.tools.r1.perception import RecordedPerception
from components.tools.r1.toolkit import R1Toolkit, bind_episode
from robots.robotwin.calibration import RobotwinFrame, robotwin_calibration
from robots.robotwin.env_client import RoboTwinEnvClient
from robots.robotwin.instructions import resolve_robotwin_full_description
from rpent.r1.scene import LocalClient, SceneCache
from rpent.tools import ToolResult
from rpent.utils.projection import valid_depth

_POSITION_TOL_M = 0.004
_ROTATION_TOL_RAD = 0.02
_OPENING_TOL = 0.08


def planner_command_pose(
    planner: Any, actual_base_pose: Any, target_pose: Any
) -> list[float]:
    """Map a world goal through the native planner's nominal base convention."""
    pose_type = type(actual_base_pose)
    nominal_base = planner.robot_origion_pose * pose_type(
        -np.asarray(planner.frame_bias)
    )
    goal = (
        nominal_base
        * actual_base_pose.inv()
        * pose_type(target_pose[:3], target_pose[3:])
    )
    return [*goal.p, *goal.q]


class ArmClient(RoboTwinEnvClient):
    """Use ordinary EnvClient actions plus calibrated controls within this process."""

    def __init__(
        self, native: Any, meta: dict[str, Any], *, record_artifacts: bool = False
    ) -> None:
        from components.sim.robotwin.env_server import RoboTwinEnvFacade

        self._env = native
        facade = RoboTwinEnvFacade(
            native,
            metadata=meta,
            render_obs=record_artifacts,
            resolve_instruction=self._description,
        )
        super().__init__(LocalClient(facade), expected_meta=meta)

    def render_cameras(self, cameras: tuple[str, ...], *, depth: bool = False):
        return self._env.render_cameras(cameras, depth=depth)

    def coordinate_calibration(self) -> dict[str, Any]:
        with self._env.locked_task() as task:
            cal = robotwin_calibration(task)
            self._pad_offsets_in_finger_m = cal.get("pad_offsets_in_finger_m")
            return cal

    def measured_grippers(self) -> dict[str, dict[str, float]]:
        with self._env.locked_task() as task:
            robot = task.robot
            pad_offsets = getattr(self, "_pad_offsets_in_finger_m", None)
            result = {}
            for side in ("left", "right"):
                entity = getattr(robot, f"{side}_entity")
                gripper_joints = getattr(robot, f"{side}_gripper")
                joint, multiplier, offset = gripper_joints[0]
                index = entity.get_active_joints().index(joint)
                position = float(entity.get_qpos()[index])
                low, high = getattr(robot, f"{side}_gripper_scale")
                opening = ((position - offset) / multiplier - low) / (high - low)
                jaw_mm: float | None = None
                if pad_offsets and side in pad_offsets and len(gripper_joints) >= 2:
                    fingers = [j.child_link for j, _, _ in gripper_joints[:2]]
                    world_pads = []
                    for link, local_offset in zip(
                        fingers, pad_offsets[side][:2], strict=True
                    ):
                        mat = link.get_pose().to_transformation_matrix()
                        world_pads.append(
                            mat[:3, :3] @ np.asarray(local_offset, dtype=float)
                            + mat[:3, 3]
                        )
                    jaw_mm = round(
                        float(np.linalg.norm(world_pads[0] - world_pads[1])) * 1000.0, 1
                    )
                else:
                    jaw_mm = round(abs(2.0 * position) * 1000.0, 1)
                result[side] = {
                    "opening": round(float(np.clip(opening, 0.0, 1.0)), 3),
                    "jaw_mm": jaw_mm,
                }
            return result

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        with self._env.locked_task() as task:
            robot = task.robot
            planner = getattr(robot, f"{arm}_planner")
            base_name = planner.robot_config["robot_cfg"]["kinematics"]["base_link"]
            link = next(
                lnk
                for lnk in getattr(robot, f"{arm}_entity").get_links()
                if lnk.get_name() == base_name
            )
            cmd_pose = planner_command_pose(planner, link.get_pose(), target_pose)
        return super().plan_arm_path(arm, cmd_pose)

    def step_dense_arm(
        self, arm: Literal["left", "right"], position: np.ndarray, velocity: np.ndarray
    ) -> int:
        history_complete = self._history_complete
        self._history_complete = False
        info = self._env.step_dense_arm(arm, position, velocity, env_id=0)
        status = self._require_episode_status(info)
        self._history_complete = history_complete
        self._record_qpos_history(info)
        self.terminated = bool(status["eval_success"])
        limit = status["step_lim"]
        self.truncated = (
            not self.terminated
            and limit is not None
            and status["take_action_cnt"] >= limit
        )
        self.last_info = info
        return int(info["executed_actions"])

    @staticmethod
    def _description(native: Any, name: str, seed: int) -> str | None:
        """Resolve placeholders from this reset, leaving fallback to the facade."""
        try:
            with native.locked_task() as task:
                get_info = getattr(task, "get_info", None)
                info = get_info() if callable(get_info) else {}
            return resolve_robotwin_full_description(
                name, task_info=info if isinstance(info, dict) else {}, seed=seed
            )
        except (FileNotFoundError, ImportError, KeyError, ValueError):
            return None


class RoboTwinPrimitives(RecordedPerception):
    """Dual-arm Aloha general-frame control and RGB-D perception."""

    cameras = ROBOTWIN_CAMERA_NAMES
    action_batch = DualArmBatch
    merge_action_result_fields = True
    defer_unrecorded_capture = True

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )
        self.frame = RobotwinFrame.from_calibration(env.coordinate_calibration())
        self.coordinates = self.frame.coordinates
        self._save_artifact("coordinates.json", self.frame.metadata(), None)

    @property
    def ended(self) -> bool:
        return self.env.truncated or super().ended

    def native_success(self) -> bool:
        self._success |= bool(self.env.last_info["episode_status"]["eval_success"])
        return self._success

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        terminated = self.native_success()
        return {"terminated": terminated, "truncated": not terminated and self.ended}

    def jaw_mm(self) -> dict[str, float]:
        if not hasattr(self, "_last_jaw_mm"):
            self.robot_state()
        return dict(self._last_jaw_mm)

    def robot_state(self) -> dict[str, Any]:
        native = self.env.last_info["robot_state"]
        raw = self.env.measured_grippers()
        state: dict[str, Any] = {"env_steps": self.env_steps}
        jaw_map: dict[str, float] = {}
        for arm, gripper in raw.items():
            state[arm] = {
                "pose": self.frame.model_pose(native[f"{arm}_tcp_pose"], arm),
                "opening": round(float(gripper["opening"]), 3),
            }
            jaw_map[arm] = gripper["jaw_mm"]
        self._last_jaw_mm = jaw_map
        return state

    @staticmethod
    def _format_robotwin_capture(
        rgb: np.ndarray, depth: np.ndarray, meta: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        extrinsic = np.asarray(meta["extrinsic_cv"], dtype=float)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))
        elif extrinsic.shape != (4, 4):
            raise ValueError("camera extrinsic must be a 3x4 or 4x4 transform")
        depth_arr = np.asarray(depth, dtype=np.float32)
        if depth_arr.ndim == 3:
            depth_arr = depth_arr[..., 0]
        calibration = {
            "intrinsic_K": np.asarray(meta["intrinsic_K"]).tolist(),
            "extrinsic_cam2world": np.linalg.inv(extrinsic).tolist(),
            "height": int(depth_arr.shape[0]),
            "width": int(depth_arr.shape[1]),
        }
        depth_m = np.where(valid_depth(depth_arr), depth_arr, np.nan)
        return np.asarray(rgb), depth_m, calibration

    def capture_all(self) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        return {
            camera: self._format_robotwin_capture(rgb, depth, meta)
            for camera, ((rgb, depth), meta) in self.env.render_cameras(
                self.cameras, depth=True
            ).items()
        }

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        (rgb, depth), meta = self.env.render_cameras((camera,), depth=True)[camera]
        return self._format_robotwin_capture(rgb, depth, meta)

    def _execute_arm_path(
        self, arm: Literal["left", "right"], position: np.ndarray, velocity: np.ndarray
    ) -> None:
        count = min(len(position), self._max_episode_steps - self.env_steps)
        for start in range(0, count, 64):
            self._check_cancelled()
            end = min(start + 64, count)
            executed = self.env.step_dense_arm(
                arm, position[start:end], velocity[start:end]
            )
            expected = end - start
            if not 0 <= executed <= expected or (
                executed < expected and not self.ended
            ):
                raise RuntimeError(
                    f"Invalid dense motion receipt: {executed}/{expected} steps"
                )
            self.env_steps += executed
            if self.ended:
                break

    def _move_arm(
        self, arm: Literal["left", "right"], target: np.ndarray
    ) -> ToolResult:
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        state = self.env.last_info["robot_state"]
        tcp = geometry.pose_matrix(state[f"{arm}_tcp_pose"])
        eef = geometry.pose_matrix(state[f"{arm}_eef_pose"])
        desired = target @ np.linalg.inv(np.linalg.inv(eef) @ tcp)
        pose = [
            *desired[:3, 3],
            *geometry.quaternion_wxyz(Rotation.from_matrix(desired[:3, :3])),
        ]
        self._check_cancelled()
        plan = self.env.plan_arm_path(arm, pose)
        if (
            plan["status"] != "Success"
            or plan.get("position") is None
            or not len(plan["position"])
        ):
            return ToolResult(
                data={"status": "partial", "reason": "plan_failed", "arm": arm}
            )
        position = np.asarray(plan["position"], dtype=np.float64)
        velocity = np.asarray(plan["velocity"], dtype=np.float64)
        start_steps = self.env_steps
        self._execute_arm_path(arm, position, velocity)
        motion_end = self.env_steps
        while True:
            native = self.env.last_info["robot_state"][f"{arm}_tcp_pose"]
            actual = geometry.pose_matrix(native)
            distance = np.linalg.norm(target[:3, 3] - actual[:3, 3])
            angle = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude()
            reached = distance < _POSITION_TOL_M and angle < _ROTATION_TOL_RAD
            settling_steps = self.env_steps - motion_end
            if reached or self.ended or settling_steps >= 30:
                break
            hold = np.repeat(position[-1:], min(10, 30 - settling_steps), axis=0)
            self._execute_arm_path(arm, hold, np.zeros_like(hold))

        data = {
            "status": "reached" if reached else "partial",
            "env_steps": self.env_steps - start_steps,
            "arm": arm,
            "position_error_m": round(float(distance), 4),
            "rotation_error_rad": round(float(angle), 3),
            "settling_steps": settling_steps,
        }
        if not reached:
            data["reason"] = "not_at_target"
        return ToolResult(data=data)

    def move_to(
        self,
        arm: Literal["left", "right"],
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move an anatomical arm's native grasp TCP to an absolute general-frame target."""
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both"})
        native = self.env.last_info["robot_state"]
        target = self.frame.world_target(
            xyz, orientation_rpy, native[f"{arm}_tcp_pose"], arm
        )
        return self._move_arm(arm, geometry.pose_matrix(target))

    def set_gripper(
        self,
        arm: Literal["left", "right"],
        opening: float,
    ) -> ToolResult:
        """Set one normalized gripper opening while holding both arm poses."""
        remaining = self._max_episode_steps - self.env_steps
        if self.ended or remaining <= 0:
            return ToolResult(data={"error": "episode_ended"})
        initial = np.asarray(
            self.env.last_info["robot_state"]["qpos_target14"], dtype=float
        )
        target = initial.copy()
        target[6 if arm == "left" else 13] = opening
        fractions = np.linspace(0.1, 1.0, 10)[:remaining, None]
        waypoints = initial + (target - initial) * fractions
        result = self.env.chunk_step(waypoints, action_type="qpos")
        executed = int(result[4]["executed_actions"])
        self.env_steps += executed
        measured = self.env.measured_grippers()
        actual_opening = float(measured[arm]["opening"])
        reached = abs(actual_opening - opening) < _OPENING_TOL
        data: dict[str, Any] = {
            "status": "reached" if reached else "partial",
            "arm": arm,
            "env_steps": executed,
            "opening_error": round(opening - actual_opening, 3),
        }
        if not reached:
            data["reason"] = "opening_differs"
        return ToolResult(data=data)


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = 10000,
    assets_path: str | None = None,
    render_quality: str = "fast",
    cache: SceneCache | None = None,
    **options: Any,
) -> Iterator[R1Toolkit]:
    """Start one native RoboTwin task at the requested seed."""
    name = task["task_name"]
    config = task.get("task_config", "demo_randomized")
    seed = task["seed"]
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or config not in ROBOTWIN_TASK_CONFIGS
    ):
        raise ValueError("Invalid RoboTwin task name or configuration")
    if type(seed) is not int or seed < 0 or max_episode_steps < 1:
        raise ValueError("Invalid RoboTwin seed or horizon")
    if render_quality not in ("fast", "high"):
        raise ValueError("render_quality must be fast or high")
    assets = assets_path or os.environ.get("ROBOTWIN_ASSETS_PATH")
    if not assets:
        raise ValueError("Set ROBOTWIN_ASSETS_PATH on the simulator host")
    identity = {
        "task_name": name,
        "task_config": config,
        "seed": seed,
        "max_episode_steps": max_episode_steps,
    }

    def create():
        from components.sim.robotwin.env_server import make_env

        return make_env(assets_path=assets, cpu_bookkeeping=True, **identity)

    key = (name, config, assets, max_episode_steps)
    with cache.use(key, create) if cache is not None else closing(create()) as native:
        with native.episode_cameras(fast=render_quality == "fast"):
            client = ArmClient(
                native,
                env_runtime_contract(**identity),
                record_artifacts=options.get("record_artifacts", False),
            )
        with bind_episode(
            RoboTwinPrimitives,
            client,
            Path(__file__).parent / "prompts/r1.md",
            init_state_id=seed,
            max_episode_steps=max_episode_steps,
            cache=cache,
            **options,
        ) as kit:
            yield kit
