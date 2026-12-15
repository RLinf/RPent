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
from PIL import Image, ImageDraw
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

    def __init__(self, native: Any, meta: dict[str, Any]) -> None:
        from components.sim.robotwin.env_server import RoboTwinEnvFacade

        self._env = native
        facade = RoboTwinEnvFacade(native, metadata=meta)
        super().__init__(LocalClient(facade), expected_meta=meta)
        self.reset()

    def render_cameras(self, cameras: tuple[str, ...], *, depth: bool = False):
        return self._env.render_cameras(cameras, depth=depth)

    def coordinate_calibration(self) -> dict[str, Any]:
        sub_env = self._env._sub_env(0)
        with sub_env.lock:
            cal = robotwin_calibration(sub_env.task)
            self._pad_offsets_in_finger_m = cal.get("pad_offsets_in_finger_m")
            return cal

    def measured_grippers(self) -> dict[str, dict[str, float]]:
        sub_env = self._env._sub_env(0)
        with sub_env.lock:
            robot = sub_env.task.robot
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
                    "joint_position": position,
                    "commanded_opening": float(getattr(robot, f"{side}_gripper_val")),
                }
            return result

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        sub_env = self._env._sub_env(0)
        with sub_env.lock:
            robot = sub_env.task.robot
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
        info = self._env.step_dense_arm(arm, position, velocity, env_id=0)
        status = self._require_episode_status(info)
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

    def use_description(self, name: str, seed: int) -> None:
        """Fill task placeholders from this reset. Fall back to the published instruction."""
        slot = self._env._sub_env(0)
        with slot.lock:
            get_info = getattr(slot.task, "get_info", None)
            info = get_info() if callable(get_info) else {}
        try:
            description = resolve_robotwin_full_description(
                name, task_info=info if isinstance(info, dict) else {}, seed=seed
            )
        except (FileNotFoundError, ImportError, KeyError, ValueError):
            return
        if description:
            self._env.set_task_language(description, env_id=0)


class RoboTwinPrimitives(RecordedPerception):
    """Dual-arm Aloha general-frame control and RGB-D perception."""

    cameras = ROBOTWIN_CAMERA_NAMES
    action_batch = DualArmBatch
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
        annotate_tcp: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )
        self._annotate_tcp = bool(annotate_tcp)
        calibration = self._call_calibration()
        self.frame = RobotwinFrame.from_calibration(calibration)
        self.coordinates = self.frame.coordinates
        self._save_artifact("coordinates.json", self.frame.metadata(), None)

    def _call_calibration(self) -> dict[str, Any]:
        return self.env.coordinate_calibration()

    def _call_measured_grippers(self) -> dict[str, dict[str, float]]:
        return self.env.measured_grippers()

    def native_success(self) -> bool:
        self._success |= bool(self.env.last_info["episode_status"]["eval_success"])
        return self._success

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        terminated = self.native_success()
        truncated = (not terminated) and bool(
            getattr(self.env, "truncated", False)
            or state.get("truncated", self.env_steps >= self._max_episode_steps)
        )
        return {"terminated": terminated, "truncated": truncated}

    def jaw_mm(self) -> dict[str, float]:
        cached = getattr(self, "_last_jaw_mm", None)
        if cached is not None:
            return dict(cached)
        raw = self._call_measured_grippers()
        return {
            arm: round(
                float(
                    raw[arm]["jaw_mm"]
                    if "jaw_mm" in raw[arm]
                    else abs(2.0 * float(raw[arm].get("joint_position", 0.0))) * 1000.0
                ),
                1,
            )
            for arm in ("left", "right")
            if arm in raw
        }

    def robot_state(self) -> dict[str, Any]:
        native = self.env.last_info["robot_state"]
        raw = self._call_measured_grippers()
        state: dict[str, Any] = {"env_steps": self.env_steps}
        jaw_map: dict[str, float] = {}
        for arm, gripper in raw.items():
            state[arm] = {
                "pose": self.frame.model_pose(native[f"{arm}_tcp_pose"], arm),
                "opening": round(float(gripper["opening"]), 3),
            }
            if "jaw_mm" in gripper:
                jaw_map[arm] = round(float(gripper["jaw_mm"]), 1)
            elif "joint_position" in gripper:
                jaw_map[arm] = round(
                    abs(2.0 * float(gripper["joint_position"])) * 1000.0, 1
                )
        self._last_jaw_mm = jaw_map
        return state

    def annotate(
        self,
        image: np.ndarray,
        calibration: dict[str, Any],
        state: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Optionally project measured TCPs onto RGB views (disabled by default for Sim2Real)."""
        if not getattr(self, "_annotate_tcp", False):
            return image
        state = self.robot_state() if state is None else state
        view = Image.fromarray(image).convert("RGB")
        draw = ImageDraw.Draw(view)
        extrinsic = np.linalg.inv(np.asarray(calibration["extrinsic_cam2world"]))
        intrinsic = np.asarray(calibration["intrinsic_K"])
        for arm, color in (("left", "cyan"), ("right", "yellow")):
            world_xyz = self.coordinates.world_position(
                np.asarray(state[arm]["pose"]["xyz"])
            )
            camera = extrinsic @ np.r_[world_xyz, 1.0]
            if camera[2] <= 0:
                continue
            pixel = intrinsic @ camera[:3]
            col, row = np.rint(pixel[:2] / pixel[2]).astype(int)
            if 0 <= col < view.width and 0 <= row < view.height:
                draw.ellipse(
                    (col - 5, row - 5, col + 5, row + 5), outline=color, width=2
                )
                draw.text((col + 6, row), arm.upper(), fill=color)
        return np.asarray(view)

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
        valid = np.isfinite(depth_arr) & (depth_arr > 0)
        depth_m = np.where(valid, depth_arr, np.nan).astype(np.float32)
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

    @staticmethod
    def _matrix(pose: Any) -> np.ndarray:
        return geometry.pose_matrix(pose)

    def _execute_arm_path(
        self, arm: Literal["left", "right"], position: np.ndarray, velocity: np.ndarray
    ) -> ToolResult:
        count = min(len(position), self._max_episode_steps - self.env_steps)
        if self.ended or count <= 0:
            return ToolResult(data={"error": "episode_ended"})
        before = self.env_steps
        for start in range(0, count, 64):
            self._check_cancelled()
            end = min(start + 64, count)
            self.env_steps += self.env.step_dense_arm(
                arm, position[start:end], velocity[start:end]
            )
            if self.ended:
                break
        return ToolResult(
            data={"status": "reached", "env_steps": self.env_steps - before}
        )

    def _pose_errors(self, goals: dict[str, np.ndarray]) -> tuple[dict[str, Any], bool]:
        errors = {}
        for name, desired in goals.items():
            actual = self._matrix(self.env.last_info["robot_state"][f"{name}_tcp_pose"])
            errors[name] = {
                "position_error_m": float(
                    np.linalg.norm(desired[:3, 3] - actual[:3, 3])
                ),
                "rotation_error_rad": float(
                    Rotation.from_matrix(desired[:3, :3] @ actual[:3, :3].T).magnitude()
                ),
            }
        reached = all(
            v["position_error_m"] < _POSITION_TOL_M
            and v["rotation_error_rad"] < _ROTATION_TOL_RAD
            for v in errors.values()
        )
        return errors, reached

    def _move_arm(
        self, arm: Literal["left", "right"], target: np.ndarray
    ) -> ToolResult:
        state = self.env.last_info["robot_state"]
        tcp = self._matrix(state[f"{arm}_tcp_pose"])
        eef = self._matrix(state[f"{arm}_eef_pose"])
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
        goals = {arm: target}
        start_steps = self.env_steps
        result = self._execute_arm_path(arm, position, velocity)
        if result.is_error:
            return result
        settling_steps = 0
        errors, reached = self._pose_errors(goals)
        while not reached and not self.ended and settling_steps < 30:
            count = min(10, self._max_episode_steps - self.env_steps)
            if count <= 0:
                break
            hold = np.repeat(position[-1:], count, axis=0)
            before = self.env_steps
            result = self._execute_arm_path(arm, hold, np.zeros_like(hold))
            if result.is_error:
                return result
            settling_steps += self.env_steps - before
            errors, reached = self._pose_errors(goals)
        arm_err = errors[arm]
        result.data.update(
            status="reached" if reached else "partial",
            arm=arm,
            env_steps=self.env_steps - start_steps,
            position_error_m=round(arm_err["position_error_m"], 4),
            rotation_error_rad=round(arm_err["rotation_error_rad"], 3),
            settling_steps=settling_steps,
        )
        if not reached:
            result.data["reason"] = "not_at_target"
        return result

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
        return self._move_arm(arm, self._matrix(target))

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
        waypoints = np.asarray(
            [initial + (target - initial) * frac for frac in np.linspace(0.1, 1.0, 10)]
        )[:remaining]
        result = self.env.chunk_step(waypoints, action_type="qpos")
        executed = int(result[4]["executed_actions"])
        self.env_steps += executed
        measured = self._call_measured_grippers()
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


class _Scene:
    """Keep the native planners across same-task resets in one process."""

    def __init__(self, assets: str, identity: dict[str, Any]) -> None:
        from components.sim.robotwin.env_server import make_env

        self.native = make_env(assets_path=assets, **identity)

    def close(self) -> None:
        from components.sim.robotwin.env_server import _teardown_env

        # Clearing a shared Vulkan cache can invalidate the next scene.
        _teardown_env(self.native, clear_cache=False)


@contextmanager
def open_episode(
    task: dict[str, Any],
    *,
    max_episode_steps: int = 10000,
    assets_path: str | None = None,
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
        return _Scene(assets, identity)

    key = (name, config, assets, max_episode_steps)
    with cache.use(key, create) if cache is not None else closing(create()) as scene:
        client = ArmClient(scene.native, env_runtime_contract(**identity))
        client.use_description(name, seed)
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
