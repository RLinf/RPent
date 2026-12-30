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

"""RoboDojo dual-arm ARX-X5 general-frame RL adapter."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np

from components.sim.robodojo import env_server
from components.sim.robodojo.access import CAMERAS, public_episode_budget
from components.sim.robodojo.tasks import validate_task
from components.tools.rollout.actions import DualArmBatch
from components.tools.rollout.adapter import BaseRobotAdapter
from components.tools.rollout.servo import rpy_of
from components.tools.rollout.toolkit import (
    RolloutToolkit,
    bind_episode,
    resolve_render_quality,
)
from robots.robodojo import robot_spec
from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.primitives import RoboDojoPrimitives as NativePrimitives
from rpent.components.env.isaac import require_isaac_eula
from rpent.components.env.scene import SceneCache, check_step_limit
from rpent.spatial.calibration import Coordinates, pose_matrix
from rpent.spatial.orientation import (
    rotmat_to_rotvec,
    rotmat_to_wxyz,
    rpy_to_rotmat,
)
from rpent.spatial.projection import valid_depth
from rpent.tools import ToolResult
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcClient, make_rpc_client, wait_for_ready


class RoboDojoPrimitives(BaseRobotAdapter):
    """Episode adapter using RoboDojo's native planner, acknowledged actions, and RGB-D."""

    action_batch = DualArmBatch
    merge_action_result_fields = True
    cameras = CAMERAS
    _SETTLE_MAX_STEPS = 20
    _SETTLE_CHUNK_STEPS = 5
    _POSITION_TOL_M = 0.005
    _ROTATION_TOL_RAD = 0.05

    def __init__(self, *, calibration: dict, jaw_reader, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.native = NativePrimitives(
            env=self.env, check_cancelled=self._check_cancelled
        )
        self.calibration = calibration
        self._jaw_reader = jaw_reader
        self.coordinates = Coordinates.from_control(self.calibration)
        self._last_robot_state: dict[str, Any] | None = None
        self._cached_status: dict[str, Any] | None = None

    def _ingest_status(self, status: Mapping[str, Any]) -> None:
        self._cached_status = dict(status)
        self.env_steps = int(status["step"])
        self._success |= bool(status.get("success", False))

    def _check_execution(self, result: ToolResult) -> bool:
        status = result.data.get("episode_status")
        if status is not None:
            self._ingest_status(status)
        if result.data.get("stop_reason") == "cancelled":
            raise ToolCancelled(result.data.get("error", "cancelled"))
        if result.data.get("stop_reason") in {
            "execution_unknown",
            "synchronization_lost",
            "runtime_failure",
        } or result.data.get("feedback_error"):
            self.record_failure(
                {"execution_uncertain": result.execution_uncertain, **result.data}
            )
            result.data["status"] = "error"
            return False
        return True

    def _pose(self, arm: str, motion: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        native = pose_matrix(motion[f"{arm}_eef_pose"])
        cal = self.calibration["tools"][arm]
        offset = np.asarray(cal["offset_in_native_m"])
        rotation = np.asarray(cal["rotation_to_native"])
        xyz = native[:3, 3] + native[:3, :3] @ offset
        axes = native[:3, :3] @ rotation
        return self.coordinates.points(xyz), self.coordinates.orientation(axes)

    def _native_call(self, operation, *args, executes_action: bool = False, **kwargs):
        if self.infrastructure_error is not None:
            raise RuntimeError("native environment unavailable; attempt has ended")
        try:
            return operation(*args, **kwargs)
        except ToolCancelled:
            raise
        except Exception as error:
            self._record_infrastructure_error(
                error, execution_uncertain=executes_action
            )
            raise

    def _get_status(self, *, refresh: bool = False) -> dict[str, Any]:
        if refresh or self._cached_status is None:
            status = self._native_call(self.env.get_status)
            self._ingest_status(status)
        return self._cached_status or {"step": self.env_steps, "success": self._success}

    def native_success(self) -> bool:
        if self.infrastructure_error is not None:
            return self._success
        self._get_status()
        return self._success

    def progress(self) -> float:
        if self.infrastructure_error is not None:
            return 0.0
        if self.native_success():
            return 1.0
        score = float(self._native_call(self.env.get_score))
        return float(np.clip(score / 100.0, 0.0, 1.0)) if np.isfinite(score) else 0.0

    @property
    def ended(self) -> bool:
        return (
            self.infrastructure_error is not None
            or self.native_success()
            or self.env.episode_ended
            or self.env_steps >= self._max_episode_steps
        )

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        success = self.native_success()
        return {
            "terminated": success,
            "truncated": not success
            and self.infrastructure_error is None
            and self.ended,
        }

    def jaw_mm(self) -> dict[str, float]:
        return self._native_call(self._jaw_reader)

    def robot_state(self) -> dict[str, Any]:
        if self.infrastructure_error is not None:
            return {**(self._last_robot_state or {}), "state_stale": True}
        status = self._get_status(refresh=self._cached_status is None)
        self.env_steps = int(status["step"])
        motion = self._native_call(self.env.get_motion_state)
        budget = public_episode_budget(status)
        result: dict[str, Any] = {
            "env_steps": self.env_steps,
            "step_limit": budget["step_limit"],
            "remaining_steps": budget["remaining_steps"],
        }
        for arm in ("left", "right"):
            xyz, rotation = self._pose(arm, motion)
            result[arm] = {
                "pose": {
                    "xyz": [round(float(v), 4) for v in xyz],
                    "orientation_rpy": rpy_of(rotation),
                },
                "opening": round(float(motion[f"{arm}_gripper"]), 3),
            }
        self._last_robot_state = result
        return result

    def capture_all(self) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        vision = self._native_call(self.env.get_obs)["vision"]
        return {
            camera: self._extract_capture(vision[camera]) for camera in self.cameras
        }

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return self._extract_capture(
            self._native_call(self.env.get_obs)["vision"][camera]
        )

    def _extract_capture(
        self, frame: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        depth = frame.get("distance_to_image_plane")
        if depth is None:
            depth = frame.get("depth")
        if depth is None:
            depth_m: np.ndarray | None = None
        else:
            depth_arr = np.asarray(depth, dtype=np.float32)
            if depth_arr.ndim == 3:
                depth_arr = depth_arr[..., 0]
            depth_m = np.where(valid_depth(depth_arr), depth_arr, np.float32(np.nan))
        return (
            np.asarray(frame["color"]),
            depth_m,
            {
                "intrinsic_matrix": np.asarray(frame["intrinsic_matrix"]).tolist(),
                "camera_to_world": np.asarray(frame["extrinsic_matrix"]).tolist(),
                "camera_axes": "opengl",
                "raw_point_map_frame": "sim_world",
                "raw_point_map_unit": "m",
                "coordinates": self.coordinates.metadata(),
                "env_steps": self.env_steps,
            },
        )

    def move_to(
        self,
        arm: Literal["left", "right"],
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Move one grasp TCP to absolute xyz in metres and fixed-axis XYZ RPY in radians."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        start_steps = self.env_steps
        motion = self._native_call(self.env.get_motion_state)
        current_xyz, current_rotation = self._pose(arm, motion)
        target = current_xyz if xyz is None else np.asarray(xyz, dtype=float)
        rotation = (
            current_rotation
            if orientation_rpy is None
            else rpy_to_rotmat(orientation_rpy)
        )
        translation = np.linalg.norm(target - current_xyz)
        rotation_change = float(
            np.linalg.norm(rotmat_to_rotvec(rotation @ current_rotation.T))
        )
        substeps = 10 if translation <= 0.03 and rotation_change <= 0.1 else 25
        native_rotation = self.coordinates.world_orientation(rotation)
        world_tcp_xyz = self.coordinates.world_position(target)
        cal = self.calibration["tools"][arm]
        native_rotation = native_rotation @ np.asarray(cal["rotation_to_native"]).T
        native_xyz = world_tcp_xyz - native_rotation @ np.asarray(
            cal["offset_in_native_m"]
        )
        target_quat = rotmat_to_wxyz(native_rotation).tolist()

        result = self._native_call(
            self.native.move_to,
            executes_action=True,
            arm=arm,
            xyz=native_xyz.tolist(),
            quat=target_quat,
            substeps=substeps,
        )
        result.data.pop("final_eef_xyz", None)
        result.data.pop("final_dist_m", None)
        if not self._check_execution(result) or not result.data.get("success"):
            reason = (
                "feedback_error"
                if result.data.get("feedback_error")
                else result.data.get("stop_reason", "motion_failed")
            )
            result.data.update(
                arm=arm,
                status="partial" if reason == "plan_failed" else "error",
                reason=reason,
                env_steps=self.env_steps - start_steps,
            )
            return result
        # Hold the final command while PhysX settles. Stop on any unacknowledged step.
        motion = self._native_call(self.env.get_motion_state)
        held = motion.get("targets", {}).get(f"{arm}_arm_joint_state")
        settling_steps = 0
        while True:
            measured_xyz, measured_rotation = self._pose(arm, motion)
            distance = float(np.linalg.norm(measured_xyz - target))
            angle = float(
                np.linalg.norm(rotmat_to_rotvec(rotation @ measured_rotation.T))
            )
            reached = (
                distance <= self._POSITION_TOL_M and angle <= self._ROTATION_TOL_RAD
            )
            chunk = min(
                self._SETTLE_CHUNK_STEPS,
                self._SETTLE_MAX_STEPS - settling_steps,
                self._max_episode_steps - self.env_steps,
            )
            if reached or held is None or chunk <= 0 or self.ended:
                break
            before = self.env_steps
            updates = [{"arm": arm, "arm_qpos": list(held)} for _ in range(chunk)]
            data = self._native_call(
                self.native.execute_updates, updates, executes_action=True
            )
            receipt = ToolResult(
                data=data, execution_uncertain=data.get("execution_uncertain") is True
            )
            if not self._check_execution(receipt) or receipt.data.get("error"):
                receipt.data.update(
                    arm=arm, status="error", env_steps=self.env_steps - start_steps
                )
                return receipt
            motion = self._native_call(self.env.get_motion_state)
            if self.env_steps <= before:
                held = None
            settling_steps += max(0, self.env_steps - before)

        status = (
            "error" if result.data.get("error") else "reached" if reached else "partial"
        )
        return ToolResult(
            data={
                "arm": arm,
                "position_error_m": round(distance, 4),
                "rotation_error_rad": round(angle, 3),
                "settling_steps": settling_steps,
                "env_steps": max(0, self.env_steps - start_steps),
                "status": status,
                **(
                    {"error": result.data["error"]}
                    if result.data.get("error") is not None
                    else {}
                ),
                **(
                    {"reason": self.ended_reason() if self.ended else "not_at_target"}
                    if status == "partial"
                    else {}
                ),
            }
        )

    def set_gripper(
        self,
        arm: Literal["left", "right"],
        opening: float,
    ) -> ToolResult:
        """Set the selected gripper opening, 0 closed to 1 open, retaining both arm targets."""
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        start_steps = self.env_steps
        result = self._native_call(
            self.native.set_gripper, executes_action=True, arm=arm, val=opening
        )
        if not self._check_execution(result):
            result.data.setdefault("arm", arm)
            return result
        measured = float(self._native_call(self.env.get_motion_state)[f"{arm}_gripper"])
        result.data.update(
            arm=arm,
            opening=round(measured, 3),
            opening_error=round(float(opening - measured), 3),
            env_steps=max(0, self.env_steps - start_steps),
        )
        if result.data.get("error"):
            result.data["status"] = "error"
        elif not result.data.get("completed", True):
            result.data.update(
                status="partial",
                reason=self.ended_reason()
                if self.ended
                else result.data.get("stop_reason", "incomplete"),
            )
        elif abs(measured - opening) <= 0.05:
            result.data["status"] = "reached"
        else:
            result.data.update(
                status="partial",
                reason=self.ended_reason() if self.ended else "opening_differs",
            )
        if (
            opening == 0
            and result.data.get("completed", True)
            and result.data.get("stop_reason") == "completed"
            and result.data["status"] != "error"
        ):
            result.data["grasp_status"] = "unverified"
        return result


def _spawn_r1_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon, RpcClient]:
    """Spawn one R1 Isaac Sim env server inheriting the service's visible devices."""
    host, port = "127.0.0.1", pick_free_port()
    overrides = robot_spec._runtime_overrides(args)
    daemon = ProcessDaemon(
        name="robodojo_env_server",
        cmd=[
            sys.executable,
            "-u",
            "-m",
            "robots.robodojo.rollout_env",
            "--task",
            args.task,
            "--layout",
            str(args.layout),
            "--seed",
            str(getattr(args, "seed", 0)),
            "--env-cfg-type",
            args.env_cfg_type,
            "--num-envs",
            "1",
            "--max-episode-steps",
            str(args.max_episode_steps),
            "--host",
            host,
            "--port",
            str(port),
            "--save-dir",
            str(output_dir),
            "--headless",
            "--enable_cameras",
            "--transport",
            "http",
            "--parent-watch",
        ]
        + (["--random"] if getattr(args, "random", False) else []),
        env_overrides=overrides,
        log_path=str(Path(output_dir) / "robodojo_env_server.log"),
    )
    daemon.start()
    try:
        rpc = make_rpc_client(f"http://{host}:{port}")
    except BaseException:
        daemon.stop()
        raise
    return daemon, rpc


class EpisodeScene:
    """Keep one Isaac process alive across resets of the same R1 task."""

    def __init__(self, args: argparse.Namespace):
        # Inherit the service's visible devices. The child uses local device 0.
        args.xpolicylab_root = None
        with ExitStack() as stack:
            directory = stack.enter_context(
                TemporaryDirectory(prefix="rpent-robodojo-")
            )
            daemon, self.rpc = _spawn_r1_env_server(args, Path(directory))
            stack.callback(daemon.stop)
            stack.callback(self.rpc.close)
            try:
                wait_for_ready(self.rpc, daemon=daemon, timeout_s=900)
            except (RuntimeError, TimeoutError):
                # Keep the startup error on the server before the temporary log disappears.
                if daemon and daemon.log_path:
                    with suppress(OSError), open(daemon.log_path, "rb") as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
                        get_logger(__name__).error(
                            "RoboDojo startup failed: %s",
                            log.read(4096).decode(errors="replace"),
                        )
                raise
            self._resources = stack.pop_all()

    def close(self) -> None:
        self._resources.close()


@contextmanager
def open_episode(
    task: Mapping[str, Any],
    *,
    max_episode_steps: int = 700,
    cache: SceneCache | None = None,
    render_quality: str | None = None,
    **options: Any,
) -> Iterator[RolloutToolkit]:
    """Use the same scene, planner and execution receipts as the RoboDojo CLI."""
    check_step_limit(max_episode_steps)
    resolve_render_quality(render_quality)

    name = task.get("task_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Expected a RoboDojo task_name")
    args = env_server.build_parser().parse_args([])
    args.mode = "r1"
    args.task = name
    args.layout = task.get("layout", 0)
    args.seed = task.get("seed", 0)
    args.env_cfg_type = task.get("env_cfg_type", "arx_x5")
    args.random = task.get("random", False)
    if (
        any(type(i) is not int or i < 0 for i in (args.layout, args.seed))
        or args.seed >= 2**32
        or type(args.random) is not bool
        or args.env_cfg_type not in ("arx_x5", "aloha")
    ):
        raise ValueError("Invalid RoboDojo layout, seed, random or env_cfg_type")
    from robodojo_runtime import source_root

    args.source_root = str(source_root())
    if problem := validate_task(name, args.source_root):
        raise ValueError(problem)
    require_isaac_eula()
    args.max_episode_steps = max_episode_steps
    key = (name, args.env_cfg_type, args.random, max_episode_steps)

    def reset(scene: EpisodeScene) -> None:
        scene.rpc.call("env.select_trial", args=(args.layout, args.seed), timeout_s=120)

    with (
        cache.use(key, lambda: EpisodeScene(args), reset=reset)
        if cache is not None
        else closing(EpisodeScene(args))
    ) as scene:
        rpc = scene.rpc
        env = RoboDojoEnvClient(
            rpc,
            expected_meta=env_server.build_meta(args),
            record_vpp2_history=False,
        )
        calibration = rpc.call("env.calibrate", timeout_s=120)
        with bind_episode(
            RoboDojoPrimitives,
            env,
            Path(__file__).parent / "prompts" / "rollout.md",
            init_state_id=args.layout,
            max_episode_steps=max_episode_steps,
            cache=cache,
            adapter_options={
                "calibration": calibration,
                "jaw_reader": lambda: rpc.call("env.measure_jaws"),
            },
            **options,
        ) as kit:
            yield kit
