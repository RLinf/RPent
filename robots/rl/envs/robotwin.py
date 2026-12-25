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

import gc
import os
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from robots.rl import geometry
from robots.rl.envs.robotwin_general import RobotwinFrame, robotwin_calibration
from robots.rl.perception import RecordedPerception
from rpent.tools import ToolResult
from rpent.utils.transforms import quaternion_wxyz

_POSITION_TOL_M = 0.004
_ROTATION_TOL_RAD = 0.02
_OPENING_TOL = 0.08
_ACTIVE_RENDER_QUALITY: str = "fast"


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid RoboTwin render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _install_curobo_single_planner_patch() -> None:
    """Configure RoboTwin's ``CuroboPlanner`` for shared-server or lean single-arm mode.

    - When ``RPENT_CUROBO_ENDPOINT`` is set, replaces ``CuroboPlanner`` with
      ``RemoteCuroboPlanner`` so workers hold zero CuRobo ``MotionGen`` instances
      and zero PyTorch CUDA context (bit-identical via per-GPU ``curobo_server``).
    - Otherwise, skips constructing & warming up unused ``motion_gen_batch`` to
      save ~1.5 GiB peak VRAM and ~15 s startup time per worker.
    """
    curobo_endpoint = os.environ.get("RPENT_CUROBO_ENDPOINT", "").strip()
    if curobo_endpoint:
        import contextlib
        import io
        import sys

        from robots.robotwin.curobo_client import RemoteCuroboPlanner

        # Upstream robotwin.envs.robot.planner imports curobo at module top-level,
        # which immediately initializes a ~2.4 GiB PyTorch CUDA context per worker.
        # Block curobo during planner import so workers remain 100% CUDA-free.
        block_curobo = "robotwin.envs.robot.planner" not in sys.modules
        sentinel = object()
        saved_curobo = sys.modules.get("curobo", sentinel)
        if block_curobo:
            sys.modules["curobo"] = None  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                import robotwin.envs.robot.planner as planner_mod
        except Exception:
            return
        finally:
            if block_curobo:
                if saved_curobo is sentinel:
                    sys.modules.pop("curobo", None)
                else:
                    sys.modules["curobo"] = saved_curobo  # type: ignore[assignment]

        if getattr(planner_mod, "CuroboPlanner", None) is not RemoteCuroboPlanner:
            planner_mod.CuroboPlanner = RemoteCuroboPlanner
        robot_mod = sys.modules.get("robotwin.envs.robot.robot")
        if (
            robot_mod is not None
            and getattr(robot_mod, "CuroboPlanner", None) is not RemoteCuroboPlanner
        ):
            robot_mod.CuroboPlanner = RemoteCuroboPlanner
        return

    try:
        import robotwin.envs.robot.planner as planner_mod
    except Exception:
        return

    cls = getattr(planner_mod, "CuroboPlanner", None)
    if cls is None or getattr(cls.__init__, "_rpent_no_batch", False):
        return

    def _lean_init(
        self,
        robot_origion_pose,
        active_joints_name,
        all_joints,
        robot_config=None,
    ):
        super(cls, self).__init__()
        planner_mod.ta.setup_logging("CRITICAL")
        planner_mod.logger.setup_logger(level="error", logger_name="'curobo")
        if robot_config is None:
            raise ValueError("[Planner.py]: CuroboPlanner robot_config is None!")
        self.robot_config = robot_config
        self.robot_origion_pose = robot_origion_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        self.frame_bias = self.robot_config["planner"]["frame_bias"]
        world_config = {
            "cuboid": {
                "table": {
                    "dims": [0.7, 2, 0.04],
                    "pose": [
                        self.robot_origion_pose.p[1],
                        0.0,
                        0.74 - self.robot_origion_pose.p[2],
                        1,
                        0,
                        0,
                        0.0,
                    ],
                },
            }
        }
        motion_gen_config = planner_mod.MotionGenConfig.load_from_robot_config(
            self.robot_config,
            world_config,
            interpolation_dt=1 / 250,
            num_trajopt_seeds=1,
        )
        self.motion_gen = planner_mod.MotionGen(motion_gen_config)
        self.motion_gen.warmup()
        self.motion_gen_batch = None

    _lean_init._rpent_no_batch = True  # type: ignore[attr-defined]
    cls.__init__ = _lean_init

    # Also ensure local CuroboPlanner.plan_path resets ik_solver.solver's MPPI seed
    # alongside motion_gen.reset(reset_seed=True) so local and shared CuRobo server
    # are 100% bit-identical and invariant to episode reuse / worker interleaving.
    orig_plan_path = getattr(cls, "plan_path", None)
    if orig_plan_path is not None and not getattr(
        orig_plan_path, "_rpent_det_seed", False
    ):

        def _det_plan_path(
            self,
            curr_joint_pos,
            target_gripper_pose,
            constraint_pose=None,
            arms_tag=None,
        ):
            mg = getattr(self, "motion_gen", None)
            if (
                mg is not None
                and hasattr(mg, "ik_solver")
                and hasattr(mg.ik_solver, "solver")
            ):
                mg.ik_solver.solver.reset_seed()
            return orig_plan_path(
                self,
                curr_joint_pos,
                target_gripper_pose,
                constraint_pose=constraint_pose,
                arms_tag=arms_tag,
            )

        _det_plan_path._rpent_det_seed = True  # type: ignore[attr-defined]
        cls.plan_path = _det_plan_path


def _install_render_quality_scene_patch() -> None:
    """Install an idempotent ``Base_Task.setup_scene`` hook honoring ``_ACTIVE_RENDER_QUALITY``.

    In ``fast`` mode:
      - Caps SAPIEN material/texture pools at 4096 instead of 50000.
      - Switches camera shader dir from ``"rt"`` (32-SPP + OIDN) to ``"default"``
        rasterization BEFORE ``load_camera()`` runs.
      - Deliberately keeps ``Color`` at its default float32 format (never
        ``r8g8b8a8unorm``) to avoid SAPIEN linear/sRGB mismatch.
    """
    try:
        import sapien
        from robotwin.envs._base_task import Base_Task
    except Exception:
        return
    if getattr(Base_Task.setup_scene, "_rpent_quality_hook", False):
        return
    orig_setup_scene = Base_Task.setup_scene

    def _patched_setup_scene(self, **kwargs):
        if _ACTIVE_RENDER_QUALITY != "fast":
            return orig_setup_scene(self, **kwargs)
        orig_set_global = sapien.render.set_global_config

        def _capped_set_global(*args, **gkwargs):
            gkwargs["max_num_materials"] = min(
                int(gkwargs.get("max_num_materials", 4096)), 4096
            )
            gkwargs["max_num_textures"] = min(
                int(gkwargs.get("max_num_textures", 4096)), 4096
            )
            return orig_set_global(*args, **gkwargs)

        sapien.render.set_global_config = _capped_set_global
        try:
            res = orig_setup_scene(self, **kwargs)
        finally:
            sapien.render.set_global_config = orig_set_global
        # Switch shader BEFORE load_camera() constructs cameras.
        # Keep default float32 Color format (do NOT force r8g8b8a8unorm).
        sapien.render.set_camera_shader_dir("default")
        return res

    _patched_setup_scene._rpent_quality_hook = True  # type: ignore[attr-defined]
    Base_Task.setup_scene = _patched_setup_scene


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


def release_unused_batch_planners(env: Any) -> None:
    """Drop unused batch cuRobo planners to keep GPU memory tight."""
    import sys

    sub_env = env._sub_env(0)
    with sub_env.lock:
        robot = getattr(sub_env.task, "robot", None)
        if robot is not None:
            for arm in ("left", "right"):
                planner = getattr(robot, f"{arm}_planner", None)
                if planner is not None:
                    planner.motion_gen_batch = None
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_initialized():
            cuda.empty_cache()


class LocalRoboTwinEnv:
    """In-process RoboTwin host exposing the same interface as RoboTwinEnvClient.

    Runs directly inside a warm GPU worker process (zero extra env_server IPC hop).
    """

    def __init__(
        self,
        *,
        task_name: str,
        task_config: str,
        seed: int,
        assets_path: str,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
        render_quality: str | None = None,
    ) -> None:
        global _ACTIVE_RENDER_QUALITY
        from components.sim.robotwin.env_server import make_env

        self._render_quality = _resolve_render_quality(render_quality)
        _ACTIVE_RENDER_QUALITY = self._render_quality
        _install_curobo_single_planner_patch()
        _install_render_quality_scene_patch()

        self._env = make_env(
            task_name=task_name,
            task_config=task_config,
            seed=seed,
            assets_path=assets_path,
            max_episode_steps=max_episode_steps,
        )
        self._env._render_quality = self._render_quality
        self._task_name = task_name
        self._task_config = task_config
        self._seed = int(seed)
        self._max_episode_steps = int(max_episode_steps)
        self._record_artifacts = bool(record_artifacts)
        release_unused_batch_planners(self._env)
        self.reset_episode(
            seed=self._seed,
            max_episode_steps=self._max_episode_steps,
            record_artifacts=self._record_artifacts,
        )

    def reset_episode(
        self,
        *,
        seed: int,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        """Reset this same-task RoboTwin host to ``seed``, reusing its CuRobo planners."""
        global _ACTIVE_RENDER_QUALITY
        from components.sim.robotwin.env_server import _evaluation_language

        _ACTIVE_RENDER_QUALITY = self._render_quality
        self._seed = int(seed)
        self._max_episode_steps = int(max_episode_steps)
        self._record_artifacts = bool(record_artifacts)
        if hasattr(self._env, "cfg") and self._env.cfg is not None:
            self._env.cfg.max_episode_steps = self._max_episode_steps
        _, info = self._env.reset(
            env_idx=[0],
            env_seeds=[self._seed],
            render_obs=self._record_artifacts,
            render_quality=self._render_quality,
        )
        release_unused_batch_planners(self._env)
        actual = info["episode_status"]["actual_seed"]
        if actual != self._seed:
            raise RuntimeError(
                f"RoboTwin exact seed mismatch: requested {self._seed}, got {actual}"
            )
        from robots.robotwin.instructions import resolve_robotwin_full_description

        task_info: dict[str, Any] = {}
        try:
            sub_env = self._env._sub_env(0)
            with sub_env.lock:
                get_info = getattr(sub_env.task, "get_info", None)
                if callable(get_info):
                    raw_info = get_info()
                    if isinstance(raw_info, dict):
                        task_info = dict(raw_info)
        except Exception:
            task_info = {}
        try:
            resolved_lang = resolve_robotwin_full_description(
                self._task_name, task_info=task_info, seed=self._seed
            )
        except Exception:
            resolved_lang = _evaluation_language(
                self._task_config, self._task_name, self._seed
            )
        if resolved_lang:
            self._env.set_task_language(resolved_lang, env_id=0)
        self.last_info: dict[str, Any] = info
        self.terminated = bool(info["episode_status"]["eval_success"])
        self.truncated = False

    def get_task_language(self) -> str:
        return self._env.get_task_language(env_id=0)

    def render_cameras(
        self, camera_names: tuple[str, ...], *, depth: bool = False
    ) -> dict[str, tuple[Any, dict[str, Any]]]:
        return self._env.render_cameras(camera_names, depth=depth, env_id=0)

    def render_camera(self, camera_name: str, *, depth: bool = False) -> Any:
        return self._env.render_camera(camera_name, depth=depth, env_id=0)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        return self._env.get_camera_meta(camera_name, env_id=0)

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
        return self._env.plan_arm_path(0, arm, cmd_pose)

    def step_dense_arm(
        self, arm: Literal["left", "right"], position: np.ndarray, velocity: np.ndarray
    ) -> int:
        info = self._env.step_dense_arm(arm, position, velocity, env_id=0)
        status = info["episode_status"]
        self.terminated = bool(status["eval_success"])
        limit = status["step_lim"]
        self.truncated = limit is not None and status["take_action_cnt"] >= limit
        self.last_info = info
        return int(info["executed_actions"])

    def chunk_step(
        self, actions: np.ndarray, *, action_type: Literal["qpos", "ee"] = "qpos"
    ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        obs_list, rew, term, trunc, info_list = self._env.chunk_step(
            np.asarray(actions, dtype=np.float64),
            action_type=action_type,
            render_obs=self._record_artifacts,
        )
        info = info_list[0]
        status = info["episode_status"]
        self.terminated = bool(status["eval_success"])
        limit = status["step_lim"]
        self.truncated = limit is not None and status["take_action_cnt"] >= limit
        self.last_info = info
        return (
            obs_list[0],
            np.asarray(rew)[0],
            bool(np.any(term[0])),
            bool(np.any(trunc[0])),
            info,
        )

    def close(self) -> None:
        # Keep SAPIEN Vulkan cache warm across episodes in persistent workers
        # (clear_cache=True tears down shared Vulkan state and can segfault on reuse).
        offload = getattr(self._env, "offload", None)
        if callable(offload):
            offload(clear_cache=False)
        elif callable(getattr(self._env, "close", None)):
            self._env.close(clear_cache=False)


class RoboTwinRLPrimitives(RecordedPerception):
    """Dual-arm Aloha general-frame control and RGB-D perception."""

    cameras = ("head", "left_wrist", "right_wrist")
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
        render_all = getattr(self.env, "render_cameras", None)
        if callable(render_all):
            batch = render_all(self.cameras, depth=True)
            return {
                camera: self._format_robotwin_capture(rgb, depth, meta)
                for camera, ((rgb, depth), meta) in batch.items()
            }
        return super().capture_all()

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        rgb, depth = self.env.render_camera(camera, depth=True)
        meta = self.env.get_camera_meta(camera)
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
            *quaternion_wxyz(Rotation.from_matrix(desired[:3, :3])),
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
