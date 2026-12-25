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

"""PEAR single-slot Isaac Sim 5.1 / RoboDojo runtime for RL workers."""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from components.sim.robodojo.agent_support import (
    _arm_target,
    _gripper_value,
    _motion_robot,
    _motion_state,
    _obs_dict,
    _plan_arm_path,
)
from components.sim.robodojo.rlinf_env import (
    _bind_sorting_demo,
    _infer_action_type,
    _policy_action,
    _read_robodojo_progress_score,
)
from robots.rl.pool.isaac_pear import (
    PEAR_DENOISER_KIT_FLAGS,
    PEAR_ISAAC_KIT_FLAGS,
    configure_cuda_visible_devices,
    launch_isaac_app,
    resolve_isaac_cache_root,
)
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

_COMMON_KIT_FLAGS = (
    "--enable isaacsim.replicator.behavior",
    "--enable isaacsim.sensors.camera",
    *PEAR_ISAAC_KIT_FLAGS,
    "--/physics/cudaDevice=0",
    "--/physics/numThreads=2",
    "--/persistent/physics/numThreads=2",
    # RoboDojo uses CPU PhysX with use_fabric=False while IsaacLab's headless
    # rendering .kit disables updateToUsd and enables FabricSceneDelegate.
    # Re-enable USD sync so Hydra/RTX renders live arm, gripper, and object motion.
    "--/physics/updateToUsd=true",
    "--/app/useFabricSceneDelegate=false",
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
)
# Balanced RTX preset: preserves DLAA/denoiser & translucency while cutting VRAM.
_FAST_KIT_FLAGS = (
    "--/rtx/ambientOcclusion/enabled=false",
    "--/rtx/reflections/enabled=false",
    "--/rtx-transient/resourcemanager/memoryBudget=0.04",
    "--/rtx/hydra/materialSyncLoads=true",
)
_FAST_CAMERA_RESOLUTION = [512, 384]
# Multiple render passes after suppressed trajectory stepping flush DLAA/TAA
# temporal history cleanly on moving wrist cameras (~17 ms/pass).
_RENDER_FLUSH_FRAMES = 3


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid RoboDojo render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _find_headless_rendering_kit() -> str | None:
    """Locate ``isaaclab.python.headless.rendering.kit`` across editable or wheel installs."""
    try:
        import isaaclab

        pkg = Path(isaaclab.__file__).resolve()
        for parent in (pkg.parent, *pkg.parents[:5]):
            cand = parent / "apps" / "isaaclab.python.headless.rendering.kit"
            if cand.is_file():
                return str(cand)
    except Exception:
        pass
    return None


def _ensure_curobo_configs(assets_path: str) -> None:
    """Expand ``curobo_tmp.yml`` -> ``curobo.yml`` without importing curobo or rlinf."""
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot_dir in sorted(robots_dir.iterdir()):
        if not robot_dir.is_dir():
            continue
        cfg = robot_dir / "curobo.yml"
        if cfg.is_file():
            try:
                text = cfg.read_text()
                if "${ASSETS_PATH}" not in text and assets_path in text:
                    continue
            except OSError:
                pass
        tpl = robot_dir / "curobo_tmp.yml"
        if not tpl.is_file():
            continue
        content = tpl.read_text().replace("${ASSETS_PATH}", str(assets_path))
        tmp = cfg.with_name(f".{cfg.name}.{os.getpid()}.tmp")
        tmp.write_text(content)
        try:
            os.replace(tmp, cfg)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


_CUROBO_IK_SOLVER_CACHE: dict[tuple[str, float, tuple[str, ...]], Any] = {}
_CUROBO_IK_ONLY_INSTALLED = False

# PEAR MotionController constants (pear/envs/robodojo/controller.py).
_PEAR_STEP_M = 0.02
_PEAR_STEP_RAD = math.radians(10.0)
_PEAR_JOINT_STEP_RAD = 0.3
_PEAR_POS_TOL_M = 0.003
_PEAR_ROT_TOL_RAD = 0.02
_PEAR_GRIP_TOL_M = 0.0025
_PEAR_GRIP_STILL_M = 3e-4
_PEAR_GRIP_STILL_STEP_N = 3
_PEAR_PROGRESS_M = 0.001
_PEAR_PROGRESS_RAD = 0.005
_PEAR_STALL_STEP_N = 6
_PEAR_MAX_ACTION_STEP_N = 100
_PEAR_MAX_GRIP_STEP_N = 25
_PEAR_IK_JUMP_RAD = 1.0
_PEAR_IK_SEED_N = 32
_PEAR_ELBOW_INDEX = 2
_PEAR_ELBOW_OFFSET_RAD = math.atan2(0.056, 0.245)
_PEAR_ELBOW_RANGE_RAD = (-_PEAR_ELBOW_OFFSET_RAD, math.pi - _PEAR_ELBOW_OFFSET_RAD)


def _install_ik_only_curobo_patch() -> None:
    """Patch RoboDojo's ``CuroboPlanner`` to build & cache ONLY ``InverseKinematics``.

    Upstream ``CuroboPlanner.__init__`` constructs and warms up unused ``MotionPlanner(1)``
    and ``BatchMotionPlanner(BATCH_NUM)`` (~3.5 GiB VRAM + ~20 s per scene). PEAR's
    waypoint-IK ``MotionController`` needs only ``InverseKinematics`` (32 seeds).
    """
    global _CUROBO_IK_ONLY_INSTALLED
    if _CUROBO_IK_ONLY_INSTALLED:
        return
    import yaml
    from curobo.inverse_kinematics import InverseKinematics
    from curobo.types import DeviceCfg, ToolPoseCriteria
    from env.planner_manager import curobo_planner as cp_mod

    def _ik_only_init(
        self: Any,
        robot_origin_pose: Any,
        active_joints_name: Any,
        all_joints: Any,
        dt: Any = None,
        yml_path: str | None = None,
        table_height: float = 0.74,
    ) -> None:
        if yml_path is None:
            raise ValueError("[Planner.py]: CuroboPlanner yml_path is None!")
        self.yml_path = yml_path
        self.dt = dt
        self.robot_origin_pose = robot_origin_pose
        self.active_joints_name = list(active_joints_name)
        self.all_joints = list(all_joints)
        with open(self.yml_path) as fh:
            yml_data = yaml.safe_load(fh)
        self.frame_bias = yml_data["planner"]["frame_bias"]
        self.robot_cfg, self.scene_model = self._build_robot_and_scene_cfg(
            yml_data, table_height
        )
        cspace_cfg = self.robot_cfg["robot_cfg"]["kinematics"].get("cspace", {})
        self.cspace_joint_names = list(
            cspace_cfg.get("joint_names", list(self.active_joints_name))
        )
        retract_cfg = cspace_cfg.get("default_joint_position", None)
        self.cspace_retract_config = (
            np.zeros(len(self.cspace_joint_names), dtype=np.float32)
            if retract_cfg is None
            else np.asarray(retract_cfg, dtype=np.float32).reshape(-1)
        )
        self._active_to_cspace_idx = [
            self.cspace_joint_names.index(j) for j in self.active_joints_name
        ]
        self.device_cfg = DeviceCfg()
        self.use_cuda_graph = True
        self.use_graph_planner = False
        self.motion_planner = None
        self.motion_planner_batch = None
        self._batch_pad_templates = None

        cache_key = (
            str(Path(self.yml_path).resolve()),
            round(float(table_height), 4),
            tuple(self.active_joints_name),
        )
        if cache_key not in _CUROBO_IK_SOLVER_CACHE:
            _CUROBO_IK_SOLVER_CACHE[cache_key] = InverseKinematics(self._build_ik_cfg())
        self.ik_solver = _CUROBO_IK_SOLVER_CACHE[cache_key]
        ik_names = list(self.ik_solver.joint_names)
        if ik_names != self.cspace_joint_names:
            new_retract = np.zeros(len(ik_names), dtype=np.float32)
            for idx, name in enumerate(ik_names):
                if name in self.cspace_joint_names:
                    new_retract[idx] = self.cspace_retract_config[
                        self.cspace_joint_names.index(name)
                    ]
            self.cspace_joint_names = ik_names
            self.cspace_retract_config = new_retract
            self._active_to_cspace_idx = [
                ik_names.index(n) for n in self.active_joints_name
            ]
        self.tool_frames = list(self.ik_solver.tool_frames)
        if not self.tool_frames:
            raise ValueError("No tool_frames found in curobo robot configuration.")
        self.ee_link = self.tool_frames[0]
        self._default_tool_pose_criteria = {
            f: ToolPoseCriteria(device_cfg=self.device_cfg) for f in self.tool_frames
        }

    cp_mod.CuroboPlanner.__init__ = _ik_only_init
    cp_mod.CuroboPlanner.destroy = lambda self: None
    _CUROBO_IK_ONLY_INSTALLED = True


def _quat_normalize_wxyz(q: Any) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("quaternion must be finite and nonzero")
    arr = arr / norm
    return -arr if arr[0] < 0 else arr


def _quat_to_mat_wxyz(q: Any) -> np.ndarray:
    w, x, y, z = _quat_normalize_wxyz(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_angle_wxyz(a: Any, b: Any) -> float:
    dot = abs(float(np.dot(_quat_normalize_wxyz(a), _quat_normalize_wxyz(b))))
    return 2.0 * math.acos(min(1.0, dot))


def _slerp_wxyz(a: Any, b: Any, t: float) -> np.ndarray:
    qa, qb = _quat_normalize_wxyz(a), _quat_normalize_wxyz(b)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        return _quat_normalize_wxyz(qa + t * (qb - qa))
    theta = math.acos(min(1.0, dot))
    return _quat_normalize_wxyz(
        (math.sin((1.0 - t) * theta) * qa + math.sin(t * theta) * qb) / math.sin(theta)
    )


def _release_batch_planners(env: Any) -> None:
    """Release unused ``BatchMotionPlanner`` (~1.7 GiB VRAM) after scene creation."""
    robot_mgr = getattr(env, "robot_manager", None)
    planners = getattr(robot_mgr, "planner", None)
    if isinstance(planners, dict):
        for planner in planners.values():
            if hasattr(planner, "motion_planner_batch"):
                planner.motion_planner_batch = None
            if hasattr(planner, "_batch_pad_templates"):
                planner._batch_pad_templates = None
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _safe_copy_keep_callable(obj: Any) -> Any:
    """Deep-copy nested containers/arrays while preserving callables (matches RoboDojo)."""
    if callable(obj):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, dict):
        return {k: _safe_copy_keep_callable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_copy_keep_callable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_safe_copy_keep_callable(v) for v in obj)
    try:
        return deepcopy(obj)
    except Exception:
        return obj


_REWARD_MANAGER_PER_SLOT_ATTRS = (
    "check_list",
    "final_check_list",
    "query_list",
    "trigger_check_list",
    "trigger_query_list",
    "score_list",
    "score_achieved",
    "score_completed_count",
    "score_meta",
    "score_trigger_meta",
    "final_score_list",
    "final_score_achieved",
    "final_score_completed_count",
    "final_score_meta",
)
_FUNC_PARSER_PER_SLOT_ATTRS = (
    "pre_state",
    "robot_origin_endpose",
    "joint_ratio_transition_state",
)


def _snapshot_reward_manager_slots(
    env: Any, slot_ids: list[int]
) -> dict[int, dict[str, Any]]:
    """Snapshot per-slot mutable state of RoboDojo's ``RewardManager`` & ``Func_Parser``."""
    rm = getattr(env, "reward_manager", None)
    if rm is None:
        return {}
    fp = getattr(rm, "func_parser", None)
    gated = getattr(rm, "_gated_score_lst", None)
    snaps: dict[int, dict[str, Any]] = {}
    for sid in slot_ids:
        rm_state: dict[str, Any] = {}
        for attr in _REWARD_MANAGER_PER_SLOT_ATTRS:
            seq = getattr(rm, attr, None)
            if isinstance(seq, list) and sid < len(seq):
                rm_state[attr] = _safe_copy_keep_callable(seq[sid])
        if isinstance(gated, list) and sid < len(gated):
            rm_state["_gated_score_lst"] = _safe_copy_keep_callable(gated[sid])
        fp_state: dict[str, Any] = {}
        if fp is not None:
            for attr in _FUNC_PARSER_PER_SLOT_ATTRS:
                seq = getattr(fp, attr, None)
                if isinstance(seq, list) and sid < len(seq):
                    fp_state[attr] = _safe_copy_keep_callable(seq[sid])
        snaps[sid] = {"rm": rm_state, "fp": fp_state}
    return snaps


def _restore_reward_manager_slots(env: Any, snaps: dict[int, dict[str, Any]]) -> None:
    """Restore per-slot mutable state of RoboDojo's ``RewardManager`` & ``Func_Parser``."""
    if not snaps:
        return
    rm = getattr(env, "reward_manager", None)
    if rm is None:
        return
    fp = getattr(rm, "func_parser", None)
    gated = getattr(rm, "_gated_score_lst", None)
    for sid, state in snaps.items():
        rm_state = state.get("rm") or {}
        for attr, val in rm_state.items():
            if attr == "_gated_score_lst":
                if isinstance(gated, list) and sid < len(gated):
                    gated[sid] = _safe_copy_keep_callable(val)
                continue
            seq = getattr(rm, attr, None)
            if isinstance(seq, list) and sid < len(seq):
                seq[sid] = _safe_copy_keep_callable(val)
        if fp is not None:
            fp_state = state.get("fp") or {}
            for attr, val in fp_state.items():
                seq = getattr(fp, attr, None)
                if isinstance(seq, list) and sid < len(seq):
                    seq[sid] = _safe_copy_keep_callable(val)


def _isaac_scene(env: Any) -> Any:
    """Return the underlying IsaacLab ``InteractiveScene`` from a RoboDojo ``CollectEnv``."""
    for cand in (
        getattr(env, "scene", None),
        getattr(getattr(env, "robot_manager", None), "scene", None),
    ):
        if cand is not None:
            return cand
    sim_env = getattr(env, "sim", None)
    if sim_env is not None:
        unwrapped = getattr(sim_env, "unwrapped", sim_env)
        scene = getattr(unwrapped, "scene", None) or getattr(sim_env, "scene", None)
        if scene is not None:
            return scene
    return None


def _isaac_sim_ctx(env: Any) -> Any:
    """Return the underlying IsaacLab ``SimulationContext`` owning ``.render()``."""
    sim_env = getattr(env, "sim", None)
    if sim_env is not None:
        unwrapped = getattr(sim_env, "unwrapped", sim_env)
        for obj in (
            getattr(unwrapped, "sim", None),
            getattr(sim_env, "sim", None),
            unwrapped,
            sim_env,
        ):
            if obj is not None and hasattr(obj, "render"):
                return obj
    return None


@contextmanager
def _suppress_sim_render(env: Any, *, enabled: bool):
    """Skip per-substep RTX rendering during trajectory stepping; flush on get_obs()."""
    if not enabled:
        yield
        return
    sim_ctx = _isaac_sim_ctx(env)
    if sim_ctx is None or not hasattr(sim_ctx, "render"):
        yield
        return
    orig_render = sim_ctx.render
    sim_ctx.render = lambda *args, **kwargs: None
    try:
        yield
    finally:
        sim_ctx.render = orig_render


# ---------------------------------------------------------------------------
# PEAR single-slot in-process RoboDojo runtime (1 App = 1 slot + CUDA MPS)
# ---------------------------------------------------------------------------


class RoboDojoSlotEnv:
    """Single-slot RoboDojo adapter backed by ``RoboDojoEpisodeRuntime``."""

    def __init__(
        self,
        runtime: RoboDojoEpisodeRuntime,
        *,
        slot_id: int = 0,
        meta: dict[str, Any],
        effective_slots: int = 1,
    ) -> None:
        self._runtime = runtime
        self.slot_id = int(slot_id)
        self.effective_slots = int(effective_slots)
        self._meta = dict(meta)
        self._episode_ended = False
        self._cached_instruction: str | None = None
        self.last_info: dict[str, Any] = {
            "init_state_id": meta.get("layout", meta.get("seed", 0)),
            "slot_id": self.slot_id,
        }

    @property
    def episode_ended(self) -> bool:
        return self._episode_ended

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def get_task_language(self) -> str:
        if self._cached_instruction is None:
            from components.sim.robodojo.tasks import resolve_instruction

            self._cached_instruction = resolve_instruction(
                self._runtime.env,
                env_idx=self.slot_id,
                task_name=self._meta.get("task"),
            )
        return self._cached_instruction

    def coordinate_calibration(self) -> dict[str, Any]:
        from components.sim.robodojo.coordinates import calibrate

        return calibrate(self._runtime.env, env_idx=self.slot_id)

    def get_status(self) -> dict[str, Any]:
        status = self._runtime.get_slot_status(self.slot_id)
        if (
            status["success"]
            or status["step"] >= status["step_limit"]
            or bool(self._runtime.env.end_flag[self.slot_id])
            or status.get("env_end_reason") == "unstable"
        ):
            self._episode_ended = True
        return status

    def get_motion_state(self) -> dict[str, Any]:
        return self._runtime.get_slot_motion_state(self.slot_id)

    def get_obs(self) -> dict[str, Any]:
        from components.sim.robodojo.access import public_observation

        self._runtime.flush_render_if_dirty()
        obs = _obs_dict(self._runtime.env, None, env_idx=self.slot_id)
        return public_observation(obs)

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return _plan_arm_path(self._runtime.env, arm, target_pose, env_idx=self.slot_id)

    def move_arm_cartesian(
        self,
        arm: str,
        *,
        goal_tcp_world_xyz: list[float],
        goal_native_quat: list[float],
        tool_offset_in_native_m: list[float],
        expected_step: int | None = None,
    ) -> dict[str, Any]:
        receipt = self._runtime.move_slot_arm_cartesian(
            self.slot_id,
            arm,
            goal_tcp_world_xyz=goal_tcp_world_xyz,
            goal_native_quat=goal_native_quat,
            tool_offset_in_native_m=tool_offset_in_native_m,
            expected_step=expected_step,
        )
        if receipt.get("terminated") or receipt.get("truncated"):
            self._episode_ended = True
        return receipt

    def move_gripper(
        self,
        arm: str,
        opening: float,
        *,
        expected_step: int | None = None,
    ) -> dict[str, Any]:
        receipt = self._runtime.move_slot_gripper(
            self.slot_id,
            arm,
            opening,
            expected_step=expected_step,
        )
        if receipt.get("terminated") or receipt.get("truncated"):
            self._episode_ended = True
        return receipt

    def step_joint_trajectory(
        self,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        receipt = self._runtime.step_slot_trajectory(
            self.slot_id,
            arm,
            updates,
            expected_step=expected_step,
            render=render,
        )
        if receipt.get("terminated") or receipt.get("truncated"):
            self._episode_ended = True
        return receipt

    def step_joint_update(
        self,
        arm: str,
        arm_qpos: list[float] | None = None,
        gripper: float | None = None,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
    ) -> dict[str, Any]:
        del capture
        return self.step_joint_trajectory(
            arm,
            [{"arm_qpos": arm_qpos, "gripper": gripper}],
            expected_step=expected_step,
            render=render,
        )

    def close(self) -> None:
        return None


class RoboDojoEpisodeRuntime:
    """PEAR single-slot Isaac Sim 5.1 / RoboDojo runtime (1 App = 1 slot + CUDA MPS)."""

    def __init__(
        self,
        *,
        cuda_device: int | None,
        scratch_dir: Path | None = None,
        assets_path: str | None = None,
        source_root: str | None = None,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
    ) -> None:
        if int(slots_per_worker) > 1:
            raise ValueError("RoboDojo PEAR runtime requires slots_per_worker == 1")
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("RoboDojo Isaac runtime must start on the main thread")
        self.device = cuda_device
        self._scratch_dir = scratch_dir
        if scratch_dir is not None:
            scratch_dir.mkdir(parents=True, exist_ok=True)
        self._render_quality = _resolve_render_quality(render_quality)
        self._slots_per_worker = 1

        if cuda_device is not None:
            configure_cuda_visible_devices(cuda_device)

        import robodojo_runtime

        resolved_source = (
            Path(source_root).expanduser().resolve()
            if source_root
            else robodojo_runtime.source_root()
        )
        os.environ["ROBODOJO_SOURCE_ROOT"] = str(resolved_source)
        os.environ["ROBODOJO_ROOT"] = str(resolved_source)
        if assets_path:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(
                Path(assets_path).expanduser().resolve()
            )
        resolved_assets = str(robodojo_runtime.assets_root())
        os.environ["ROBODOJO_ASSETS_ROOT"] = resolved_assets
        _ensure_curobo_configs(resolved_assets)
        if str(resolved_source) not in sys.path:
            sys.path.insert(0, str(resolved_source))

        default_mesh_store = str(resolve_isaac_cache_root() / "robodojo_mesh_store")
        mesh_store = Path(os.environ.get("ROBODOJO_MESH_STORE_DIR", default_mesh_store))
        try:
            mesh_store.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        # IMPORTANT: Do NOT import curobo before AppLauncher (pip warp shadows omni.warp.core).
        from isaaclab.app import AppLauncher

        exp = _find_headless_rendering_kit() or ""
        kit_parts = [
            *_COMMON_KIT_FLAGS,
            *PEAR_DENOISER_KIT_FLAGS,
            f"--/UJITSO/datastore/localCachePath={mesh_store}",
        ]
        portable_root = os.environ.get("RPENT_ISAAC_PORTABLE_ROOT", "").strip()
        if portable_root:
            kit_parts.extend(["--portable", "--portable-root", portable_root])
        if self._render_quality == "fast":
            kit_parts.extend(_FAST_KIT_FLAGS)
        if cuda_device is not None:
            kit_parts.append(f"--/renderer/activeGpu={cuda_device}")
        extra_kit = os.environ.get("RPENT_ISAAC_KIT_ARGS", "").strip()
        if extra_kit:
            kit_parts.append(extra_kit)

        self._app = launch_isaac_app(
            AppLauncher,
            headless=True,
            enable_cameras=True,
            device="cpu",
            experience=exp,
            kit_args=" ".join(kit_parts),
            wait_denoiser=(self._render_quality != "fast"),
        )
        _install_ik_only_curobo_patch()
        self._env: Any = None
        self._scene_key: tuple[Any, ...] | None = None
        self._orig_real_map_res: dict[str, list[int]] | None = None
        self._render_dirty: bool = True
        self._scene_failed: bool = False
        self._diverged: bool = False
        self._last_finite_motion: dict[str, Any] | None = None
        self._active_session: str | None = None

    @property
    def env(self) -> Any:
        if self._env is None:
            raise RuntimeError("RoboDojo scene is not initialized")
        return self._env

    def _apply_real_map_resolution(self) -> None:
        """Override ``CameraManager.REAL_MAP`` resolution before ``create_collect_env()``."""
        from env.camera_manager import camera_manager as cm

        real_map = getattr(cm, "REAL_MAP", None)
        if not isinstance(real_map, dict):
            return
        if self._orig_real_map_res is None:
            self._orig_real_map_res = {
                k: list(v["resolution"])
                for k, v in real_map.items()
                if isinstance(v, dict) and "resolution" in v
            }
        for key, orig_res in self._orig_real_map_res.items():
            entry = real_map.get(key)
            if isinstance(entry, dict) and "resolution" in entry:
                entry["resolution"] = (
                    list(_FAST_CAMERA_RESOLUTION)
                    if self._render_quality == "fast"
                    else list(orig_res)
                )

    def flush_render_if_dirty(self) -> None:
        """Flush RTX render passes before camera observation readback."""
        if not self._render_dirty or self._env is None:
            return
        sim_ctx = _isaac_sim_ctx(self._env)
        if sim_ctx is not None:
            for _ in range(_RENDER_FLUSH_FRAMES):
                sim_ctx.render()
        scene = _isaac_scene(self._env)
        if scene is not None and hasattr(scene, "update"):
            scene.update(dt=0.0)
        self._render_dirty = False

    def _is_slot_unstable(self, slot_id: int = 0) -> bool:
        if self._diverged:
            return True
        env = self._env
        if env is None:
            return False
        unstable_slots = getattr(env, "_rpent_unstable_slots", None)
        native_unstable = getattr(env, "unstable_envs", None)
        return (isinstance(unstable_slots, set) and slot_id in unstable_slots) or (
            isinstance(native_unstable, set) and slot_id in native_unstable
        )

    def _mark_diverged(self, slot_id: int = 0) -> None:
        """Mark the episode unstable/truncated and flag the worker for recycle on close."""
        self._diverged = True
        self._scene_failed = True
        env = self._env
        if env is None:
            return
        unstable = getattr(env, "_rpent_unstable_slots", None)
        if isinstance(unstable, set):
            unstable.add(slot_id)
        native_unstable = getattr(env, "unstable_envs", None)
        if isinstance(native_unstable, set):
            native_unstable.add(slot_id)
        try:
            env.end_flag[slot_id] = True
            env.success[slot_id] = False
        except Exception:
            pass

    def get_slot_motion_state(self, slot_id: int = 0) -> dict[str, Any]:
        """Return measured robot state, falling back to cached finite state on PhysX divergence."""
        if self._is_slot_unstable(slot_id):
            self._scene_failed = True
            if self._last_finite_motion is not None:
                return deepcopy(self._last_finite_motion)
        try:
            state = _motion_state(self.env, env_idx=slot_id)
        except (ValueError, RuntimeError):
            self._mark_diverged(slot_id)
            if self._last_finite_motion is not None:
                return deepcopy(self._last_finite_motion)
            raise
        self._last_finite_motion = deepcopy(state)
        return state

    def get_slot_status(self, slot_id: int = 0) -> dict[str, Any]:
        """Evaluate single-slot success & normalized progress score."""
        env = self.env
        if self._is_slot_unstable(slot_id):
            self._scene_failed = True
            return {
                "step": int(env.take_action_cnt[slot_id]),
                "step_limit": int(env.step_lim),
                "success": False,
                "score": 0.0,
                "env_end_reason": "unstable",
            }
        try:
            success = bool(env.is_success(env_idx=slot_id))
        except Exception:
            self._mark_diverged(slot_id)
            return {
                "step": int(env.take_action_cnt[slot_id]),
                "step_limit": int(env.step_lim),
                "success": False,
                "score": 0.0,
                "env_end_reason": "unstable",
            }
        return {
            "step": int(env.take_action_cnt[slot_id]),
            "step_limit": int(env.step_lim),
            "success": success,
            "score": _read_robodojo_progress_score(env, slot_id),
        }

    def _reset_scene(
        self,
        *,
        task_name: str,
        layout: int,
        seed: int,
        max_episode_steps: int,
        random_mode: bool,
        initial: bool = False,
    ) -> None:
        from robodojo_runtime.bridge import _random_reset, _standard_reset

        env = self._env
        self._diverged = False
        self._last_finite_motion = None
        env.step_lim = int(max_episode_steps)
        seed_manager = env.seed_manager
        eval_dir_seed = int(seed) % 3 if (random_mode and int(seed) >= 3) else int(seed)
        seed_manager.config["seed"] = eval_dir_seed
        excluded_layouts = range(20) if (random_mode and int(seed) >= 10000) else None
        seed_manager.init_eval(completed_layout_ids=excluded_layouts)
        if excluded_layouts is not None and seed_manager.seed_list:
            seed_manager.seed_info = {
                new_idx: seed_manager.seed_info[orig_idx]
                for new_idx, orig_idx in enumerate(seed_manager.seed_list)
            }
            seed_manager.seed_list = list(range(len(seed_manager.seed_info)))
            seed_manager.ed_idx = len(seed_manager.seed_list)
        if getattr(env, "interact", False) or task_name == "imitate_sorting_sequence":
            _bind_sorting_demo(env, seed_manager.eval_seed, graceful_unstable=True)

        with _suppress_sim_render(env, enabled=not initial):
            if random_mode:
                from env.seeding import seed_everywhere
                from utils.cluttered_generator import UnStableError

                if task_name == "imitate_sorting_sequence" and seed_manager.seed_info:
                    seed_everywhere(int(seed))
                    heldout_choices = [
                        int(Path(v["scene_layout"]).stem.rsplit("_", 1)[-1])
                        for v in seed_manager.seed_info.values()
                    ]
                    chosen_layout = heldout_choices[int(seed) % len(heldout_choices)]
                    seed_manager.init_eval()
                    _standard_reset(env, [int(chosen_layout)])
                else:
                    for _stab_try in range(8):
                        seed_everywhere(int(seed) + _stab_try * 100003)
                        try:
                            _random_reset(env)
                            break
                        except UnStableError:
                            if _stab_try == 7:
                                raise
            else:
                _standard_reset(env, [int(layout)])
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        env.step_lim = int(max_episode_steps)
        self._last_finite_motion = deepcopy(_motion_state(env, env_idx=0))
        self._render_dirty = True

    def _solve_pear_ik_step(
        self,
        env: Any,
        robot: Any,
        link_world_pose: list[float],
        current_joints: np.ndarray,
        *,
        slot_id: int = 0,
    ) -> list[float] | None:
        """PEAR 32-seed IK solver with 2pi turn unwrapping, X5 elbow filter, and step clamp."""
        from utils.transformer import calculate_target_pose

        manager = env.robot_manager
        planner = manager.ik_solver[robot.robot_name]
        rel_pose = np.asarray(link_world_pose, dtype=np.float64).copy()
        origin = manager.scene.env_origins[slot_id]
        if hasattr(origin, "detach"):
            origin = origin.detach().cpu().numpy()
        rel_pose[:3] -= np.asarray(origin, dtype=np.float64)

        target = calculate_target_pose(
            list(robot.entity_origin_pose),
            planner.robot_origin_pose,
            rel_pose.tolist(),
        )
        position, quaternion = planner._trans_from_world_to_base(
            np.asarray(planner.robot_origin_pose, dtype=np.float32),
            np.asarray(target, dtype=np.float32),
        )
        position = position + np.asarray(planner.frame_bias, dtype=np.float32)

        result = planner.ik_solver.solve_pose(
            goal_tool_poses=planner._build_goal_pose(position, quaternion),
            current_state=planner._build_joint_state(current_joints),
            return_seeds=_PEAR_IK_SEED_N,
        )
        if result.success is None:
            return None

        names = list(result.js_solution.joint_names)
        positions = (
            result.js_solution.position.detach().cpu().numpy().reshape(-1, len(names))
        )
        joint_indices = [names.index(name) for name in planner.active_joints_name]
        succ_mask = result.success.detach().cpu().numpy().reshape(-1)

        articulation = manager.robot_key[manager.robot_list.index(robot)]
        limits = articulation.data.joint_pos_limits[slot_id, robot.arm_joint_indices]
        if hasattr(limits, "detach"):
            limits = limits.detach().cpu().numpy()
        limits = np.asarray(limits, dtype=np.float64)

        is_arx_x5 = (
            self._scene_key is not None
            and self._scene_key[1] == "arx_x5"
            and len(robot.arm_joint_indices) == 6
        )
        elbow_lo, elbow_hi = _PEAR_ELBOW_RANGE_RAD

        for seed_idx in np.flatnonzero(succ_mask):
            joints = np.asarray(positions[seed_idx, joint_indices], dtype=np.float64)
            joints = joints - 2.0 * np.pi * np.round(
                (joints - current_joints) / (2.0 * np.pi)
            )
            if is_arx_x5 and not (elbow_lo <= joints[_PEAR_ELBOW_INDEX] <= elbow_hi):
                continue
            jump = float(np.max(np.abs(joints - current_joints)))
            if jump > _PEAR_IK_JUMP_RAD:
                continue
            if jump > _PEAR_JOINT_STEP_RAD:
                joints = current_joints + (joints - current_joints) * (
                    _PEAR_JOINT_STEP_RAD / jump
                )
            if np.any(joints < limits[:, 0] - 1e-4) or np.any(
                joints > limits[:, 1] + 1e-4
            ):
                continue
            joints = np.clip(joints, limits[:, 0], limits[:, 1])
            return joints.astype(np.float32).tolist()
        return None

    def move_slot_arm_cartesian(
        self,
        slot_id: int,
        arm: str,
        *,
        goal_tcp_world_xyz: list[float],
        goal_native_quat: list[float],
        tool_offset_in_native_m: list[float],
        expected_step: int | None = None,
    ) -> dict[str, Any]:
        """Execute PEAR's closed-loop waypoint-IK arm controller with contact stall stop."""
        from robodojo_runtime.bridge import _control_info_from_action

        env = self.env
        before = int(env.take_action_cnt[slot_id])

        def _make_receipt(
            outcome: str,
            rejection: str | None = None,
            motion: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            status = self.get_slot_status(slot_id)
            terminated = bool(status["success"])
            truncated = (not terminated) and (
                status["step"] >= status["step_limit"]
                or bool(env.end_flag[slot_id])
                or status.get("env_end_reason") == "unstable"
            )
            out: dict[str, Any] = {
                "step_before": before,
                "step_after": status["step"],
                "executed_actions": status["step"] - before,
                "episode_status": status,
                "terminated": terminated,
                "truncated": truncated,
                "outcome": outcome,
                "motion_state": (
                    motion
                    if motion is not None
                    else self.get_slot_motion_state(slot_id)
                ),
            }
            if rejection is not None:
                out["rejection"] = rejection
            return out

        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return _make_receipt(
                "rejected", "native action counter differs from expected_step"
            )

        robot = _motion_robot(env, arm)
        goal_tcp = np.asarray(goal_tcp_world_xyz, dtype=np.float64)
        goal_quat = _quat_normalize_wxyz(goal_native_quat)
        offset_m = np.asarray(tool_offset_in_native_m, dtype=np.float64)

        last_motion = self.get_slot_motion_state(slot_id)
        pre_status = self.get_slot_status(slot_id)
        if (
            pre_status["success"]
            or pre_status["step"] >= pre_status["step_limit"]
            or bool(env.end_flag[slot_id])
            or pre_status.get("env_end_reason") == "unstable"
        ):
            return _make_receipt("done", motion=last_motion)

        manager = env.robot_manager
        action = dict(last_motion["targets"])

        def _measured_tcp_pose() -> tuple[np.ndarray, np.ndarray]:
            link = np.asarray(
                manager.get_real_endpose(robot, [slot_id], is_relative=False)[slot_id],
                dtype=np.float64,
            )
            if not np.isfinite(link).all():
                raise ValueError("non-finite endpose")
            lquat = _quat_normalize_wxyz(link[3:])
            tcp = link[:3] + _quat_to_mat_wxyz(lquat) @ offset_m
            return tcp, lquat

        try:
            start_tcp, start_quat = _measured_tcp_pose()
        except (ValueError, RuntimeError):
            self._mark_diverged(slot_id)
            return _make_receipt("done", motion=last_motion)

        wp_tcp, wp_quat = start_tcp.copy(), start_quat.copy()
        dist_m = float(np.linalg.norm(goal_tcp - start_tcp))
        ang_rad = _quat_angle_wxyz(start_quat, goal_quat)
        waypoint_n = max(
            1,
            math.ceil(max(dist_m / _PEAR_STEP_M, ang_rad / _PEAR_STEP_RAD) - 1e-9),
        )
        wp_idx = 0
        least_dist, least_ang = math.inf, math.inf
        stall_steps = 0
        outcome = "stopped"

        try:
            with _suppress_sim_render(env, enabled=True):
                for _ in range(_PEAR_MAX_ACTION_STEP_N):
                    cur_step = int(env.take_action_cnt[slot_id])
                    if cur_step >= int(env.step_lim) or bool(env.end_flag[slot_id]):
                        outcome = "done"
                        break
                    try:
                        cur_tcp, cur_quat = _measured_tcp_pose()
                        current_joints = np.asarray(
                            manager.get_joint(robot, [slot_id])[slot_id],
                            dtype=np.float64,
                        )
                        if not np.isfinite(current_joints).all():
                            raise ValueError("non-finite arm joints")
                    except (ValueError, RuntimeError):
                        self._mark_diverged(slot_id)
                        outcome = "done"
                        break

                    wp_dist = float(np.linalg.norm(wp_tcp - cur_tcp))
                    wp_ang = _quat_angle_wxyz(cur_quat, wp_quat)
                    if (
                        wp_idx < waypoint_n
                        and wp_dist <= _PEAR_STEP_M
                        and wp_ang <= _PEAR_STEP_RAD
                    ):
                        wp_idx += 1
                        frac = wp_idx / waypoint_n
                        wp_tcp = start_tcp + frac * (goal_tcp - start_tcp)
                        wp_quat = _slerp_wxyz(start_quat, goal_quat, frac)

                    wp_link_xyz = wp_tcp - _quat_to_mat_wxyz(wp_quat) @ offset_m
                    solved_q = self._solve_pear_ik_step(
                        env,
                        robot,
                        [*wp_link_xyz.tolist(), *wp_quat.tolist()],
                        current_joints,
                        slot_id=slot_id,
                    )
                    if solved_q is not None:
                        action[f"{arm}_arm_joint_state"] = solved_q

                    flat_action = _policy_action(action)
                    control = _control_info_from_action(
                        env, flat_action, _infer_action_type(flat_action)
                    )
                    env.take_action_cnt[slot_id] += 1
                    env.apply_target(control, slot_id)

                    try:
                        last_motion = _motion_state(env, env_idx=slot_id)
                        self._last_finite_motion = deepcopy(last_motion)
                        meas_tcp, meas_quat = _measured_tcp_pose()
                    except Exception:
                        self._mark_diverged(slot_id)
                        outcome = "done"
                        break

                    if (
                        self._is_slot_unstable(slot_id)
                        or bool(env.end_flag[slot_id])
                        or bool(env.is_success(env_idx=slot_id))
                    ):
                        outcome = "done"
                        break

                    goal_dist = float(np.linalg.norm(goal_tcp - meas_tcp))
                    goal_ang = _quat_angle_wxyz(meas_quat, goal_quat)
                    if goal_dist <= _PEAR_POS_TOL_M and goal_ang <= _PEAR_ROT_TOL_RAD:
                        outcome = "reached"
                        break
                    if (
                        goal_dist < least_dist - _PEAR_PROGRESS_M
                        or goal_ang < least_ang - _PEAR_PROGRESS_RAD
                    ):
                        stall_steps = 0
                    else:
                        stall_steps += 1
                        if stall_steps >= _PEAR_STALL_STEP_N:
                            held_q = np.asarray(
                                manager.get_joint(robot, [slot_id])[slot_id],
                                dtype=np.float32,
                            )
                            if np.isfinite(held_q).all():
                                action[f"{arm}_arm_joint_state"] = held_q.tolist()
                            outcome = "stopped"
                            break
                    least_dist = min(least_dist, goal_dist)
                    least_ang = min(least_ang, goal_ang)
        finally:
            self._render_dirty = True

        return _make_receipt(outcome, motion=last_motion)

    def move_slot_gripper(
        self,
        slot_id: int,
        arm: str,
        opening: float,
        *,
        expected_step: int | None = None,
    ) -> dict[str, Any]:
        """Execute PEAR's gripper controller with finger-still grasp detection."""
        from robodojo_runtime.bridge import _control_info_from_action

        env = self.env
        before = int(env.take_action_cnt[slot_id])
        opening_val = _gripper_value(opening)

        def _make_receipt(
            outcome: str,
            rejection: str | None = None,
            motion: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            status = self.get_slot_status(slot_id)
            terminated = bool(status["success"])
            truncated = (not terminated) and (
                status["step"] >= status["step_limit"]
                or bool(env.end_flag[slot_id])
                or status.get("env_end_reason") == "unstable"
            )
            out: dict[str, Any] = {
                "step_before": before,
                "step_after": status["step"],
                "executed_actions": status["step"] - before,
                "episode_status": status,
                "terminated": terminated,
                "truncated": truncated,
                "outcome": outcome,
                "motion_state": (
                    motion
                    if motion is not None
                    else self.get_slot_motion_state(slot_id)
                ),
            }
            if rejection is not None:
                out["rejection"] = rejection
            return out

        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return _make_receipt(
                "rejected", "native action counter differs from expected_step"
            )

        robot = _motion_robot(env, arm)
        last_motion = self.get_slot_motion_state(slot_id)
        current_norm = float(np.clip(last_motion[f"{arm}_gripper"], 0.0, 1.0))
        if abs(current_norm - opening_val) <= 0.02:
            return _make_receipt("reached", motion=last_motion)

        pre_status = self.get_slot_status(slot_id)
        if (
            pre_status["success"]
            or pre_status["step"] >= pre_status["step_limit"]
            or bool(env.end_flag[slot_id])
            or pre_status.get("env_end_reason") == "unstable"
        ):
            return _make_receipt("done", motion=last_motion)

        manager = env.robot_manager
        action = dict(last_motion["targets"])
        action[f"{arm}_ee_joint_state"] = [opening_val]
        lo, hi = robot.gripper_scale
        target_finger = (
            lo + opening_val * (hi - lo)
            if robot.gripper_move["sign"] == 1
            else hi - opening_val * (hi - lo)
        )
        prev_fingers = np.asarray(
            manager.get_end_effector_real_val(robot, [slot_id])[slot_id],
            dtype=np.float64,
        )
        if not np.isfinite(prev_fingers).all():
            self._mark_diverged(slot_id)
            return _make_receipt("done", motion=last_motion)

        still_steps = 0
        outcome = "stopped"

        try:
            with _suppress_sim_render(env, enabled=True):
                for _ in range(_PEAR_MAX_GRIP_STEP_N):
                    cur_step = int(env.take_action_cnt[slot_id])
                    if cur_step >= int(env.step_lim) or bool(env.end_flag[slot_id]):
                        outcome = "done"
                        break
                    flat_action = _policy_action(action)
                    control = _control_info_from_action(
                        env, flat_action, _infer_action_type(flat_action)
                    )
                    env.take_action_cnt[slot_id] += 1
                    env.apply_target(control, slot_id)

                    try:
                        last_motion = _motion_state(env, env_idx=slot_id)
                        self._last_finite_motion = deepcopy(last_motion)
                        meas_fingers = np.asarray(
                            manager.get_end_effector_real_val(robot, [slot_id])[
                                slot_id
                            ],
                            dtype=np.float64,
                        )
                        if not np.isfinite(meas_fingers).all():
                            raise ValueError("non-finite finger state")
                    except Exception:
                        self._mark_diverged(slot_id)
                        outcome = "done"
                        break

                    if (
                        self._is_slot_unstable(slot_id)
                        or bool(env.end_flag[slot_id])
                        or bool(env.is_success(env_idx=slot_id))
                    ):
                        outcome = "done"
                        break

                    is_still = (
                        float(np.max(np.abs(meas_fingers - prev_fingers)))
                        < _PEAR_GRIP_STILL_M
                    )
                    still_steps = still_steps + 1 if is_still else 0
                    prev_fingers = meas_fingers
                    if abs(float(meas_fingers[0]) - target_finger) <= _PEAR_GRIP_TOL_M:
                        outcome = "reached"
                        break
                    if still_steps >= _PEAR_GRIP_STILL_STEP_N:
                        outcome = "stopped"
                        break
        finally:
            self._render_dirty = True

        return _make_receipt(outcome, motion=last_motion)

    def step_slot_trajectory(
        self,
        slot_id: int,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        """Step single-slot joint/gripper waypoints."""
        from robodojo_runtime.bridge import _control_info_from_action

        env = self.env
        before = int(env.take_action_cnt[slot_id])

        def _make_receipt(rejection: str | None = None) -> dict[str, Any]:
            status = self.get_slot_status(slot_id)
            terminated = bool(status["success"])
            truncated = (not terminated) and (
                status["step"] >= status["step_limit"]
                or bool(env.end_flag[slot_id])
                or status.get("env_end_reason") == "unstable"
            )
            out: dict[str, Any] = {
                "step_before": before,
                "step_after": status["step"],
                "executed_actions": status["step"] - before,
                "episode_status": status,
                "terminated": terminated,
                "truncated": truncated,
                "motion_state": self.get_slot_motion_state(slot_id),
            }
            if rejection is not None:
                out["rejection"] = rejection
            if render:
                from components.sim.robodojo.access import public_observation

                self.flush_render_if_dirty()
                out["observation"] = public_observation(
                    _obs_dict(env, None, env_idx=slot_id)
                )
            else:
                out["observation"] = None
            return out

        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return _make_receipt("native action counter differs from expected_step")

        try:
            robot = _motion_robot(env, arm)
            validated: list[tuple[list[float] | None, float | None]] = []
            for item in updates:
                arm_qpos = item.get("arm_qpos")
                gripper = item.get("gripper")
                if arm_qpos is None and gripper is None:
                    raise ValueError("set arm_qpos and/or gripper")
                q = (
                    _arm_target(env, robot, arm_qpos, env_idx=slot_id)
                    if arm_qpos is not None
                    else None
                )
                g = _gripper_value(gripper) if gripper is not None else None
                validated.append((q, g))
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return _make_receipt(str(exc))

        pre_status = self.get_slot_status(slot_id)
        if (
            not validated
            or pre_status["success"]
            or pre_status["step"] >= pre_status["step_limit"]
            or bool(env.end_flag[slot_id])
            or pre_status.get("env_end_reason") == "unstable"
        ):
            return _make_receipt()

        action = dict(self.get_slot_motion_state(slot_id)["targets"])
        try:
            with _suppress_sim_render(env, enabled=True):
                n_updates = len(validated)
                for idx, (q, g) in enumerate(validated):
                    cur_step = int(env.take_action_cnt[slot_id])
                    if cur_step >= int(env.step_lim) or bool(env.end_flag[slot_id]):
                        break
                    if q is not None:
                        action[f"{arm}_arm_joint_state"] = q
                    if g is not None:
                        action[f"{arm}_ee_joint_state"] = [g]
                    flat_action = _policy_action(action)
                    control = _control_info_from_action(
                        env, flat_action, _infer_action_type(flat_action)
                    )
                    env.take_action_cnt[slot_id] += 1
                    env.apply_target(control, slot_id)
                    try:
                        self._last_finite_motion = deepcopy(
                            _motion_state(env, env_idx=slot_id)
                        )
                    except Exception:
                        self._mark_diverged(slot_id)
                        break
                    if ((idx + 1) % 5 == 0 or idx == n_updates - 1) and bool(
                        env.is_success(env_idx=slot_id)
                    ):
                        break
        finally:
            self._render_dirty = True

        return _make_receipt()

    def open_episode(
        self,
        *,
        task_name: str,
        layout: int,
        seed: int,
        env_cfg_type: str = "arx_x5",
        max_episode_steps: int = 10000,
        random_mode: bool = False,
        session_id: str | None = None,
    ) -> RoboDojoSlotEnv:
        """Open a single-slot seeded RoboDojo episode."""
        if self._scene_failed:
            raise RuntimeError(
                "RoboDojo scene initialization failed; restart the worker"
            )
        os.environ["ROBODOJO_STEP_LIM"] = str(int(max_episode_steps))
        scene_key = (
            str(task_name),
            str(env_cfg_type),
            bool(random_mode),
            self._render_quality,
        )
        meta = {
            "action_protocol_version": 1,
            "task": task_name,
            "layout": int(layout),
            "seed": int(seed),
            "env_cfg_type": env_cfg_type,
            "device_id": int(self.device) if self.device is not None else 0,
            "num_envs": 1,
            "slot_id": 0,
            "max_episode_steps": int(max_episode_steps),
            "random": bool(random_mode),
            "episode_protocol": True,
            "mode": "eval-fair",
        }

        if self._env is not None and self._scene_key == scene_key:
            self._reset_scene(
                task_name=task_name,
                layout=int(layout),
                seed=int(seed),
                max_episode_steps=int(max_episode_steps),
                random_mode=bool(random_mode),
            )
            self.flush_render_if_dirty()
            self._active_session = session_id or "__default__"
            return RoboDojoSlotEnv(self, slot_id=0, effective_slots=1, meta=meta)

        self._release_scene()
        try:
            from robodojo_runtime.bridge import _build_env_cfg
            from src.collect_client.collect_env import create_collect_env

            self._apply_real_map_resolution()
            save_dir = (
                str(self._scratch_dir) if self._scratch_dir is not None else os.getcwd()
            )
            cfg_args = argparse.Namespace(
                task=str(task_name),
                env_cfg_type=str(env_cfg_type),
                num_envs=1,
                cuda_device=0,
                save_dir=save_dir,
            )
            env_cfg = _build_env_cfg(cfg_args)
            if self._render_quality == "fast":
                for k, v in (
                    ("enable_translucency", True),
                    ("enable_reflections", False),
                    ("enable_ambient_occlusion", False),
                ):
                    OmegaConf.update(env_cfg, f"sim.render.{k}", v, force_add=True)
            env = create_collect_env(env_cfg, self._app)
            _release_batch_planners(env)
            self._env = env
            self._scene_key = scene_key
            self._reset_scene(
                task_name=task_name,
                layout=int(layout),
                seed=int(seed),
                max_episode_steps=int(max_episode_steps),
                random_mode=bool(random_mode),
                initial=True,
            )
            self.flush_render_if_dirty()
            self._active_session = session_id or "__default__"
            return RoboDojoSlotEnv(self, slot_id=0, effective_slots=1, meta=meta)
        except BaseException:
            self._scene_failed = True
            try:
                self._release_scene()
            except Exception:
                logger.exception("RoboDojo could not release a failed scene")
            raise

    def _release_scene(self) -> None:
        env, self._env = self._env, None
        self._scene_key = None
        self._active_session = None
        self._diverged = False
        self._last_finite_motion = None
        self._render_dirty = True
        if env is None:
            return
        try:
            manager = getattr(env, "capture_manager", None) or getattr(
                getattr(env, "obs_manager", None), "capture_manager", None
            )
            if manager is not None:
                for camera in getattr(manager, "tiled_cameras", ()) or ():
                    annotators = getattr(camera, "_annotators", None)
                    rp_path = getattr(camera, "_render_product_path", None)
                    if isinstance(annotators, dict):
                        for ann in list(annotators.values()):
                            try:
                                if rp_path:
                                    ann.detach([rp_path])
                            except Exception:
                                pass
                        annotators.clear()
                destroy = getattr(manager, "destroy", None)
                if callable(destroy):
                    try:
                        destroy()
                    except Exception:
                        pass
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            try:
                import omni.usd

                omni.usd.get_context().new_stage()
                if self._app is not None:
                    self._app.update()
            except Exception:
                pass
        finally:
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    def close_slot(self, session_id: str) -> None:
        if self._active_session == session_id:
            self._active_session = None
        if self._scene_failed:
            self._release_scene()
            raise RuntimeError(
                "RoboDojo scene initialization failed; restart the worker"
            )

    def close_episode(self) -> None:
        self.close_slot(self._active_session or "__default__")

    def close(self) -> None:
        try:
            self._release_scene()
        finally:
            if self._app is not None:
                app, self._app = self._app, None
                try:
                    import omni.replicator.core as rep

                    rep.orchestrator.stop()
                except Exception:
                    pass
                app.close()
                gc.collect()
