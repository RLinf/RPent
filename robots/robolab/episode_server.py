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

"""Headless native RoboLab DROID runtime (single-slot and Cohort multi-slot)."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from robots.rl.pool.isaac_pear import (  # noqa: E402
    PEAR_ISAAC_KIT_FLAGS,
    configure_cuda_visible_devices,
    launch_isaac_app,
)
from robots.robolab.access import CAMERAS, require_isaac_eula  # noqa: E402
from robots.robolab.geometry import inner_pad_center, root_control_action  # noqa: E402
from rpent.utils.logging import get_logger  # noqa: E402
from rpent.utils.rpc import RpcFacade  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402
from rpent.utils.transforms import compose_transforms, rotation_from_wxyz  # noqa: E402

logger = get_logger(__name__)

_JAWS = ("left_inner_finger", "right_inner_finger")
_GRIPPER_PATH = "Gripper/Robotiq_2F_85"
_PAD_MESH = "Defeatured_2F_85_PAD_OPEN_fingertipsstep"

# Fast RTX preset (PEAR-aligned conservative policy): preserves NRD real-time direct/GI
# shadow denoising and native texture-streaming budgets (preventing 1-spp DomeLight speckle
# noise or blurred/unloaded textures), disables AO/reflections/DLSS-G/PathTracing OptiX
# denoiser, shrinks unused default 1280x720 viewport to 64x64, and uses DLSS Performance
# (execMode=0).
_FAST_KIT_FLAGS = (
    "--/app/renderer/resolution/width=64",
    "--/app/renderer/resolution/height=64",
    "--/app/window/width=64",
    "--/app/window/height=64",
    "--/rtx/rendermode=RaytracedLighting",
    "--/rtx/ambientOcclusion/enabled=false",
    "--/rtx/reflections/enabled=false",
    "--/rtx-transient/dlssg/enabled=false",
    "--/rtx/pathtracing/optixDenoiser/enabled=false",
    "--/rtx/post/dlss/execMode=0",
    "--/rtx-transient/resourcemanager/memoryBudget=0.02",
    "--/rtx/materialDb/syncLoads=true",
    "--/rtx/hydra/materialSyncLoads=true",
    "--/omni.kit.plugin/syncUsdLoads=true",
)
# Right-sized single-environment (num_envs == 1) PhysX GPU buffer capacities.
# Upstream RoboLab base.py hardcodes 1 GiB each for temp/heap/collision_stack (3 GiB)
# plus 4096-env IsaacLab contact/aggregate pair tables; shrinking strictly the buffer
# capacities for num_envs=1 saves >3.1 GiB per worker with 100% identical solver physics.
_SINGLE_ENV_PHYSX_CAPACITIES: dict[str, int] = {
    "gpu_temp_buffer_capacity": 2**24,  # 16 MiB (vs 2**30 = 1 GiB)
    "gpu_heap_capacity": 2**25,  # 32 MiB initial, auto-grows (vs 2**30 = 1 GiB)
    "gpu_collision_stack_size": 2**25,  # 32 MiB (vs 2**30 = 1 GiB)
    "gpu_max_rigid_contact_count": 2
    ** 19,  # 524,288 contacts (>250x 1-env need, vs 2**23)
    "gpu_max_rigid_patch_count": 2**15,  # 32,768 patches (vs 5 * 2**15)
    "gpu_found_lost_pairs_capacity": 2**18,  # 262,144 pairs (vs 2**21)
    "gpu_found_lost_aggregate_pairs_capacity": 2**19,  # 524,288 pairs (vs 2**25)
    "gpu_total_aggregate_pairs_capacity": 2**18,  # 262,144 pairs (vs 2**21)
    "gpu_max_soft_body_contacts": 2**17,  # 131,072 (vs 2**20)
    "gpu_max_particle_contacts": 2**17,  # 131,072 (vs 2**20)
    "gpu_max_num_partitions": 4,  # power of 2 (vs 8)
}
_COMMON_KIT_FLAGS = (
    *PEAR_ISAAC_KIT_FLAGS,
    "--/physics/cudaDevice=0",
    "--/physics/numThreads=2",
    "--/persistent/physics/numThreads=2",
)
# PEAR DROID absolute-IK straight-elbow damping (panda_joint4 > -1.0 -> 0.05 else 0.01).
_ELBOW_JOINT_NAME = "panda_joint4"
_ELBOW_STRAIGHT_RAD = -1.0
_IK_DAMPING_DEFAULT = 0.01
_IK_DAMPING_STRAIGHT = 0.05
# Multiple render passes after suppressed stepping flush DLAA/TAA temporal history
# cleanly on moving wrist cameras and eliminate first-frame speckle noise.
_RENDER_FLUSH_FRAMES = 3


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid RoboLab render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _numpy(value) -> np.ndarray:
    """Read IsaacLab's tensor data under either native buffer backend."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (np.generic, float, int)):
        return np.asarray(value)
    import torch

    if not isinstance(value, torch.Tensor):
        import warp

        value = warp.to_torch(value)
    return value.detach().cpu().numpy()


@lru_cache(maxsize=16)
def _pad_offsets(usd_path: str) -> np.ndarray:
    """Read each opposed contact-pad centre in its own rigid jaw frame (cached per USD)."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    gripper = stage.GetDefaultPrim().GetPath().AppendPath(_GRIPPER_PATH)
    cache = UsdGeom.XformCache()
    flange = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(gripper.AppendChild("base_link"))
    )
    world_to_flange = flange.GetInverse()
    jaw_frames = [
        cache.GetLocalToWorldTransform(stage.GetPrimAtPath(gripper.AppendChild(name)))
        for name in _JAWS
    ]
    offsets = []
    for index, name in enumerate(_JAWS):
        pad = gripper.AppendPath(f"{name}/{_PAD_MESH}_01/{_PAD_MESH}")
        mesh_prim = stage.GetPrimAtPath(pad)
        mesh = UsdGeom.Mesh(mesh_prim)
        mesh_to_flange = cache.GetLocalToWorldTransform(mesh_prim) * world_to_flange
        points = np.asarray(
            [tuple(mesh_to_flange.Transform(p)) for p in mesh.GetPointsAttr().Get()]
        )
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        polygons = np.split(
            indices, np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1]
        )
        other_pad = gripper.AppendPath(f"{_JAWS[1 - index]}/{_PAD_MESH}_01/{_PAD_MESH}")
        other_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(other_pad))
        other_to_flange = (
            cache.GetLocalToWorldTransform(other_mesh.GetPrim()) * world_to_flange
        )
        other_center = np.mean(
            [
                tuple(other_to_flange.Transform(p))
                for p in other_mesh.GetPointsAttr().Get()
            ],
            axis=0,
        )
        centre = inner_pad_center(points, polygons, other_center)
        flange_to_jaw = (jaw_frames[index] * world_to_flange).GetInverse()
        offsets.append(tuple(flange_to_jaw.Transform(Gf.Vec3d(*centre))))
    arr = np.asarray(offsets, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def _prim(env, asset, slot_id: int = 0):
    from isaacsim.core.utils.stage import get_current_stage

    env_path = env.scene.env_prim_paths[slot_id]
    path = asset.prim_path.replace("/World/envs/env_.*", env_path).replace(
        "{ENV_REGEX_NS}", env_path
    )
    prim = get_current_stage().GetPrimAtPath(path)
    if not prim.IsValid():
        raise ValueError(f"No active RoboLab geometry at {path}")
    return prim


def _table_top(env, slot_id: int = 0) -> np.ndarray:
    """Measure the task table's rendered top plane in the active USD scene."""
    from pxr import Usd, UsdGeom

    asset = getattr(env.cfg.scene, "table", None) or env.cfg.scene.table_fixture
    table = _prim(env, asset, slot_id=slot_id)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    extent = bounds.ComputeWorldBound(table).ComputeAlignedRange()
    if extent.IsEmpty():
        raise ValueError(f"RoboLab table has no measurable geometry: {table.GetPath()}")
    top = np.asarray(extent.GetMidpoint())
    top[2] = extent.GetMax()[2]
    return top


@contextmanager
def _suppress_sim_render(env: Any, *, enabled: bool):
    """Skip per-substep RTX rendering during physics steps; flushed once on get_obs()."""
    if not enabled:
        yield
        return
    sim = getattr(env, "sim", None)
    if sim is None or not hasattr(sim, "render"):
        yield
        return
    orig_render = sim.render
    sim.render = lambda *args, **kwargs: None
    try:
        yield
    finally:
        sim.render = orig_render


def _destroy_scene_cameras(env: Any) -> None:
    """Explicitly release Replicator RenderProducts and annotators before env.close()."""
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", None)
    if not isinstance(sensors, dict):
        return
    for sensor in sensors.values():
        annotators = getattr(sensor, "_annotators", None)
        rp_path = getattr(sensor, "_render_product_path", None)
        rp_paths = getattr(sensor, "_render_product_paths", None)
        if isinstance(annotators, dict):
            for ann in list(annotators.values()):
                try:
                    if rp_paths:
                        ann.detach(list(rp_paths))
                    elif rp_path:
                        ann.detach([rp_path])
                except Exception:
                    pass
        rp = getattr(sensor, "_render_product", None)
        if rp is not None and hasattr(rp, "destroy"):
            try:
                rp.destroy()
            except Exception:
                pass


def _find_subtask_term(env: Any) -> Any:
    """Locate ``SubtaskCompletionRecorderTerm`` on ``env.recorder_manager`` if active."""
    rm = getattr(env, "recorder_manager", None)
    if rm is None:
        return None
    try:
        from robolab.core.events.subtask_recorder import SubtaskCompletionRecorderTerm

        get_term = getattr(rm, "get_term", None)
        if callable(get_term):
            return get_term(SubtaskCompletionRecorderTerm)
    except Exception:
        pass
    terms = getattr(rm, "_terms", None)
    if isinstance(terms, dict):
        for term in terms.values():
            if hasattr(term, "subtask_state_machines"):
                return term
    return None


def _read_subtask_score(env: Any, slot_id: int) -> float:
    """Read normalized ``[0.0, 1.0]`` subtask progress for ``slot_id``."""
    term = _find_subtask_term(env)
    if term is None:
        return 0.0
    sms = getattr(term, "subtask_state_machines", None)
    if not sms or slot_id >= len(sms):
        return 0.0
    try:
        val = float(sms[slot_id].get_total_score())
    except Exception:
        return 0.0
    if not np.isfinite(val):
        return 0.0
    return float(np.clip(val, 0.0, 1.0))


def _reset_subtask_tracker(env: Any, env_ids: list[int]) -> None:
    """Reset per-slot ``SubtaskStateMachine``, ``EventTracker``, and cached error/info buffers."""
    term = _find_subtask_term(env)
    if term is None or not env_ids:
        return
    try:
        term.reset(env_ids=env_ids)
    except Exception:
        sms = getattr(term, "subtask_state_machines", None) or []
        for eid in env_ids:
            if eid < len(sms):
                sms[eid].reset()
    sms = getattr(term, "subtask_state_machines", None) or []
    infos = getattr(term, "infos", None)
    final_infos = getattr(term, "_final_infos", None)
    last_err_infos = getattr(term, "_last_error_infos", None)
    last_err_scores = getattr(term, "_last_error_scores", None)
    for eid in env_ids:
        total = len(sms[eid].subtasks) if eid < len(sms) else 0
        if isinstance(infos, list) and eid < len(infos):
            infos[eid] = {
                "status": 0,
                "completed": 0,
                "total": total,
                "info": "",
                "score": 0.0,
            }
        if isinstance(final_infos, list) and eid < len(final_infos):
            final_infos[eid] = None
        if isinstance(last_err_infos, list) and eid < len(last_err_infos):
            last_err_infos[eid] = None
        if isinstance(last_err_scores, list) and eid < len(last_err_scores):
            last_err_scores[eid] = 0.0


def _resolve_robolab_instruction(instruction: Any, tier: str = "specific") -> str:
    """Resolve the requested RoboLab instruction tier (default ``specific``)."""
    from robolab.core.task.instruction import (
        instruction_text,
        select_instruction_fields,
    )

    if isinstance(instruction, str):
        return instruction_text(instruction)
    try:
        selected = select_instruction_fields(instruction, tier)
        if tier in selected and str(selected[tier]).strip():
            return str(selected[tier]).strip()
    except Exception:
        pass
    return instruction_text(instruction)


def episode_status(step: int, step_limit: int, verdict: bool | None) -> dict[str, Any]:
    """Combine the official frozen-environment result with the RPent step cap."""
    return {
        "step": step,
        "success": verdict is True,
        "terminated": verdict is True,
        "truncated": verdict is False or (verdict is None and step >= step_limit),
    }


class RoboLabEpisodeEnvFacade(MainThreadServeMixin, RpcFacade):
    """Expose only measurements and one acknowledged absolute-IK action for one slot."""

    def __init__(
        self,
        env,
        instruction: str,
        meta: dict[str, Any],
        cameras: tuple[str, ...] = CAMERAS,
        *,
        slot_id: int = 0,
        runtime: RoboLabEpisodeRuntime | None = None,
        effective_slots: int = 1,
    ) -> None:
        from pxr import UsdGeom

        super().__init__()
        self.env = env
        self.slot_id = int(slot_id)
        self.effective_slots = int(effective_slots)
        self._runtime = runtime
        self.cameras = tuple(cameras)
        self.meta = {
            **meta,
            "cameras": list(self.cameras),
            "camera_dimensions": {
                name: {
                    "height": int(env.scene[name].data.output["rgb"].shape[1]),
                    "width": int(env.scene[name].data.output["rgb"].shape[2]),
                }
                for name in self.cameras
            },
        }
        self.instruction = instruction
        self.step_count = 0
        self._diverged = False
        self._last_finite_motion: dict[str, Any] | None = None
        self.robot = env.scene["robot"]
        self._body_indices = {
            name: self.robot.body_names.index(name)
            for name in ("panda_link0", "base_link", *_JAWS)
        }
        self._finger_index = self.robot.joint_names.index("finger_joint")
        self._elbow_index = (
            self.robot.joint_names.index(_ELBOW_JOINT_NAME)
            if _ELBOW_JOINT_NAME in self.robot.joint_names
            else None
        )
        self._pad_offsets = _pad_offsets(self.robot.cfg.spawn.usd_path)
        self._calibration = self._measure_calibration()
        self._last_finite_motion = self.get_motion_state()
        wrist = _prim(env, env.cfg.scene.wrist_cam, slot_id=self.slot_id)
        if wrist.GetParent().GetName() != "base_link":
            raise ValueError("RoboLab wrist_cam must be attached to the DROID flange")
        # USD matrices use row vectors. Read the fixed camera transform once.
        self._wrist_in_flange = np.asarray(
            UsdGeom.Xformable(wrist).GetLocalTransformation()
        ).T
        self._rpc.update(
            {
                "env.get_env_meta": self.get_env_meta,
                "env.get_task_language": self.get_task_language,
                "env.get_status": self.get_status,
                "env.get_motion_state": self.get_motion_state,
                "env.get_obs": self.get_obs,
                "env.coordinate_calibration": self.coordinate_calibration,
                "env.step": self.step_to,
            }
        )
        self._readonly_methods.update(self._rpc.keys() - {"env.step"})

    def get_env_meta(self) -> dict[str, Any]:
        """Return the fixed task, seed, camera sizes, and step limits."""
        return dict(self.meta)

    def get_task_language(self) -> str:
        """Return the native task instruction."""
        return self.instruction

    def coordinate_calibration(self) -> dict[str, Any]:
        """Return the measured mounting frame and grasp-axis calibration."""
        return self._calibration

    def _root_pose(self) -> tuple[np.ndarray, np.ndarray]:
        data = self.robot.data
        idx = self.slot_id
        return (
            _numpy(data.root_pos_w[idx]),
            rotation_from_wxyz(_numpy(data.root_quat_w[idx])).as_matrix(),
        )

    def _measure_calibration(self) -> dict[str, Any]:
        index = self._body_indices["panda_link0"]
        data = self.robot.data
        idx = self.slot_id
        motion = self.get_motion_state()
        flange_q = np.asarray(motion["flange_quaternion_wxyz"], dtype=np.float64)
        root_q = np.asarray(_numpy(data.root_quat_w[idx]), dtype=np.float64)
        base_q = np.asarray(_numpy(data.body_quat_w[idx, index]), dtype=np.float64)
        if (
            not np.isfinite(flange_q).all()
            or np.linalg.norm(flange_q) < 1e-6
            or not np.isfinite(root_q).all()
            or np.linalg.norm(root_q) < 1e-6
            or not np.isfinite(base_q).all()
            or np.linalg.norm(base_q) < 1e-6
        ):
            raise RuntimeError("RoboLab zero norm quaternions during calibration")
        flange = rotation_from_wxyz(flange_q).as_matrix()
        pads = motion["pad_centres_world_m"]
        left_to_right = flange.T @ (pads[0] - pads[1])
        flange_to_tcp = flange.T @ (
            motion["tcp_world_xyz"] - motion["flange_world_xyz"]
        )
        # Guard against transient post-reset jaw contact jitter that slightly
        # tilts the finger pads before grasp_axes(left_to_right, flange_to_tcp)
        # validates |x_hat @ z_hat| <= 0.1.
        lr_norm = float(np.linalg.norm(left_to_right))
        ft_norm = float(np.linalg.norm(flange_to_tcp))
        cos_xz = (
            abs(float(np.dot(left_to_right, flange_to_tcp)) / (lr_norm * ft_norm))
            if lr_norm > 1e-6 and ft_norm > 1e-6
            else 1.0
        )
        if cos_xz > 0.1 and self._runtime is not None:
            cached_cal = getattr(self._runtime, "_cached_nominal_jaw_cal", None)
            if cached_cal is not None:
                left_to_right, flange_to_tcp = cached_cal
                cos_xz = 0.0
            elif cos_xz <= 0.35 and ft_norm > 1e-6:
                # Project out minor transient axial tilt along flange_to_tcp.
                z_hat = flange_to_tcp / ft_norm
                proj = left_to_right - float(np.dot(left_to_right, z_hat)) * z_hat
                if float(np.linalg.norm(proj)) > 1e-6:
                    left_to_right = proj
                    cos_xz = 0.0
        if cos_xz <= 0.1 and self._runtime is not None:
            if getattr(self._runtime, "_cached_nominal_jaw_cal", None) is None:
                self._runtime._cached_nominal_jaw_cal = (
                    left_to_right.copy(),
                    flange_to_tcp.copy(),
                )
        root_xyz, root_rotation = self._root_pose()
        return {
            "coordinate_calibration": {
                "base_xyz": _numpy(data.body_pos_w[idx, index]).tolist(),
                "base_rotation": rotation_from_wxyz(base_q).as_matrix().tolist(),
                "table_top_xyz": _table_top(self.env, slot_id=idx).tolist(),
                "tcp": "robotiq_inner_contact_pad_midpoint",
            },
            "left_to_right_in_flange": left_to_right.tolist(),
            "flange_to_tcp_in_flange": flange_to_tcp.tolist(),
            "pad_offsets_in_jaw_m": self._pad_offsets.tolist(),
            "control_root_world_xyz": root_xyz.tolist(),
            "control_root_world_rotation": root_rotation.tolist(),
        }

    def get_status(self) -> dict[str, Any]:
        if self._diverged:
            return {
                "step": self.step_count,
                "success": False,
                "terminated": False,
                "truncated": True,
                "score": 0.0,
                "env_end_reason": "physics_diverged",
            }
        verdict = self.env.get_env_results()[self.slot_id]["success"]
        status = episode_status(
            self.step_count, self.meta["max_episode_steps"], verdict
        )
        status["score"] = _read_subtask_score(self.env, self.slot_id)
        return status

    def _readings_finite(
        self, xyz: np.ndarray, quat: np.ndarray, finger_pos: np.ndarray
    ) -> bool:
        if (
            not np.isfinite(xyz).all()
            or not np.isfinite(quat).all()
            or not np.isfinite(finger_pos).all()
        ):
            return False
        norms = np.linalg.norm(quat, axis=-1)
        return bool(np.all(norms >= 1e-6))

    def _apply_ik_damping(self) -> None:
        if self._elbow_index is None:
            return
        try:
            unwrapped = getattr(self.env, "unwrapped", self.env)
            term = unwrapped.action_manager.get_term("arm_action")
            ik_params = term.cfg.controller.ik_params
            elbow_rad = float(
                _numpy(self.robot.data.joint_pos[self.slot_id, self._elbow_index])
            )
            ik_params["lambda_val"] = (
                _IK_DAMPING_STRAIGHT
                if elbow_rad > _ELBOW_STRAIGHT_RAD
                else _IK_DAMPING_DEFAULT
            )
        except Exception:
            pass

    def get_motion_state(self) -> dict[str, Any]:
        if self._diverged and self._last_finite_motion is not None:
            return {**self._last_finite_motion, "status": self.get_status()}
        data = self.robot.data
        idx = self.slot_id
        indices = [self._body_indices[name] for name in ("base_link", *_JAWS)]
        xyz = _numpy(data.body_pos_w[idx, indices])
        quat = _numpy(data.body_quat_w[idx, indices])
        finger_raw = _numpy(data.joint_pos[idx, self._finger_index])
        if not self._readings_finite(xyz, quat, finger_raw):
            self._diverged = True
            if self._runtime is not None:
                self._runtime._slot_diverged.add(idx)
                self._runtime._scene_failed = True
            if self._last_finite_motion is not None:
                return {**self._last_finite_motion, "status": self.get_status()}
            raise RuntimeError("RoboLab physics diverged on initial state")
        pads = xyz[1:] + rotation_from_wxyz(quat[1:]).apply(self._pad_offsets)
        native_close = float(finger_raw) / (np.pi / 4)
        state = {
            "flange_world_xyz": xyz[0],
            "flange_quaternion_wxyz": quat[0],
            "tcp_world_xyz": pads.mean(axis=0),
            "pad_centres_world_m": pads,
            "opening": float(np.clip(1 - native_close, 0, 1)),
            "status": self.get_status(),
        }
        self._last_finite_motion = state
        return state

    def get_obs(self) -> dict[str, Any]:
        if self._runtime is not None:
            self._runtime.flush_render_if_dirty()
        idx = self.slot_id
        frames = {}
        for name in self.cameras:
            data = self.env.scene[name].data
            camera_to_world = np.eye(4)
            if name == "wrist_cam":
                # IsaacLab 2.2 reads camera poses from USD, which retains the
                # authored arm pose with Fabric enabled. RTX renders the live arm.
                index = self._body_indices["base_link"]
                robot = self.robot.data
                camera_to_world[:3, :3] = rotation_from_wxyz(
                    _numpy(robot.body_quat_w[idx, index])
                ).as_matrix()
                camera_to_world[:3, 3] = _numpy(robot.body_pos_w[idx, index])
                camera_to_world = compose_transforms(
                    camera_to_world, self._wrist_in_flange
                )
            else:
                camera_to_world[:3, :3] = rotation_from_wxyz(
                    _numpy(data.quat_w_opengl[idx])
                ).as_matrix()
                camera_to_world[:3, 3] = _numpy(data.pos_w[idx])
            frames[name] = {
                "color": _numpy(data.output["rgb"][idx, ..., :3]),
                "distance_to_image_plane": _numpy(
                    data.output["distance_to_image_plane"][idx, ..., 0]
                ),
                "intrinsic_matrix": _numpy(data.intrinsic_matrices[idx]),
                "camera_to_world": camera_to_world,
            }
        return {"vision": frames, "status": self.get_status()}

    def step_to(self, xyz, quaternion_wxyz, opening, expected_step) -> dict[str, Any]:
        """Validate a world setpoint, advance this slot once, and return measured state."""
        import torch

        if expected_step != self.step_count:
            raise ValueError(
                f"RoboLab step mismatch: expected {expected_step}, "
                f"server is at {self.step_count}"
            )
        status = self.get_status()
        if status["terminated"] or status["truncated"]:
            raise ValueError("RoboLab episode has ended")
        xyz, quat = (
            np.asarray(xyz, dtype=float),
            np.asarray(quaternion_wxyz, dtype=float),
        )
        if (
            xyz.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(xyz).all()
            or not np.isfinite(quat).all()
            or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)
            or not 0 <= opening <= 1
        ):
            raise ValueError(
                "RoboLab expects finite xyz, unit WXYZ, and opening in [0, 1]"
            )
        action = root_control_action(
            xyz,
            rotation_from_wxyz(quat).as_matrix(),
            opening,
            *self._root_pose(),
        )
        self._apply_ik_damping()
        try:
            if self._runtime is not None:
                self._runtime.step_slot(self.slot_id, action)
            else:
                self.env.step(
                    torch.as_tensor(
                        action[None, :], dtype=torch.float32, device=self.env.device
                    )
                )
        except torch.linalg.LinAlgError:
            self.step_count += 1
            self._diverged = True
            if self._runtime is not None:
                self._runtime._slot_diverged.add(self.slot_id)
                self._runtime._scene_failed = True
            return self.get_motion_state()
        self.step_count += 1
        return self.get_motion_state()


def resolve_robolab_shoulder_camera(
    task: str,
    seed: int,
    *,
    shoulder_camera: str | None = None,
    randomize_shoulder_camera: bool = False,
) -> str:
    """Resolve the active RoboLab over-shoulder camera deterministically for ``(task, seed)``."""
    import hashlib

    env_rand = os.environ.get("RPENT_ROBOLAB_RANDOMIZE_SHOULDER", "").strip().lower()
    use_rand = bool(randomize_shoulder_camera) or env_rand in {"1", "true", "yes"}
    if shoulder_camera in {
        "over_shoulder_left_camera",
        "over_shoulder_right_camera",
    }:
        return shoulder_camera
    if shoulder_camera == "random" or use_rand:
        digest = hashlib.sha256(f"{task}:{int(seed)}".encode()).digest()
        return (
            "over_shoulder_right_camera"
            if (digest[0] & 1)
            else "over_shoulder_left_camera"
        )
    return "over_shoulder_left_camera"


def _apply_single_env_physx_cfg(cfg: Any) -> None:
    """Shrink multi-env PhysX GPU buffer capacities to ample single-env sizes without touching solver physics."""
    scene_cfg = getattr(cfg, "scene", None)
    if int(getattr(scene_cfg, "num_envs", 1) or 1) != 1:
        return
    physx = getattr(getattr(cfg, "sim", None), "physx", None)
    if physx is None:
        return
    for attr_name, target_cap in _SINGLE_ENV_PHYSX_CAPACITIES.items():
        if hasattr(physx, attr_name):
            cur = getattr(physx, attr_name)
            if isinstance(cur, int) and cur > target_cap:
                setattr(physx, attr_name, int(target_cap))


def _apply_fast_render_cfg(cfg: Any, *, native_recording: bool = False) -> None:
    """Configure IsaacLab RenderCfg for fast RL mode while keeping NRD direct/GI denoising intact."""
    render_cfg = getattr(getattr(cfg, "sim", None), "render", None)
    if render_cfg is not None:
        if hasattr(render_cfg, "rendering_mode"):
            render_cfg.rendering_mode = "balanced"
        if hasattr(render_cfg, "enable_dlssg"):
            render_cfg.enable_dlssg = False
        if hasattr(render_cfg, "enable_ambient_occlusion"):
            render_cfg.enable_ambient_occlusion = False
        if hasattr(render_cfg, "enable_reflections"):
            render_cfg.enable_reflections = False
        if hasattr(render_cfg, "dlss_mode"):
            # IsaacLab RenderCfg.dlss_mode is int | None: 0=Performance, 1=Balanced, 2=Quality, 3=Auto.
            render_cfg.dlss_mode = 0
    if not native_recording:
        viewer = getattr(cfg, "viewer", None)
        if viewer is not None and hasattr(viewer, "resolution"):
            viewer.resolution = (64, 64)


def _install_contact_object_guard() -> None:
    """Filter phantom ``contact_object_list`` names absent from the USD scene."""
    from robolab.core.environments import config as robolab_cfg_mod
    from robolab.core.sensors import contact_sensor_utils

    orig = contact_sensor_utils.create_contact_sensors
    if getattr(orig, "_rpent_sanitized", False):
        return

    def _safe_create_contact_sensors(env_cfg):
        objs = getattr(env_cfg, "contact_object_list", None)
        scene = getattr(env_cfg, "scene", None)
        if objs and scene is not None:
            missing = [name for name in objs if not hasattr(scene, name)]
            if missing:
                logger.warning(
                    "RoboLab task %s declares missing scene contact objects %s; skipping them",
                    getattr(env_cfg, "_task_name", type(env_cfg).__name__),
                    missing,
                )
                env_cfg.contact_object_list = [
                    name for name in objs if hasattr(scene, name)
                ]
        return orig(env_cfg)

    _safe_create_contact_sensors._rpent_sanitized = True  # type: ignore[attr-defined]
    contact_sensor_utils.create_contact_sensors = _safe_create_contact_sensors
    robolab_cfg_mod.create_contact_sensors = _safe_create_contact_sensors


class RoboLabEpisodeRuntime:
    """PEAR single-slot IsaacLab RoboLab DROID runtime (1 App = 1 slot + CUDA MPS)."""

    def __init__(
        self,
        *,
        cuda_device: int | None,
        scratch_dir: Path | None = None,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
    ) -> None:
        if int(slots_per_worker) > 1:
            raise ValueError("RoboLab PEAR runtime requires slots_per_worker == 1")
        require_isaac_eula()
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self._render_quality = _resolve_render_quality(render_quality)
        self._slots_per_worker = 1
        self._default_render_size = (
            (640, 360) if self._render_quality == "fast" else (768, 432)
        )

        kit_parts = list(_COMMON_KIT_FLAGS)
        portable_root = os.environ.get("RPENT_ISAAC_PORTABLE_ROOT", "").strip()
        if portable_root:
            kit_parts.extend(["--portable", "--portable-root", portable_root])
        if self._render_quality == "fast":
            kit_parts.extend(_FAST_KIT_FLAGS)
        if cuda_device is not None:
            configure_cuda_visible_devices(cuda_device)
            kit_parts.append(f"--/renderer/activeGpu={cuda_device}")
        extra_kit_args = os.environ.get("RPENT_ISAAC_KIT_ARGS", "").strip()
        if extra_kit_args:
            kit_parts.append(extra_kit_args)
        kit_args = " ".join(kit_parts)

        import cv2  # noqa: F401  # Load OpenCV before Kit, as RoboLab does.
        from isaaclab.app import AppLauncher

        self.device = cuda_device
        self._scratch_dir = scratch_dir
        if scratch_dir is not None:
            scratch_dir.mkdir(exist_ok=True)
        self._app = launch_isaac_app(
            AppLauncher,
            headless=True,
            enable_cameras=True,
            device="cuda:0",
            renderer="realtime",
            kit_args=kit_args,
        )
        self._scene: Any = None
        self._scene_key: tuple[Any, ...] | None = None
        self._native_episode_length_s: float = 0.0
        self._step_dt: float = 0.0
        self._active_cameras: tuple[str, ...] = CAMERAS
        self._instruction: str = ""
        self._defer_render: bool = True
        self._render_dirty: bool = True
        self._scratch: TemporaryDirectory[str] | None = None
        self._scene_failed = False
        self._slot_diverged: set[int] = set()
        self._slot_last_action: dict[int, np.ndarray] = {}
        self._active_session: str | None = None

    def flush_render_if_dirty(self) -> None:
        """Execute RTX render passes + camera readback when scene state changed."""
        if not self._render_dirty or self._scene is None:
            return
        env = self._scene
        for _ in range(_RENDER_FLUSH_FRAMES):
            env.sim.render()
        for name in self._active_cameras:
            sensor = env.scene[name]
            update_fn = getattr(sensor, "update", None)
            if callable(update_fn):
                update_fn(0.0, force_recompute=True)
        self._render_dirty = False

    def _default_hold_action(self, env: Any, slot_id: int) -> np.ndarray:
        """Compute a zero-motion hold action for ``slot_id``."""
        cached = self._slot_last_action.get(slot_id)
        if cached is not None:
            return cached
        robot = env.scene["robot"]
        base_idx = robot.body_names.index("base_link")
        finger_idx = robot.joint_names.index("finger_joint")
        flange_xyz = _numpy(robot.data.body_pos_w[slot_id, base_idx])
        flange_quat = _numpy(robot.data.body_quat_w[slot_id, base_idx])
        root_xyz = _numpy(robot.data.root_pos_w[slot_id])
        root_quat = _numpy(robot.data.root_quat_w[slot_id])
        if (
            not np.isfinite(flange_xyz).all()
            or not np.isfinite(flange_quat).all()
            or float(np.linalg.norm(flange_quat)) < 1e-6
            or not np.isfinite(root_xyz).all()
            or not np.isfinite(root_quat).all()
            or float(np.linalg.norm(root_quat)) < 1e-6
        ):
            return np.zeros(7, dtype=np.float64)
        root_rot = rotation_from_wxyz(root_quat).as_matrix()
        native_close = float(_numpy(robot.data.joint_pos[slot_id, finger_idx])) / (
            np.pi / 4
        )
        opening = float(np.clip(1.0 - native_close, 0.0, 1.0))
        return root_control_action(
            flange_xyz,
            rotation_from_wxyz(flange_quat).as_matrix(),
            opening,
            root_xyz,
            root_rot,
        )

    def step_slot(self, slot_id: int, action: np.ndarray) -> None:
        """Step the single-slot RoboLab scene with deferred camera rendering."""
        import torch

        env = self._scene
        if env is None:
            raise RuntimeError("RoboLab scene is not initialized")
        self._slot_last_action[slot_id] = np.asarray(action, dtype=np.float64).copy()
        tensor = torch.as_tensor(
            action[None, :], dtype=torch.float32, device=env.device
        )
        with _suppress_sim_render(env, enabled=self._defer_render):
            env.step(tensor)
        self._render_dirty = True

    @property
    def retained_case(self) -> str | None:
        """Identify the warm-loaded ``robolab:<task>:<shoulder>`` scene available for fast reset."""
        if (
            self._scene is None
            or self._scene_key is None
            or self._scene_failed
            or self._slot_diverged
        ):
            return None
        task_name, active_shoulder, _w, _h, native_recording = self._scene_key
        if native_recording:
            return None
        return f"robolab:{task_name}:{active_shoulder}"

    def evict_idle(self) -> None:
        """Release any retained scene on an idle worker."""
        self._release_scene()

    def _reset_scene(self, seed: int, *, initial: bool = False) -> None:
        env = self._scene
        try:
            unwrapped = getattr(env, "unwrapped", env)
            term = unwrapped.action_manager.get_term("arm_action")
            term.cfg.controller.ik_params["lambda_val"] = _IK_DAMPING_DEFAULT
            ik_ctrl = getattr(term, "_ik_controller", None)
            if ik_ctrl is not None and callable(getattr(ik_ctrl, "reset", None)):
                ik_ctrl.reset()
            proc_act = getattr(term, "_processed_actions", None)
            if proc_act is not None and callable(getattr(proc_act, "zero_", None)):
                proc_act.zero_()
        except Exception:
            pass
        try:
            articulations = getattr(getattr(env, "scene", None), "articulations", None)
            if isinstance(articulations, dict):
                for art in articulations.values():
                    data = getattr(art, "data", None)
                    def_pos = getattr(data, "default_joint_pos", None)
                    def_vel = getattr(data, "default_joint_vel", None)
                    if def_pos is not None and callable(
                        getattr(art, "set_joint_position_target", None)
                    ):
                        art.set_joint_position_target(def_pos.clone())
                    if def_vel is not None and callable(
                        getattr(art, "set_joint_velocity_target", None)
                    ):
                        art.set_joint_velocity_target(def_vel.clone())
                    if def_pos is not None and callable(
                        getattr(art, "set_joint_effort_target", None)
                    ):
                        art.set_joint_effort_target(def_pos.clone().zero_())
        except Exception:
            pass
        ws_mod = sys.modules.get("robolab.core.world.world_state")
        global_world = (
            getattr(ws_mod, "_global_world", None) if ws_mod is not None else None
        )
        pred_state = getattr(global_world, "_predicate_state", None)
        if isinstance(pred_state, dict):
            pred_state.clear()
        rm = getattr(env, "recorder_manager", None)
        if rm is not None and callable(getattr(rm, "clear", None)):
            try:
                rm.clear()
            except Exception:
                pass
        with _suppress_sim_render(env, enabled=self._defer_render and not initial):
            env.reset_eval_state()
            env.reset(seed=int(seed))
        _reset_subtask_tracker(env, [0])
        self._slot_diverged.clear()
        self._slot_last_action.clear()
        self._render_dirty = True

    def open_episode(
        self,
        *,
        task: str,
        seed: int,
        max_episode_steps: int,
        save_dir: Path | None,
        render_width: int | None = None,
        render_height: int | None = None,
        shoulder_camera: str | None = None,
        randomize_shoulder_camera: bool = False,
        session_id: str | None = None,
    ) -> RoboLabEpisodeEnvFacade:
        """Open (or warm-reuse) a single-slot seeded RoboLab episode."""
        if max_episode_steps <= 0:
            raise ValueError("max episode steps must be positive")
        if self._scene_failed:
            raise RuntimeError(
                "RoboLab scene initialization failed; restart the worker"
            )

        import copy
        import inspect

        from robolab.constants import set_output_dir
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.registrations.droid.auto_env_registrations_abs_ik import (
            auto_register_droid_abs_ik_envs,
        )

        active_shoulder = resolve_robolab_shoulder_camera(
            task,
            int(seed),
            shoulder_camera=shoulder_camera,
            randomize_shoulder_camera=randomize_shoulder_camera,
        )
        active_cameras = (active_shoulder, "wrist_cam")

        width = int(render_width or self._default_render_size[0])
        height = int(render_height or self._default_render_size[1])
        native_recording = save_dir is not None
        scene_key = (task, active_shoulder, width, height, native_recording)

        if (
            self._scene is not None
            and self._scene_key == scene_key
            and not self._slot_diverged
        ):
            step_dt = float(getattr(self, "_step_dt", 0.0) or 0.0)
            native_len_s = float(getattr(self, "_native_episode_length_s", 0.0) or 0.0)
            if step_dt > 0.0 and native_len_s > 0.0 and hasattr(self._scene, "cfg"):
                self._scene.cfg.episode_length_s = max(
                    native_len_s,
                    float(max_episode_steps) * step_dt,
                )
            self._reset_scene(int(seed))
            self.flush_render_if_dirty()
            self._active_session = session_id or "__default__"
            return RoboLabEpisodeEnvFacade(
                self._scene,
                self._instruction,
                {
                    "task": task,
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                    "native_max_episode_steps": int(self._scene.max_episode_length),
                    "device_id": self.device,
                    "num_envs": 1,
                    "slot_id": 0,
                },
                cameras=self._active_cameras,
                slot_id=0,
                runtime=self,
                effective_slots=1,
            )

        self._release_scene()

        try:
            if save_dir is None:
                self._scratch = TemporaryDirectory(
                    prefix="episode-", dir=self._scratch_dir
                )
                save_dir = Path(self._scratch.name)
            save_dir.mkdir(parents=True, exist_ok=True)
            set_output_dir(str(save_dir))
            _install_contact_object_guard()
            auto_register_droid_abs_ik_envs(task=task)
            cfg = parse_env_cfg(
                task,
                device="cuda:0",
                seed=int(seed),
                num_envs=1,
                use_fabric=True,
            )
            _apply_single_env_physx_cfg(cfg)
            if self._render_quality == "fast":
                _apply_fast_render_cfg(cfg, native_recording=native_recording)
            step_dt = float(getattr(cfg.sim, "dt", 0.0)) * int(
                getattr(cfg.decimation, "value", getattr(cfg, "decimation", 0))
            )
            native_episode_length_s = float(
                getattr(cfg, "episode_length_s", 0.0) or 0.0
            )
            if step_dt > 0:
                cfg.episode_length_s = max(
                    native_episode_length_s,
                    float(max_episode_steps) * step_dt,
                )
            if not native_recording:
                if getattr(cfg, "subtasks", None) is not None:
                    import robolab.constants
                    from isaaclab.managers import (
                        DatasetExportMode,
                        RecorderManagerBaseCfg,
                    )
                    from isaaclab.utils import configclass
                    from robolab.core.events.subtask_recorder import (
                        SubtaskCompletionRecorderCfg,
                    )

                    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True

                    @configclass
                    class _InMemorySubtaskRecorderCfg(RecorderManagerBaseCfg):
                        record_subtask_completion: SubtaskCompletionRecorderCfg = (
                            SubtaskCompletionRecorderCfg()
                        )
                        dataset_export_dir_path: str = str(save_dir)
                        dataset_filename: str = "subtask_only.hdf5"
                        dataset_export_mode: DatasetExportMode = (
                            DatasetExportMode.EXPORT_NONE
                        )

                    cfg.recorders = _InMemorySubtaskRecorderCfg()
                else:
                    cfg.recorders = None
                if hasattr(cfg, "observations") and hasattr(
                    cfg.observations, "image_obs"
                ):
                    cfg.observations.image_obs = None
                if hasattr(cfg.scene, "lazy_sensor_update"):
                    cfg.scene.lazy_sensor_update = True
            if hasattr(cfg.scene, "egocentric_mirrored_camera"):
                cfg.scene.egocentric_mirrored_camera = None
            if hasattr(cfg, "observations") and hasattr(
                cfg.observations, "viewport_cam"
            ):
                cfg.observations.viewport_cam = None

            if active_shoulder == "over_shoulder_right_camera":
                from robolab.variations.camera import OverShoulderRightCameraCfg

                cfg.scene.over_shoulder_right_camera = copy.deepcopy(
                    OverShoulderRightCameraCfg().over_shoulder_right_camera
                )
                if hasattr(cfg.scene, "over_shoulder_left_camera"):
                    cfg.scene.over_shoulder_left_camera = None
                image_obs = getattr(
                    getattr(cfg, "observations", None), "image_obs", None
                )
                if image_obs is not None:
                    for attr_name in list(vars(image_obs)):
                        term = getattr(image_obs, attr_name, None)
                        params = getattr(term, "params", None)
                        if isinstance(params, dict):
                            sc = params.get("sensor_cfg")
                            if getattr(sc, "name", None) == "over_shoulder_left_camera":
                                sc.name = "over_shoulder_right_camera"

            for name in active_cameras:
                camera = getattr(cfg.scene, name)
                camera.width = width
                camera.height = height
                camera.data_types = list(
                    dict.fromkeys((*camera.data_types, "distance_to_image_plane"))
                )

            create_kwargs: dict[str, Any] = {
                "policy": "rpent",
                "renderer": "realtime",
            }
            if self._render_quality == "fast":
                try:
                    if "rendering_mode" in inspect.signature(create_env).parameters:
                        create_kwargs["rendering_mode"] = "balanced"
                except (TypeError, ValueError):
                    pass
            env, cfg = create_env(cfg, **create_kwargs)
            self._scene = env
            self._scene_key = scene_key
            self._native_episode_length_s = native_episode_length_s
            self._step_dt = step_dt
            self._active_cameras = active_cameras
            self._instruction = _resolve_robolab_instruction(
                cfg.instruction, tier="specific"
            )
            self._defer_render = not native_recording
            self._reset_scene(int(seed), initial=True)
            self.flush_render_if_dirty()

            self._active_session = session_id or "__default__"
            return RoboLabEpisodeEnvFacade(
                env,
                self._instruction,
                {
                    "task": task,
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                    "native_max_episode_steps": int(env.max_episode_length),
                    "device_id": self.device,
                    "num_envs": 1,
                    "slot_id": 0,
                },
                cameras=active_cameras,
                slot_id=0,
                runtime=self,
                effective_slots=1,
            )
        except BaseException:
            self._scene_failed = True
            try:
                self._release_scene()
            except Exception:
                logger.exception("RoboLab could not release a failed scene")
            raise

    def _release_scene(self) -> None:
        env, self._scene = self._scene, None
        scratch, self._scratch = self._scratch, None
        self._scene_key = None
        self._native_episode_length_s = 0.0
        self._step_dt = 0.0
        self._active_session = None
        self._slot_diverged.clear()
        self._slot_last_action.clear()
        self._render_dirty = True
        try:
            if env is not None:
                from robolab.core.environments.runtime import end_episode
                from robolab.core.world.world_state import clear_world_cache

                try:
                    _destroy_scene_cameras(env)
                finally:
                    try:
                        end_episode(env)
                    finally:
                        try:
                            env.close()
                        finally:
                            clear_world_cache()
                try:
                    import omni.usd

                    omni.usd.get_context().new_stage()
                    if self._app is not None:
                        self._app.update()
                except Exception:
                    pass
                gc.collect()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
        finally:
            if scratch is not None:
                scratch.cleanup()

    def close_slot(self, session_id: str) -> None:
        """Release the active single-slot episode while keeping healthy scenes warm."""
        if self._active_session == session_id:
            self._active_session = None
        self._slot_last_action.clear()
        if self._scene_failed or self._slot_diverged:
            self._scene_failed = True
            self._release_scene()
            raise RuntimeError(
                "RoboLab scene initialization failed; restart the worker"
            )

    def close_episode(self) -> None:
        self.close_slot(self._active_session or "__default__")

    def close(self) -> None:
        """Release the scene and Isaac application."""
        try:
            self._release_scene()
        finally:
            if self._app is not None:
                app, self._app = self._app, None
                app.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native RoboLab DROID env RPC server")
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument("--render-quality", choices=("high", "fast"), default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_episode_steps <= 0:
        raise ValueError("max episode steps must be positive")
    runtime = RoboLabEpisodeRuntime(
        cuda_device=args.cuda_device, render_quality=args.render_quality
    )
    try:
        facade = runtime.open_episode(
            task=args.task,
            seed=args.seed,
            max_episode_steps=args.max_episode_steps,
            save_dir=args.save_dir,
        )
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
