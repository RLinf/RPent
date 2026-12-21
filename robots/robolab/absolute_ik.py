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

"""Control one RoboLab scene with absolute DROID end-effector poses.

The standard RoboLab server steps joint targets. R1 needs Isaac's IK controller
and live grasp measurements on the simulation thread.
"""

from __future__ import annotations

import gc
import os
import shlex
import sys
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from robots.robolab.geometry import inner_pad_center, root_control_action
from rpent.components.env.isaac import require_isaac_eula
from rpent.spatial.orientation import quat_to_rotmat
from rpent.spatial.transforms import compose_transforms
from rpent.utils.logging import get_logger

CAMERAS = ("over_shoulder_left_camera", "wrist_cam")


logger = get_logger(__name__)

_JAWS = ("left_inner_finger", "right_inner_finger")
_GRIPPER_PATH = "Gripper/Robotiq_2F_85"
_PAD_MESH = "Defeatured_2F_85_PAD_OPEN_fingertipsstep"

# Keep denoising and texture streaming enabled for the planner images.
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
# RoboLab defaults to buffers sized for thousands of concurrent environments.
_SINGLE_ENV_PHYSX_CAPACITIES: dict[str, int] = {
    "gpu_temp_buffer_capacity": 2**24,
    "gpu_heap_capacity": 2**25,
    "gpu_collision_stack_size": 2**25,
    "gpu_max_rigid_contact_count": 2**19,
    "gpu_max_rigid_patch_count": 2**15,
    "gpu_found_lost_pairs_capacity": 2**18,
    "gpu_found_lost_aggregate_pairs_capacity": 2**19,
    "gpu_total_aggregate_pairs_capacity": 2**18,
    "gpu_max_soft_body_contacts": 2**17,
    "gpu_max_particle_contacts": 2**17,
    "gpu_max_num_partitions": 4,
}
_COMMON_KIT_FLAGS = (
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/physics/cudaDevice=0",
    "--/physics/numThreads=2",
    "--/persistent/physics/numThreads=2",
)
# DROID absolute-IK straight-elbow damping (panda_joint4 > -1.0 -> 0.05 else 0.01).
_ELBOW_JOINT_NAME = "panda_joint4"
_ELBOW_STRAIGHT_RAD = -1.0
_IK_DAMPING_DEFAULT = 0.01
_IK_DAMPING_STRAIGHT = 0.05
# Multiple render passes after suppressed stepping flush DLAA/TAA temporal history
# cleanly on moving wrist cameras and eliminate first-frame speckle noise.
_RENDER_FLUSH_FRAMES = 3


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
    sim = getattr(env, "sim", None)
    if not enabled or not hasattr(sim, "render"):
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
                    logger.warning(
                        "Unable to detach a RoboLab camera annotator", exc_info=True
                    )
        rp = getattr(sensor, "_render_product", None)
        if rp is not None and hasattr(rp, "destroy"):
            try:
                rp.destroy()
            except Exception:
                logger.warning(
                    "Unable to destroy a RoboLab render product", exc_info=True
                )


def _find_subtask_term(env: Any) -> Any:
    """Locate ``SubtaskCompletionRecorderTerm`` on ``env.recorder_manager`` if active."""
    rm = getattr(env, "recorder_manager", None)
    if rm is None:
        return None
    try:
        from robolab.core.events.subtask_recorder import SubtaskCompletionRecorderTerm

        get_term = getattr(rm, "get_term", None)
        if callable(get_term):
            term = get_term(SubtaskCompletionRecorderTerm)
            if term is not None:
                return term
    except (ImportError, KeyError, TypeError, ValueError):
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
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(val):
        return 0.0
    return float(np.clip(val, 0.0, 1.0))


def _reset_subtask_tracker(env: Any, env_ids: list[int]) -> None:
    """Reset per-slot ``SubtaskStateMachine``, ``EventTracker``, and cached error/info buffers."""
    term = _find_subtask_term(env)
    if term is None or not env_ids:
        return
    # The native reset also clears the event tracker and per-slot event history.
    term.reset(env_ids=env_ids)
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
        raw = selected.get(tier)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    except (KeyError, ValueError, TypeError):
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


class RoboLabEpisode:
    """Expose only measurements and one acknowledged absolute-IK action for one slot."""

    def __init__(
        self,
        env: Any,
        instruction: str,
        meta: dict[str, Any],
        cameras: tuple[str, ...] = CAMERAS,
        *,
        runtime: RoboLabEpisodeRuntime,
    ) -> None:
        """Bind a single initialized RoboLab Isaac environment slot for one episode."""
        from pxr import UsdGeom

        self.env = env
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
        wrist = _prim(env, env.cfg.scene.wrist_cam, slot_id=0)
        if wrist.GetParent().GetName() != "base_link":
            raise ValueError("RoboLab wrist_cam must be attached to the DROID flange")
        # USD matrices use row vectors. Read the fixed camera transform once.
        self._wrist_in_flange = np.asarray(
            UsdGeom.Xformable(wrist).GetLocalTransformation()
        ).T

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
        idx = 0
        return (
            _numpy(data.root_pos_w[idx]),
            quat_to_rotmat(_numpy(data.root_quat_w[idx])),
        )

    def _measure_calibration(self) -> dict[str, Any]:
        index = self._body_indices["panda_link0"]
        data = self.robot.data
        idx = 0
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
        flange = quat_to_rotmat(flange_q)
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
        if cos_xz > 0.1:
            cached_cal = self._runtime._cached_nominal_jaw_cal
            if (
                cached_cal is not None
                and lr_norm > 1e-6
                and ft_norm > 1e-6
                and cos_xz <= 0.35
            ):
                left_to_right, flange_to_tcp = cached_cal
            elif cos_xz <= 0.35 and ft_norm > 1e-6:
                # Project out minor transient axial tilt along flange_to_tcp.
                z_hat = flange_to_tcp / ft_norm
                proj = left_to_right - float(np.dot(left_to_right, z_hat)) * z_hat
                if float(np.linalg.norm(proj)) > 1e-6:
                    left_to_right = proj
        elif self._runtime._cached_nominal_jaw_cal is None:
            self._runtime._cached_nominal_jaw_cal = (
                left_to_right.copy(),
                flange_to_tcp.copy(),
            )
        return {
            "coordinate_calibration": {
                "base_xyz": _numpy(data.body_pos_w[idx, index]).tolist(),
                "base_rotation": quat_to_rotmat(base_q).tolist(),
                "table_top_xyz": _table_top(self.env, slot_id=idx).tolist(),
                "tcp": "robotiq_inner_contact_pad_midpoint",
            },
            "left_to_right_in_flange": left_to_right.tolist(),
            "flange_to_tcp_in_flange": flange_to_tcp.tolist(),
        }

    def get_status(self) -> dict[str, Any]:
        """Return the episode step count, verdict flags, and normalized subtask score."""
        if self._diverged:
            return {
                "step": self.step_count,
                "success": False,
                "terminated": False,
                "truncated": True,
                "score": 0.0,
                "env_end_reason": "physics_diverged",
            }
        verdict = self.env.get_env_results()[0]["success"]
        status = episode_status(
            self.step_count, self.meta["max_episode_steps"], verdict
        )
        status["score"] = _read_subtask_score(self.env, 0)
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
        unwrapped = getattr(self.env, "unwrapped", self.env)
        term = unwrapped.action_manager.get_term("arm_action")
        ik_params = term.cfg.controller.ik_params
        elbow_rad = float(_numpy(self.robot.data.joint_pos[0, self._elbow_index]))
        ik_params["lambda_val"] = (
            _IK_DAMPING_STRAIGHT
            if elbow_rad > _ELBOW_STRAIGHT_RAD
            else _IK_DAMPING_DEFAULT
        )

    def get_motion_state(self) -> dict[str, Any]:
        """Read current world flange pose, contact-pad TCP, gripper opening, and status."""
        if self._diverged and self._last_finite_motion is not None:
            return {**self._last_finite_motion, "status": self.get_status()}
        data = self.robot.data
        idx = 0
        indices = [self._body_indices[name] for name in ("base_link", *_JAWS)]
        xyz = _numpy(data.body_pos_w[idx, indices])
        quat = _numpy(data.body_quat_w[idx, indices])
        finger_raw = _numpy(data.joint_pos[idx, self._finger_index])
        if not self._readings_finite(xyz, quat, finger_raw):
            self._diverged = True
            self._runtime._scene_failed = True
            if self._last_finite_motion is not None:
                return {**self._last_finite_motion, "status": self.get_status()}
            raise RuntimeError("RoboLab physics diverged on initial state")
        pads = xyz[1:] + np.stack(
            [
                quat_to_rotmat(q) @ offset
                for q, offset in zip(quat[1:], self._pad_offsets, strict=True)
            ]
        )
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
        """Flush deferred RTX rendering and return calibrated RGB-D frames and status."""
        motion = self.get_motion_state()
        self._runtime.flush_render_if_dirty()
        idx = 0
        frames = {}
        for name in self.cameras:
            data = self.env.scene[name].data
            camera_to_world = np.eye(4)
            if name == "wrist_cam":
                # IsaacLab 2.2 reads camera poses from USD, which retains the
                # authored arm pose with Fabric enabled. RTX renders the live arm.
                camera_to_world[:3, :3] = quat_to_rotmat(
                    motion["flange_quaternion_wxyz"]
                )
                camera_to_world[:3, 3] = motion["flange_world_xyz"]
                camera_to_world = compose_transforms(
                    camera_to_world, self._wrist_in_flange
                )
            else:
                camera_to_world[:3, :3] = quat_to_rotmat(
                    _numpy(data.quat_w_opengl[idx])
                )
                camera_to_world[:3, 3] = _numpy(data.pos_w[idx])
            frames[name] = {
                "color": _numpy(data.output["rgb"][idx, ..., :3]),
                "distance_to_image_plane": _numpy(
                    data.output["distance_to_image_plane"][idx, ..., 0]
                ),
                "intrinsic_matrix": _numpy(data.intrinsic_matrices[idx]),
                "camera_to_world": camera_to_world,
            }
        return {"vision": frames, "status": motion["status"]}

    def step_to(
        self,
        xyz: Any,
        quaternion_wxyz: Any,
        opening: float,
        expected_step: int,
    ) -> dict[str, Any]:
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
            quat_to_rotmat(quat),
            opening,
            *self._root_pose(),
        )
        self._apply_ik_damping()
        try:
            self._runtime.step(action)
        except torch.linalg.LinAlgError:
            self.step_count += 1
            self._diverged = True
            self._runtime._scene_failed = True
            return self.get_motion_state()
        self.step_count += 1
        return self.get_motion_state()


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


def _apply_fast_render_cfg(cfg: Any) -> None:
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
    viewer = getattr(cfg, "viewer", None)
    if hasattr(viewer, "resolution"):
        viewer.resolution = (64, 64)


class RoboLabEpisodeRuntime:
    """Own the Kit application and at most one reusable DROID scene."""

    def __init__(self, *, render_quality: str = "fast") -> None:
        require_isaac_eula()
        self._render_quality = render_quality
        self._default_render_size = (
            (640, 360) if self._render_quality == "fast" else (768, 432)
        )

        kit_parts = list(_COMMON_KIT_FLAGS)
        portable_root = os.environ.get("RPENT_ISAAC_PORTABLE_ROOT", "").strip()
        if portable_root:
            kit_parts.extend(
                ["--portable", f"--portable-root={shlex.quote(portable_root)}"]
            )
        if self._render_quality == "fast":
            kit_parts.extend(_FAST_KIT_FLAGS)
        extra_kit_args = os.environ.get("RPENT_ISAAC_KIT_ARGS", "").strip()
        extra_tokens = shlex.split(extra_kit_args) if extra_kit_args else []
        has_active_gpu_override = any(
            token == "--/renderer/activeGpu"
            or token.startswith("--/renderer/activeGpu=")
            for token in extra_tokens
        )
        first_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if not has_active_gpu_override and first_gpu:
            if first_gpu.isascii() and first_gpu.isdigit():
                kit_parts.append(f"--/renderer/activeGpu={first_gpu}")
            else:
                logger.warning(
                    "CUDA_VISIBLE_DEVICES=%r is not a numeric GPU index; pass "
                    "--/renderer/activeGpu in RPENT_ISAAC_KIT_ARGS if Vulkan selects the wrong GPU",
                    first_gpu,
                )
        if extra_kit_args:
            kit_parts.append(extra_kit_args)
        kit_args = " ".join(kit_parts)

        import cv2  # noqa: F401  # Load OpenCV before Kit, as RoboLab does.
        from isaaclab.app import AppLauncher

        self._app = AppLauncher(
            headless=True,
            enable_cameras=True,
            device="cuda:0",
            renderer="realtime",
            kit_args=kit_args,
        ).app
        self._scene: Any = None
        self._scene_key: tuple[Any, ...] | None = None
        self._native_episode_length_s: float = 0.0
        self._step_dt: float = 0.0
        self._active_cameras: tuple[str, ...] = CAMERAS
        self._instruction: str = ""
        self._render_dirty: bool = True
        self._scratch: TemporaryDirectory[str] | None = None
        self._scene_failed = False
        self._cached_nominal_jaw_cal: tuple[np.ndarray, np.ndarray] | None = None

    def flush_render_if_dirty(self) -> None:
        """Execute RTX render passes + camera readback when scene state changed."""
        if not self._render_dirty or self._scene is None or self._scene_failed:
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

    def step(self, action: np.ndarray) -> None:
        """Step the single-slot RoboLab scene with deferred camera rendering."""
        import torch

        env = self._scene
        if env is None:
            raise RuntimeError("RoboLab scene is not initialized")
        tensor = torch.as_tensor(
            action[None, :], dtype=torch.float32, device=env.device
        )
        with _suppress_sim_render(env, enabled=True):
            env.step(tensor)
        self._render_dirty = True

    def _reset_scene(self, seed: int, *, initial: bool = False) -> None:
        env = self._scene
        unwrapped = getattr(env, "unwrapped", env)
        term = unwrapped.action_manager.get_term("arm_action")
        term.cfg.controller.ik_params["lambda_val"] = _IK_DAMPING_DEFAULT
        ik_ctrl = getattr(term, "_ik_controller", None)
        if ik_ctrl is not None and callable(getattr(ik_ctrl, "reset", None)):
            ik_ctrl.reset()
        proc_act = getattr(term, "_processed_actions", None)
        if proc_act is not None and callable(getattr(proc_act, "zero_", None)):
            proc_act.zero_()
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
        ws_mod = sys.modules.get("robolab.core.world.world_state")
        global_world = (
            getattr(ws_mod, "_global_world", None) if ws_mod is not None else None
        )
        pred_state = getattr(global_world, "_predicate_state", None)
        if isinstance(pred_state, dict):
            pred_state.clear()
        rm = getattr(env, "recorder_manager", None)
        if rm is not None and callable(getattr(rm, "clear", None)):
            rm.clear()
        with _suppress_sim_render(env, enabled=not initial):
            env.reset_eval_state()
            env.reset(seed=int(seed))
        _reset_subtask_tracker(env, [0])
        self._render_dirty = True

    @property
    def failed(self) -> bool:
        """Whether the active scene experienced physics divergence and needs recreation."""
        return self._scene_failed

    def open_episode(
        self,
        *,
        task: str,
        seed: int,
        max_episode_steps: int,
        active_shoulder: str,
    ) -> RoboLabEpisode:
        """Open (or warm-reuse) a single-slot seeded RoboLab episode."""
        if max_episode_steps <= 0:
            raise ValueError("max episode steps must be positive")
        if self._scene_failed:
            raise RuntimeError(
                "RoboLab scene initialization failed; restart the worker"
            )

        import copy
        import inspect

        from robolab.constants import clear_output_dir, set_output_dir
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.registrations.droid.auto_env_registrations_abs_ik import (
            auto_register_droid_abs_ik_envs,
        )

        active_cameras = (active_shoulder, "wrist_cam")

        width, height = self._default_render_size
        scene_key = (task, active_shoulder)

        reuse = self._scene is not None and self._scene_key == scene_key
        if not reuse:
            # Resolve a new task before touching the current USD stage.
            scratch = TemporaryDirectory(prefix="episode-")
            try:
                set_output_dir(scratch.name)
                auto_register_droid_abs_ik_envs(task=task)
                cfg = parse_env_cfg(
                    task, device="cuda:0", seed=int(seed), num_envs=1, use_fabric=True
                )
            except BaseException as exc:
                scratch.cleanup()
                if self._scratch is None:
                    clear_output_dir()
                else:
                    set_output_dir(self._scratch.name)
                if isinstance(exc, (KeyError, ValueError, FileNotFoundError)):
                    raise ValueError(f"Invalid RoboLab task {task!r}: {exc}") from exc
                raise

        try:
            if reuse:
                self._set_horizon(self._scene.cfg, max_episode_steps)
                self._reset_scene(int(seed))
                self.flush_render_if_dirty()
                return self._episode(task, seed, max_episode_steps)

            if self._scratch is not None:
                set_output_dir(self._scratch.name)
            try:
                self.release_scene()
            finally:
                self._scratch = scratch
                set_output_dir(scratch.name)
            _apply_single_env_physx_cfg(cfg)
            if self._render_quality == "fast":
                _apply_fast_render_cfg(cfg)
            self._step_dt = float(cfg.sim.dt) * int(
                getattr(cfg.decimation, "value", cfg.decimation)
            )
            self._native_episode_length_s = float(cfg.episode_length_s)
            self._set_horizon(cfg, max_episode_steps)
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
                    dataset_export_dir_path: str = self._scratch.name
                    dataset_filename: str = "subtask_only.hdf5"
                    dataset_export_mode: DatasetExportMode = (
                        DatasetExportMode.EXPORT_NONE
                    )

                cfg.recorders = _InMemorySubtaskRecorderCfg()
            else:
                cfg.recorders = None
            if hasattr(cfg, "observations") and hasattr(cfg.observations, "image_obs"):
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
            self._active_cameras = active_cameras
            self._instruction = _resolve_robolab_instruction(
                cfg.instruction, tier="specific"
            )
            self._reset_scene(int(seed), initial=True)
            self.flush_render_if_dirty()

            return self._episode(task, seed, max_episode_steps)
        except BaseException as exc:
            self._scene_failed = True
            try:
                self.release_scene()
            except Exception:
                logger.exception("RoboLab could not release a failed scene")
            if isinstance(exc, (ValueError, KeyError)):
                raise RuntimeError(
                    f"RoboLab could not initialize {task!r}: {exc}"
                ) from exc
            raise

    def _set_horizon(self, cfg: Any, steps: int) -> None:
        # Keep Isaac running through the R1 budget. episode_status enforces the
        # requested cutoff, even when it is shorter than the task's own horizon.
        cfg.episode_length_s = max(self._native_episode_length_s, steps * self._step_dt)

    def _episode(self, task: str, seed: int, max_episode_steps: int) -> RoboLabEpisode:
        return RoboLabEpisode(
            self._scene,
            self._instruction,
            {
                "task": task,
                "seed": seed,
                "max_episode_steps": max_episode_steps,
                # R1 observations report Isaac's effective limit after configuration.
                "native_max_episode_steps": int(self._scene.max_episode_length),
            },
            cameras=self._active_cameras,
            runtime=self,
        )

    def release_scene(self) -> None:
        """Unload the USD stage while keeping Kit on its owner thread."""
        env, self._scene = self._scene, None
        scratch, self._scratch = self._scratch, None
        self._scene_key = None
        self._native_episode_length_s = 0.0
        self._step_dt = 0.0
        self._render_dirty = True
        self._cached_nominal_jaw_cal = None
        try:
            if env is not None:
                from robolab.core.environments.runtime import end_episode
                from robolab.core.world.world_state import clear_world_cache

                with ExitStack() as cleanup:
                    cleanup.callback(clear_world_cache)
                    cleanup.callback(env.close)
                    cleanup.callback(end_episode, env)
                    _destroy_scene_cameras(env)
                import omni.usd

                if omni.usd.get_context().new_stage() is False:
                    raise RuntimeError("Unable to reset the RoboLab USD stage")
                if self._app is not None:
                    self._app.update()
                gc.collect()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
        except BaseException:
            self._scene_failed = True
            raise
        finally:
            if scratch is not None:
                constants = sys.modules.get("robolab.constants")
                clear_fn = getattr(constants, "clear_output_dir", None)
                if self._scratch is None and callable(clear_fn):
                    clear_fn()
                scratch.cleanup()

    def close(self) -> None:
        """Release the scene and Isaac application."""
        try:
            self.release_scene()
        finally:
            if self._app is not None:
                app, self._app = self._app, None
                app.close()
