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

"""RoboColiseum G2 state formatting and EnvState RGB-D capture helpers."""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from components.sim.robocoliseum.kinematics import (
    ARMS,
    G2_GRIPPER_JOINT,
    G2_WAIST_YAW_LIMITS,
)
from components.tools.lento.state_format import encode_png_bytes

CAMERA_NAMES: tuple[str, ...] = ("head", "left_wrist", "right_wrist")


def backproject_depth_to_world(
    depth_meters: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
    *,
    pixel_center: bool = True,
) -> np.ndarray:
    """Vectorized back-projection of a metric depth map to HxWx3 world coordinates."""
    depth, k, ext = (
        np.asarray(depth_meters, float),
        np.asarray(intrinsics, float),
        np.asarray(world_from_camera, float),
    )
    h, w = depth.shape[:2]
    off = 0.5 if pixel_center else 0.0
    u, v = np.meshgrid(np.arange(w, dtype=float) + off, np.arange(h, dtype=float) + off)
    valid = np.isfinite(depth) & (depth > 0.0)
    z = np.where(valid, depth, np.nan)
    pts = np.stack(
        [(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=-1
    )
    world = pts @ ext[:3, :3].T + ext[:3, 3]
    world[~valid] = np.nan
    return world


def _base_frame_summary(
    world_from_base: Any, waist_yaw_rad: float = 0.0
) -> dict[str, Any]:
    pose = np.asarray(world_from_base, float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("invalid world_from_base transform")
    chassis_rot = pose[:3, :3]
    rot = chassis_rot @ Rotation.from_euler("z", float(waist_yaw_rad)).as_matrix()
    refs: dict[str, list[float]] = {}
    for key, deg in (
        ("forward_tilt_30_deg", 30),
        ("forward_tilt_45_deg", 45),
        ("forward_horizontal", 90),
    ):
        rad = math.radians(deg)
        r_tool = np.array(
            [
                [0.0, math.cos(rad), math.sin(rad)],
                [1.0, 0.0, 0.0],
                [0.0, math.sin(rad), -math.cos(rad)],
            ]
        )
        quat = Rotation.from_matrix(rot @ r_tool).as_quat()
        if quat[3] < 0.0:
            quat = -quat
        refs[key] = [round(float(v), 6) for v in quat]

    def axes(m: np.ndarray) -> dict[str, list[float]]:
        return {
            k: [round(float(v), 6) for v in m[:, i]]
            for i, k in enumerate(("forward", "left", "up"))
        }

    return {
        "position_world_m": [float(v) for v in pose[:3, 3]],
        "axes_world": axes(rot),
        "chassis_axes_world": axes(chassis_rot),
        "reference_grasp_orientations_xyzw": refs,
    }


def format_robot_state(
    raw: Mapping[str, Any], default_arm: str = "right"
) -> dict[str, Any]:
    """Project raw G2 sensor snapshot links and joints into model-visible robot state."""
    arms: dict[str, dict[str, Any]] = {}
    for side in ARMS:
        st = raw["arms"][side]
        pose = np.asarray(st["world_from_tool"])
        arms[side] = {
            "pose_reference": "native_gripper_center",
            "tool_link": st["tool_link"],
            "eef_position_world_m": pose[:3, 3].tolist(),
            "eef_quaternion_xyzw": Rotation.from_matrix(pose[:3, :3])
            .as_quat()
            .tolist(),
            "arm_qpos_rad": st["joint_qpos_rad"],
            "gripper_joint_rad": raw["gripper_joint_positions"][G2_GRIPPER_JOINT[side]],
            "contact": {"available": False},
        }
        if "gripper_targets" in raw:
            arms[side]["gripper_target_rad"] = raw["gripper_targets"][side]
        if (
            isinstance(raw.get("fixed_attachments"), dict)
            and side in raw["fixed_attachments"]
        ):
            arms[side]["fixed_attachment"] = {
                "prim_path": raw["fixed_attachments"][side],
                "symmetry_flip_disabled": True,
            }
    robot: dict[str, Any] = {
        **{k: v for k, v in arms[default_arm].items() if k != "fixed_attachment"},
        "selected_arm": default_arm,
        "arms": arms,
        "control_steps": raw["control_steps"],
    }
    if "waist_yaw_rad" in raw:
        torso: dict[str, Any] = {
            "available": True,
            "waist_yaw_rad": float(raw["waist_yaw_rad"]),
            "limits_rad": list(G2_WAIST_YAW_LIMITS),
        }
        if "waist_yaw_target" in raw:
            torso["target_rad"] = float(raw["waist_yaw_target"])
        robot["torso"] = torso
    if "world_from_base" in raw:
        robot["base"] = _base_frame_summary(
            raw["world_from_base"], raw.get("waist_yaw_rad", 0.0)
        )
    return robot


def extract_episode_budget(task_status: Any) -> dict[str, int] | None:
    """Project public step-budget counters without exposing oracle task_success."""
    if not isinstance(task_status, Mapping):
        return None
    return {
        k: int(task_status[k])
        for k in ("control_steps", "max_episode_steps", "remaining_steps")
        if task_status.get(k) is not None
    } or None


def _validate_depth_and_cal(
    depth: np.ndarray, k_mat: np.ndarray, ext: np.ndarray
) -> None:
    d, k, e = np.asarray(depth, float), np.asarray(k_mat, float), np.asarray(ext, float)
    if d.ndim != 2 or not np.isfinite(d).all() or bool(np.any(d < 0)):
        raise ValueError("invalid top-down metric depth map")
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.allclose(k[2], [0, 0, 1], atol=1e-6)
    ):
        raise ValueError("invalid camera intrinsics matrix")
    rot = e[:3, :3]
    if (
        e.shape != (4, 4)
        or not np.isfinite(e).all()
        or not np.allclose(e[3], [0, 0, 0, 1], atol=1e-6)
        or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
    ):
        raise ValueError("camera extrinsic_cam2world is not a proper rigid transform")


def prepare_boundary_capture(
    env: Any,
    *,
    default_arm: str,
    cameras: Sequence[str] = CAMERA_NAMES,
) -> dict[str, Any]:
    """Fetch, validate, and format one G2 RGB-D snapshot before committing to EnvState."""
    started, raw = time.perf_counter(), env.sensor_snapshot()
    raw_cams = raw["cameras"]
    if len(raw_cams) != len(cameras) or [c["camera"] for c in raw_cams] != list(
        cameras
    ):
        raise ValueError(
            "RoboColiseum camera identity or order does not match the request"
        )
    rgb_by_cam: dict[str, np.ndarray] = {}
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for entry in raw_cams:
        cam = str(entry["camera"])
        rgb = np.ascontiguousarray(np.asarray(entry["rgb_top_down"], dtype=np.uint8))
        depth = np.ascontiguousarray(
            np.asarray(entry["depth_meters"], dtype=np.float32)
        )
        cal = entry["calibration"]
        k_mat = np.ascontiguousarray(np.asarray(cal["intrinsic_K"], dtype=np.float64))
        ext = np.ascontiguousarray(
            np.asarray(cal["extrinsic_cam2world"], dtype=np.float64)
        )
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
            raise ValueError(f"{cam}: RGB and depth shapes disagree")
        _validate_depth_and_cal(depth, k_mat, ext)
        rgb_by_cam[cam] = rgb
        arrays[cam] = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k_mat,
            "world_from_camera": ext,
        }
    robot = format_robot_state(raw, default_arm)
    ts = raw["task_status"]
    return {
        "step_state": {
            "episode_id": str(raw["episode_id"]),
            "observation_id": f"sensor_{uuid.uuid4().hex}",
            "robot": robot,
            "episode_status": extract_episode_budget(ts),
            "selected_arm": robot["selected_arm"],
            "arms": robot["arms"],
            "torso": robot.get("torso"),
            "capture_s": time.perf_counter() - started,
        },
        "terminated": bool(ts["terminated"]),
        "truncated": bool(ts["truncated"]),
        "rgb_by_cam": rgb_by_cam,
        "arrays": arrays,
    }


def encode_camera_images(
    obs_id: str,
    rgb_by_cam: Mapping[str, np.ndarray],
    cameras: Sequence[str] = CAMERA_NAMES,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Encode native-resolution RGB PNGs with explicit short API labels."""
    metas, pngs = [], []
    for cam in cameras:
        rgb = rgb_by_cam[cam]
        h, w = rgb.shape[:2]
        metas.append(
            {
                "camera": cam,
                "label": f"Current camera: {cam}",
                "observation_id": obs_id,
                "width": int(w),
                "height": int(h),
            }
        )
        pngs.append(encode_png_bytes(rgb))
    return metas, pngs


def build_semantic_map_input(
    step_state: Mapping[str, Any],
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    cameras: Sequence[str] = CAMERA_NAMES,
) -> SimpleNamespace:
    """Build the on-demand frame view ``SemanticMap.refresh`` expects without saving world_xyz."""
    obs_id = step_state["observation_id"]
    frames = [
        SimpleNamespace(
            camera=cam,
            observation_id=obs_id,
            rgb=arrays[cam]["rgb"],
            depth_meters=arrays[cam]["depth"],
            intrinsics=arrays[cam]["intrinsics"],
            world_from_camera=arrays[cam]["world_from_camera"],
            world_xyz=backproject_depth_to_world(
                arrays[cam]["depth"],
                arrays[cam]["intrinsics"],
                arrays[cam]["world_from_camera"],
                pixel_center=True,
            ),
        )
        for cam in cameras
    ]
    return SimpleNamespace(
        episode_id=step_state["episode_id"],
        observation_id=obs_id,
        capture_s=float(step_state.get("capture_s", 0.0)),
        frames=tuple(frames),
    )
