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

"""Capture G2 metric RGB-D frames and measured link poses at one paused boundary."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = {"head": "head", "left_wrist": "left_hand", "right_wrist": "right_hand"}
_CAMERA_QUALITY_KEYS = ("camera_noise", "camera_occlusion", "camera_drop_frame")
DEFAULT_TOOL_LINKS = {
    "left": "gripper_l_center_link",
    "right": "gripper_r_center_link",
}
WAIST_YAW_JOINT = "idx05_body_joint5"


def resolve_tool_links(env: Any) -> dict[str, str]:
    """Normalize ``api_core.end_effector_name`` (dict or str) to both G2 arms."""
    tools = env.api_core.end_effector_name
    if isinstance(tools, dict):
        return {"left": str(tools["left"]), "right": str(tools["right"])}
    resolved = dict(DEFAULT_TOOL_LINKS)
    if isinstance(tools, str) and tools:
        resolved["left" if ("_l_" in tools or "left" in tools.lower()) else "right"] = (
            tools
        )
    return resolved


def world_from_link(pose: Any) -> np.ndarray:
    """Convert a native ``(position_xyz, quaternion_wxyz)`` tuple to a 4x4 transform."""
    pos, quat = (np.asarray(v, dtype=float) for v in pose)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("invalid measured link position")
    if quat.shape != (4,) or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4):
        raise ValueError("invalid measured wxyz quaternion")
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    mat[:3, 3] = pos
    return mat


def _camera(
    bundle: dict[str, Any], name: str, world_from_base: np.ndarray
) -> dict[str, Any]:
    native = CAMERAS[name]
    meta = bundle["calibration"][native]
    if not meta["available"]:
        raise ValueError(f"{name} calibration unavailable: {meta.get('reason')}")
    if (
        meta["frame"] != "base_link"
        or meta["units"] != "m"
        or not meta["rgb_depth_aligned"]
        or not meta["pose_checked_against_render"]
        or meta["depth_kind"] != "distance_to_image_plane"
    ):
        raise ValueError(f"{name} has incompatible RGB-D calibration")
    rgb = np.asarray(bundle["images"][native])
    raw_depth = np.asarray(bundle["depth"][native])
    size = (meta["height"], meta["width"])
    if rgb.shape != (*size, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"{name} invalid native RGB")
    if raw_depth.shape != size or raw_depth.dtype.kind != "f":
        raise ValueError(f"{name} expected floating point metric depth")
    depth = np.where(np.isfinite(raw_depth) & (raw_depth > 0), raw_depth, 0).astype(
        np.float32
    )
    k = np.array(
        [[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1.0]]
    )
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"{name} invalid intrinsics")
    ext = np.asarray(meta["optical_to_frame"], dtype=float)
    if (
        ext.shape != (4, 4)
        or not np.isfinite(ext).all()
        or not np.allclose(ext[3], (0, 0, 0, 1))
    ):
        raise ValueError(f"{name} invalid optical transform")
    if meta["model"] not in {"pinhole", "opencv_pinhole"}:
        raise ValueError(f"{name} unsupported lens model {meta['model']}")
    dist = np.asarray(meta["distortion"], dtype=float)
    if not np.isfinite(dist).all():
        raise ValueError(f"{name} invalid distortion")
    if np.any(dist):
        import cv2

        maps = cv2.initUndistortRectifyMap(k, dist, None, k, size[::-1], cv2.CV_32FC1)
        rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
        depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)
    return {
        "camera": name,
        "depth_encoding": "metric_top_down",
        "rgb_top_down": rgb.copy(),
        "depth_meters": depth,
        "calibration": {
            "intrinsic_K": k,
            "extrinsic_cam2world": world_from_base @ ext,
            "width": size[1],
            "height": size[0],
        },
    }


def apply_camera_quality_augmentation(
    frames: list[dict[str, Any]],
    camera_gen_config: dict[str, Any] | None,
    dirt_cache: dict[str, Any] | None,
) -> None:
    """Apply Genie Sim pixel-aligned RGB augmentation and blank dropped depth."""
    if not camera_gen_config or not any(
        (camera_gen_config.get(k) or {}).get("enable") for k in _CAMERA_QUALITY_KEYS
    ):
        return
    from geniesim_benchmark.utils.generalization_utils import (
        apply_camera_image_augmentation,
    )

    images = {CAMERAS[f["camera"]]: f["rgb_top_down"] for f in frames}
    augmented = apply_camera_image_augmentation(
        dirt_cache if dirt_cache is not None else {}, images, camera_gen_config
    )
    for frame in frames:
        aug_rgb = np.asarray(augmented[CAMERAS[frame["camera"]]], dtype=np.uint8)
        frame["rgb_top_down"] = aug_rgb.copy()
        if not aug_rgb.any():
            frame["depth_meters"] = np.zeros_like(frame["depth_meters"])


def _capture(env: Any, episode_id: str, *, images: bool) -> dict[str, Any]:
    if not env.api_core.physics_paused:
        raise RuntimeError("capture_snapshot requires a paused native episode")
    tools = resolve_tool_links(env)
    ik_ends = {"left": "arm_l_end_link", "right": "arm_r_end_link"}
    links = ["base_link", "arm_base_link", *tools.values(), *ik_ends.values()]
    bundle = (
        env.data_courier.get_obs_bundle(fetch_images=True, link_names=links)
        if images
        else env.api_core.run_on_render_loop(
            env.api_core._get_obs_bundle, None, None, links, True
        )
    )
    poses, joints = bundle["link_poses"], bundle["joint_state"]
    w_base = world_from_link(poses["base_link"])
    state: dict[str, Any] = {
        "episode_id": episode_id,
        "simulation_time_s": float(bundle["simulation_time"]),
        "control_steps": int(env.current_step),
        "world_from_base": w_base,
        "world_from_arm_base": world_from_link(poses["arm_base_link"]),
        "arms": {
            s: {
                "tool_link": tools[s],
                "world_from_ik_end": world_from_link(poses[ik_ends[s]]),
                "world_from_tool": world_from_link(poses[tools[s]]),
                "joint_qpos_rad": [
                    float(joints[k]) for k in env.cfg[f"{s}_arm_joints"]
                ],
            }
            for s in ("left", "right")
        },
        "gripper_joint_positions": {
            k: float(joints[k]) for k in env.cfg["gripper_joints"]
        },
    }
    if WAIST_YAW_JOINT in joints:
        state["waist_yaw_rad"] = float(joints[WAIST_YAW_JOINT])
    if images:
        frames = [_camera(bundle, name, w_base) for name in CAMERAS]
        ids = {bundle["calibration"][k]["snapshot_id"] for k in CAMERAS.values()}
        if len(ids) != 1 or not all(isinstance(v, str) and v for v in ids):
            raise ValueError("cameras do not share a native capture ID")
        state.update(cameras=frames, observation_id=ids.pop())
    return state


def capture_snapshot(env: Any, episode_id: str) -> dict[str, Any]:
    """Read a calibrated RGB-D snapshot from a paused native episode."""
    return _capture(env, episode_id, images=True)


def capture_model_state(env: Any, episode_id: str) -> dict[str, Any]:
    """Read joints and link poses without rendering or stepping physics."""
    return _capture(env, episode_id, images=False)
