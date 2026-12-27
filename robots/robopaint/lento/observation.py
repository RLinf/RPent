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

"""EnvState-backed RGB-D capture, 20 Hz motion streaming, and image helpers for RoboPaint."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from components.tools.lento.state_format import encode_png_bytes
from rpent.session import StepRecord

ROBOPAINT_CAMERAS = ("canvas_cam", "scene_cam", "side_cam", "practice_cam")
ROBOPAINT_MODEL_IMAGE_SIZE = 512
ROBOPAINT_MAX_DATA_BYTES = 512 * 1024 * 1024
ROBOPAINT_TARGET_OBSERVATION_ID = "robopaint:target"
CANVAS_CAM_LABEL = (
    "RoboPaint canvas camera; current overhead view of the drawing sheets."
)
TARGET_IMAGE_LABEL = "RoboPaint target reference image; not a current simulator camera."
CONTROL_HZ, MAX_ROWS, DEFAULT_MAX_STEPS = 20, 200, 20


def build_ee_pose_trajectory(
    *,
    start_xyz: Sequence[float],
    start_quaternion_xyzw: Sequence[float],
    primitive: str,
    max_steps: int = DEFAULT_MAX_STEPS,
    xyz: Sequence[float] | None = None,
    quaternion_xyzw: Sequence[float] | None = None,
    dxyz: Sequence[float] | None = None,
    rotation_vector_world: Sequence[float] | None = None,
) -> np.ndarray:
    """Build a ``(count, 7)`` float64 ``[x, y, z, qw, qx, qy, qz]`` trajectory at 20 Hz."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    p0 = np.asarray(start_xyz, float)
    r0 = Rotation.from_quat(np.asarray(start_quaternion_xyzw, float))
    if primitive == "move_pose":
        p1 = p0 if xyz is None else np.asarray(xyz, float)
        r1 = r0 if quaternion_xyzw is None else Rotation.from_quat(quaternion_xyzw)
    elif primitive == "move_delta":
        p1 = p0 + (np.zeros(3) if dxyz is None else np.asarray(dxyz, float))
        r1 = (
            Rotation.from_rotvec(rotation_vector_world) * r0
            if rotation_vector_world is not None
            else r0
        )
    else:
        raise ValueError(f"unsupported RoboPaint motion primitive: {primitive!r}")
    n = min(max_steps, MAX_ROWS)
    frac = np.arange(1, n + 1, dtype=float) / n
    pos = p0[None, :] + frac[:, None] * (p1 - p0)[None, :]
    rots = Slerp([0.0, 1.0], Rotation.from_quat([r0.as_quat(), r1.as_quat()]))(frac)
    return np.concatenate([pos, rots.as_quat()[:, [3, 0, 1, 2]]], axis=1)


def execute_ee_pose_motion(
    env: Any,
    *,
    primitive: str,
    path: np.ndarray,
    cameras: Sequence[str],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Stream an interpolated brush-tip ``ee_pose`` chunk to an ``eai-standard`` server."""
    dt = 1.0 / CONTROL_HZ
    res = env.submit(
        "ee_pose",
        path,
        dt=dt,
        interpolate="linear",
        cameras=tuple(cameras),
        video="none",
        depth="none",
        note=f"lento {primitive}",
    )
    ex, end = int(res.meta.get("executed_rows", 0)), path[-1, :3]
    idx, cnt = env.spec()["proprio_groups"]["tcp_pose"][:2]
    actual = np.asarray(res.meta["proprio"]["now"], float)[idx : idx + cnt]
    q_tgt = Rotation.from_quat(path[-1, 3:][[1, 2, 3, 0]])
    q_act = Rotation.from_quat(actual[[4, 5, 6, 3]])
    args = {
        "action_type": "ee_pose",
        "rows": len(path),
        "dt_s": dt,
        "target_position_world_m": end.tolist(),
    }
    info = {
        "ok": res.stopped is None and ex == len(path),
        "executed_rows": ex,
        "requested_rows": len(path),
        "stopped": res.stopped,
        "control_steps": int(res.meta.get("control_steps_chunk", 0)),
        "final_dist_m": float(np.linalg.norm(end - actual[:3])),
        "orientation_error_rad": float((q_tgt * q_act.inv()).magnitude()),
        "controller": "eai-standard-2.x-ee_pose",
    }
    return primitive, args, info


def load_target_image(target_image: Path | str) -> tuple[Path, str, np.ndarray]:
    """Load, hash, and freeze the fixed target reference RGB image."""
    path = Path(target_image).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RoboPaint target image is missing: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as img:
        arr = np.ascontiguousarray(np.asarray(img.convert("RGB"), np.uint8)).copy()
    arr.setflags(write=False)
    return path, sha, arr


def validate_service_cameras(spec: dict[str, Any]) -> None:
    if missing := set(ROBOPAINT_CAMERAS) - spec.get("cameras", {}).keys():
        raise ValueError(
            f"RoboPaint /spec is missing public cameras: {sorted(missing)}"
        )


def _resolve_cal(
    cam: str,
    spec_cam: dict[str, Any],
    obs_cam: dict[str, Any],
    result_ext: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    raw_k = obs_cam.get("intrinsic_cv")
    if raw_k is None:
        raw_k = spec_cam.get("intrinsic_cv")
    if raw_k is None:
        raise ValueError(f"camera {cam!r} missing intrinsic_cv")
    raw_ext = obs_cam.get("extrinsic_cv")
    if raw_ext is None and cam in result_ext:
        seq = np.asarray(result_ext[cam], float)
        raw_ext = (
            seq[-1] if seq.ndim == 3 and len(seq) else (seq if seq.ndim == 2 else None)
        )
    if raw_ext is None:
        raw_ext = spec_cam.get("extrinsic_cv")
    if raw_ext is None:
        raw_ext = (spec_cam.get("mount") or {}).get("extrinsic_cv")
    if raw_ext is None:
        raise ValueError(f"camera {cam!r} missing extrinsic_cv")
    ext = np.eye(4, dtype=float)
    ext[:3, :4] = np.asarray(raw_ext, float)
    if not np.isfinite(ext).all():
        raise ValueError(f"camera {cam!r} extrinsic_cv is non-finite")
    return np.asarray(raw_k, float), np.linalg.inv(ext)


def prepare_step_capture(
    env: Any, *, task_id: str, validate_depth: bool = False
) -> dict[str, Any]:
    """Fetch 4-camera RGB-D + proprio from ``env`` and validate before opening a StepRecord."""
    spec = env.spec()
    obs = env.get_obs(cameras=ROBOPAINT_CAMERAS, depth=True, video="none")
    meta, prop = obs.meta, np.asarray(obs.meta["proprio"]["now"], float)
    ts, tc = spec["proprio_groups"]["tcp_pose"][:2]
    js, jc = spec["proprio_groups"]["joint_pos"][:2]
    tcp, joints = prop[ts : ts + tc], prop[js : js + jc]
    if not (np.isfinite(tcp).all() and np.isfinite(joints).all()):
        raise ValueError("RoboPaint proprio contains non-finite values")
    steps, cam_meta = int(meta["control_steps"]), meta.get("cameras", {})
    last_depth = getattr(obs, "last_depth", None) or {}
    res_ext = getattr(obs, "extrinsic_cv", None) or {}
    arrays, resized, sizes = {}, {}, {}
    sz = (ROBOPAINT_MODEL_IMAGE_SIZE, ROBOPAINT_MODEL_IMAGE_SIZE)
    for cam in ROBOPAINT_CAMERAS:
        rgb = np.array(obs.last[cam], np.uint8, order="C", copy=True)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"expected RGB for {cam}, got shape {rgb.shape}")
        depth: np.ndarray | None
        if cam not in last_depth:
            if validate_depth:
                raise ValueError(f"missing metric depth for {cam}")
            depth = None
        else:
            depth = np.array(last_depth[cam], np.float32, order="C", copy=True)
            if depth.shape != rgb.shape[:2]:
                raise ValueError(
                    f"depth for {cam} has shape {depth.shape}, expected {rgb.shape[:2]}"
                )
            if validate_depth and (not np.isfinite(depth).all() or np.any(depth < 0)):
                raise ValueError("invalid top-down metric depth map")
        k, wfc = _resolve_cal(
            cam, spec["cameras"][cam], cam_meta.get(cam) or {}, res_ext
        )
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("invalid camera intrinsics matrix")
        if not np.isfinite(wfc).all():
            raise ValueError("invalid camera world_from_camera transform")
        cam_arrays: dict[str, np.ndarray] = {
            "rgb": rgb,
            "intrinsics": np.ascontiguousarray(k).copy(),
            "world_from_camera": np.ascontiguousarray(wfc).copy(),
        }
        if depth is not None:
            # When validate_depth=False, unavailable depth is omitted above while a
            # present depth array is intentionally retained unvalidated for callers.
            cam_arrays["depth"] = depth
        arrays[cam] = cam_arrays
        sizes[cam] = [int(rgb.shape[1]), int(rgb.shape[0])]
        resized[cam] = np.asarray(
            Image.fromarray(rgb).resize(sz, Image.Resampling.LANCZOS), np.uint8
        )
    state = {
        "episode_id": str(meta.get("episode", task_id or "robopaint")),
        "observation_id": f"robopaint:{meta.get('calls', 0)}:{steps}",
        "robot": {
            "eef_position_world_m": tcp[:3].tolist(),
            "eef_quaternion_xyzw": tcp[[4, 5, 6, 3]].tolist(),
            "joint_positions_rad": joints.tolist(),
            "gripper_available": False,
            "tool": spec["static"]["brush"],
            "control_steps": steps,
        },
        "native_sizes": sizes,
    }
    return {"state": state, "resized": resized, "arrays": arrays}


@dataclass(frozen=True)
class PaintFrame:
    """The committed observation and its five planner views, published together."""

    record: StepRecord
    resized: dict[str, np.ndarray]
    target: np.ndarray

    @cached_property
    def _pngs(self) -> tuple[bytes, ...]:
        return tuple(encode_png_bytes(i) for i in (*self.resized.values(), self.target))

    def images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        st, sz = self.record.state, ROBOPAINT_MODEL_IMAGE_SIZE
        metas: list[dict[str, Any]] = []
        for cam in self.resized:
            w, h = st["native_sizes"][cam]
            metas.append(
                {
                    "camera": cam,
                    "observation_id": st["observation_id"],
                    "width": sz,
                    "height": sz,
                    "native_width": w,
                    "native_height": h,
                    "label": CANVAS_CAM_LABEL
                    if cam == "canvas_cam"
                    else f"Current camera: {cam}",
                }
            )
        metas.append(
            {
                "camera": "target",
                "observation_id": ROBOPAINT_TARGET_OBSERVATION_ID,
                "width": self.target.shape[1],
                "height": self.target.shape[0],
                "label": TARGET_IMAGE_LABEL,
            }
        )
        return metas, list(self._pngs)
