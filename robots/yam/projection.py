# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CV depth projection, including active RealSense distortion coefficients.

The no-distortion path needs only NumPy. Distorted cameras use the actual SDK
deprojection implementation and cache unit-depth rays per active profile.
No camera is opened here. See librealsense/src/rs.cpp rs2_deproject_pixel_to_point.
"""

from functools import lru_cache
from typing import Any

import numpy as np

from rpent.install import require


@lru_cache(maxsize=6)
def _rays(height: int, width: int, k: tuple, model: str, coeffs: tuple) -> np.ndarray:
    intrinsic = np.array(k).reshape(3, 3)
    if not np.isfinite(intrinsic).all() or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError(
            "active camera intrinsic_K must be finite with positive focal lengths"
        )
    model = model.rsplit(".", 1)[-1].strip().lower().replace(" ", "_")
    if model in {"none", "0"} and not any(coeffs):
        rows, cols = np.mgrid[:height, :width]
        rays = np.stack(
            (
                (cols - intrinsic[0, 2]) / intrinsic[0, 0],
                (rows - intrinsic[1, 2]) / intrinsic[1, 1],
                np.ones((height, width)),
            ),
            axis=-1,
        )
    else:
        rs = require("robot-yam", "pyrealsense2")
        if model == "modified_brown_conrady":
            raise ValueError(
                "RealSense cannot deproject modified_brown_conrady color directly; rectify the stream first"
            )
        known_models = {
            "none",
            "inverse_brown_conrady",
            "brown_conrady",
            "ftheta",
            "kannala_brandt4",
        }
        if model not in known_models:
            raise ValueError(f"unsupported RealSense distortion model {model!r}")
        intr = rs.intrinsics()
        intr.width, intr.height = width, height
        intr.fx, intr.fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        intr.ppx, intr.ppy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        intr.model, intr.coeffs = getattr(rs.distortion, model), list(coeffs)
        rays = np.asarray(
            [
                rs.rs2_deproject_pixel_to_point(intr, [col, row], 1.0)
                for row in range(height)
                for col in range(width)
            ]
        ).reshape(height, width, 3)
    rays = rays.astype(np.float32)
    rays.setflags(write=False)
    return rays


_KNOWN_DISTORTION_MODELS = frozenset(
    {
        "none",
        "inverse_brown_conrady",
        "brown_conrady",
        "ftheta",
        "kannala_brandt4",
    }
)


def _normalize_distortion_model(model: str) -> str:
    return model.rsplit(".", 1)[-1].strip().lower().replace(" ", "_")


def validate_camera_meta_header(
    depth_shape: tuple[int, ...], camera_meta: dict
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], str, tuple[float, ...]]:
    """Validate camera calibration metadata without importing pyrealsense2 or building rays."""
    try:
        raw_height = camera_meta["height"]
        raw_width = camera_meta["width"]
        raw_transform = camera_meta["cam2world_cv"]
        raw_intrinsic = camera_meta["intrinsic_K"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid camera metadata field: {exc}") from exc
    if (
        isinstance(raw_height, bool)
        or isinstance(raw_width, bool)
        or not isinstance(raw_height, (int, np.integer))
        or not isinstance(raw_width, (int, np.integer))
        or int(raw_height) <= 0
        or int(raw_width) <= 0
    ):
        raise ValueError("camera metadata height and width must be positive integers")
    height, width = int(raw_height), int(raw_width)
    if depth_shape != (height, width):
        raise ValueError(
            f"depth shape {depth_shape} differs from active profile {(height, width)}"
        )
    try:
        transform = np.asarray(raw_transform, dtype=np.float64)
        intrinsic = np.asarray(raw_intrinsic, dtype=np.float64)
        coeffs = np.asarray(
            camera_meta.get("distortion_coeffs", [0.0] * 5), dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid camera calibration array: {exc}") from exc
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("cam2world_cv must be a finite 4x4 transform")
    if camera_meta.get("projection_valid") is False:
        raise ValueError(
            camera_meta.get("projection_limitation", "frame and FK are not aligned")
        )
    if (
        intrinsic.shape != (3, 3)
        or not np.isfinite(intrinsic).all()
        or intrinsic[0, 0] <= 0
        or intrinsic[1, 1] <= 0
    ):
        raise ValueError(
            "active camera intrinsic_K must be finite with positive focal lengths"
        )
    if coeffs.shape != (5,) or not np.isfinite(coeffs).all():
        raise ValueError("distortion_coeffs must contain five finite values")
    raw_model = camera_meta.get(
        "distortion_model", "none" if not np.any(coeffs) else "unknown"
    )
    model = _normalize_distortion_model(str(raw_model))
    if model == "modified_brown_conrady":
        raise ValueError(
            "RealSense cannot deproject modified_brown_conrady color directly; rectify the stream first"
        )
    if model == "0" and not np.any(coeffs):
        model = "none"
    elif model not in _KNOWN_DISTORTION_MODELS:
        raise ValueError(f"unsupported RealSense distortion model {model!r}")
    return transform, intrinsic, (height, width), model, tuple(float(c) for c in coeffs)


def validate_camera_meta(
    depth_shape: tuple[int, ...], camera_meta: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cam2world transform, unit-depth rays)`` for RealSense metadata."""
    transform, intrinsic, (height, width), model, coeffs = validate_camera_meta_header(
        depth_shape, camera_meta
    )
    rays = _rays(height, width, tuple(intrinsic.ravel()), model, coeffs)
    return transform, rays


def world_from_depth(
    depth_metric: np.ndarray, camera_meta: dict[str, Any]
) -> np.ndarray:
    depth = np.asarray(depth_metric)
    if depth.ndim != 2:
        raise ValueError(f"depth_metric must have shape [H,W], got {depth.shape}")
    return world_from_depth_region(
        depth, camera_meta, 0, 0, depth.shape[0], depth.shape[1]
    )


def world_from_depth_region(
    depth_metric: np.ndarray,
    camera_meta: dict[str, Any],
    row_start: int,
    col_start: int,
    row_end: int,
    col_end: int,
) -> np.ndarray:
    """Project a half-open [row_start:row_end, col_start:col_end] region using cached RealSense rays."""
    depth = np.asarray(depth_metric)
    if depth.ndim != 2:
        raise ValueError(f"depth_metric must have shape [H,W], got {depth.shape}")
    height, width = depth.shape
    if not (0 <= row_start <= row_end <= height and 0 <= col_start <= col_end <= width):
        raise ValueError(
            f"region rows [{row_start}, {row_end}) / cols [{col_start}, {col_end}) "
            f"is outside depth shape {(height, width)}"
        )
    transform, rays = validate_camera_meta(depth.shape, camera_meta)
    depth_patch = np.asarray(
        depth[row_start:row_end, col_start:col_end], dtype=np.float32
    )
    ray_patch = rays[row_start:row_end, col_start:col_end]
    world = (ray_patch * depth_patch[..., None]) @ transform[:3, :3].T + transform[
        :3, 3
    ]
    world[~np.isfinite(depth_patch) | (depth_patch <= 0)] = np.nan
    return world.astype(np.float32)
