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

"""Back-project optical depth for calibrated pinhole cameras."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

CameraAxes = Literal["opencv", "opengl"]


def map_pixel(
    pixel: Sequence[int], source: Sequence[int], target: Sequence[int]
) -> tuple[int, int]:
    """Map a displayed pixel centre to the target raster in row-column order."""
    r, c = pixel
    h, w = source
    nh, nw = target
    return min(nh - 1, (2 * r + 1) * nh // (2 * h)), min(
        nw - 1, (2 * c + 1) * nw // (2 * w)
    )


def map_box(
    box: Sequence[int], source: Sequence[int], target: Sequence[int]
) -> tuple[int, int, int, int]:
    """Round half-open row and column bounds outwards."""
    r0, c0, r1, c1 = box
    h, w = source
    nh, nw = target
    return r0 * nh // h, c0 * nw // w, (r1 * nh + h - 1) // h, (c1 * nw + w - 1) // w


def valid_depth(depth: np.ndarray) -> np.ndarray:
    """Return the pixels with finite positive optical depth."""
    return np.isfinite(depth) & (depth > 0)


def mask_clipped_depth(depth: np.ndarray, meta: Mapping[str, Any]) -> np.ndarray:
    """Discard depth samples sitting on either MuJoCo clipping plane."""
    arr = np.asarray(depth)
    near = meta["depth_near"] * (1 + 1e-4)
    far = meta["depth_far"] * (1 - 1e-5)
    return np.where((arr > near) & (arr < far), arr, np.nan)


def _validate_calibration(
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    camera_axes: CameraAxes,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(intrinsic, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(
            "intrinsic must be a finite 3x3 matrix with positive focal lengths"
        )
    pose = np.asarray(cam2world, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("cam2world must be a finite 4x4 matrix")
    if camera_axes == "opengl":
        pose = pose @ np.diag([1.0, -1.0, -1.0, 1.0])
    elif camera_axes != "opencv":
        raise ValueError(
            f"camera_axes must be 'opencv' or 'opengl', got {camera_axes!r}"
        )
    return k, pose


def back_project_pixels(
    depth_m: np.ndarray,
    rows: Sequence[int] | np.ndarray,
    cols: Sequence[int] | np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    *,
    camera_axes: CameraAxes,
    mask_invalid: bool = True,
) -> np.ndarray:
    """Project selected ``(rows, cols)`` pixels from metric depth to float64 [N, 3] world xyz.

    Args:
        depth_m: Optical depth in metres with shape [H, W].
        rows: 1-D integer row pixel indices into ``depth_m``.
        cols: 1-D integer column pixel indices into ``depth_m`` (same length as ``rows``).
        intrinsic: Zero-skew 3x3 pinhole intrinsics in pixels.
        cam2world: 4x4 pose mapping camera coordinates into the world.
        camera_axes: Axes of the input pose (``"opencv"`` or ``"opengl"``).
        mask_invalid: Replace nonpositive and nonfinite depths with NaN.
    """
    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must have shape [H, W], got {depth.shape}")
    k, pose = _validate_calibration(intrinsic, cam2world, camera_axes)

    rows_raw = np.asarray(rows)
    cols_raw = np.asarray(cols)
    if rows_raw.ndim != 1 or cols_raw.ndim != 1 or rows_raw.shape != cols_raw.shape:
        raise ValueError(
            "rows and cols must be 1D sequences of the same length, got shapes "
            f"{rows_raw.shape} and {cols_raw.shape}"
        )
    if rows_raw.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if not np.issubdtype(rows_raw.dtype, np.integer) or not np.issubdtype(
        cols_raw.dtype, np.integer
    ):
        raise ValueError("rows and cols must contain integer pixel indices")
    rows_i = rows_raw.astype(np.intp, copy=False)
    cols_i = cols_raw.astype(np.intp, copy=False)

    height, width = depth.shape
    if (
        (rows_i < 0).any()
        or (rows_i >= height).any()
        or (cols_i < 0).any()
        or (cols_i >= width).any()
    ):
        raise IndexError(f"pixel indices must be within [0, {height}) x [0, {width})")

    z = np.asarray(depth[rows_i, cols_i], dtype=np.float64)
    if mask_invalid:
        z = np.where(valid_depth(z), z, np.nan)
    x = z * ((cols_i - k[0, 2]) / k[0, 0])
    y = z * ((rows_i - k[1, 2]) / k[1, 1])
    cam = np.column_stack((x, y, z))
    return cam @ pose[:3, :3].T + pose[:3, 3]


def world_from_depth(
    depth_m: np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    *,
    camera_axes: CameraAxes,
    mask_invalid: bool = True,
) -> np.ndarray:
    """Project a metric optical depth image to a float64 [H, W, 3] world map.

    Args:
        depth_m: Optical depth in metres with shape [H, W].
        intrinsic: Zero-skew 3x3 pinhole intrinsics in pixels.
        cam2world: 4x4 pose mapping camera coordinates into the world.
        camera_axes: Axes of the input pose. OpenCV uses +Y down and +Z
            forward. OpenGL and USD use +Y up and -Z forward. Both use +X right.
        mask_invalid: Replace nonpositive and nonfinite depths with NaN.
    """
    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must have shape [H, W], got {depth.shape}")
    k, pose = _validate_calibration(intrinsic, cam2world, camera_axes)

    z = np.asarray(depth, dtype=np.float64)
    if mask_invalid:
        z = np.where(valid_depth(z), z, np.nan)
    height, width = z.shape
    rows = np.arange(height)[:, None]
    cols = np.arange(width)
    x = z * ((cols - k[0, 2]) / k[0, 0])
    y = z * ((rows - k[1, 2]) / k[1, 1])
    # Avoid allocating a second full image of homogeneous camera points.
    world = np.empty((*z.shape, 3), dtype=np.float64)
    for axis in range(3):
        a, b, c, offset = pose[axis]
        world[..., axis] = a * x + b * y + c * z + offset
    return world
