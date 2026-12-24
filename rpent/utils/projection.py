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

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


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


def _calibration(
    camera_meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve OpenCV ``(3x3 K, 4x4 cam2world)`` from either OpenCV or USD camera metadata."""
    if "intrinsic_K" in camera_meta:
        intrinsic = np.asarray(camera_meta["intrinsic_K"], dtype=np.float64)
    elif "intrinsic_matrix" in camera_meta:
        intrinsic = np.asarray(camera_meta["intrinsic_matrix"], dtype=np.float64)
    else:
        raise KeyError("camera_meta must provide intrinsic_K or intrinsic_matrix")

    return intrinsic, camera_to_world(camera_meta)


def camera_to_world(camera_meta: dict[str, Any]) -> np.ndarray:
    """Resolve the camera pose in OpenCV axes from OpenCV or USD metadata."""
    if "extrinsic_cam2world" in camera_meta:
        extrinsic = np.asarray(camera_meta["extrinsic_cam2world"], dtype=np.float64)
    elif "camera_to_world" in camera_meta:
        # USD (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
        extrinsic = np.asarray(
            camera_meta["camera_to_world"], dtype=np.float64
        ) @ np.diag([1.0, -1.0, -1.0, 1.0])
    else:
        raise KeyError(
            "camera_meta must provide extrinsic_cam2world or camera_to_world"
        )
    return extrinsic


def valid_depth(depth: np.ndarray) -> np.ndarray:
    """Return the pixels with finite positive optical depth."""
    return np.isfinite(depth) & (depth > 0)


def back_project_pixels(
    depth_m: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    camera_meta: dict[str, Any],
) -> np.ndarray:
    """Back-project only the queried ``(rows, cols)`` pixels from metric depth to world xyz."""
    rows_i = np.asarray(rows, dtype=np.intp).reshape(-1)
    cols_i = np.asarray(cols, dtype=np.intp).reshape(-1)
    if rows_i.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    z = np.asarray(depth_m[rows_i, cols_i], dtype=np.float64)
    z = np.where(valid_depth(z), z, np.nan)
    intrinsic, extrinsic = _calibration(camera_meta)
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    x = (cols_i - cx) * z / fx
    y = (rows_i - cy) * z / fy
    cam = np.column_stack((x, y, z))
    return cam @ extrinsic[:3, :3].T + extrinsic[:3, 3]


def world_from_depth(
    depth_m: np.ndarray,
    camera_meta: dict[str, Any],
    *,
    dtype: npt.DTypeLike = np.float64,
    mask_invalid: bool = True,
) -> np.ndarray:
    """Project an optical depth raster to world coordinates.

    By default nonpositive and nonfinite depths produce NaN points. Callers
    that already handle missing depths can retain their original values.
    """
    scalar = np.dtype(dtype).type
    z = np.asarray(depth_m, dtype=scalar)
    h, w = z.shape[:2]
    if mask_invalid:
        z = np.where(valid_depth(z), z, scalar(np.nan))
    intrinsic, extrinsic = _calibration(camera_meta)
    fx, fy = scalar(intrinsic[0, 0]), scalar(intrinsic[1, 1])
    cx, cy = scalar(intrinsic[0, 2]), scalar(intrinsic[1, 2])
    cols = (np.arange(w, dtype=scalar) - cx) / fx
    rows = (np.arange(h, dtype=scalar) - cy) / fy
    x = z * cols[None, :]
    y = z * rows[:, None]
    rot = extrinsic[:3, :3].astype(scalar)
    trans = extrinsic[:3, 3].astype(scalar)
    out = np.empty((h, w, 3), dtype=scalar)
    out[..., 0] = rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z + trans[0]
    out[..., 1] = rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z + trans[1]
    out[..., 2] = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z + trans[2]
    return out
