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
from typing import Literal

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
