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

"""Measured mounting frames, RGB-D surface geometry, and image coordinate mapping."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image

#: Minimum number of valid points for surface statistics.
MIN_SURFACE_POINTS = 10
#: Major/minor xy variance ratio required to report a surface direction.
_AXIS_RATIO = 2.0

NATIVE_SIZE = 1024


@dataclass(frozen=True)
class Coordinates:
    """Map simulator-world positions and rotations into the measured robot mounting frame."""

    origin: np.ndarray
    rotation: np.ndarray
    table_height_m: float | None = None
    floor_height_m: float | None = None
    version: int = 0
    tcp: str = "native_grasp_tcp"

    def after(self, previous: Coordinates) -> Coordinates:
        """Advance the version only when the measured mount frame changes."""
        changed = not (
            np.allclose(self.origin, previous.origin, rtol=0, atol=1e-6)
            and np.allclose(self.rotation, previous.rotation, rtol=0, atol=1e-6)
        )
        return replace(self, version=previous.version + int(changed))

    def points(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, dtype=np.float64) - self.origin) @ self.rotation

    def world_position(self, position: np.ndarray) -> np.ndarray:
        return self.origin + self.rotation @ position

    def orientation(self, world_rotation: np.ndarray) -> np.ndarray:
        return self.rotation.T @ world_rotation

    def world_orientation(self, rotation: np.ndarray) -> np.ndarray:
        return self.rotation @ rotation

    def metadata(self) -> dict[str, Any]:
        return {
            "tcp": self.tcp,
            "units": {"position": "metres", "orientation": "radians"},
            "axes": {"x": "forward", "y": "robot_left", "z": "up"},
            "origin_in_sim_world": self.origin.tolist(),
            "rotation_to_sim_world": self.rotation.tolist(),
            "raw_point_map_frame": "sim_world",
            "raw_point_map_unit": "m",
            "contract_version": "episode_coordinates_v2",
            "frame_version": self.version,
            "table_height_above_base_m": self.table_height_m,
            **(
                {
                    "support_surface": "floor",
                    "floor_height_above_base_m": self.floor_height_m,
                }
                if self.floor_height_m is not None
                else {}
            ),
        }

    def description(self) -> dict[str, Any]:
        metadata = self.metadata()
        return {
            "tcp": metadata["tcp"],
            "units": metadata["units"],
            "axes": metadata["axes"],
            "contract_version": metadata["contract_version"],
            "frame_version": self.version,
            "orientation": (
                "fixed-axis XYZ RPY radians; tool +z runs along the brush toward its tip"
                if self.tcp == "native_flange"
                else (
                    "fixed-axis XYZ RPY radians; tool +z runs along the tool toward its tip (no gripper jaws)"
                    if self.tcp == "native_tool_tip"
                    else "fixed-axis XYZ RPY radians; tool +x closes the jaws, +z approaches"
                )
            ),
            "table_height_above_base_m": None
            if self.table_height_m is None
            else round(self.table_height_m, 6),
            **(
                {
                    "support_surface": "floor",
                    "floor_height_above_base_m": round(self.floor_height_m, 6),
                }
                if self.floor_height_m is not None
                else {}
            ),
        }


def surface_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Summarize visible surface points, or return None when too few exist."""
    if len(points) < MIN_SURFACE_POINTS:
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    variances, axes = np.linalg.eigh(xy.T @ xy / len(xy))
    axis_yaw = None
    if variances[1] > _AXIS_RATIO * variances[0]:
        heading = math.atan2(axes[1, 1], axes[0, 1])
        axis_yaw = round((heading + math.pi / 2) % math.pi - math.pi / 2, 3)
    return {
        "world_xyz": _rounded(np.median(points, axis=0)),
        "top_z_m": round(float(high[2]), 4),
        "size_xyz_m": _rounded(high - low),
        "axis_yaw": axis_yaw,
    }


def box_from_xyxy(box: list[float], shape: tuple[int, ...]) -> list[int]:
    """Convert a SAM3 [x0, y0, x1, y1] box to an exclusive row/col box."""
    height, width = shape[:2]
    x0, y0, x1, y1 = box
    return [
        min(max(math.floor(y0), 0), height),
        min(max(math.floor(x0), 0), width),
        min(max(math.ceil(y1), 0), height),
        min(max(math.ceil(x1), 0), width),
    ]


def box_from_mask(mask: np.ndarray) -> list[int]:
    """Return the exclusive row/col bounds of a nonempty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1]


def display_shape(native_shape: tuple[int, int], size: int | None) -> tuple[int, int]:
    """Return (height, width) with the longer side scaled to size."""
    if size is None:
        return native_shape
    if size < 1 or min(native_shape) < 1:
        raise ValueError("image dimensions must be positive")
    h, w = native_shape
    scale = size / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def encode_png(
    image: np.ndarray | bytes, *, size: tuple[int, int] | None = None
) -> bytes:
    """Resize a live or losslessly compressed capture to (width, height)."""
    source = (
        Image.open(io.BytesIO(image))
        if isinstance(image, bytes)
        else Image.fromarray(np.asarray(image, dtype=np.uint8))
    )
    with source:
        if size is not None and source.size != size:
            source = source.resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        source.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(value), 4) for value in values]
