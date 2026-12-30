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

"""In-memory RGB-D frames, lazy PNG encoding, and local depth surface summaries."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from rpent.spatial.projection import CameraAxes, back_project_pixels, valid_depth

__all__ = [
    "MIN_SURFACE_POINTS",
    "RGBDFrame",
    "display_shape",
    "encode_png",
    "segment_box",
    "surface_geometry",
]

#: Minimum number of valid points for surface statistics.
MIN_SURFACE_POINTS = 10
#: Major/minor xy variance ratio required to report a surface direction.
_AXIS_RATIO = 2.0


def encode_png(
    image: np.ndarray | bytes,
    *,
    size: tuple[int, int] | None = None,
    compress_level: int = 1,
) -> bytes:
    """Encode (and optionally resize to ``(width, height)``) an RGB array or PNG bytes."""
    source = (
        Image.open(io.BytesIO(image))
        if isinstance(image, bytes)
        else Image.fromarray(np.asarray(image, dtype=np.uint8))
    )
    with source:
        if size is not None and source.size != size:
            source = source.resize(size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        source.save(buf, format="PNG", compress_level=compress_level)
        return buf.getvalue()


def _camera_calibration(
    camera_meta: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, CameraAxes]:
    """Resolve ``(3x3 K, 4x4 cam2world, camera_axes)`` from camera metadata.

    Requires ``intrinsic_K`` or ``intrinsic_matrix`` and either
    ``extrinsic_cam2world`` (defaults ``camera_axes`` to ``"opencv"`` when
    omitted) or ``camera_to_world`` (requires an explicit ``camera_axes`` of
    ``"opencv"`` or ``"opengl"``).
    """
    if "intrinsic_K" in camera_meta:
        intrinsic = np.asarray(camera_meta["intrinsic_K"], dtype=np.float64)
    elif "intrinsic_matrix" in camera_meta:
        intrinsic = np.asarray(camera_meta["intrinsic_matrix"], dtype=np.float64)
    else:
        raise KeyError("camera_meta must provide intrinsic_K or intrinsic_matrix")

    raw_axes = camera_meta.get("camera_axes")
    if "extrinsic_cam2world" in camera_meta:
        extrinsic = np.asarray(camera_meta["extrinsic_cam2world"], dtype=np.float64)
        axes_value = "opencv" if raw_axes is None else raw_axes
    elif "camera_to_world" in camera_meta:
        extrinsic = np.asarray(camera_meta["camera_to_world"], dtype=np.float64)
        if raw_axes is None:
            raise KeyError(
                "camera_meta with camera_to_world must provide explicit "
                "camera_axes ('opencv' or 'opengl')"
            )
        axes_value = raw_axes
    else:
        raise KeyError(
            "camera_meta must provide extrinsic_cam2world or camera_to_world"
        )
    if axes_value not in ("opencv", "opengl"):
        raise ValueError(
            f"camera_axes must be 'opencv' or 'opengl', got {axes_value!r}"
        )
    axes: CameraAxes = "opencv" if axes_value == "opencv" else "opengl"
    return intrinsic, extrinsic, axes


def display_shape(native_shape: tuple[int, int], size: int | None) -> tuple[int, int]:
    """Return ``(height, width)`` with the longer side scaled to ``size``."""
    if size is None:
        return native_shape
    if size < 1 or min(native_shape) < 1:
        raise ValueError("image dimensions must be positive")
    h, w = native_shape
    scale = size / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(value), 4) for value in values]


def surface_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Summarize visible 3D surface points, or return None when too few exist."""
    if len(points) < MIN_SURFACE_POINTS:
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    variances, axes = np.linalg.eigh(xy.T @ xy / len(xy))
    axis_yaw = None
    size = _rounded(high - low)
    if any(size[:2]) and variances[1] > _AXIS_RATIO * variances[0]:
        heading = math.atan2(axes[1, 1], axes[0, 1])
        axis_yaw = round((heading + math.pi / 2) % math.pi - math.pi / 2, 3)
    return {
        "world_xyz": _rounded(np.median(points, axis=0)),
        "top_z_m": round(float(high[2]), 4),
        "size_xyz_m": size,
        "axis_yaw": axis_yaw,
    }


def segment_box(mask: np.ndarray, box: list[float] | None) -> list[int]:
    """Clip an ``xyxy`` box to ``mask`` bounds, falling back to the nonempty mask extent."""
    height, width = mask.shape
    if box is not None and len(box) == 4 and np.isfinite(box).all():
        x0, y0, x1, y1 = box
        left, right = max(x0, 0), min(x1, width)
        top, bottom = max(y0, 0), min(y1, height)
        if left < right and top < bottom:
            return [
                math.floor(top),
                math.floor(left),
                math.ceil(bottom),
                math.ceil(right),
            ]
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1]


@dataclass
class RGBDFrame:
    """In-memory RGB-D capture with compact 2D metric depth and lazy PNG encoding.

    Supports either compact 2D ``depth_m`` (back-projecting only queried pixels via
    :func:`rpent.spatial.projection.back_project_pixels`) or precomputed 3D
    ``world`` point maps.
    """

    raw_rgb: np.ndarray | None
    annotated_rgb: np.ndarray | None
    world: np.ndarray | None = None
    calibration: dict[str, Any] = field(default_factory=dict)
    depth_m: np.ndarray | None = None
    shape: tuple[int, int] = field(init=False, default=(0, 0))
    _raw_png: bytes | None = field(init=False, default=None)
    _annotated_png: bytes | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        for frame in (self.annotated_rgb, self.raw_rgb, self.depth_m, self.world):
            if frame is not None:
                self.shape = frame.shape[:2]
                break

    @property
    def depth_shape(self) -> tuple[int, int]:
        """Return ``(height, width)`` of the stored depth or point map, or ``(0, 0)``."""
        depth = self.depth_m if self.depth_m is not None else self.world
        return depth.shape[:2] if depth is not None else (0, 0)

    def sample_pixel(self, row: int, col: int) -> np.ndarray:
        """Back-project or look up one native pixel's 3D world coordinates."""
        if self.depth_m is not None:
            k, pose, axes = _camera_calibration(self.calibration)
            return back_project_pixels(
                self.depth_m,
                np.array([row], dtype=np.intp),
                np.array([col], dtype=np.intp),
                k,
                pose,
                camera_axes=axes,
            )[0]
        assert self.world is not None
        return self.world[row, col]

    def sample_box(self, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """Sample valid 3D world points inside a half-open native ``[r0:r1, c0:c1]`` box."""
        if self.depth_m is not None:
            sub = self.depth_m[r0:r1, c0:c1]
            rr, cc = np.nonzero(valid_depth(sub))
            k, pose, axes = _camera_calibration(self.calibration)
            return back_project_pixels(
                self.depth_m, rr + r0, cc + c0, k, pose, camera_axes=axes
            )
        assert self.world is not None
        sub = self.world[r0:r1, c0:c1].reshape(-1, 3)
        return sub[np.isfinite(sub).all(axis=1)]

    def sample_mask(self, mask: np.ndarray) -> np.ndarray:
        """Sample 3D world points at True entries of a native boolean ``mask``."""
        if self.depth_m is not None:
            rr, cc = np.nonzero(mask)
            k, pose, axes = _camera_calibration(self.calibration)
            return back_project_pixels(self.depth_m, rr, cc, k, pose, camera_axes=axes)
        assert self.world is not None
        return self.world[mask]

    def raw_png(self) -> bytes:
        """Return lazily encoded raw PNG bytes for model or perception queries."""
        if self._raw_png is None:
            if self.raw_rgb is None:
                raise RuntimeError("raw_rgb was released before PNG encoding")
            self._raw_png = encode_png(self.raw_rgb)
        return self._raw_png

    def annotated_png(self, size_hw: tuple[int, int]) -> bytes:
        """Return lazily encoded (and optionally resized) annotated PNG bytes."""
        if size_hw != self.shape:
            source = self.annotated_rgb
            if source is None:
                source = self._annotated_png or self.raw_png()
            return encode_png(source, size=size_hw[::-1])
        if self._annotated_png is None:
            if self.annotated_rgb is None or self.annotated_rgb is self.raw_rgb:
                return self.raw_png()
            self._annotated_png = encode_png(self.annotated_rgb)
        return self._annotated_png

    def release_uncompressed_rgb(self, *, keep_png: bool = True) -> None:
        """Release uncompressed RGB arrays while keeping depth and optional raw PNG."""
        if keep_png:
            if self.raw_rgb is not None:
                self.raw_png()
        else:
            self._raw_png = None
        self._annotated_png = None
        self.raw_rgb = self.annotated_rgb = None
