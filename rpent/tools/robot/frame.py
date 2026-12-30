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

"""Calibrated immutable RGB-D camera frame with lazy sparse 3-D projection."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from rpent.spatial.projection import (
    CameraAxes,
    back_project_pixels,
    valid_depth,
    world_from_depth,
)
from rpent.tools.media import png_shape
from rpent.utils.image import decode_rgb_png, encode_png_bytes

__all__ = ["CalibratedFrame"]

_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def _snapshot(value: np.ndarray, dtype: type | None = None) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _is_int(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


def _is_standard_pinhole(intrinsics: np.ndarray) -> bool:
    return bool(
        intrinsics[0, 0] > 0
        and intrinsics[1, 1] > 0
        and intrinsics[0, 1] == 0
        and intrinsics[1, 0] == 0
    )


def _validate_pixel_indices(
    rows: Sequence[int] | np.ndarray,
    cols: Sequence[int] | np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    rows_raw = np.asarray(rows)
    cols_raw = np.asarray(cols)
    if rows_raw.ndim != 1 or cols_raw.ndim != 1 or rows_raw.shape != cols_raw.shape:
        raise ValueError(
            "rows and cols must be 1D sequences of the same length, got shapes "
            f"{rows_raw.shape} and {cols_raw.shape}"
        )
    if rows_raw.size == 0:
        empty = np.empty((0,), dtype=np.intp)
        return empty, empty
    if not np.issubdtype(rows_raw.dtype, np.integer) or not np.issubdtype(
        cols_raw.dtype, np.integer
    ):
        raise ValueError("rows and cols must contain integer pixel indices")
    rows_i = rows_raw.astype(np.intp, copy=False)
    cols_i = cols_raw.astype(np.intp, copy=False)
    height, width = shape
    if (
        (rows_i < 0).any()
        or (rows_i >= height).any()
        or (cols_i < 0).any()
        or (cols_i >= width).any()
    ):
        raise IndexError(f"pixel indices must be within [0, {height}) x [0, {width})")
    return rows_i, cols_i


class CalibratedFrame:
    """One aligned RGB/3-D camera observation in a caller-owned metric frame.

    Supply either ``world_xyz`` or optical-axis ``depth_m`` with pinhole
    ``intrinsics`` and ``camera_to_world`` (or set ``require_3d=False`` for
    RGB-only cameras). By default ``camera_to_world`` uses OpenCV camera axes
    (+Y down, +Z forward); pass ``camera_axes="opengl"`` for OpenGL/USD/MuJoCo
    poses (+Y up, -Z forward), which are normalized to OpenCV axes on
    construction.

    Depth-backed observations project lazily: sparse queries via
    :meth:`sample_pixels`, :meth:`sample_box`, and :meth:`sample_mask` only
    back-project requested pixels, while :attr:`world_xyz` materializes and
    caches the full ``[H, W, 3]`` map on demand. Arrays are copied and read-only.
    """

    camera: str
    step: int
    world_frame_id: str
    image_shape: tuple[int, int]
    depth_m: np.ndarray | None
    intrinsics: np.ndarray | None
    camera_to_world: np.ndarray | None
    up_direction: np.ndarray | None
    valid_mask: np.ndarray
    source_refs: dict[str, str]
    role: str | None
    is_primary: bool
    _has_3d: bool
    _rgb: np.ndarray | None
    _png_bytes: bytes | None
    _world_xyz: np.ndarray | None
    _lock: threading.Lock

    def __init__(
        self,
        camera: str,
        step: int,
        world_frame_id: str,
        rgb: np.ndarray,
        world_xyz: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
        camera_to_world: np.ndarray | None = None,
        up_direction: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        source_refs: Mapping[str, str] | None = None,
        *,
        camera_axes: CameraAxes = "opencv",
        role: str | None = None,
        is_primary: bool = False,
        require_3d: bool = True,
    ) -> None:
        if (
            not camera.strip()
            or not world_frame_id.strip()
            or not _is_int(step)
            or step < 0
        ):
            raise ValueError(
                "observation requires a camera, frame ID and recorded step"
            )
        step = int(step)
        if camera_axes not in ("opencv", "opengl"):
            raise ValueError(
                f"camera_axes must be 'opencv' or 'opengl', got {camera_axes!r}"
            )
        rgb_snap = _snapshot(rgb)
        if rgb_snap.dtype != np.uint8 or rgb_snap.ndim != 3 or rgb_snap.shape[2] != 3:
            raise ValueError("RGB must be a uint8 array with shape [H,W,3]")
        if min(rgb_snap.shape[:2]) < 1:
            raise ValueError("geometry images must have nonempty dimensions")
        shape = (int(rgb_snap.shape[0]), int(rgb_snap.shape[1]))

        depth = None
        if depth_m is not None:
            depth_arr = np.asarray(depth_m)
            depth_dtype: Any = np.float32 if depth_arr.dtype == np.float32 else float
            depth = _snapshot(depth_arr, depth_dtype)
        if depth is not None and depth.shape != shape:
            raise ValueError("metric depth must match the RGB resolution")

        transform = camera_to_world
        if transform is not None:
            transform = _snapshot(transform, float)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-4)
                or not np.allclose(
                    transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4
                )
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)
            ):
                raise ValueError("camera_to_world must be a finite rigid 4x4 transform")
            if camera_axes == "opengl":
                transform = _snapshot(transform @ _OPENGL_TO_OPENCV, float)
        elif camera_axes == "opengl":
            raise ValueError("camera_axes='opengl' requires camera_to_world")

        k = intrinsics
        if k is not None:
            k = _snapshot(k, float)
            if (
                k.shape != (3, 3)
                or not np.isfinite(k).all()
                or abs(np.linalg.det(k)) < 1e-12
                or not np.allclose(k[2], [0, 0, 1])
            ):
                raise ValueError("intrinsics must be an invertible pinhole 3x3 matrix")

        world: np.ndarray | None = None
        has_3d = True
        if world_xyz is not None:
            world = _snapshot(world_xyz, float)
            if world.shape != (*shape, 3):
                raise ValueError("world_xyz must match RGB with shape [H,W,3]")
            valid = np.isfinite(world).all(axis=-1)
            if depth is not None:
                valid &= valid_depth(depth)
            elif transform is not None:
                optical_depth = (world - transform[:3, 3]) @ transform[:3, 2]
                valid &= valid_depth(optical_depth)
        elif depth is not None and k is not None and transform is not None:
            valid = valid_depth(depth)
        elif not require_3d:
            has_3d = False
            valid = np.zeros(shape, dtype=bool)
        else:
            raise ValueError("supply world_xyz or depth_m with intrinsics and pose")

        if valid_mask is not None:
            supplied = np.asarray(valid_mask)
            if supplied.shape != shape or supplied.dtype != np.bool_:
                raise ValueError("valid_mask must be a boolean array matching RGB")
            valid &= supplied

        up = up_direction
        if up is not None:
            up = np.asarray(up, dtype=float)
            if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
                raise ValueError("up_direction must be a finite nonzero 3-vector")
            up = _snapshot(up / np.linalg.norm(up))

        self._init_fields(
            camera=camera,
            step=step,
            world_frame_id=world_frame_id,
            image_shape=shape,
            depth_m=depth,
            intrinsics=k,
            camera_to_world=transform,
            up_direction=up,
            valid_mask=_snapshot(valid),
            source_refs={} if source_refs is None else dict(source_refs),
            role=role,
            is_primary=bool(is_primary),
            has_3d=has_3d,
            rgb=rgb_snap,
            png_bytes=None,
            world_xyz=world,
        )

    def _init_fields(
        self,
        *,
        camera: str,
        step: int,
        world_frame_id: str,
        image_shape: tuple[int, int],
        depth_m: np.ndarray | None,
        intrinsics: np.ndarray | None,
        camera_to_world: np.ndarray | None,
        up_direction: np.ndarray | None,
        valid_mask: np.ndarray,
        source_refs: dict[str, str],
        role: str | None,
        is_primary: bool,
        has_3d: bool,
        rgb: np.ndarray | None,
        png_bytes: bytes | None,
        world_xyz: np.ndarray | None,
    ) -> None:
        for attr, val in (
            ("camera", camera),
            ("step", step),
            ("world_frame_id", world_frame_id),
            ("image_shape", image_shape),
            ("depth_m", depth_m),
            ("intrinsics", intrinsics),
            ("camera_to_world", camera_to_world),
            ("up_direction", up_direction),
            ("valid_mask", valid_mask),
            ("source_refs", MappingProxyType(dict(source_refs))),
            ("role", role),
            ("is_primary", is_primary),
            ("_has_3d", has_3d),
            ("_rgb", rgb),
            ("_png_bytes", png_bytes),
            ("_world_xyz", world_xyz),
            ("_lock", threading.Lock()),
        ):
            object.__setattr__(self, attr, val)

    def _clone(self, **overrides: Any) -> CalibratedFrame:
        clone = object.__new__(CalibratedFrame)
        fields = {
            "camera": self.camera,
            "step": self.step,
            "world_frame_id": self.world_frame_id,
            "image_shape": self.image_shape,
            "depth_m": self.depth_m,
            "intrinsics": self.intrinsics,
            "camera_to_world": self.camera_to_world,
            "up_direction": self.up_direction,
            "valid_mask": self.valid_mask,
            "source_refs": dict(self.source_refs),
            "role": self.role,
            "is_primary": self.is_primary,
            "has_3d": self._has_3d,
            "rgb": self._rgb,
            "png_bytes": self._png_bytes,
            "world_xyz": self._world_xyz,
        }
        fields.update(overrides)
        clone._init_fields(**fields)
        return clone

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(camera={self.camera!r}, step={self.step}, "
            f"world_frame_id={self.world_frame_id!r}, "
            f"image_shape={self.image_shape!r})"
        )

    @property
    def has_3d(self) -> bool:
        """Whether this frame carries metric 3-D world coordinates or calibrated depth."""
        return self._has_3d

    @property
    def rgb(self) -> np.ndarray:
        """Return the read-only RGB raster, decoding retained PNG bytes if compacted."""
        if self._rgb is not None:
            return self._rgb
        if self._png_bytes is not None:
            return _snapshot(decode_rgb_png(self._png_bytes))
        raise RuntimeError("RGB image was released for this observation")

    @property
    def world_xyz(self) -> np.ndarray:
        """Return the read-only ``[H, W, 3]`` world map, projecting lazily if needed."""
        if not self._has_3d:
            raise ValueError(
                f"frame {self.camera!r} at step {self.step} has no 3-D geometry"
            )
        world = self._world_xyz
        if world is not None:
            return world
        with self._lock:
            if self._world_xyz is None:
                computed = self._project_full_world()
                computed.setflags(write=False)
                object.__setattr__(self, "_world_xyz", computed)
            return self._world_xyz

    def _project_pixels(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        if not self._has_3d:
            raise ValueError(
                f"frame {self.camera!r} at step {self.step} has no 3-D geometry"
            )
        assert (
            self.depth_m is not None
            and self.intrinsics is not None
            and self.camera_to_world is not None
        )
        if _is_standard_pinhole(self.intrinsics):
            return back_project_pixels(
                self.depth_m,
                rows,
                cols,
                self.intrinsics,
                self.camera_to_world,
                camera_axes="opencv",
                mask_invalid=True,
            )
        if rows.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        z = np.asarray(self.depth_m[rows, cols], dtype=np.float64)
        z = np.where(valid_depth(z), z, np.nan)
        pixels = np.column_stack((cols, rows, np.ones(rows.size, dtype=np.float64)))
        camera_points = (pixels @ np.linalg.inv(self.intrinsics).T) * z[:, None]
        return (
            camera_points @ self.camera_to_world[:3, :3].T + self.camera_to_world[:3, 3]
        )

    def _project_full_world(self) -> np.ndarray:
        assert (
            self.depth_m is not None
            and self.intrinsics is not None
            and self.camera_to_world is not None
        )
        if _is_standard_pinhole(self.intrinsics):
            return world_from_depth(
                self.depth_m,
                self.intrinsics,
                self.camera_to_world,
                camera_axes="opencv",
                mask_invalid=True,
            )
        rows, cols = np.indices(self.image_shape)
        pixels = np.stack((cols, rows, np.ones(self.image_shape)), axis=-1)
        z = np.where(valid_depth(self.depth_m), self.depth_m, np.nan)
        camera_points = (pixels @ np.linalg.inv(self.intrinsics).T) * z[..., None]
        return (
            camera_points @ self.camera_to_world[:3, :3].T + self.camera_to_world[:3, 3]
        )

    def sample_pixels(
        self,
        rows: Sequence[int] | np.ndarray,
        cols: Sequence[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``(world_xyz [N, 3], valid [N])`` at native pixels without projecting the full frame."""
        if not self._has_3d:
            raise ValueError(
                f"frame {self.camera!r} at step {self.step} has no 3-D geometry"
            )
        rows_i, cols_i = _validate_pixel_indices(rows, cols, self.image_shape)
        if rows_i.size == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=bool)
        points = (
            self._world_xyz[rows_i, cols_i]
            if self._world_xyz is not None
            else self._project_pixels(rows_i, cols_i)
        )
        valid = self.valid_mask[rows_i, cols_i] & np.isfinite(points).all(axis=-1)
        return points, valid

    def sample_box(self, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        """Sample valid ``[K, 3]`` world points inside half-open native ``[r0:r1, c0:c1]``."""
        if not self._has_3d:
            raise ValueError(
                f"frame {self.camera!r} at step {self.step} has no 3-D geometry"
            )
        bounds = (r0, c0, r1, c1)
        height, width = self.image_shape
        if any(not _is_int(v) for v in bounds):
            raise ValueError(f"box [{r0}, {c0}, {r1}, {c1}] bounds must be integers")
        r0_i, c0_i, r1_i, c1_i = (int(v) for v in bounds)
        if not (0 <= r0_i <= r1_i <= height) or not (0 <= c0_i <= c1_i <= width):
            raise ValueError(
                f"box [{r0_i}, {c0_i}, {r1_i}, {c1_i}] must satisfy "
                f"0 <= r0 <= r1 <= {height} and 0 <= c0 <= c1 <= {width}"
            )
        if r0_i == r1_i or c0_i == c1_i:
            return np.empty((0, 3), dtype=np.float64)
        sub_valid = self.valid_mask[r0_i:r1_i, c0_i:c1_i]
        if self._world_xyz is not None:
            points = self._world_xyz[r0_i:r1_i, c0_i:c1_i][sub_valid]
            return points[np.isfinite(points).all(axis=-1)]
        rr, cc = np.nonzero(sub_valid)
        if rr.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        points = self._project_pixels(rr + r0_i, cc + c0_i)
        return points[np.isfinite(points).all(axis=-1)]

    def sample_mask(self, mask: np.ndarray) -> np.ndarray:
        """Sample valid ``[K, 3]`` world points inside a native boolean ``mask``."""
        if not self._has_3d:
            raise ValueError(
                f"frame {self.camera!r} at step {self.step} has no 3-D geometry"
            )
        arr = np.asarray(mask)
        if arr.dtype != np.bool_ or arr.shape != self.image_shape:
            raise ValueError(
                f"mask must be a boolean array with shape {self.image_shape}, "
                f"got dtype={arr.dtype} shape={arr.shape}"
            )
        selected = arr & self.valid_mask
        if self._world_xyz is not None:
            points = self._world_xyz[selected]
            return points[np.isfinite(points).all(axis=-1)]
        rr, cc = np.nonzero(selected)
        if rr.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        points = self._project_pixels(rr, cc)
        return points[np.isfinite(points).all(axis=-1)]

    def optical_depth(self) -> np.ndarray | None:
        """Return optical-axis depths when supplied or derivable from the pose."""
        if self.depth_m is not None:
            return self.depth_m
        if self._has_3d and self.camera_to_world is not None:
            transform = self.camera_to_world
            return (self.world_xyz - transform[:3, 3]) @ transform[:3, 2]
        return None

    def png_bytes(self) -> bytes:
        """Encode and cache the RGB raster as PNG bytes without Pillow."""
        cached = self._png_bytes
        if cached is not None:
            return cached
        with self._lock:
            if self._png_bytes is None:
                if self._rgb is None:
                    raise RuntimeError("RGB image was released for this observation")
                object.__setattr__(
                    self, "_png_bytes", encode_png_bytes(self._rgb, compress_level=1)
                )
            return self._png_bytes

    def with_step(
        self,
        step: int,
        *,
        source_refs: Mapping[str, str] | None = None,
    ) -> CalibratedFrame:
        """Return an immutable copy bound to a recorded step index and optional refs."""
        if not _is_int(step) or step < 0:
            raise ValueError(f"step must be a nonnegative int, got {step!r}")
        refs = dict(self.source_refs)
        if source_refs:
            refs.update(source_refs)
        return self._clone(step=int(step), source_refs=refs)

    def compact_rgb(self, *, keep_png: bool = True) -> CalibratedFrame:
        """Return an immutable view with uncompressed RGB released to save memory."""
        if self._rgb is None:
            if keep_png:
                if self._png_bytes is None:
                    raise RuntimeError(
                        "cannot retain PNG bytes after RGB was already released"
                    )
                return self
            if self._png_bytes is None:
                return self
        retained_png = self.png_bytes() if keep_png else None
        return self._clone(rgb=None, png_bytes=retained_png)

    @classmethod
    def from_png(
        cls,
        *,
        camera: str,
        step: int,
        world_frame_id: str,
        png_bytes: bytes,
        world_xyz: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
        camera_to_world: np.ndarray | None = None,
        up_direction: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        source_refs: Mapping[str, str] | None = None,
        camera_axes: CameraAxes = "opencv",
        role: str | None = None,
        is_primary: bool = False,
        require_3d: bool = True,
    ) -> CalibratedFrame:
        """Build an immutable frame directly from encoded PNG bytes without decoding RGB eagerly."""
        if (
            not camera.strip()
            or not world_frame_id.strip()
            or not _is_int(step)
            or step < 0
        ):
            raise ValueError(
                "observation requires a camera, frame ID and recorded step"
            )
        step = int(step)
        if camera_axes not in ("opencv", "opengl"):
            raise ValueError(
                f"camera_axes must be 'opencv' or 'opengl', got {camera_axes!r}"
            )
        raw_png = bytes(png_bytes)
        shape = png_shape(raw_png)
        if shape is None or min(shape) < 1:
            raise ValueError("png_bytes must be a valid non-empty PNG image")

        depth = None
        if depth_m is not None:
            depth_arr = np.asarray(depth_m)
            depth_dtype: Any = np.float32 if depth_arr.dtype == np.float32 else float
            depth = _snapshot(depth_arr, depth_dtype)
        if depth is not None and depth.shape != shape:
            raise ValueError("metric depth must match the RGB resolution")

        transform = camera_to_world
        if transform is not None:
            transform = _snapshot(transform, float)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-4)
                or not np.allclose(
                    transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4
                )
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-4)
            ):
                raise ValueError("camera_to_world must be a finite rigid 4x4 transform")
            if camera_axes == "opengl":
                transform = _snapshot(transform @ _OPENGL_TO_OPENCV, float)
        elif camera_axes == "opengl":
            raise ValueError("camera_axes='opengl' requires camera_to_world")

        k = intrinsics
        if k is not None:
            k = _snapshot(k, float)
            if (
                k.shape != (3, 3)
                or not np.isfinite(k).all()
                or abs(np.linalg.det(k)) < 1e-12
                or not np.allclose(k[2], [0, 0, 1])
            ):
                raise ValueError("intrinsics must be an invertible pinhole 3x3 matrix")

        world: np.ndarray | None = None
        has_3d = True
        if world_xyz is not None:
            world = _snapshot(world_xyz, float)
            if world.shape != (*shape, 3):
                raise ValueError("world_xyz must match RGB with shape [H,W,3]")
            valid = np.isfinite(world).all(axis=-1)
            if depth is not None:
                valid &= valid_depth(depth)
            elif transform is not None:
                optical_depth = (world - transform[:3, 3]) @ transform[:3, 2]
                valid &= valid_depth(optical_depth)
        elif depth is not None and k is not None and transform is not None:
            valid = valid_depth(depth)
        elif not require_3d:
            has_3d = False
            valid = np.zeros(shape, dtype=bool)
        else:
            raise ValueError("supply world_xyz or depth_m with intrinsics and pose")

        if valid_mask is not None:
            supplied = np.asarray(valid_mask)
            if supplied.shape != shape or supplied.dtype != np.bool_:
                raise ValueError("valid_mask must be a boolean array matching RGB")
            valid &= supplied

        up = up_direction
        if up is not None:
            up = np.asarray(up, dtype=float)
            if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
                raise ValueError("up_direction must be a finite nonzero 3-vector")
            up = _snapshot(up / np.linalg.norm(up))

        frame = object.__new__(cls)
        frame._init_fields(
            camera=camera,
            step=step,
            world_frame_id=world_frame_id,
            image_shape=shape,
            depth_m=depth,
            intrinsics=k,
            camera_to_world=transform,
            up_direction=up,
            valid_mask=_snapshot(valid),
            source_refs={} if source_refs is None else dict(source_refs),
            role=role,
            is_primary=bool(is_primary),
            has_3d=has_3d,
            rgb=None,
            png_bytes=raw_png,
            world_xyz=world,
        )
        return frame
