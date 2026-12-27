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

"""Explicit camera observations for geometry, independent of sensor file layouts."""

from __future__ import annotations

import io
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from rpent.spatial.projection import (
    CameraAxes,
    back_project_pixels,
    map_box,
    map_pixel,
    valid_depth,
    world_from_depth,
)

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


class GeometryObservation:
    """One aligned RGB/3-D observation in a caller-owned metric coordinate frame.

    Supply either ``world_xyz`` or optical-axis ``depth_m`` with pinhole
    ``intrinsics`` and ``camera_to_world``. By default ``camera_to_world`` uses
    OpenCV camera axes (+Y down, +Z forward); pass ``camera_axes="opengl"`` for
    OpenGL/USD/MuJoCo poses (+Y up, -Z forward), which are normalized to OpenCV
    axes on construction.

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

        depth = None if depth_m is None else _snapshot(depth_m, float)
        if depth is not None and depth.shape != shape:
            raise ValueError("metric depth must match the RGB resolution")

        transform = camera_to_world
        if transform is not None:
            transform = _snapshot(transform, float)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                # Native renderers may publish a rotation computed in float32.
                or not np.allclose(
                    transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6
                )
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1)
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
        else:
            if depth is None or k is None or transform is None:
                raise ValueError("supply world_xyz or depth_m with intrinsics and pose")
            valid = valid_depth(depth)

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

        object.__setattr__(self, "camera", camera)
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "world_frame_id", world_frame_id)
        object.__setattr__(self, "image_shape", shape)
        object.__setattr__(self, "depth_m", depth)
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "camera_to_world", transform)
        object.__setattr__(self, "up_direction", up)
        object.__setattr__(self, "valid_mask", _snapshot(valid))
        object.__setattr__(
            self, "source_refs", {} if source_refs is None else dict(source_refs)
        )
        object.__setattr__(self, "_rgb", rgb_snap)
        object.__setattr__(self, "_png_bytes", None)
        object.__setattr__(self, "_world_xyz", world)
        object.__setattr__(self, "_lock", threading.Lock())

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
    def rgb(self) -> np.ndarray:
        """Return the read-only RGB raster, decoding retained PNG bytes if compacted."""
        if self._rgb is not None:
            return self._rgb
        if self._png_bytes is not None:
            with Image.open(io.BytesIO(self._png_bytes)) as img:
                return _snapshot(np.asarray(img.convert("RGB"), dtype=np.uint8))
        raise RuntimeError("RGB image was released for this observation")

    @property
    def world_xyz(self) -> np.ndarray:
        """Return the read-only ``[H, W, 3]`` world map, projecting lazily if needed."""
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
        if self.camera_to_world is not None:
            transform = self.camera_to_world
            return (self.world_xyz - transform[:3, 3]) @ transform[:3, 2]
        return None

    def png_bytes(self) -> bytes:
        """Encode and cache the RGB raster as PNG bytes for perception models."""
        cached = self._png_bytes
        if cached is not None:
            return cached
        with self._lock:
            if self._png_bytes is None:
                if self._rgb is None:
                    raise RuntimeError("RGB image was released for this observation")
                buffer = io.BytesIO()
                Image.fromarray(self._rgb).save(buffer, format="PNG", compress_level=1)
                object.__setattr__(self, "_png_bytes", buffer.getvalue())
            return self._png_bytes

    def compact_rgb(self, *, keep_png: bool = True) -> GeometryObservation:
        """Return an immutable view with uncompressed RGB released to save memory.

        Depth, calibration, and any already-materialized ``world_xyz`` remain
        shared and read-only. When ``keep_png`` is ``True``, encoded PNG bytes
        stay cached so :meth:`png_bytes` and :attr:`rgb` continue to work.
        """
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
        clone = object.__new__(GeometryObservation)
        object.__setattr__(clone, "camera", self.camera)
        object.__setattr__(clone, "step", self.step)
        object.__setattr__(clone, "world_frame_id", self.world_frame_id)
        object.__setattr__(clone, "image_shape", self.image_shape)
        object.__setattr__(clone, "depth_m", self.depth_m)
        object.__setattr__(clone, "intrinsics", self.intrinsics)
        object.__setattr__(clone, "camera_to_world", self.camera_to_world)
        object.__setattr__(clone, "up_direction", self.up_direction)
        object.__setattr__(clone, "valid_mask", self.valid_mask)
        object.__setattr__(clone, "source_refs", dict(self.source_refs))
        object.__setattr__(clone, "_rgb", None)
        object.__setattr__(clone, "_png_bytes", retained_png)
        object.__setattr__(clone, "_world_xyz", self._world_xyz)
        object.__setattr__(clone, "_lock", threading.Lock())
        return clone


class ObservationProvider(Protocol):
    """Resolve camera names and steps without exposing environment file conventions."""

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        """Return one aligned snapshot; resolve step=-1 to its recorded source step."""
        ...


@runtime_checkable
class _MultiResolutionProvider(ObservationProvider, Protocol):
    def get_observation_at_shape(
        self, *, camera: str, step: int, image_shape: list[int]
    ) -> GeometryObservation: ...


def recorded_observation(
    provider: ObservationProvider,
    *,
    camera: str,
    step: int,
    image_shape: list[int] | None = None,
) -> GeometryObservation:
    """Resolve one recorded view and check its identity before using any pixels."""
    if not _is_int(step) or step < -1:
        raise ValueError(f"Expected -1 or a recorded step, got {step!r}.")
    step = int(step)
    if image_shape is not None and isinstance(provider, _MultiResolutionProvider):
        obs = provider.get_observation_at_shape(
            camera=camera, step=step, image_shape=image_shape
        )
    else:
        obs = provider.get_observation(camera=camera, step=step)
    if (
        not isinstance(obs, GeometryObservation)
        or obs.camera != camera
        or (step >= 0 and obs.step != step)
    ):
        raise ValueError("Provider returned a different camera or step.")
    if image_shape is not None:
        _check_raster(image_shape, obs)
    return obs


def _check_raster(image_shape: list[int], obs: GeometryObservation) -> None:
    h, w = image_shape
    nh, nw = obs.image_shape
    if h * nw != w * nh:
        raise ValueError(
            "Selection must use the full calibrated image at its original aspect ratio."
        )


class MultiViewObservationProvider(ObservationProvider, Protocol):
    """Optionally enumerate additional calibrated snapshots; acquisition belongs to the caller."""

    def additional_observations(
        self, primary: GeometryObservation
    ) -> Iterable[GeometryObservation]:
        """Yield other actual cameras in the same metric frame and identify their recorded step."""
        ...


Index = Annotated[int, Field(strict=True, ge=0)]
Size = Annotated[int, Field(strict=True, gt=0)]


class ImageSelection(BaseModel):
    """Native or resized full-frame pixels, with exclusive bottom/right box edges."""

    model_config = ConfigDict(extra="forbid")
    image_shape: Annotated[
        list[Size],
        Field(
            min_length=2,
            max_length=2,
            description="Height and width of the image used to select these pixels.",
        ),
    ]
    points_rc: (
        Annotated[
            list[Annotated[list[Index], Field(min_length=2, max_length=2)]],
            Field(min_length=1, max_length=16),
        ]
        | None
    ) = None
    box_rc: Annotated[list[Index], Field(min_length=4, max_length=4)] | None = None
    height_m: (
        Annotated[list[FiniteFloat | None], Field(min_length=2, max_length=2)] | None
    ) = None

    @model_validator(mode="after")
    def check_extent(self):
        if (self.points_rc is None) == (self.box_rc is None):
            raise ValueError("Supply points_rc or box_rc.")
        h, w = self.image_shape
        for i, (r, c) in enumerate(self.points_rc or ()):
            if r >= h or c >= w:
                raise ValueError(
                    f"Pixel [{r}, {c}] at index {i} exceeds image_shape [{h}, {w}]. "
                    f"Choose rows 0..{h - 1} and columns 0..{w - 1} on the same "
                    "image used to declare image_shape."
                )
        if self.box_rc:
            r0, c0, r1, c1 = self.box_rc
            if not (r0 < r1 <= h and c0 < c1 <= w):
                raise ValueError(
                    f"box_rc={self.box_rc} is invalid for image_shape [{h}, {w}]. "
                    f"Use 0 <= top < bottom <= {h} and 0 <= left < right <= {w}. "
                    "Select the visible box on the same image used to declare image_shape."
                )
        if self.height_m is not None:
            low, high = self.height_m
            if low is not None and high is not None and low > high:
                raise ValueError(
                    "height_m is [low, high] in metres and requires low <= high."
                )
        return self

    def native(self, obs: GeometryObservation):
        """Map pixel centers and half-open boxes to the measured raster."""
        nh, nw = obs.image_shape
        _check_raster(self.image_shape, obs)
        if self.points_rc is not None:
            return [
                map_pixel(point, self.image_shape, (nh, nw)) for point in self.points_rc
            ], None
        return [], map_box(self.box_rc, self.image_shape, (nh, nw))
