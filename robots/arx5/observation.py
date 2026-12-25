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

"""ARX RGB-D snapshot and calibrated table geometry."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import yaml
from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    field_validator,
    model_validator,
)
from scipy.spatial.transform import Rotation

from robots.arx5.thresholds import BASELINE
from rpent.utils.rpc import make_rpc_client

Arm = Literal["left", "right"]
Camera = Literal["head", "left_wrist", "right_wrist"]
ARMS = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")


class ArmConfig(BaseModel):
    """External RPC endpoint and calibration for one arm."""

    model_config = ConfigDict(extra="forbid")
    endpoint: str
    table_from_base: list[list[float]]
    home_joints_rad: list[FiniteFloat] | None = Field(
        default=None, min_length=6, max_length=6
    )

    @field_validator("table_from_base")
    @classmethod
    def validate_transform(cls, value):
        """Require a rigid calibrated transform."""
        _transform(value)
        return value


class CameraConfig(BaseModel):
    """Reference-frame transform and enabled camera profile."""

    model_config = ConfigDict(extra="forbid")
    serial: str = Field(min_length=1)
    size: tuple[PositiveInt, PositiveInt]
    parent_from_camera: list[list[float]]

    @field_validator("parent_from_camera")
    @classmethod
    def validate_transform(cls, value):
        """Require a rigid calibrated transform."""
        _transform(value)
        return value


class ArxConfig(BaseModel):
    """Endpoints and calibration for one dual-arm station."""

    model_config = ConfigDict(extra="forbid")
    arms: dict[Arm, ArmConfig]
    camera_endpoint: str = Field(pattern=r"^http://127\.0\.0\.1:[1-9][0-9]{0,4}$")
    cameras: dict[Camera, CameraConfig]
    j6_to_tcp_m: tuple[float, float, float] = (0.12, 0.0, 0.0)

    @model_validator(mode="after")
    def validate_station(self):
        """Require a complete and unambiguous dual-arm station."""
        if set(self.arms) != set(ARMS) or set(self.cameras) != set(CAMERAS):
            raise ValueError("Configure both arms and all three cameras")
        if len({arm.endpoint for arm in self.arms.values()}) != len(ARMS):
            raise ValueError("Each ARX arm needs a separate endpoint")
        port = urlsplit(self.camera_endpoint).port
        if any(urlsplit(arm.endpoint).port == port for arm in self.arms.values()):
            raise ValueError("Expected a camera port distinct from both arm ports")
        if len({camera.serial for camera in self.cameras.values()}) != len(CAMERAS):
            raise ValueError("Each ARX camera needs a unique serial")
        if not np.isfinite(self.j6_to_tcp_m).all():
            raise ValueError("TCP offset must be finite")
        return self

    @classmethod
    def load(cls, path: Path) -> ArxConfig:
        """Read calibration and endpoints from the station YAML file."""
        return cls.model_validate(yaml.safe_load(path.read_text()))


def _transform(value) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape == (4, 4) and np.isfinite(result).all():
        r = result[:3, :3]
        if (
            np.allclose(result[3], [0, 0, 0, 1])
            and np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(r), 1)
        ):
            return result
    raise ValueError("Calibration must contain a finite rigid 4x4 transform")


def pose_matrix(state: dict) -> np.ndarray:
    """Convert SDK J6 telemetry in metres and xyzw to a rigid transform."""
    result = np.eye(4)
    quaternion = np.asarray(state["tcp_quaternion_xyzw"], dtype=float)
    if quaternion.shape != (4,) or not np.isclose(
        np.linalg.norm(quaternion), 1, atol=1e-4
    ):
        raise ValueError("Invalid J6 quaternion")
    result[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    result[:3, 3] = state["tcp_xyz_m"]
    if not np.isfinite(result).all():
        raise ValueError("Invalid J6 position")
    return result


@dataclass(frozen=True)
class PoseError:
    """Errors at the grasp center and J6 relative to a base-frame TCP goal."""

    tcp_m: float
    j6_m: float
    angle_deg: float

    @property
    def within_tolerance(self) -> bool:
        return self.within_limits(tcp_m=BASELINE.final_tcp_m)

    def within_limits(self, *, tcp_m: float) -> bool:
        """Use the requested grasp-center tolerance with fixed J6 and angle limits."""
        # Allow roundoff at inclusive limits after frame/quaternion conversion.
        return (
            self.tcp_m <= tcp_m + 1e-12
            and self.j6_m <= BASELINE.final_j6_m + 1e-12
            and self.angle_deg <= BASELINE.final_angle_deg + 1e-12
        )

    @classmethod
    def measure(
        cls,
        state: dict,
        target: np.ndarray,
        orientation: Rotation,
        offset: np.ndarray,
        *,
        measured_offset: np.ndarray | None = None,
    ) -> PoseError:
        """Compare measured J6 feedback with the desired grasp center and rotation."""
        measured = pose_matrix(state)
        # The pads can shift as the jaws settle, even with J6 stationary.
        actual = offset if measured_offset is None else measured_offset
        center = (measured @ [*actual, 1.0])[:3]
        j6_target = target - orientation.apply(offset)
        angle = (Rotation.from_matrix(measured[:3, :3]) * orientation.inv()).magnitude()
        return cls(
            float(np.linalg.norm(center - target)),
            float(np.linalg.norm(measured[:3, 3] - j6_target)),
            float(np.degrees(angle)),
        )


@dataclass
class CameraFrame:
    """Raw colour and metric aligned depth in a calibrated optical frame."""

    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: dict
    table_from_camera: np.ndarray

    def png(self) -> bytes:
        """Encode the full-resolution RGB frame as a PNG."""
        with BytesIO() as out:
            Image.fromarray(self.rgb).save(out, format="PNG", compress_level=1)
            return out.getvalue()

    def _real_sense_intrinsics(self):
        import pyrealsense2 as rs

        height, width = self.depth_m.shape
        intr = rs.intrinsics()
        intr.width, intr.height = width, height
        p = self.intrinsics
        intr.fx, intr.fy, intr.ppx, intr.ppy = p["fx"], p["fy"], p["cx"], p["cy"]
        intr.model = getattr(rs.distortion, p["model"])
        intr.coeffs = p["coeffs"]
        return intr

    def deproject(self, col: int, row: int) -> np.ndarray:
        """Back-project one original-image pixel into the calibrated table frame."""
        p = self.intrinsics
        depth = float(self.depth_m[row, col])
        if any(p["coeffs"]):
            import pyrealsense2 as rs

            camera_xyz = rs.rs2_deproject_pixel_to_point(
                self._real_sense_intrinsics(), [float(col), float(row)], depth
            )
        else:
            camera_xyz = [
                (col - p["cx"]) / p["fx"] * depth,
                (row - p["cy"]) / p["fy"] * depth,
                depth,
            ]
        return (self.table_from_camera @ [*camera_xyz, 1])[:3]

    def project(self, xyz: np.ndarray) -> np.ndarray | None:
        """Project a table-frame point into this camera."""
        point = self.table_from_camera[:3, :3].T @ (xyz - self.table_from_camera[:3, 3])
        if point[2] <= 0:
            return None
        p = self.intrinsics
        if any(p["coeffs"]):
            import pyrealsense2 as rs

            return np.array(
                rs.rs2_project_point_to_pixel(
                    self._real_sense_intrinsics(), point.tolist()
                )
            )
        return point[:2] / point[2] * [p["fx"], p["fy"]] + [p["cx"], p["cy"]]


@dataclass
class Observation:
    """Selected calibrated views and both measured J6 poses from one observation."""

    observation_id: str
    frames: dict[Camera, CameraFrame]
    poses: dict[Arm, dict]

    @property
    def j6(self) -> dict[Arm, dict]:
        """Return arm states in their SDK zero frames."""
        return {side: pose["state"] for side, pose in self.poses.items()}

    @cached_property
    def _png_frames(self) -> tuple[bytes, ...]:
        return tuple(frame.png() for frame in self.frames.values())

    def images(self) -> tuple[list[dict], list[bytes]]:
        """Return RPent image metadata and full-resolution PNGs in camera order."""
        return (
            [
                {
                    "camera": name,
                    "observation_id": self.observation_id,
                    "width": frame.rgb.shape[1],
                    "height": frame.rgb.shape[0],
                }
                for name, frame in self.frames.items()
            ],
            list(self._png_frames),
        )


class SnapshotClient:
    """Read observations from the native station RPC."""

    def __init__(self, config: ArxConfig, views: tuple[Camera, ...] = CAMERAS):
        self._config = config
        self._views = views
        self._camera = make_rpc_client(config.camera_endpoint)

    def close(self) -> None:
        """Release the camera client without stopping the service."""
        self._camera.close()

    def capture(self, after_s: float | None = None) -> Observation:
        """Fetch RGB-D and J6 state, with fresh frames after a completed action."""
        sample = self._camera.call(
            "env.get_observation",
            kwargs={"after_s": after_s, "views": self._views},
            timeout_s=8,
        )
        if sample["views"].keys() != set(self._views):
            raise ValueError("Unexpected camera views in ARX5 snapshot")
        for name, view in sample["views"].items():
            width, height = self._config.cameras[name].size
            view["rgb"] = _unpack_pixels(view.pop("rgb_zlib"), "u1", (height, width, 3))
            view["depth_m"] = _unpack_pixels(
                view.pop("depth_m_zlib"), "<f4", (height, width)
            )
        return _calibrated_observation(sample, self._config)


def compress_pixels(array: np.ndarray) -> np.ndarray:
    """Return a lossless byte array for RPent's ndarray RPC transport."""
    return np.frombuffer(zlib.compress(array.tobytes(), level=1), dtype=np.uint8)


def _unpack_pixels(
    data: bytes | np.ndarray, dtype: str, shape: tuple[int, ...]
) -> np.ndarray:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError(f"Invalid compressed {dtype} image for shape {shape}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def _calibrated_observation(sample: dict, config: ArxConfig) -> Observation:
    """Apply the station calibration to a single verified RGB-D and J6 observation."""
    poses = sample["poses"]
    frames = {}
    for name, view in sample["views"].items():
        profile = config.cameras[name]
        w, h = profile.size
        if (
            view["serial"] != profile.serial
            or view["rgb"].shape != (h, w, 3)
            or view["depth_m"].shape != (h, w)
        ):
            raise ValueError(f"{name}: RGB-D serial or size differs from calibration")
        intr = view["intrinsics"]
        if (
            not np.isfinite([intr[k] for k in ("fx", "fy", "cx", "cy")]).all()
            or min(intr["fx"], intr["fy"]) <= 0
        ):
            raise ValueError(f"{name}: invalid intrinsics")
        matrix = np.asarray(profile.parent_from_camera)
        if name != "head":
            side = name.removesuffix("_wrist")
            pose = poses[side]
            state = pose["state"]
            if pose["arm"] != side or pose["tcp_frame"] != f"{side}_sdk_zero":
                raise ValueError(f"{name}: unexpected arm or J6 reference frame")
            matrix = (
                np.asarray(config.arms[side].table_from_base)
                @ pose_matrix(state)
                @ matrix
            )
        frames[name] = CameraFrame(view["rgb"], view["depth_m"], intr, matrix)
    return Observation(sample["observation_id"], frames, poses)


def locate_surface(
    observation: Observation,
    pixels: dict[Camera, tuple[float, float]],
    camera: Camera,
) -> dict:
    """Locate a table-frame surface from (column, row) pixels in one snapshot.

    Prefer head depth and check its projection against the requested view.
    """
    points = {}
    for view, xy in pixels.items():
        h, w = observation.frames[view].depth_m.shape
        if np.isfinite(xy).all():
            col, row = np.rint(xy).astype(int)
            if 0 <= col < w and 0 <= row < h:
                points[view] = (int(col), int(row))

    source = points.get(camera)
    order = CAMERAS if camera == "head" else ("head", camera)
    receipt = {
        "observation_id": observation.observation_id,
        "camera": camera,
        "pixel_xy": source,
        "frame": "table",
    }
    for view in order:
        selected = points.get(view)
        if selected is None:
            continue
        frame = observation.frames[view]
        pixel = _surface_pixel(frame.depth_m, selected)
        if pixel is None:
            continue
        xyz = frame.deproject(*pixel)
        if view != camera and source is not None:
            projected = observation.frames[camera].project(xyz)
            if projected is None or np.linalg.norm(projected - source) > 24:
                continue
        return {
            **receipt,
            "found": True,
            "xyz": xyz.tolist(),
            "depth_camera": view,
            "depth_pixel_xy": pixel,
        }
    return {**receipt, "found": False, "error": "No consistent surface depth"}


def _surface_pixel(depth: np.ndarray, pixel: tuple[int, int]) -> tuple[int, int] | None:
    col, row = pixel
    center = depth[row, col]
    if not np.isfinite(center) or center <= 0:
        return None
    x, y = max(0, col - 2), max(0, row - 2)
    patch = depth[y : row + 3, x : col + 3]
    valid = np.isfinite(patch) & (patch > 0)
    inliers = valid & (np.abs(patch - center) <= 0.015)
    if inliers.sum() < max(5, 0.6 * valid.sum()):
        return None
    rows, cols = np.where(inliers)
    values = patch[inliers]
    nearest = (rows + y - row) ** 2 + (cols + x - col) ** 2
    index = np.lexsort((nearest, np.abs(values - np.median(values))))[0]
    return (int(cols[index] + x), int(rows[index] + y))
