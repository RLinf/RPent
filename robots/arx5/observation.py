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

import json
import zlib
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from time import time
from typing import TYPE_CHECKING, Literal
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from components.models.molmo.client import MolmoClient
    from robots.arx5.env_client import Arx5EnvClient

Arm = Literal["left", "right"]
Camera = Literal["head", "left_wrist", "right_wrist"]
ARMS = ("left", "right")
CAMERAS = ("head", "left_wrist", "right_wrist")
MAX_CAMERA_SKEW_MS = 100
_MAX_ARCHIVE_BYTES = 32 << 20


class ArmConfig(BaseModel):
    """External RPC endpoint and calibration for one arm."""

    model_config = ConfigDict(extra="forbid")
    endpoint: str
    table_from_base: list[list[float]]
    home_joints_rad: list[float] | None = Field(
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
    size: tuple[int, int]
    # Older station files may specify the external producer's native depth size.
    depth_size: tuple[int, int] | None = None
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
    cameras: dict[Camera, CameraConfig]
    snapshot_url: str | None = None
    snapshot_token_file: Path | None = None
    molmo_endpoint: str
    j6_to_tcp_m: tuple[float, float, float] = (0.12, 0.0, 0.0)

    @model_validator(mode="after")
    def validate_station(self):
        """Require a complete and unambiguous dual-arm station."""
        if set(self.arms) != set(ARMS) or set(self.cameras) != set(CAMERAS):
            raise ValueError("Configure both arms and all three cameras")
        if len({arm.endpoint for arm in self.arms.values()}) != len(ARMS):
            raise ValueError("Each ARX arm needs a separate endpoint")
        if len({camera.serial for camera in self.cameras.values()}) != len(CAMERAS):
            raise ValueError("Each ARX camera needs a unique serial")
        if not np.isfinite(self.j6_to_tcp_m).all():
            raise ValueError("TCP offset must be finite")
        return self

    @classmethod
    def load(cls, path: Path) -> ArxConfig:
        """Read station YAML and resolve a relative token path beside the config."""
        config = cls.model_validate(yaml.safe_load(path.read_text()))
        if config.snapshot_token_file is not None:
            config.snapshot_token_file = (
                path.parent / config.snapshot_token_file.expanduser()
            )
        return config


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


@dataclass
class CameraFrame:
    """Raw colour and metric aligned depth in a calibrated optical frame."""

    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: dict
    table_from_camera: np.ndarray
    exposure_s: float | None = None

    def png(self) -> bytes:
        """Encode the full-resolution RGB frame for RPent and Molmo."""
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
    """Three calibrated views and both measured J6 poses from one observation."""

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
    """Read observations from the station RPC or an external snapshot URL."""

    def __init__(self, config: ArxConfig, right: Arx5EnvClient):
        self._right = right
        self._config = config

    def capture(self, after_s: float | None = None) -> Observation:
        """Fetch RGB-D and J6 state, with fresh frames after a completed action."""
        if self._config.snapshot_url is None:
            sample = self._right.call("get_observation", after_s=after_s)
            for name, view in sample["views"].items():
                width, height = self._config.cameras[name].size
                view["rgb"] = _unpack_pixels(
                    view.pop("rgb_zlib"), "u1", (height, width, 3)
                )
                view["depth_m"] = _unpack_pixels(
                    view.pop("depth_m_zlib"), "<f4", (height, width)
                )
            return _calibrated_observation(sample, self._config)
        headers = {}
        if self._config.snapshot_token_file is not None:
            token = self._config.snapshot_token_file.read_text().strip()
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self._config.snapshot_url, headers=headers)
        for _ in range(3):
            with urlopen(request, timeout=8) as response:
                data = response.read(_MAX_ARCHIVE_BYTES + 1)
            if len(data) > _MAX_ARCHIVE_BYTES:
                raise ValueError("ARX snapshot exceeds the payload limit")
            snapshot = decode_snapshot(data, self._config)
            if after_s is None or all(
                frame.exposure_s is not None and frame.exposure_s > after_s
                for frame in snapshot.frames.values()
            ):
                return snapshot
        raise RuntimeError("No external snapshot after the completed motion")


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
    for name in CAMERAS:
        view = sample["views"][name]
        profile = config.cameras[name]
        w, h = profile.size
        if (
            view["serial"] != profile.serial
            or view["rgb"].shape != (h, w, 3)
            or view["depth_m"].shape != (h, w)
        ):
            raise ValueError(
                f"{name}: RGB-D does not match its calibrated camera profile"
            )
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
        frames[name] = CameraFrame(
            view["rgb"], view["depth_m"], intr, matrix, view.get("exposure_s")
        )
    return Observation(sample["observation_id"], frames, poses)


def decode_snapshot(data: bytes, config: ArxConfig) -> Observation:
    """Read the optional external station archive into the same calibrated observation."""
    with ZipFile(BytesIO(data)) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > _MAX_ARCHIVE_BYTES:
            raise ValueError("ARX snapshot exceeds the decoded payload limit")
        capture = json.loads(archive.read("capture.json"))
        if (
            capture["sync_clock"] != "realsense_global_time"
            or not 0 <= capture["color_skew_ms"] <= MAX_CAMERA_SKEW_MS
        ):
            raise ValueError("ARX snapshot is missing a synchronized RGB-D triplet")
        poses = {arm: json.loads(archive.read(f"pico-{arm}-pose.json")) for arm in ARMS}
        views = {}
        for camera in CAMERAS:
            view = capture["views"][camera]
            width, height = config.cameras[camera].size
            if (
                tuple(view["size"]) != (width, height)
                or view["depth_aligned_to"] != "color"
                or view["timestamp_domain"] != "global_time"
                or view["depth_timestamp_domain"] != "global_time"
                or not abs(view["color_timestamp_ms"] - view["depth_timestamp_ms"])
                <= 30
            ):
                raise ValueError(f"{camera}: unsynchronized RGB-D profile")
            if not -0.5 <= time() - view["color_timestamp_ms"] / 1000 <= 15:
                raise ValueError(f"{camera}: stale RGB-D timestamps")
            exposure = view["host_exposure_ns"] / 1e9
            if camera != "head":
                state = poses[camera.removesuffix("_wrist")]["state"]
                if not abs(state["observed_at_s"] - exposure) <= 0.1:
                    raise ValueError(f"{camera}: J6 feedback does not match exposure")
            rgb_name = next(
                name for name in archive.namelist() if name.startswith(f"{camera}-rgb.")
            )
            with Image.open(BytesIO(archive.read(rgb_name))) as image:
                rgb = np.array(image.convert("RGB"))
            compact = f"{camera}-depth.u16.zlib"
            if compact in archive.namelist():
                depth = _unpack_pixels(archive.read(compact), "<u2", (height, width))
            else:
                with Image.open(BytesIO(archive.read(f"{camera}-depth.png"))) as image:
                    depth = np.array(image)
            scale = view["depth_scale_m"]
            if not 0 < scale < 1:
                raise ValueError(f"{camera}: invalid depth scale")
            views[camera] = {
                "serial": view["serial"],
                "rgb": rgb,
                "depth_m": depth.astype(np.float32) * scale,
                "intrinsics": view["intrinsics"],
                "exposure_s": exposure,
            }
    return _calibrated_observation(
        {"observation_id": capture["observation_id"], "views": views, "poses": poses},
        config,
    )


def ground_surface(
    observation: Observation, molmo: MolmoClient, query: str, camera: Camera
) -> dict:
    """Ground on one snapshot, preferring head depth with cross-view verification."""
    points = {}

    def point(view):
        if view not in points:
            frame = observation.frames[view]
            result = molmo.ground_surface(frame.rgb, query)
            h, w = frame.depth_m.shape
            xy = result.point_xy
            if result.found and xy is not None and np.isfinite(xy).all():
                col, row = np.rint(xy).astype(int)
                points[view] = (
                    (int(col), int(row))
                    if (
                        result.image_size in (None, (w, h))
                        and 0 <= col < w
                        and 0 <= row < h
                    )
                    else None
                )
            else:
                points[view] = None
        return points[view]

    source = point(camera)
    order = CAMERAS if camera == "head" else ("head", camera)
    receipt = {
        "observation_id": observation.observation_id,
        "camera": camera,
        "pixel_xy": source,
        "frame": "table",
    }
    for view in order:
        selected = point(view)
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
