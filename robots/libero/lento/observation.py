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

"""Lento boundary RGB-D observation capture, array refs, and grounding for LIBERO."""

from __future__ import annotations

import base64
import io
import time
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from robots.libero.lento.contacts import format_contact_telemetry

CAMERA_NAMES: tuple[str, str] = ("agentview", "wrist")
MUJOCO_CAMERA_MAP: dict[str, str] = {
    "agentview": "agentview",
    "wrist": "robot0_eye_in_hand",
}
DEFAULT_IMAGE_SIZE = 512
DEFAULT_MAX_DATA_BYTES = 256 * 1024 * 1024
STATE_SCHEMA = "rpent.lento.current_state.v1"
NDARRAY_WIRE_KEY = "__ndarray__"


def encode_ndarray_wire(array: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array into the stateless worker ndarray IPC envelope."""
    contiguous = np.ascontiguousarray(array)
    return {
        NDARRAY_WIRE_KEY: {
            "dtype": str(contiguous.dtype),
            "shape": list(contiguous.shape),
            "b64": base64.b64encode(contiguous.tobytes(order="C")).decode("ascii"),
        }
    }


def decode_ndarray_wire(payload: dict[str, Any]) -> np.ndarray:
    """Decode an ndarray IPC envelope back to an independent NumPy array."""
    spec = payload[NDARRAY_WIRE_KEY]
    raw = base64.b64decode(spec["b64"].encode("ascii"))
    return (
        np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
    )


def opengl_depth_to_metric(
    depth_buffer: np.ndarray, *, depth_near: float, depth_far: float
) -> np.ndarray:
    """Convert MuJoCo's OpenGL normalized depth buffer [0, 1] into meters."""
    near = float(depth_near)
    far = float(depth_far)
    d = np.asarray(depth_buffer, dtype=np.float32).squeeze()
    if d.ndim != 2:
        raise ValueError(f"expected 2D depth buffer, got shape {d.shape}")
    if (
        not np.isfinite(near)
        or not np.isfinite(far)
        or not 0.0 < near < far
        or not np.isfinite(d).all()
        or bool(np.any((d < 0.0) | (d > 1.0)))
    ):
        raise ValueError("invalid MuJoCo depth buffer or near/far clipping range")
    metric = near / (1.0 - d * (1.0 - near / far))
    return np.asarray(metric, dtype=np.float32)


def backproject_depth_to_world(
    depth_meters: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
) -> np.ndarray:
    """Back-project top-down metric depth to world XYZ using integer pixel indices.

    Matches Lento LIBERO ``_world_from_depth`` and RPent ``robots.libero.tools._world_from_depth``:
    ``extrinsic_cam2world`` from ``robosuite.utils.camera_utils.get_camera_extrinsic_matrix``
    already applies ``diag(1, -1, -1)`` into the OpenCV optical frame (+x right,
    +y down, +z forward), so no secondary optical-axis flip is performed.
    """
    depth = np.asarray(depth_meters, dtype=np.float64)
    if depth.ndim != 2 or not np.isfinite(depth).all() or bool(np.any(depth < 0)):
        raise ValueError("invalid top-down metric depth map")
    k_mat = np.asarray(intrinsics, dtype=np.float64)
    extrinsic = np.asarray(world_from_camera, dtype=np.float64)
    if (
        k_mat.shape != (3, 3)
        or not np.isfinite(k_mat).all()
        or k_mat[0, 0] <= 0
        or k_mat[1, 1] <= 0
        or not np.allclose(k_mat[2], [0.0, 0.0, 1.0], atol=1e-6)
    ):
        raise ValueError("invalid camera intrinsics matrix")
    rot = extrinsic[:3, :3]
    if (
        extrinsic.shape != (4, 4)
        or not np.isfinite(extrinsic).all()
        or not np.allclose(extrinsic[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
    ):
        raise ValueError("camera extrinsic_cam2world is not a proper rigid transform")

    fx, fy = k_mat[0, 0], k_mat[1, 1]
    cx, cy = k_mat[0, 2], k_mat[1, 2]
    height, width = depth.shape
    rr, cc = np.mgrid[0:height, 0:width]
    camera_points = np.stack(
        [(cc - cx) * depth / fx, (rr - cy) * depth / fy, depth, np.ones_like(depth)],
        axis=-1,
    )
    world_xyz = (camera_points @ extrinsic.T)[..., :3]
    world_xyz[depth <= 0.0] = np.nan
    return world_xyz


def convert_libero_rgbd(
    rgb_bottom_up: np.ndarray,
    depth_buffer_bottom_up: np.ndarray,
    camera_meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw MuJoCo bottom-up RGB-D and calibration into top-down arrays.

    Returns ``(rgb_top_down, depth_meters_top_down, world_xyz, intrinsics, world_from_camera)``.
    """
    rgb_arr = np.asarray(rgb_bottom_up)
    if rgb_arr.dtype != np.uint8:
        rgb_arr = rgb_arr.astype(np.uint8)
    if rgb_arr.ndim != 3 or rgb_arr.shape[-1] != 3:
        raise ValueError(f"expected HxWx3 RGB buffer, got shape {rgb_arr.shape}")
    metric_bottom_up = opengl_depth_to_metric(
        depth_buffer_bottom_up,
        depth_near=camera_meta["depth_near"],
        depth_far=camera_meta["depth_far"],
    )
    rgb_top_down = np.ascontiguousarray(rgb_arr[::-1])
    depth_top_down = np.ascontiguousarray(metric_bottom_up[::-1])
    if depth_top_down.shape != rgb_top_down.shape[:2]:
        raise ValueError(
            f"RGB shape {rgb_top_down.shape[:2]} and depth shape {depth_top_down.shape} mismatch"
        )
    intrinsics = np.asarray(camera_meta["intrinsic_K"], dtype=np.float64)
    world_from_camera = np.asarray(camera_meta["extrinsic_cam2world"], dtype=np.float64)
    world_xyz = backproject_depth_to_world(
        depth_top_down, intrinsics, world_from_camera
    )
    return rgb_top_down, depth_top_down, world_xyz, intrinsics, world_from_camera


@dataclass(frozen=True)
class CameraFrame:
    """One calibrated top-down RGB-D camera frame."""

    observation_id: str
    camera: str
    rgb: np.ndarray
    depth_meters: np.ndarray
    world_xyz: np.ndarray
    world_from_camera: np.ndarray
    intrinsics: np.ndarray

    def __post_init__(self) -> None:
        for attr in (
            "rgb",
            "depth_meters",
            "world_xyz",
            "world_from_camera",
            "intrinsics",
        ):
            arr = np.ascontiguousarray(getattr(self, attr)).copy()
            arr.setflags(write=False)
            object.__setattr__(self, attr, arr)


@dataclass
class LentoObservation:
    """One boundary observation shared by observe, data.*, and ground."""

    episode_id: str
    observation_id: str
    frames: tuple[CameraFrame, ...]
    robot_raw: dict[str, Any]
    capture_s: float
    control_steps: int | None = None
    captured_at_monotonic: float = 0.0
    _png_cache: tuple[tuple[dict[str, Any], bytes], ...] | None = field(
        default=None, init=False, repr=False
    )

    def frame(self, camera: str) -> CameraFrame:
        for item in self.frames:
            if item.camera == camera:
                return item
        raise ValueError(
            f"unknown camera {camera!r}; available: {[f.camera for f in self.frames]}"
        )

    def robot(self) -> dict[str, Any]:
        # Expose only raw left/right pad readings: expose only raw left/right
        # pad readings (never bilateral, recent_stable, object names, or poses).
        contact = format_contact_telemetry(
            self.robot_raw.get("contact"),
            control_steps=self.control_steps,
        )
        return {
            "eef_position_world_m": np.asarray(
                self.robot_raw["robot0_eef_pos"], dtype=float
            ).tolist(),
            "eef_quaternion_xyzw": np.asarray(
                self.robot_raw["robot0_eef_quat"], dtype=float
            ).tolist(),
            "gripper_qpos_m": np.asarray(
                self.robot_raw["robot0_gripper_qpos"], dtype=float
            ).tolist(),
            "contact": contact,
            "control_steps": self.control_steps,
        }

    def observe_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Encode and cache top-down 512x512 RGB PNGs in camera order."""
        if self._png_cache is None:
            encoded: list[tuple[dict[str, Any], bytes]] = []
            for frame in self.frames:
                height, width = frame.rgb.shape[:2]
                buf = io.BytesIO()
                Image.fromarray(frame.rgb).save(buf, format="PNG", compress_level=1)
                meta = {
                    "camera": frame.camera,
                    "observation_id": self.observation_id,
                    "width": int(width),
                    "height": int(height),
                }
                encoded.append((meta, buf.getvalue()))
            self._png_cache = tuple(encoded)
        metas = [dict(meta) for meta, _ in self._png_cache]
        pngs = [png for _, png in self._png_cache]
        return metas, pngs


class LentoObservationCache:
    """Captures 512x512 agentview + wrist RGB-D only at init and motion boundaries."""

    def __init__(
        self,
        env: Any,
        *,
        image_size: int = DEFAULT_IMAGE_SIZE,
        cameras: tuple[str, ...] = CAMERA_NAMES,
    ) -> None:
        if type(image_size) is not int or not 16 <= image_size <= 1024:
            raise ValueError(f"invalid Lento image_size: {image_size!r}")
        self._env = env
        self.image_size = image_size
        self.cameras = tuple(cameras)
        self.episode_id = f"sim_{uuid.uuid4().hex}"
        self.current: LentoObservation | None = None
        self.captures = 0

    def reset_episode(self) -> None:
        self.episode_id = f"sim_{uuid.uuid4().hex}"
        self.current = None

    def capture_rgb_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Render lightweight live RGB PNGs without depth conversion or mutating cached state."""
        metas: list[dict[str, Any]] = []
        pngs: list[bytes] = []
        obs_id = (
            self.current.observation_id if self.current is not None else self.episode_id
        )
        for public_name in self.cameras:
            mujoco_name = MUJOCO_CAMERA_MAP.get(public_name, public_name)
            rendered = self._env.render_camera(
                camera_name=mujoco_name,
                height=self.image_size,
                width=self.image_size,
                depth=False,
            )
            rgb_raw = (
                rendered[0]
                if isinstance(rendered, (tuple, list)) and len(rendered) >= 1
                else rendered
            )
            rgb = np.ascontiguousarray(np.asarray(rgb_raw, dtype=np.uint8)[::-1])
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
            metas.append(
                {
                    "camera": public_name,
                    "observation_id": obs_id,
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "live_poll": True,
                }
            )
            pngs.append(buf.getvalue())
        return metas, pngs

    def capture(self, *, control_steps: int | None = None) -> LentoObservation:
        """Render all configured cameras and read proprioception without stepping physics."""
        started = time.perf_counter()
        observation_id = f"sensor_{uuid.uuid4().hex}"
        frames: list[CameraFrame] = []
        for public_name in self.cameras:
            mujoco_name = MUJOCO_CAMERA_MAP.get(public_name, public_name)
            rendered = self._env.render_camera(
                camera_name=mujoco_name,
                height=self.image_size,
                width=self.image_size,
                depth=True,
            )
            if not isinstance(rendered, (tuple, list)) or len(rendered) != 2:
                raise RuntimeError(
                    f"render_camera({mujoco_name!r}, depth=True) did not return (rgb, depth)"
                )
            rgb_raw, depth_raw = rendered
            meta = self._env.get_camera_meta(
                camera_name=mujoco_name,
                height=self.image_size,
                width=self.image_size,
            )
            if not isinstance(meta, dict):
                raise RuntimeError(f"camera metadata missing for {mujoco_name!r}")
            rgb, depth_m, world_xyz, intrinsics, extrinsic = convert_libero_rgbd(
                rgb_raw, depth_raw, meta
            )
            frames.append(
                CameraFrame(
                    observation_id=observation_id,
                    camera=public_name,
                    rgb=rgb,
                    depth_meters=depth_m,
                    world_xyz=world_xyz,
                    world_from_camera=extrinsic,
                    intrinsics=intrinsics,
                )
            )
        raw = self._env.raw_obs()
        robot_raw: dict[str, Any] = {
            "robot0_eef_pos": np.asarray(raw["robot0_eef_pos"], dtype=float).copy(),
            "robot0_eef_quat": np.asarray(raw["robot0_eef_quat"], dtype=float).copy(),
            "robot0_gripper_qpos": np.asarray(
                raw["robot0_gripper_qpos"], dtype=float
            ).copy(),
        }
        # Boundary-only read-only pad contact query (Lento boundary contact query).
        # Stubs / older env servers without get_pad_contacts degrade to available=False.
        effective_control_steps = control_steps
        if hasattr(self._env, "get_pad_contacts"):
            pad_contacts = self._env.get_pad_contacts()
            if isinstance(pad_contacts, dict):
                robot_raw["contact"] = pad_contacts
                native_steps = pad_contacts.get("control_steps")
                if isinstance(native_steps, int) and not isinstance(native_steps, bool):
                    effective_control_steps = native_steps
        obs = LentoObservation(
            episode_id=self.episode_id,
            observation_id=observation_id,
            frames=tuple(frames),
            robot_raw=robot_raw,
            capture_s=time.perf_counter() - started,
            control_steps=effective_control_steps,
            captured_at_monotonic=time.monotonic(),
        )
        self.current = obs
        self.captures += 1
        return obs

    def get(self) -> LentoObservation:
        """Return the cached boundary observation without touching the simulator."""
        if self.current is None:
            raise RuntimeError(
                "current observation unavailable; capture initial observation before reading"
            )
        return self.current


class ObservationRefs:
    """Capability handles for rgb/depth/intrinsics/world_from_camera arrays."""

    _FIELDS: tuple[tuple[str, str, str | None], ...] = (
        ("rgb", "rgb", None),
        ("depth", "depth_meters", "meter"),
        ("intrinsics", "intrinsics", "pixel"),
        ("world_from_camera", "world_from_camera", None),
    )

    def __init__(self, max_bytes: int = DEFAULT_MAX_DATA_BYTES) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self._frames: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        self._refs: dict[str, np.ndarray] = {}

    def clear(self) -> None:
        self._frames.clear()
        self._refs.clear()
        self.size = 0

    def capture(self, observation: LentoObservation) -> list[dict[str, Any]]:
        """Register all arrays from ``observation`` and return advertised metadata rows."""
        key = (observation.episode_id, observation.observation_id)
        if key in self._frames:
            return deepcopy(self._frames[key])
        arrays: list[tuple[str, str, str | None, np.ndarray]] = []
        for frame in observation.frames:
            for kind, attr, units in self._FIELDS:
                arr = getattr(frame, attr, None)
                if arr is not None:
                    arrays.append(
                        (frame.camera, kind, units, np.ascontiguousarray(arr).copy())
                    )
        needed = sum(arr.nbytes for _, _, _, arr in arrays)
        if self.size + needed > self.max_bytes:
            raise RuntimeError(
                "observation retention limit reached; existing references were not evicted"
            )
        rows: list[dict[str, Any]] = []
        for camera, kind, units, arr in arrays:
            token = uuid.uuid4().hex
            self._refs[token] = arr
            rows.append(
                {
                    "ref": token,
                    "episode_id": key[0],
                    "observation_id": key[1],
                    "camera": camera,
                    "kind": kind,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "units": units,
                }
            )
        self.size += needed
        self._frames[key] = rows
        return deepcopy(rows)

    def read_array(self, ref: str | dict[str, Any]) -> np.ndarray:
        """Return a copy of the referenced array or raise ValueError if unknown/expired."""
        token = ref.get("ref") if isinstance(ref, dict) else ref
        if not isinstance(token, str) or token not in self._refs:
            raise ValueError("unknown or expired observation ref")
        return self._refs[token].copy()

    def read_wire(self, ref: str | dict[str, Any]) -> dict[str, Any]:
        """Return the ``{"__ndarray__": ...}`` wire payload for ``ref``."""
        return encode_ndarray_wire(self.read_array(ref))


class PixelGrounding:
    """Direct 0-based ``[col, row]`` pixel lookup on the current cached RGB-D observation."""

    def __init__(self, observations: LentoObservationCache) -> None:
        self.observations = observations
        self.measurements: list[dict[str, Any]] = []

    def ground_pixel(
        self,
        pixel_xy: list[int] | tuple[int, int],
        camera: str,
        observation_id: str,
    ) -> dict[str, Any]:
        observation = self.observations.get()
        result: dict[str, Any] = {
            "camera": camera,
            "observation_id": observation.observation_id,
            "episode_id": observation.episode_id,
            "frame": "world",
            "units": "meter",
            "pointing_source": "pixel",
            "found": False,
            "scope": "visible surface measurement, not a gripper pose",
        }
        if observation_id != observation.observation_id:
            return {
                **result,
                "error": "selected pixel belongs to a stale observation",
            }
        frame = observation.frame(camera)
        col, row = int(pixel_xy[0]), int(pixel_xy[1])
        height, width = frame.rgb.shape[:2]
        if not (0 <= col < width and 0 <= row < height):
            return {**result, "error": "pixel outside source image"}
        xyz = frame.world_xyz[row, col]
        if not np.isfinite(xyz).all() or float(frame.depth_meters[row, col]) <= 0.0:
            return {**result, "error": "selected pixel has no valid measured depth"}
        result.update(
            found=True,
            pixel_xy=[col, row],
            world_xyz=[float(v) for v in xyz],
        )
        self.measurements.append(deepcopy(result))
        return result


class MolmoSurfaceGrounding:
    """Molmo pixel prediction + calibrated depth lookup on the current cached observation."""

    def __init__(self, client: Any, observations: LentoObservationCache) -> None:
        self.client = client
        self.observations = observations
        self.measurements: list[dict[str, Any]] = []

    def ground_on_observation(
        self,
        observation: LentoObservation,
        query: str,
        camera: str = "agentview",
        *,
        record: bool = True,
        check_current: bool = False,
    ) -> dict[str, Any]:
        frame = observation.frame(camera)
        started = time.perf_counter()
        if hasattr(self.client, "ground_surface"):
            answer = self.client.ground_surface(frame.rgb, query)
        else:
            answer = self.client.ground(frame.rgb, query)
        result: dict[str, Any] = {
            "query": query,
            "camera": camera,
            "observation_id": observation.observation_id,
            "episode_id": observation.episode_id,
            "frame": "world",
            "units": "meter",
            "scope": "visible surface measurement, not a gripper pose",
            "molmo_s": time.perf_counter() - started,
            "found": bool(answer.found),
        }
        if check_current and self.observations.current is not observation:
            return {
                **result,
                "found": False,
                "error": "observation changed during localization",
            }
        if not answer.found:
            return result
        point = np.asarray(answer.point_xy, dtype=float)
        height, width = frame.rgb.shape[:2]
        if (
            point.shape != (2,)
            or not np.isfinite(point).all()
            or answer.image_size is None
            or tuple(answer.image_size) != (width, height)
        ):
            return {
                **result,
                "found": False,
                "error": "invalid Molmo pixel or image dimensions",
            }
        col, row = np.rint(point).astype(int)
        if not (0 <= col < width and 0 <= row < height):
            return {**result, "found": False, "error": "pixel outside source image"}
        xyz = frame.world_xyz[row, col]
        if not np.isfinite(xyz).all() or float(frame.depth_meters[row, col]) <= 0.0:
            return {
                **result,
                "found": False,
                "error": "selected pixel has no valid measured depth",
            }
        result.update(
            pixel_xy=[int(col), int(row)],
            world_xyz=[float(v) for v in xyz],
        )
        if record:
            self.measurements.append(deepcopy(result))
        return result

    def ground(self, query: str, camera: str = "agentview") -> dict[str, Any]:
        observation = self.observations.get()
        return self.ground_on_observation(
            observation, query, camera, record=True, check_current=True
        )
