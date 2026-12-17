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

"""Optional wrist-camera hand-eye calibration for the SO-101.

Most SO-101 setups have one RGB wrist camera and no depth camera. Calibrating
that camera still recovers metric positions on the table: the intrinsics turn
a pixel into a viewing ray, the camera-in-gripper transform and the arm's
forward kinematics place the ray in the base frame, and the ray meets the
table plane. Only points on the table can be located this way; an object's
height above it is not observed.

The calibration is one YAML file named by ``perception.wrist_calibration`` in
the robot config. Without it the SO-101 tools are unchanged. Create the file
with ``python -m robots.so101.calibration``, which moves the arm over a
chessboard lying on the table and solves the calibration from the views.

Pixels address the wrist camera at native resolution, the first image of
``view_env_state``. A file is tied to that resolution and to the arm's URDF and
joint calibration: recalibrate after re-running ``lerobot-calibrate``,
remounting the camera, or changing the camera resolution.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import yaml
from pydantic import Field

from robots.so101.kinematics import SO101Kinematics
from rpent.session import EnvState
from rpent.tools import ToolResult, tool

#: The calibration file format this module reads and writes.
CALIBRATION_VERSION = 1
#: Viewing rays flatter than this against the table are refused: one pixel of
#: error there moves the intersection by centimetres.
MIN_RAY_ELEVATION_DEG = 15.0
#: An intersection farther than this from the camera is a pixel off the
#: workspace, so it is refused instead of reported.
MAX_RAY_LENGTH_M = 1.0
#: The board is fixed, so every view should place it at the same base pose. A
#: larger spread means the board moved, the joint calibration is off, or the
#: views were too similar for the hand-eye solve. The SO-101's proportional
#: servos flex under load by a few degrees between poses, so a small spread
#: survives a good calibration; ``consistency_mm`` reports what it costs.
MAX_BOARD_SPREAD_M = 0.03
MAX_BOARD_ROTATION_SPREAD_DEG = 10.0
#: Cross-view consistency worse than this means the calibration cannot locate
#: table points usefully, whatever the angles say.
MAX_CONSISTENCY_M = 0.03
#: Fewest views that show the board for a solve.
MIN_SOLVE_SAMPLES = 8
#: Joint offsets around the start pose visited while collecting. They turn the
#: camera about three different axes (pan, wrist_flex, wrist_roll), which the
#: hand-eye solve needs, while keeping a board under the start view in sight.
COLLECTION_OFFSETS_RAD = (
    (0.0, 0.0, 0.0, 0.0, 0.0),
    (0.12, 0.0, 0.0, 0.0, 0.0),
    (-0.12, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.15, 0.0),
    (0.0, 0.0, 0.0, -0.15, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.4),
    (0.0, 0.0, 0.0, 0.0, -0.4),
    (0.0, 0.08, -0.1, 0.0, 0.0),
    (0.0, -0.08, 0.1, 0.0, 0.0),
    (0.1, 0.0, 0.0, 0.1, 0.3),
    (-0.1, 0.0, 0.0, 0.1, -0.3),
    (0.1, 0.0, 0.0, -0.1, -0.3),
    (-0.1, 0.0, 0.0, -0.1, 0.3),
    (0.0, 0.06, -0.08, 0.12, 0.6),
    (0.0, -0.06, 0.08, -0.12, -0.6),
)
#: Collection skips poses that would bring the fingertips this close to the
#: table, so the arm never sweeps across the board.
MIN_COLLECTION_TIP_HEIGHT_M = 0.08
#: Wait after each collection move so the camera's cached frame is current.
COLLECTION_SETTLE_S = 0.6


@dataclass(frozen=True)
class WristCalibration:
    """Wrist-camera intrinsics, camera-in-gripper transform, and table plane."""

    path: Path
    image_size: tuple[int, int]
    camera_matrix: np.ndarray
    distortion: np.ndarray
    gripper_from_camera: np.ndarray
    table_height_m: float
    residuals: dict[str, float]

    def base_from_camera(self, joints: Any, kinematics: SO101Kinematics) -> np.ndarray:
        """Camera pose in the base frame for five arm joints."""
        return kinematics.gripper_pose(joints) @ self.gripper_from_camera

    def table_point(
        self, pixel: tuple[float, float], joints: Any, kinematics: SO101Kinematics
    ) -> dict[str, Any]:
        """Intersect a pixel's viewing ray with the table plane.

        Raises:
            ValueError: If the pixel is outside the image, its ray misses the
                table, or the ray is too flat to locate the point reliably.
        """
        width, height = self.image_size
        x, y = pixel
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise ValueError(
                f"pixel ({x:g}, {y:g}) is outside the {width}x{height} wrist image"
            )
        normalized = _undistort(
            np.array(pixel, dtype=np.float64), self.camera_matrix, self.distortion
        )
        pose = self.base_from_camera(joints, kinematics)
        direction = pose[:3, :3] @ np.array([normalized[0], normalized[1], 1.0])
        direction /= np.linalg.norm(direction)
        origin = pose[:3, 3]
        drop = float(origin[2]) - self.table_height_m
        if drop <= 0.0:
            raise ValueError(
                f"the wrist camera is {-drop * 100:.1f} cm below the table plane"
            )
        elevation = math.degrees(math.asin(float(np.clip(-direction[2], -1.0, 1.0))))
        if elevation < MIN_RAY_ELEVATION_DEG:
            raise ValueError(
                f"pixel ({x:g}, {y:g}) looks {elevation:.0f} deg below the horizon; "
                f"under {MIN_RAY_ELEVATION_DEG:.0f} deg it is above the table or "
                "too flat to locate. Pick a pixel lower in the image or tilt the "
                "camera down first."
            )
        distance = drop / float(-direction[2])
        if distance > MAX_RAY_LENGTH_M:
            raise ValueError(
                f"pixel ({x:g}, {y:g}) meets the table {distance:.2f} m from the "
                "camera, outside the workspace"
            )
        return {
            "point": origin + distance * direction,
            "range_m": distance,
            "elevation_deg": elevation,
        }

    def project(
        self, point: Any, joints: Any, kinematics: SO101Kinematics
    ) -> np.ndarray | None:
        """Return the native pixel of a base-frame point, or ``None`` if behind."""
        camera_from_base = np.linalg.inv(self.base_from_camera(joints, kinematics))
        local = camera_from_base[:3, :3] @ np.asarray(point, dtype=np.float64)
        local += camera_from_base[:3, 3]
        if local[2] <= 1e-6:
            return None
        return _distort(local[:2] / local[2], self.camera_matrix, self.distortion)


def load_calibration(path: str | Path) -> WristCalibration:
    """Read and validate a wrist calibration file.

    Raises:
        ValueError: If the file is missing or any field is malformed.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError(f"wrist calibration file not found: {source}")
    try:
        raw = yaml.safe_load(source.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(
            f"wrist calibration {source} is not valid YAML: {exc}"
        ) from exc
    where = f"wrist calibration {source}"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    if raw.get("version") != CALIBRATION_VERSION:
        raise ValueError(
            f"{where}: version must be {CALIBRATION_VERSION}, got "
            f"{raw.get('version')!r}"
        )
    size = raw.get("image_size")
    if not (
        isinstance(size, list)
        and len(size) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)
    ):
        raise ValueError(f"{where}: image_size must be [width, height], got {size!r}")
    camera_matrix = _matrix(raw.get("camera_matrix"), (3, 3), f"{where}: camera_matrix")
    if camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0:
        raise ValueError(f"{where}: camera_matrix focal lengths must be positive")
    distortion = _vector(raw.get("distortion"), f"{where}: distortion")
    if distortion.size not in (4, 5, 8):
        raise ValueError(
            f"{where}: distortion must list 4, 5 or 8 OpenCV coefficients, "
            f"got {distortion.size}"
        )
    transform = _matrix(
        raw.get("gripper_from_camera"), (4, 4), f"{where}: gripper_from_camera"
    )
    rotation = transform[:3, :3]
    if not (
        np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4)
        and np.linalg.det(rotation) > 0
        and np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise ValueError(f"{where}: gripper_from_camera must be a rigid transform")
    table = raw.get("table_height_m")
    if not (
        isinstance(table, (int, float))
        and not isinstance(table, bool)
        and math.isfinite(table)
        and abs(table) < 0.2
    ):
        raise ValueError(
            f"{where}: table_height_m must be the table height in the base frame, "
            f"in metres within 0.2, got {table!r}"
        )
    residuals = raw.get("residuals") or {}
    if not isinstance(residuals, dict):
        raise ValueError(f"{where}: residuals must be a mapping")
    return WristCalibration(
        path=source,
        image_size=(int(size[0]), int(size[1])),
        camera_matrix=camera_matrix,
        distortion=distortion,
        gripper_from_camera=transform,
        table_height_m=float(table),
        residuals={str(key): float(value) for key, value in residuals.items()},
    )


def write_calibration(
    path: str | Path,
    *,
    image_size: tuple[int, int],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    gripper_from_camera: np.ndarray,
    table_height_m: float,
    residuals: dict[str, float],
) -> Path:
    """Write a calibration file that :func:`load_calibration` accepts.

    Raises:
        FileExistsError: If ``path`` already exists.
    """
    destination = Path(path).expanduser()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    payload = {
        "version": CALIBRATION_VERSION,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "camera_matrix": np.round(np.asarray(camera_matrix, float), 6).tolist(),
        "distortion": np.round(np.asarray(distortion, float).reshape(-1), 8).tolist(),
        "gripper_from_camera": np.round(
            np.asarray(gripper_from_camera, float), 7
        ).tolist(),
        "table_height_m": round(float(table_height_m), 5),
        "residuals": {key: round(float(value), 6) for key, value in residuals.items()},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(payload, sort_keys=False))
    return destination


def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        array = np.empty(0)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(
            f"{name} must be a finite {shape[0]}x{shape[1]} matrix, got {value!r}"
        )
    return array


def _vector(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        array = np.array([np.nan])
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be a list of finite numbers, got {value!r}")
    return array


def _distortion_terms(distortion: np.ndarray) -> tuple[float, ...]:
    """Pad OpenCV coefficients to ``k1 k2 p1 p2 k3 k4 k5 k6``."""
    terms = np.zeros(8)
    terms[: distortion.size] = distortion
    return tuple(float(value) for value in terms)


def _lens(x: float, y: float, terms: tuple[float, ...]) -> tuple[float, float, float]:
    """Radial factor and tangential shift of OpenCV's lens model at ``(x, y)``."""
    k1, k2, p1, p2, k3, k4, k5, k6 = terms
    r2 = x * x + y * y
    radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (
        1 + k4 * r2 + k5 * r2**2 + k6 * r2**3
    )
    shift_x = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    shift_y = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return radial, shift_x, shift_y


def _distort(
    normalized: np.ndarray, camera_matrix: np.ndarray, distortion: np.ndarray
) -> np.ndarray:
    """Map a normalized camera point to a pixel through the lens model."""
    x, y = float(normalized[0]), float(normalized[1])
    radial, shift_x, shift_y = _lens(x, y, _distortion_terms(distortion))
    return np.array(
        [
            camera_matrix[0, 0] * (x * radial + shift_x) + camera_matrix[0, 2],
            camera_matrix[1, 1] * (y * radial + shift_y) + camera_matrix[1, 2],
        ]
    )


def _undistort(
    pixel: np.ndarray, camera_matrix: np.ndarray, distortion: np.ndarray
) -> np.ndarray:
    """Invert :func:`_distort` by fixed-point iteration, as OpenCV does."""
    target_x = (pixel[0] - camera_matrix[0, 2]) / camera_matrix[0, 0]
    target_y = (pixel[1] - camera_matrix[1, 2]) / camera_matrix[1, 1]
    terms = _distortion_terms(distortion)
    x, y = target_x, target_y
    for _ in range(20):
        radial, shift_x, shift_y = _lens(x, y, terms)
        x = (target_x - shift_x) / radial
        y = (target_y - shift_y) / radial
    return np.array([x, y])


# -- planner tool ----------------------------------------------------------------


@tool(readonly=True, exclude=("state", "calibration", "kinematics"))
def locate_pixel(
    x: Annotated[float, Field(ge=0)],
    y: Annotated[float, Field(ge=0)],
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
    calibration: WristCalibration,
    kinematics: SO101Kinematics,
) -> ToolResult:
    """Turn a wrist-image pixel into a point on the table, in the base frame.

    Pick the pixel in the first image of view_env_state, the wrist camera at
    native resolution, where the object meets the table: the bottom centre of
    its outline, not its top. The point is where that pixel's viewing ray hits
    the table, so a pixel on top of an object lands beyond it. The result
    gives the point, the move_delta offset from the gripper tip to it in the
    gripper frame, the pan_rad for aim_pan, the pan_rad and reach_m for
    approach, and the image with the pixel marked so you can check the pick.
    Expect about 1 cm of error at 20 cm, growing with distance and flatter
    views.

    Args:
        x: Column in the native wrist image, from its left edge.
        y: Row in the native wrist image, from its top edge.
        step: Recorded step whose joints and image to use; -1 is the latest.
    """
    from robots.so101.tools import OVERVIEW_JOINTS_RAD

    record = state.get(step)
    if not state.exists("wrist_raw.png", step=record.step_idx):
        raise ValueError(
            f"step {record.step_idx} has no native wrist image to locate a pixel in"
        )
    image = np.asarray(state.load("wrist_raw.png", step=record.step_idx))
    height, width = image.shape[:2]
    if (width, height) != calibration.image_size:
        raise ValueError(
            f"the wrist image is {width}x{height} but {calibration.path} was "
            f"calibrated at {calibration.image_size[0]}x"
            f"{calibration.image_size[1]}; recalibrate at this resolution"
        )
    joints = np.asarray(record.state["joint_position"], dtype=np.float64)
    hit = calibration.table_point((float(x), float(y)), joints, kinematics)
    point = hit["point"]
    tip = kinematics.forward(joints)
    yaw = float(tip["yaw"])
    offset = point - np.asarray(tip["position"])
    data: dict[str, Any] = {
        "step": record.step_idx,
        "pixel": [round(float(x), 1), round(float(y), 1)],
        "table_point_m": _round3(point),
        "gripper_offset_m": _round3(
            [
                math.cos(yaw) * offset[0] + math.sin(yaw) * offset[1],
                -math.sin(yaw) * offset[0] + math.cos(yaw) * offset[1],
                offset[2],
            ]
        ),
        "range_m": round(hit["range_m"], 3),
        "view_elevation_deg": round(hit["elevation_deg"], 1),
        "height_note": "The point is on the table plane; the object's own "
        "height is not measured.",
    }
    try:
        data["aim_pan_rad"] = round(kinematics.pan_toward(point, joints), 3)
    except ValueError as exc:
        data["aim_pan_rad"] = None
        data["aim_pan_error"] = str(exc)
    try:
        data["approach"] = {
            "pan_rad": round(
                kinematics.pan_toward(point, OVERVIEW_JOINTS_RAD, pivot=(0.0, 0.0)), 3
            ),
            "reach_m": round(float(np.linalg.norm(point[:2])), 3),
        }
    except ValueError as exc:
        data["approach"] = None
        data["approach_error"] = str(exc)
    return ToolResult(data=data, images=[_mark_pixel(image, (float(x), float(y)))])


def _round3(values: Any) -> list[float]:
    return [round(float(v), 3) for v in np.asarray(values).reshape(-1)]


def _mark_pixel(image: np.ndarray, pixel: tuple[float, float]) -> bytes:
    """Draw a cross at ``pixel`` on an RGB image and encode it as PNG."""
    import imageio.v3 as iio

    marked = np.array(image[..., :3], dtype=np.uint8, copy=True)
    height, width = marked.shape[:2]
    col, row = int(round(pixel[0])), int(round(pixel[1]))
    arm = max(6, min(height, width) // 40)
    colour = np.array([255, 0, 255], dtype=np.uint8)
    for offset in (-1, 0, 1):
        if 0 <= row + offset < height:
            marked[row + offset, max(0, col - arm) : min(width, col + arm + 1)] = colour
        if 0 <= col + offset < width:
            marked[max(0, row - arm) : min(height, row + arm + 1), col + offset] = (
                colour
            )
    return iio.imwrite("<bytes>", marked, extension=".png")


# -- calibration -----------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationSample:
    """One measured arm pose and the native wrist image taken there."""

    joints: np.ndarray
    image: np.ndarray


def board_points(columns: int, rows: int, square_m: float) -> np.ndarray:
    """Inner chessboard corners in the board frame, in OpenCV's order."""
    grid = np.zeros((columns * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_m
    return grid


def find_corners(image: np.ndarray, columns: int, rows: int) -> np.ndarray | None:
    """Return sub-pixel chessboard corners in an RGB image, or ``None``."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    found, corners = cv2.findChessboardCorners(gray, (columns, rows))
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def measure_calibration(
    calibration: WristCalibration,
    joints: Any,
    image: np.ndarray,
    *,
    columns: int,
    rows: int,
    square_m: float,
    kinematics: SO101Kinematics | None = None,
) -> dict[str, Any]:
    """Measure how well a calibration places a chessboard on the table.

    The board's corners are a known grid, so locating them through the
    calibration and measuring the result checks everything at once: pixel to
    ray (intrinsics), ray to base (hand-eye and forward kinematics), and base
    to table (the plane height). A good calibration recovers the square size to
    within about 2% and keeps each row of corners straight to within a few
    millimetres.

    Raises:
        ValueError: If the board is not visible in ``image``.
    """
    corners = find_corners(image, columns, rows)
    if corners is None:
        raise ValueError(
            f"the {columns}x{rows} inner-corner board is not fully visible; "
            "move it into the wrist view and keep the jaws off it"
        )
    kinematics = kinematics or SO101Kinematics()
    points = np.array(
        [
            calibration.table_point(tuple(pixel), joints, kinematics)["point"]
            for pixel in corners.reshape(-1, 2)
        ]
    )
    result = measure_points(points, columns=columns, rows=rows, square_m=square_m)
    result["table_height_m"] = calibration.table_height_m
    return result


def measure_points(
    points: Any, *, columns: int, rows: int, square_m: float
) -> dict[str, Any]:
    """Measure a located corner grid against its known geometry."""
    grid = np.asarray(points, dtype=np.float64).reshape(rows, columns, 3)
    across = np.linalg.norm(np.diff(grid, axis=1), axis=2)
    along = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    step = float(np.mean([across.mean(), along.mean()]))
    straightness = []
    for row in grid:
        direction = row[-1] - row[0]
        direction /= np.linalg.norm(direction)
        offsets = row - row[0]
        perpendicular = offsets - np.outer(offsets @ direction, direction)
        straightness.append(float(np.linalg.norm(perpendicular, axis=1).max()))
    mean_across = np.diff(grid, axis=1).mean(axis=(0, 1))
    mean_along = np.diff(grid, axis=0).mean(axis=(0, 1))
    cosine = float(
        np.dot(mean_across, mean_along)
        / (np.linalg.norm(mean_across) * np.linalg.norm(mean_along))
    )
    return {
        "corners": int(columns * rows),
        "measured_square_mm": step * 1000.0,
        "printed_square_mm": square_m * 1000.0,
        "scale_error_pct": (step / square_m - 1.0) * 100.0,
        "step_spread_mm": float(np.std(np.append(across, along))) * 1000.0,
        "row_straightness_mm": max(straightness) * 1000.0,
        "grid_angle_deg": math.degrees(math.asin(min(1.0, abs(cosine)))),
    }


def solve_calibration(
    joints: list[np.ndarray],
    corners: list[np.ndarray],
    *,
    image_size: tuple[int, int],
    board: np.ndarray,
    kinematics: SO101Kinematics | None = None,
) -> dict[str, Any]:
    """Solve intrinsics and camera-in-gripper from views of a fixed board.

    ``joints[i]`` are the measured arm joints where ``corners[i]`` were seen.
    Returns the :func:`write_calibration` fields except ``table_height_m``;
    ``residuals["board_height_m"]`` is the board's measured height.

    Raises:
        ValueError: If there are too few views or they disagree about where
            the board is.
    """
    import cv2

    if len(joints) != len(corners):
        raise ValueError("every view needs both joints and corners")
    if len(joints) < MIN_SOLVE_SAMPLES:
        raise ValueError(
            f"{len(joints)} views show the board; at least {MIN_SOLVE_SAMPLES} "
            "are needed"
        )
    kinematics = kinematics or SO101Kinematics()
    object_points = [board.astype(np.float32)] * len(corners)
    image_points = [np.asarray(item, np.float32).reshape(-1, 1, 2) for item in corners]
    # A dozen views of a small board cannot separate tangential distortion or a
    # third radial term from the pose; fitting them anyway bends the intrinsics
    # (focal lengths off by 20%) and takes the hand-eye solve with it.
    reprojection, camera_matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3,
    )
    gripper_poses = [kinematics.gripper_pose(item) for item in joints]
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in gripper_poses],
        [pose[:3, 3] for pose in gripper_poses],
        [cv2.Rodrigues(rvec)[0] for rvec in rvecs],
        [np.asarray(tvec).reshape(3) for tvec in tvecs],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    gripper_from_camera = np.eye(4)
    gripper_from_camera[:3, :3] = rotation
    gripper_from_camera[:3, 3] = np.asarray(translation).reshape(3)

    board_poses = []
    for pose, rvec, tvec in zip(gripper_poses, rvecs, tvecs, strict=True):
        camera_from_board = np.eye(4)
        camera_from_board[:3, :3] = cv2.Rodrigues(rvec)[0]
        camera_from_board[:3, 3] = np.asarray(tvec).reshape(3)
        board_poses.append(pose @ gripper_from_camera @ camera_from_board)
    mean_origin = np.mean([pose[:3, 3] for pose in board_poses], axis=0)
    spread = max(float(np.linalg.norm(p[:3, 3] - mean_origin)) for p in board_poses)
    reference = board_poses[0][:3, :3]
    rotation_spread = max(
        math.degrees(
            math.acos(
                float(np.clip((np.trace(reference.T @ p[:3, :3]) - 1) / 2, -1, 1))
            )
        )
        for p in board_poses
    )
    # The angles alone overstate the error: what matters is how far the fixed
    # board lands in the image when each view predicts it. Reprojection through
    # the mean board pose in pixels, converted at the board's distance, is the
    # table error the calibration will actually have.
    mean_pose = np.eye(4)
    mean_pose[:3, 3] = mean_origin
    u, _, vt = np.linalg.svd(np.mean([p[:3, :3] for p in board_poses], axis=0))
    mean_pose[:3, :3] = u @ vt
    errors = []
    for pose, observed in zip(gripper_poses, corners, strict=True):
        base_from_camera = pose @ gripper_from_camera
        camera_from_board = np.linalg.inv(base_from_camera) @ mean_pose
        projected, _ = cv2.projectPoints(
            board.astype(np.float64),
            cv2.Rodrigues(camera_from_board[:3, :3])[0],
            camera_from_board[:3, 3],
            camera_matrix,
            distortion,
        )
        errors.append(
            np.linalg.norm(
                projected.reshape(-1, 2) - np.asarray(observed).reshape(-1, 2), axis=1
            )
        )
    errors = np.concatenate(errors)
    distance = float(np.linalg.norm(mean_origin - gripper_poses[0][:3, 3]))
    consistency_m = float(errors.mean()) * distance / float(camera_matrix[0, 0])
    residuals = {
        "views": float(len(joints)),
        "reprojection_px": float(reprojection),
        "board_spread_m": spread,
        "board_rotation_spread_deg": rotation_spread,
        "consistency_px": float(errors.mean()),
        "consistency_mm": consistency_m * 1000.0,
        "board_height_m": float(mean_origin[2]),
    }
    if spread > MAX_BOARD_SPREAD_M or rotation_spread > MAX_BOARD_ROTATION_SPREAD_DEG:
        raise ValueError(
            "the views disagree about where the board is: it moves "
            f"{spread * 100:.1f} cm and {rotation_spread:.1f} deg between them, "
            "more than this arm's flexing servos explain. Keep the board still "
            "during the sweep, re-run lerobot-calibrate if the joints read off, "
            "and make sure the views turn shoulder_pan, wrist_flex and "
            "wrist_roll."
        )
    if consistency_m > MAX_CONSISTENCY_M:
        raise ValueError(
            f"the calibrated views place the same board point up to "
            f"{consistency_m * 100:.1f} cm apart (mean {residuals['consistency_px']:.0f} "
            "px); that is too inconsistent to locate objects. Re-check that the "
            "cameras did not move on the arm and collect again."
        )
    return {
        "image_size": image_size,
        "camera_matrix": camera_matrix,
        "distortion": np.asarray(distortion).reshape(-1),
        "gripper_from_camera": gripper_from_camera,
        "residuals": residuals,
    }


def save_samples(directory: Path, samples: list[CalibrationSample]) -> None:
    """Store samples as ``NN.png`` plus ``samples.json`` for a later re-solve.

    Raises:
        ValueError: If ``directory`` already holds an earlier run, so a
            re-collection cannot mix with old views.
    """
    import imageio.v3 as iio

    if directory.exists():
        raise ValueError(
            f"{directory} already exists; delete it or pass another "
            "--save-samples directory so old views do not mix with new ones"
        )
    directory.mkdir(parents=True)
    index = []
    for number, sample in enumerate(samples):
        name = f"{number:02d}.png"
        iio.imwrite(directory / name, sample.image)
        index.append({"image": name, "joints": np.asarray(sample.joints).tolist()})
    (directory / "samples.json").write_text(json.dumps(index, indent=2))


def load_samples(directory: str | Path) -> list[CalibrationSample]:
    """Read samples written by :func:`save_samples`."""
    import imageio.v3 as iio

    root = Path(directory).expanduser()
    index_path = root / "samples.json"
    if not index_path.is_file():
        raise ValueError(f"{index_path} not found")
    return [
        CalibrationSample(
            joints=np.asarray(item["joints"], dtype=np.float64),
            image=np.asarray(iio.imread(root / item["image"])),
        )
        for item in json.loads(index_path.read_text())
    ]


def collection_poses(
    start: Any, kinematics: SO101Kinematics | None = None
) -> list[np.ndarray]:
    """Joint targets around ``start`` that keep the tip clear of the table."""
    kinematics = kinematics or SO101Kinematics()
    base = np.asarray(start, dtype=np.float64)
    poses = []
    for offset in COLLECTION_OFFSETS_RAD:
        target = base + np.asarray(offset)
        inside = np.all(target >= kinematics.limits[:, 0]) and np.all(
            target <= kinematics.limits[:, 1]
        )
        if (
            inside
            and kinematics.forward(target)["position"][2] >= MIN_COLLECTION_TIP_HEIGHT_M
        ):
            poses.append(target)
    return poses


def _board_visible(env: Any, overlay_path: Path, columns: int, rows: int) -> bool:
    """Check the current wrist view for the whole board and save what it sees.

    Saving the frame is the only feedback available before the arm moves: the
    live preview shows the policy's 128x128 crop, not this image.
    """
    import imageio.v3 as iio

    from robots.so101.contracts import MAIN_CAMERA

    frame = np.asarray(env.get_raw_frames()[MAIN_CAMERA])[..., ::-1]
    corners = find_corners(frame, columns, rows)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(overlay_path, _annotate(frame, corners, columns, rows))
    print(f"Wrist view saved to {overlay_path}")
    return corners is not None


def collect_samples(
    env: Any, start: Any, *, settle_s: float = COLLECTION_SETTLE_S
) -> list[CalibrationSample]:
    """Visit :func:`collection_poses` and record measured joints and images.

    ``env`` is a connected ``SO101EnvClient``. The joints recorded are the
    ones the servos reached, not the commands.
    """
    from robots.so101.contracts import MAIN_CAMERA

    samples = []
    try:
        for target in collection_poses(start):
            env.goto_joints(target)
            time.sleep(settle_s)
            joints = np.asarray(env.get_robot_state()["joint_position"], np.float64)
            frame = np.asarray(env.get_raw_frames()[MAIN_CAMERA])
            # RLinf cameras deliver BGR; samples and wrist_raw.png are RGB.
            samples.append(CalibrationSample(joints=joints, image=frame[..., ::-1]))
    finally:
        env.go_to_rest()
    return samples


def calibrate(
    samples: list[CalibrationSample],
    *,
    columns: int,
    rows: int,
    square_m: float,
    board_thickness_m: float,
    overlay_dir: Path | None = None,
) -> dict[str, Any]:
    """Detect the board in every sample and solve the calibration.

    ``overlay_dir`` receives one image per view with the detected corners
    drawn on it, which shows why a view was rejected. A view without the whole
    board in it is the usual reason a solve fails: the gripper jaws cover the
    near edge, or the board left the frame.
    """
    sizes = {sample.image.shape[1::-1] for sample in samples}
    if len(sizes) != 1:
        raise ValueError(f"samples mix image sizes {sorted(sizes)}")
    joints, corners = [], []
    detected: list[bool] = []
    for number, sample in enumerate(samples):
        found = find_corners(sample.image, columns, rows)
        detected.append(found is not None)
        if found is not None:
            joints.append(sample.joints)
            corners.append(found)
        if overlay_dir is not None:
            _write_overlay(overlay_dir, number, sample.image, found, columns, rows)
    if len(joints) < MIN_SOLVE_SAMPLES:
        missing = [str(number) for number, ok in enumerate(detected) if not ok]
        raise ValueError(
            f"the board was found in {len(joints)} of {len(samples)} views, "
            f"but at least {MIN_SOLVE_SAMPLES} are needed. Views without the "
            f"whole board: {', '.join(missing) or 'none'}. The gripper jaws "
            "usually cover the near edge of the board, so move the board 5-10 cm "
            "farther from the arm and run again"
            + (f"; see the marked views in {overlay_dir}" if overlay_dir else "")
        )
    result = solve_calibration(
        joints,
        corners,
        image_size=tuple(int(v) for v in sizes.pop()),
        board=board_points(columns, rows, square_m),
    )
    result["table_height_m"] = result["residuals"]["board_height_m"] - board_thickness_m
    result["detected"] = detected
    return result


def _annotate(image: np.ndarray, corners: Any, columns: int, rows: int) -> np.ndarray:
    """Return the view with its detected corners, or a NO BOARD note."""
    import cv2

    marked = np.array(image[..., :3], dtype=np.uint8, copy=True)
    if corners is None:
        cv2.putText(
            marked,
            "NO BOARD",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.drawChessboardCorners(marked, (columns, rows), corners, True)
    return marked


def _write_overlay(
    directory: Path,
    number: int,
    image: np.ndarray,
    corners: Any,
    columns: int,
    rows: int,
) -> None:
    """Save the view with its detected corners for review."""
    import imageio.v3 as iio

    directory.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        directory / f"{number:02d}_detected.png",
        _annotate(image, corners, columns, rows),
    )


def _verify(args: argparse.Namespace) -> int:
    """Measure the active calibration against the board on the table."""
    from robots.so101.contracts import MAIN_CAMERA
    from robots.so101.env_client import SO101EnvClient
    from robots.so101.runtime_config import get_wrist_calibration_path
    from robots.so101.tools import OVERVIEW_JOINTS_RAD
    from rpent.utils.rpc import make_rpc_client

    source = args.calibration or get_wrist_calibration_path()
    if source is None:
        raise SystemExit(
            "no calibration to check: pass --calibration or set "
            "perception.wrist_calibration in the robot config"
        )
    calibration = load_calibration(source)
    env = SO101EnvClient(make_rpc_client(args.env_endpoint))
    start = np.asarray(args.start_joints or OVERVIEW_JOINTS_RAD, dtype=np.float64)
    env.goto_joints(start)
    joints = np.asarray(env.get_robot_state()["joint_position"], dtype=np.float64)
    image = np.asarray(env.get_raw_frames()[MAIN_CAMERA])[..., ::-1]
    result = measure_calibration(
        calibration,
        joints,
        image,
        columns=args.board_columns,
        rows=args.board_rows,
        square_m=args.square_m,
    )
    print(
        f"Checked {source} on {result['corners']} corners: square "
        f"{result['measured_square_mm']:.1f} mm against the printed "
        f"{result['printed_square_mm']:.1f} mm "
        f"({result['scale_error_pct']:+.1f}%), step spread "
        f"{result['step_spread_mm']:.2f} mm, row straightness "
        f"{result['row_straightness_mm']:.1f} mm, grid at "
        f"{result['grid_angle_deg']:.1f} deg, table at "
        f"{result['table_height_m']:.4f} m."
    )
    if abs(result["scale_error_pct"]) > 3.0 or result["row_straightness_mm"] > 10.0:
        print(
            "This is worse than a usable calibration: check that the camera "
            "cannot move on the arm, that square_m matches the printed board, "
            "and collect again."
        )
        return 1
    print("The calibration measures the board geometry within a few millimetres.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Collect chessboard views with the arm and write a wrist calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate the SO-101 wrist camera against a chessboard "
        "lying on the table. With --env-endpoint the arm visits poses around "
        "--start-joints and records the views; with --samples-dir earlier "
        "views are solved again without moving the arm."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--env-endpoint", help="running SO-101 env server")
    source.add_argument("--samples-dir", help="views saved by an earlier run")
    parser.add_argument(
        "--start-joints",
        type=float,
        nargs=5,
        help="pose that sees the whole board; defaults to the scan_table "
        "overview pose, about 20 cm above the table",
    )
    parser.add_argument("--board-columns", type=int, required=True)
    parser.add_argument("--board-rows", type=int, required=True)
    parser.add_argument("--square-m", type=float, required=True)
    parser.add_argument("--board-thickness-m", type=float, default=0.0)
    parser.add_argument("--save-samples", help="directory to keep the new views in")
    parser.add_argument("--destination", help="calibration YAML to write")
    parser.add_argument(
        "--calibration",
        default=None,
        help="existing calibration to check with --verify; defaults to the one "
        "named in perception.wrist_calibration",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="capture one view of the board and measure how well the existing "
        "calibration places it on the table; writes nothing",
    )
    args = parser.parse_args(argv)
    if not args.verify and not args.destination:
        parser.error("--destination is required unless --verify is given")
    if args.verify and args.env_endpoint is None:
        parser.error("--verify requires --env-endpoint")
    if args.destination and Path(args.destination).expanduser().exists():
        parser.error(f"--destination {args.destination} already exists")

    if args.verify:
        return _verify(args)

    if args.samples_dir:
        samples = load_samples(args.samples_dir)
    else:
        from robots.so101.env_client import SO101EnvClient
        from robots.so101.tools import OVERVIEW_JOINTS_RAD
        from rpent.utils.rpc import make_rpc_client

        start = np.asarray(args.start_joints or OVERVIEW_JOINTS_RAD, dtype=np.float64)
        env = SO101EnvClient(make_rpc_client(args.env_endpoint))
        env.goto_joints(start)
        print(
            "The arm is at the start pose. Lay the chessboard flat on the table, "
            "farther from the arm than the gripper jaws, and make sure the whole "
            "board is in the wrist view."
        )
        check_path = Path("/tmp/so101_board_check.png")
        while not _board_visible(env, check_path, args.board_columns, args.board_rows):
            answer = input(
                f"No complete board in the wrist view; see {check_path}. Move or "
                "rotate the board, then press Enter to check again, or type 's' "
                "to sweep anyway: "
            )
            if answer.strip().lower() == "s":
                break
        samples = collect_samples(env, start)
        if args.save_samples:
            save_samples(Path(args.save_samples).expanduser(), samples)

    overlay_dir = (
        Path(args.save_samples).expanduser() / "detected"
        if args.save_samples
        else Path(args.samples_dir).expanduser() / "detected"
        if args.samples_dir
        else None
    )
    result = calibrate(
        samples,
        columns=args.board_columns,
        rows=args.board_rows,
        square_m=args.square_m,
        board_thickness_m=args.board_thickness_m,
        overlay_dir=overlay_dir,
    )
    destination = write_calibration(
        args.destination,
        image_size=result["image_size"],
        camera_matrix=result["camera_matrix"],
        distortion=result["distortion"],
        gripper_from_camera=result["gripper_from_camera"],
        table_height_m=result["table_height_m"],
        residuals=result["residuals"],
    )
    residuals = result["residuals"]
    print(
        f"Wrote {destination} from {int(residuals['views'])} of {len(samples)} "
        f"views: reprojection {residuals['reprojection_px']:.2f} px, board spread "
        f"{residuals['board_spread_m'] * 1000:.1f} mm / "
        f"{residuals['board_rotation_spread_deg']:.2f} deg, table at "
        f"{result['table_height_m']:.4f} m, expected table error "
        f"{residuals['consistency_mm']:.1f} mm."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
