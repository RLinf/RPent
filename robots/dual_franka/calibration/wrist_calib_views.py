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
"""ChArUco measurements and local EE poses for fixed-board wrist calibration."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .common import check_opencv, rigid_transform
else:
    from common import check_opencv, rigid_transform


def detect_board(
    image_rgb: np.ndarray,
    camera: dict[str, Any],
    *,
    squares: tuple[int, int] = (6, 8),
    square_m: float = 0.025,
    marker_m: float = 0.018,
    dictionary: str = "DICT_4X4_100",
    min_margin_px: float = 8.0,
) -> dict[str, Any]:
    """Measure T_camera_board and visible corners in an unscaled RGB frame.

    A partially visible board can qualify. Discard corners too close to an
    image edge before fitting. Pixel coordinates refer to the original image.
    """
    check_opencv()
    image = np.asarray(image_rgb)
    width, height = camera["width"], camera["height"]
    if image.shape != (height, width, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB frame of shape {(height, width, 3)}")
    if (
        not np.isfinite(min_margin_px)
        or not 0 <= min_margin_px < min(width, height) / 2
    ):
        raise ValueError("Pixel margin must be nonnegative and inside the frame")
    if (
        len(squares) != 2
        or min(squares) < 3
        or (squares[0] - 1) * (squares[1] - 1) < 15
        or not (0 < marker_m < square_m and np.isfinite(square_m))
    ):
        raise ValueError("Expected 15+ possible corners and 0 < marker_m < square_m")
    if not dictionary.startswith("DICT_") or not hasattr(cv2.aruco, dictionary):
        raise ValueError(f"Unknown ArUco dictionary {dictionary!r}")
    matrix = np.asarray(camera["K"], dtype=np.float64)
    dist = np.asarray(camera["distortion"], dtype=np.float64).reshape(-1)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
        or not np.allclose(matrix[2], [0.0, 0.0, 1.0])
        or dist.size not in (4, 5, 8, 12, 14)
        or not np.isfinite(dist).all()
    ):
        raise ValueError("Invalid OpenCV camera matrix or distortion coefficients")
    if np.any(dist) and camera["distortion_model"] != "distortion.brown_conrady":
        raise ValueError(
            f"Unsupported nonzero distortion {camera['distortion_model']!r}"
        )
    board = cv2.aruco.CharucoBoard(
        tuple(squares),
        square_m,
        marker_m,
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
    )
    board.setLegacyPattern(False)
    params = cv2.aruco.CharucoParameters()
    params.cameraMatrix, params.distCoeffs = matrix, dist
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    corners, ids, _, marker_ids = cv2.aruco.CharucoDetector(board, params).detectBoard(
        gray
    )
    if ids is None:
        raise ValueError("Board not detected")
    xy = corners.reshape(-1, 2)
    margins = np.minimum(xy, [width - 1, height - 1] - xy).min(axis=1)
    keep = margins >= min_margin_px
    corners, ids = corners[keep], ids[keep]
    if len(ids) < 15 or board.checkCharucoCornersCollinear(ids):
        raise ValueError(
            f"Need at least 15 noncollinear interior corners, found {len(ids)}"
        )
    obj, img = board.matchImagePoints(corners, ids)
    ok, rotvec, translation = cv2.solvePnP(obj, img, matrix, dist)
    if not ok:
        raise ValueError("ChArUco pose fit failed")
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(rotvec)[0], translation.ravel()
    projected = cv2.projectPoints(obj, rotvec, translation, matrix, dist)[0]
    rms = float(np.sqrt(np.mean(np.sum((img - projected) ** 2, axis=-1))))
    depth = obj.reshape(-1, 3) @ pose[2, :3] + pose[2, 3]
    if not np.all(depth > 0) or not np.isfinite(rms) or rms > 1.0:
        raise ValueError(f"Invalid board depth or reprojection RMS ({rms:.3f} px)")
    center = np.array([[[squares[0] * square_m / 2, squares[1] * square_m / 2, 0.0]]])
    center_px = cv2.projectPoints(center, rotvec, translation, matrix, dist)[0].reshape(
        2
    )
    return {
        "T_camera_board": pose.tolist(),
        "charuco_ids": ids.ravel().tolist(),
        "charuco_corners_px": corners.reshape(-1, 2).tolist(),
        "corners": len(ids),
        "markers": 0 if marker_ids is None else len(marker_ids),
        "margin_px": float(margins[keep].min()),
        "center_px": center_px.tolist(),
        "image_size": [width, height],
        "reprojection_rms_px": rms,
        "board": {
            "squares": list(squares),
            "square_m": square_m,
            "marker_m": marker_m,
            "dictionary": dictionary,
            "legacy": False,
        },
    }


def candidate_poses(
    initial_base_ee: np.ndarray,
    *,
    max_translation_m: float = 0.035,
    max_tilt_deg: float = 18.0,
) -> list[np.ndarray]:
    """Return the starting T_base_ee and 24 targets in its neighborhood.

    Use base-frame translations with nonnegative Z and tilts around axes in
    the starting EE frame. The caller checks workspace, visibility and robot
    state at each target; the generator needs no camera mounting transform.
    """
    origin = rigid_transform(initial_base_ee, "initial_base_ee")
    if not (0 <= max_translation_m <= 0.05 and 0 < max_tilt_deg <= 25):
        raise ValueError("Expected 0–0.05 m translation and (0,25] degrees of tilt")
    poses = [origin.copy()]
    for ring, scale in enumerate((0.45, 0.72, 1.0)):
        for i in range(8):
            angle = i * np.pi / 4 + ring * np.pi / 16
            tilt_axis = np.array([np.cos(angle), np.sin(angle), 0.0])
            rotation = Rotation.from_rotvec(
                tilt_axis * np.deg2rad(scale * max_tilt_deg)
            )
            # Decouple tilt and lateral motion so rotations do not all follow
            # the same arc. Keep the first ring closest to the guiding pose.
            azimuth = angle + ring * np.pi / 2
            offset = np.array([0.75 * np.cos(azimuth), 0.75 * np.sin(azimuth), 0.5])
            target = origin.copy()
            target[:3, :3] = origin[:3, :3] @ rotation.as_matrix()
            target[:3, 3] += offset * (scale**2 * max_translation_m)
            poses.append(target)
    return poses
