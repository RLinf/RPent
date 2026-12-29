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

"""Unit tests for camera calibration extraction in world_coordinates."""

from __future__ import annotations

import numpy as np
import pytest

from rpent.spatial.projection import back_project_pixels
from rpent.tools.world_coordinates import DepthWorldSource, _extract_camera_calibration


def test_extract_camera_calibration_avoids_double_flip_for_opengl() -> None:
    intrinsic_k = np.array(
        [[100.0, 0.0, 2.0], [0.0, 120.0, 3.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    cam2world_gl = np.array(
        [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, -0.25],
            [0.0, 0.0, 1.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    depth = np.full((6, 5), 2.0, dtype=np.float64)
    meta = {
        "intrinsic_K": intrinsic_k.tolist(),
        "cam2world_gl": cam2world_gl.tolist(),
        "camera_axes": "opengl",
        "height": 6,
        "width": 5,
    }

    k_out, pose_cv, axes_out = _extract_camera_calibration(meta, (6, 5))
    assert axes_out == "opencv"

    source = DepthWorldSource(
        depth=depth, intrinsic=k_out, cam2world=pose_cv, camera_axes=axes_out
    )
    actual = source.project_pixels([1, 4], [0, 3])
    expected = back_project_pixels(
        depth, [1, 4], [0, 3], intrinsic_k, cam2world_gl, camera_axes="opengl"
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    "meta",
    [
        {"cam2world_gl": np.eye(4).tolist()},
        {"intrinsic_K": np.eye(3).tolist()},
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "camera_axes": 123,
        },
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "camera_axes": "invalid",
        },
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "height": 99,
            "width": 5,
        },
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "height": 6,
        },
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "height": None,
            "width": None,
        },
        {
            "intrinsic_K": np.eye(3).tolist(),
            "cam2world_gl": np.eye(4).tolist(),
            "height": True,
            "width": 5,
        },
    ],
)
def test_extract_camera_calibration_rejects_invalid_inputs(meta: dict) -> None:
    with pytest.raises(ValueError):
        _extract_camera_calibration(meta, (6, 5))


@pytest.mark.parametrize(
    "meta,expected",
    [
        (
            {"cam2world_gl": np.eye(4).tolist()},
            "missing 'intrinsic_K' or 'intrinsic_matrix'",
        ),
        (
            {"intrinsic_K": np.eye(3).tolist()},
            "missing 'cam2world_gl' or 'extrinsic_matrix'",
        ),
    ],
)
def test_extract_camera_calibration_reports_missing_keys(
    meta: dict, expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        _extract_camera_calibration(meta, (6, 5))
