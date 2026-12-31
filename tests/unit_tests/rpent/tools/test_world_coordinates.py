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

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.session import EnvState
from rpent.spatial.projection import back_project_pixels
from rpent.tools.world_coordinates import DepthWorldSource, load_world_source


def _record_calibrated_view(
    tmp_path: Path, depth: np.ndarray, camera_meta: dict[str, Any]
) -> EnvState:
    state = EnvState(tmp_path)
    with state.record_step(
        state={
            "step_idx": 0,
            "artifacts": {"top": {}},
            "view_specs": {
                "top": {
                    "coordinate_space": "top",
                    "image_shape": list(depth.shape),
                    "pixel_order": "row_col",
                }
            },
        }
    ) as step:
        state.save("top_depth.npy", depth, step=step)
        state.save("top_camera_meta.json", camera_meta, step=step)
    return state


def test_opengl_camera_calibration_avoids_double_flip(tmp_path: Path) -> None:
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
    state = _record_calibrated_view(tmp_path, depth, meta)

    _, source, error = load_world_source(state, view="top", step=0)
    assert error is None
    assert isinstance(source, DepthWorldSource)
    assert source.camera_axes == "opencv"

    actual = source.project_pixels([1, 4], [0, 3])
    expected = back_project_pixels(
        depth, [1, 4], [0, 3], intrinsic_k, cam2world_gl, camera_axes="opengl"
    )
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ("meta", "expected_detail"),
    [
        (
            {"cam2world_gl": np.eye(4).tolist()},
            "missing 'intrinsic_K' or 'intrinsic_matrix'",
        ),
        (
            {"intrinsic_K": np.eye(3).tolist()},
            "missing 'cam2world_gl' or 'extrinsic_matrix'",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "camera_axes": 123,
            },
            "camera_axes must be 'opencv' or 'opengl'",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "camera_axes": "invalid",
            },
            "camera_axes must be 'opencv' or 'opengl'",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "height": 99,
                "width": 5,
            },
            "depth shape does not match camera metadata",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "height": 6,
            },
            "depth shape does not match camera metadata",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "height": None,
                "width": None,
            },
            "depth shape does not match camera metadata",
        ),
        (
            {
                "intrinsic_K": np.eye(3).tolist(),
                "cam2world_gl": np.eye(4).tolist(),
                "height": True,
                "width": 5,
            },
            "depth shape does not match camera metadata",
        ),
    ],
)
def test_invalid_camera_calibration_is_reported(
    tmp_path: Path, meta: dict[str, Any], expected_detail: str
) -> None:
    depth = np.ones((6, 5), dtype=np.float32)
    state = _record_calibrated_view(tmp_path, depth, meta)

    _, source, error = load_world_source(state, view="top", step=0)
    assert source is None
    assert error is not None
    assert error.data["success"] is False
    assert error.data["error"]["code"] == "world_xyz_invalid"
    assert expected_detail in error.data["error"]["detail"]
