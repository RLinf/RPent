# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MetaWorld camera projection and depth clipping geometry."""

from __future__ import annotations

import numpy as np
import pytest

from components.tools.rgbd.observation import ImageSelection
from robots.metaworld.geometry import geometry_observation


def test_projection_honors_camera_axes_and_world_rotation():
    obs = {
        "depth": np.full((3, 3), 2.0),
        "camera": {
            "clip_range": [0.01, 100],
            "intrinsics": [[2, 0, 1], [0, 2, 1], [0, 0, 1]],
            "rotation_world_from_camera": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            "position_world": [1, 2, 3],
        },
    }
    np.testing.assert_allclose(
        geometry_observation(
            np.zeros((3, 3, 3), np.uint8), obs["depth"], obs["camera"], 0, "world"
        ).world_xyz[2, 1],
        [2, 2, 1],
    )


@pytest.mark.parametrize(
    ("row", "col", "depth"),
    [
        (-1, 0, 1),
        (3, 0, 1),
        (0, 3, 1),
        (True, 0, 1),
        (1.5, 0, 1),
        (0, 0, 0),
        (0, 0, float("nan")),
        (0, 0, float("inf")),
    ],
)
def test_projection_rejects_invalid_pixels_and_depth(row, col, depth):
    if (row, col) != (0, 0):
        with pytest.raises(ValueError):
            ImageSelection(image_shape=[3, 3], points_rc=[[row, col]])
    else:
        obs = geometry_observation(
            np.zeros((3, 3, 3), np.uint8),
            np.full((3, 3), depth),
            {
                "intrinsics": np.eye(3),
                "rotation_world_from_camera": np.eye(3),
                "position_world": [0, 0, 0],
                "clip_range": [0.01, 100],
            },
            0,
            "world",
        )
        assert not obs.valid_mask[0, 0]


def test_far_plane_is_not_reported_as_a_surface():
    obs = geometry_observation(
        np.zeros((2, 2, 3), np.uint8),
        np.full((2, 2), 100.0),
        {
            "intrinsics": np.eye(3),
            "rotation_world_from_camera": np.eye(3),
            "position_world": [0, 0, 0],
            "clip_range": [0.01, 100],
        },
        0,
        "world",
    )
    assert not obs.valid_mask.any()
