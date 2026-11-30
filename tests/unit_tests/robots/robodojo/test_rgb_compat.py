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

"""Exercise RGB coordinate compatibility against deterministic candidate points."""

import pytest

from robots.robodojo import rgb_compat
from rpent.session import EnvState
from rpent.tools import ToolResult


@pytest.fixture
def saved_state(tmp_path):
    state = EnvState(tmp_path)
    for _ in range(2):
        with state.record_step(
            state={
                "view_specs": {
                    "head": {"image_shape": [64, 64]},
                    "right_wrist": {"image_shape": [64, 64]},
                }
            }
        ):
            pass
    return state


@pytest.fixture
def fake_estimator(monkeypatch):
    calls = []
    matches = {
        (9, 9): [9.0, 9.0, 18.0],
        (9, 10): [9.0, 10.0, 19.0],
        (10, 10): [10.0, 10.0, 20.0],
        (10, 11): [float("nan"), 11.0, 21.0],
    }

    def estimate(state, *, view, pixels, step):
        assert len(pixels) <= 8
        calls.append((view, pixels, step))
        return ToolResult(
            data={
                "source": "rgb_multiview_estimate",
                "step_idx": state.get(step).step_idx,
                "points": [
                    {
                        "pixel_rc": pixel,
                        "status": "candidate"
                        if tuple(pixel) in matches
                        else "uncertain",
                        "world_xyz": matches.get(tuple(pixel), [100.0, 100.0, 100.0]),
                    }
                    for pixel in pixels
                ],
                "overlays": [{"artifact": "annotated.png", "view": view}],
            },
            images=[b"overlay"],
        )

    monkeypatch.setattr(rgb_compat, "estimate_rgb_xyz", estimate)
    return calls


def test_sample_uses_center_and_full_neighborhood(saved_state, fake_estimator):
    center = rgb_compat.sample_world_xyz(
        saved_state, view="head", pixels=[[10, 10]], step=0, neighborhood=0
    )
    assert center.data["samples"][0]["xyz"] == [10.0, 10.0, 20.0]
    assert center.data["samples"][0]["valid_points"] == 1
    area = rgb_compat.sample_world_xyz(
        saved_state, view="head", pixels=[[10, 10], [10, 10]], step=0
    )
    assert area.data["source"] == "rgb_multiview_estimate"
    assert area.data["step_idx"] == 0 and area.data["image_shape"] == [64, 64]
    assert (
        area.data["samples"]
        == [
            {
                "pixel": [10, 10],
                "valid": True,
                "xyz": [9.0, 10.0, 19.0],
                "valid_points": 3,
                "valid_coordinates": [3, 3, 3],
                "searched_points": 9,
            }
        ]
        * 2
    )
    assert [pixel for _, batch, _ in fake_estimator[1:] for pixel in batch] == [
        [row, col] for row in range(9, 12) for col in range(9, 12)
    ]
    assert area.images


def test_sample_reports_unknown_and_clips_edge_neighborhood(
    saved_state, fake_estimator
):
    result = rgb_compat.sample_world_xyz(
        saved_state, view="head", pixels=[[0, 0], [10, 10]]
    )
    assert result.data["step_idx"] == 1
    assert {step for _, _, step in fake_estimator} == {1}
    assert result.data["success"]
    unknown, known = result.data["samples"]
    assert not unknown["valid"] and unknown["xyz"] is None
    assert unknown["valid_points"] == 0 and unknown["searched_points"] == 4
    assert known["valid"] and known["xyz"] == [9.0, 10.0, 19.0]


def test_entirely_unknown_sample_returns_error_and_rows(saved_state, fake_estimator):
    result = rgb_compat.sample_world_xyz(
        saved_state, view="head", pixels=[[0, 0]], neighborhood=0
    )
    assert result.data["error"]["code"] == "no_valid_world_points"
    assert result.data["samples"][0]["xyz"] is None


@pytest.mark.parametrize(
    ("pixels", "neighborhood", "code"),
    [
        ([[64, 0]], 0, "pixel_out_of_bounds"),
        ([[0], [10, 10]], 1, "invalid_pixel"),
        ([[10, 10]], 33, "invalid_neighborhood"),
        ([[10, 10]], 3, "rgb_search_limit"),
    ],
)
def test_rejected_sample_does_not_start_estimation(
    saved_state, fake_estimator, pixels, neighborhood, code
):
    result = rgb_compat.sample_world_xyz(
        saved_state, view="head", pixels=pixels, neighborhood=neighborhood
    )
    assert result.data["error"]["code"] == code
    assert not fake_estimator


def test_back_project_preserves_camera_step_and_candidate_shape(
    saved_state, fake_estimator
):
    result = rgb_compat.back_project(
        saved_state, 10, 10, camera="cam_right_wrist", step=0
    )
    assert fake_estimator == [("right_wrist", [[10, 10]], 0)]
    assert result.data["camera"] == "cam_right_wrist"
    assert result.data["step_idx"] == 0
    assert result.data["pixel"] == [10, 10]
    assert result.data["world_xyz"] == [10.0, 10.0, 20.0]
    assert result.data["source"] == "rgb_multiview_estimate"
    assert "depth_m" not in result.data


def test_back_project_returns_error_for_rejected_match(saved_state, fake_estimator):
    result = rgb_compat.back_project(saved_state, 11, 11)
    assert result.data["error"]["code"] == "no_valid_world_points"
    assert result.data["world_xyz"] is None
