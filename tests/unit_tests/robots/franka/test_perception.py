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

"""Metric projection from recorded RGB-D, calibration, and camera metadata."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from robots.franka.perception import (
    back_project,
    back_project_correspondence,
    load_calibration_bundle,
    view_perception_setup,
)
from robots.franka.runtime_config import get_robot_config_path


@pytest.mark.parametrize(
    "distance,source",
    [(2, "window_5x5"), (5, "expanded_window_11x11"), (10, "expanded_window_21x21")],
)
def test_depth_holes_expand_to_measured_surface(
    franka_recording, record_franka_rgbd, distance, source
):
    depth = np.zeros((40, 40))
    depth[20, 20 + distance] = 0.6
    record_franka_rgbd(depth)
    result = back_project(
        row=20, col=20, camera="third_person", state=franka_recording, debug=True
    )
    assert result.data["debug"]["valid_depth_pixels"] == 1
    assert result.data["point_base"] == pytest.approx([0, 0, 0.6])
    assert result.data["depth_source"] == source
    assert result.data["raw_depth_at_pixel_m"] is None
    assert result.data["foreground_replaced"] is False


def test_foreground_depth_replaces_valid_background_center(
    franka_recording, record_franka_rgbd
):
    depth = np.full((10, 10), 0.85)
    depth[3:7, 3:7] = 0.55
    depth[6, 6] = 0.85
    depth[4, 4] = 0.15
    record_franka_rgbd(depth)
    result = back_project(row=6, col=6, camera="third_person", state=franka_recording)
    assert result.data["raw_depth_at_pixel_m"] == 0.85
    assert result.data["foreground_replaced"] is True
    assert result.data["depth_m"] == 0.55
    assert result.data["point_base"] == pytest.approx([0.0055, 0.0055, 0.55])

    match = back_project_correspondence(
        wrist_row=6, wrist_col=6, state=franka_recording, debug=True
    )
    assert match.data["diagnostics"]["wrist"]["foreground_replaced"] is True
    assert "foreground" in match.data["warnings"][0]


def test_denoising_within_foreground_keeps_the_selected_surface(
    franka_recording, record_franka_rgbd
):
    depth = np.full((10, 10), 0.85)
    depth[:, :5] = 0.55
    depth[5, 4] = 0.56
    record_franka_rgbd(depth)
    result = back_project(row=5, col=4, state=franka_recording)
    assert result.data["raw_depth_at_pixel_m"] == 0.56
    assert result.data["depth_m"] == 0.55
    assert result.data["foreground_replaced"] is False


def test_missing_depth_never_returns_a_target(franka_recording, record_franka_rgbd):
    record_franka_rgbd(np.resize([0.0, np.nan, np.inf, -1.0, 11.0], (40, 40)))
    result = back_project(row=20, col=20, camera="third_person", state=franka_recording)
    assert result.is_error and "no valid depth" in result.data["error"]
    assert "point_base" not in result.data and "world_xyz" not in result.data


@pytest.mark.parametrize(
    "size_key,row,col,depth_pixel",
    [("output_resolution", 9, 10, [19, 31]), ("rgb_size", 19, 19, [39, 58])],
)
def test_rgb_coordinates_map_to_aligned_depth(
    franka_recording, record_franka_rgbd, row, col, depth_pixel, size_key
):
    depth = np.zeros((40, 60))
    depth[tuple(depth_pixel)] = 0.6
    record_franka_rgbd(
        depth,
        metadata={
            size_key: [20, 20],
            "intrinsic_K": [[100, 0, 10], [0, 100, 10], [0, 0, 1]],
        },
    )
    result = back_project(
        row=row, col=col, camera="third_person", state=franka_recording, debug=True
    )
    assert not result.is_error
    assert result.data["debug"]["depth_pixel"] == depth_pixel
    assert result.data["depth_source"] == "window_5x5"
    assert result.data["point_base"] == pytest.approx(
        [(col - 10) * 0.006, (row - 10) * 0.006, 0.6]
    )
    assert back_project(row=20, col=10, state=franka_recording).is_error


def test_unaligned_depth_is_not_scaled_as_registered_rgbd(
    franka_recording, record_franka_rgbd
):
    record_franka_rgbd(np.ones((40, 40)), metadata={"depth_aligned_to_color": False})
    result = back_project(row=20, col=20, state=franka_recording)
    assert result.is_error and "aligned" in result.data["error"]


def test_recorded_wrist_pose_and_step_are_used(franka_recording, record_franka_rgbd):
    pose = [1, 2, 3, 0, 0, np.sqrt(0.5), np.sqrt(0.5)]
    record_franka_rgbd(np.full((40, 40), 0.5), pose=pose)
    record_franka_rgbd(np.full((40, 40), 0.8))
    result = back_project(
        row=20, col=30, camera="wrist", step=0, state=franka_recording
    )
    assert result.data["point_base"] == pytest.approx([1, 2.05, 3.5])
    assert result.data["world_xyz"] == result.data["point_base"]
    assert result.data["step"] == 0
    assert franka_recording.latest_step == 1
    assert franka_recording.exists("selected_pixel.png", step=0)


def test_external_only_setup_and_projection(franka_recording, record_franka_rgbd):
    config = get_robot_config_path()
    data = yaml.safe_load(config.read_text())
    del data["perception"]["calibration"]["wrist"]
    config.write_text(yaml.safe_dump(data))
    record_franka_rgbd(np.full((40, 40), 0.5))
    setup = view_perception_setup(state=franka_recording).data
    assert set(setup["calibration"]) == {"external"}
    assert "foreground" in setup["current_policy"]
    assert not back_project(
        row=20, col=20, camera="third_person", state=franka_recording
    ).is_error
    with pytest.raises(ValueError, match="wrist"):
        back_project(row=20, col=20, camera="wrist", state=franka_recording)
    with pytest.raises(ValueError, match="wrist"):
        back_project_correspondence(wrist_row=20, wrist_col=20, state=franka_recording)


@pytest.mark.parametrize("contents", [None, "not: a calibration"])
def test_configured_wrist_calibration_errors_are_preserved(franka_recording, contents):
    config = yaml.safe_load(get_robot_config_path().read_text())
    wrist = Path(config["perception"]["calibration"]["wrist"])
    if contents is None:
        wrist.unlink()
    else:
        wrist.write_text(contents)
    with pytest.raises(ValueError, match="wrist"):
        load_calibration_bundle(require_wrist=False)


_K = [[100.0, 0, 64], [0, 90.0, 36], [0, 0, 1]]
_COEFFS = [0.25, -0.03, 0.005, -0.004, 0.01]


def _native_camera(model):
    camera = {
        "rgb_size": [32, 24],
        "intrinsic_K": [[25, 0, 15.625], [0, 30, 35 / 3], [0, 0, 1]],
        "native_size": [128, 72],
        "native_intrinsic_K": _K,
        "distortion": _COEFFS,
    }
    if model != "opencv":
        camera["rs_distortion_model"] = f"distortion.{model}"
    return camera


@pytest.mark.parametrize("model", ["brown_conrady", "inverse_brown_conrady"])
@pytest.mark.parametrize("native", [False, True], ids=["rlinf", "lento"])
def test_zero_brown_coefficients_use_pinhole_without_sdk(
    franka_recording, record_franka_rgbd, monkeypatch, model, native
):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    if native:
        camera = {**_native_camera(model), "distortion": [0.0] * 5}
        expected = [0.228, -0.13333, 0.6]
    else:
        camera = {
            "intrinsic_K": _K,
            "raw_color_intrinsics": {
                "distortion_model": f"distortion.{model}",
                "coeffs": [0.0] * 5,
            },
        }
        expected = [-0.234, -0.20667, 0.6]
    record_franka_rgbd(np.full((72, 128), 0.6), metadata=camera)
    result = back_project(
        row=5, col=25, camera="third_person", state=franka_recording, debug=True
    )
    assert result.data["point_base"] == pytest.approx(expected)
    assert result.data["debug"]["distortion_model"] == model


@pytest.mark.parametrize("model", ["ftheta", "kannala_brandt4"])
def test_zero_fisheye_coefficients_still_require_sdk(
    franka_recording, record_franka_rgbd, monkeypatch, model
):
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)
    camera = {**_native_camera(model), "distortion": [0.0] * 5}
    record_franka_rgbd(np.ones((24, 32)), metadata=camera)
    result = back_project(row=5, col=25, state=franka_recording)
    assert result.is_error and "pyrealsense2" in result.data["error"]


@pytest.mark.parametrize(
    "model,sdk", [("brown_conrady", "pyrealsense2"), ("opencv", "cv2")]
)
def test_distorted_record_requires_deprojection_sdk(
    franka_recording, record_franka_rgbd, monkeypatch, model, sdk
):
    record_franka_rgbd(np.ones((24, 32)), metadata=_native_camera(model))
    monkeypatch.setitem(sys.modules, sdk, None)
    result = back_project(row=10, col=30, state=franka_recording)
    assert result.is_error and sdk in result.data["error"]
    assert "point_base" not in result.data and "world_xyz" not in result.data


@pytest.mark.parametrize("native", [False, True], ids=["rlinf", "lento"])
def test_realsense_deprojection_uses_intrinsics_and_pixel_order(
    franka_recording, record_franka_rgbd, monkeypatch, native
):
    rs = ModuleType("pyrealsense2")
    rs.intrinsics = SimpleNamespace
    rs.distortion = SimpleNamespace(brown_conrady="BC", inverse_brown_conrady="IBC")
    rs.rs2_deproject_pixel_to_point = Mock(return_value=[0.1, -0.2, 1.0])
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)

    if native:
        camera = _native_camera("inverse_brown_conrady")
        shape, pixel, model = (24, 32), [102, 16], "IBC"
    else:
        camera = {
            "intrinsic_K": _K,
            "raw_color_intrinsics": {
                "distortion_model": "distortion.brown_conrady",
                "coeffs": _COEFFS,
            },
        }
        shape, pixel, model = (72, 128), [25, 5], "BC"
    record_franka_rgbd(np.full(shape, 0.5), metadata=camera)
    result = back_project(row=5, col=25, camera="third_person", state=franka_recording)

    intrinsics = SimpleNamespace(
        width=128, height=72, fx=100, fy=90, ppx=64, ppy=36, model=model, coeffs=_COEFFS
    )
    rs.rs2_deproject_pixel_to_point.assert_called_once_with(intrinsics, pixel, 1.0)
    assert result.data["point_base"] == pytest.approx([0.05, -0.1, 0.5])


@pytest.mark.parametrize("model", ["brown_conrady", "inverse_brown_conrady"])
@pytest.mark.parametrize("crop", [None, (0.125, 0.125, 0.875, 0.875)])
def test_main_crop_resize_and_distortion_preserve_camera_ray(
    franka_recording,
    record_franka_rgbd,
    fake_rlinf_realworld_modules,
    model,
    crop,
):
    rs = pytest.importorskip("pyrealsense2")
    from robots.franka.rpent_env import RPentFrankaEnv

    raw = {
        "width": 640,
        "height": 480,
        "fx": 600.0,
        "fy": 610.0,
        "ppx": 320.0,
        "ppy": 240.0,
        "distortion_model": f"distortion.{model}",
        "coeffs": [0.3, 0.05, 0.01, -0.02, 0.01],
    }
    info = SimpleNamespace(
        name="external",
        serial_number="camera",
        camera_type="realsense",
        crop_region=crop,
    )
    meta = RPentFrankaEnv._camera_projection_metadata(
        camera_info=info,
        raw_intrinsics=raw,
        output_size=(240, 120),
        depth_scale=0.001,
        depth_enabled=True,
    )
    x1, y1, x2, y2 = meta["crop_bounds_xyxy"]
    col, row = 170, 85
    raw_pixel = [col * (x2 - x1) / 240 + x1, row * (y2 - y1) / 120 + y1]
    intr = rs.intrinsics()
    intr.width, intr.height = 640, 480
    intr.fx, intr.fy, intr.ppx, intr.ppy = 600, 610, 320, 240
    intr.model, intr.coeffs = getattr(rs.distortion, model), raw["coeffs"]
    expected = rs.rs2_deproject_pixel_to_point(intr, raw_pixel, 0.6)
    record_franka_rgbd(np.full((120, 240), 0.6), metadata=meta)
    result = back_project(
        row=row, col=col, camera="third_person", state=franka_recording, debug=True
    )
    assert not result.is_error
    assert result.data["point_base"] == pytest.approx(expected, abs=6e-6)
    pinhole = np.linalg.inv(meta["intrinsic_K"]) @ [col, row, 1] * 0.6
    assert np.linalg.norm(np.array(expected) - pinhole) > 1e-4
    assert result.data["debug"]["distortion_model"] == model


def test_unsupported_distortion_never_falls_back_to_pinhole(
    franka_recording, record_franka_rgbd
):
    record_franka_rgbd(
        np.ones((40, 40)),
        metadata={
            "raw_color_intrinsics": {
                "distortion_model": "modified_brown_conrady",
                "coeffs": _COEFFS,
            },
        },
    )
    result = back_project(row=20, col=20, state=franka_recording)
    assert result.is_error
    assert "unsupported deprojection" in result.data["error"]
    assert "point_base" not in result.data


def test_external_offset_is_in_base_frame_after_calibration(
    franka_recording, record_franka_rgbd
):
    config = yaml.safe_load(get_robot_config_path().read_text())
    path = Path(config["perception"]["calibration"]["external"])
    calibration = yaml.safe_load(path.read_text())
    # A half turn around Z changes the camera X axis but not a base-frame offset.
    calibration["transformation"].update(qz=1, qw=0, x=0.3)
    path.write_text(yaml.safe_dump(calibration))
    record_franka_rgbd(
        np.full((40, 40), 0.5),
        metadata={"offset_base_m": [0.01, -0.02, 0.03]},
    )
    result = back_project(
        row=20, col=30, camera="third_person", state=franka_recording, debug=True
    )
    assert result.data["debug"]["point_target"] == pytest.approx([0.25, 0, 0.5])
    assert result.data["point_base"] == pytest.approx([0.26, -0.02, 0.53])
    assert result.data["world_xyz"] == result.data["point_base"]
    wrist = back_project(row=20, col=30, camera="wrist", state=franka_recording)
    assert wrist.data["point_base"] == pytest.approx([0.05, 0, 0.5])


def test_correspondence_uses_ee_pose_and_external_offset(
    franka_recording, record_franka_rgbd
):
    depth = np.full((40, 40), 0.5)
    depth[20, 20] = 0
    record_franka_rgbd(
        depth,
        metadata={"offset_base_m": [0.1, 0, 0]},
        pose=[0.15, 0, 0, 0, 0, 0, 1],
        ee_pose=[0.1, 0, 0, 0, 0, 0, 1],
    )
    result = back_project_correspondence(
        wrist_row=20,
        wrist_col=20,
        third_person_row=20,
        third_person_col=20,
        state=franka_recording,
    )
    assert result.data["source"] == "multi_view_fused"
    assert result.data["point_base"] == pytest.approx([0.1, 0, 0.5])
    assert result.data["base_point_delta_m"] == 0
    assert result.data["tcp_pose_source"].endswith("raw_base_state.ee_pose")


@pytest.mark.parametrize("model", ["opencv", "brown_conrady", "none"])
@pytest.mark.parametrize("full_depth", [True, False], ids=["native-depth", "rgb-depth"])
def test_native_projection_uses_original_pixel_and_intrinsics(
    franka_recording, record_franka_rgbd, model, full_depth
):
    if model == "opencv":
        cv2 = pytest.importorskip("cv2")
    elif model == "brown_conrady":
        rs = pytest.importorskip("pyrealsense2")
    # RGB (col=25, row=5) samples native (102, 16), independent of depth storage.
    depth = np.zeros((72, 128) if full_depth else (24, 32))
    dr, dc = (16, 102) if full_depth else (5, 25)
    depth[dr, dc] = 0.6
    record_franka_rgbd(depth, metadata=_native_camera(model))
    result = back_project(
        row=5, col=25, camera="third_person", state=franka_recording, debug=True
    )
    assert not result.is_error, result.data
    assert result.data["debug"]["depth_pixel"] == [dr, dc]
    point = np.array(result.data["point_base"])
    assert point[2] == pytest.approx(0.6)
    if model == "opencv":
        pixel, _ = cv2.projectPoints(
            point, np.zeros(3), np.zeros(3), np.array(_K), np.array(_COEFFS)
        )
        assert pixel.ravel() == pytest.approx([102, 16], abs=0.002)
    elif model == "brown_conrady":
        intr = rs.intrinsics()
        intr.width, intr.height = 128, 72
        intr.fx, intr.fy, intr.ppx, intr.ppy = 100, 90, 64, 36
        intr.model, intr.coeffs = rs.distortion.brown_conrady, _COEFFS
        assert rs.rs2_project_point_to_pixel(intr, point.tolist()) == pytest.approx(
            [102, 16], abs=0.002
        )
    else:
        assert point == pytest.approx([0.228, -0.13333, 0.6], abs=6e-6)


def test_native_projection_never_substitutes_resized_intrinsics(
    franka_recording, record_franka_rgbd
):
    record_franka_rgbd(
        np.full((40, 40), 0.5),
        metadata={"rgb_size": [20, 20], "native_size": [40, 40]},
    )
    result = back_project(row=10, col=10, state=franka_recording)
    assert result.is_error and "native_intrinsic_K" in result.data["error"]
    assert "point_base" not in result.data
