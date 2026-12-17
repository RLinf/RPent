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

"""Offline tests for the optional SO-101 wrist-camera calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from robots.so101 import calibration
from robots.so101.calibration import (
    WristCalibration,
    collection_poses,
    load_calibration,
    locate_pixel,
    solve_calibration,
    write_calibration,
)
from robots.so101.contracts import robot_state
from robots.so101.kinematics import SO101Kinematics
from robots.so101.runtime_config import get_wrist_calibration_path
from robots.so101.tools import OVERVIEW_JOINTS_RAD
from rpent.session import EnvState

IMAGE_SIZE = (640, 480)
CAMERA_MATRIX = np.array([[520.0, 0.0, 318.0], [0.0, 520.0, 242.0], [0.0, 0.0, 1.0]])
DISTORTION = np.array([-0.08, 0.03, 0.0005, -0.0004, 0.0])


def _rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _true_gripper_from_camera() -> np.ndarray:
    """A camera on the gripper, looking out along the fingers like the wrist cam."""
    transform = np.eye(4)
    # The fingers extend along gripper -z (see test_hand_vector below). The
    # optical axis (+z) follows them, and image "up" (-y) points forward along
    # the arm, which is gripper -x at the overview pose. Small extra rotations
    # model a camera that is not mounted perfectly square.
    looking_along_fingers = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )
    # A tilt about the camera x axis points it about 25 deg further down than
    # the fingers, like the real mount, so it sees the table under the jaws.
    transform[:3, :3] = (
        looking_along_fingers @ _rotation("x", -0.45) @ _rotation("y", -0.04)
    )
    transform[:3, 3] = [0.03, 0.0, -0.04]
    return transform


def _calibration(table_height_m: float = 0.0) -> WristCalibration:
    return WristCalibration(
        path=Path("synthetic.yaml"),
        image_size=IMAGE_SIZE,
        camera_matrix=CAMERA_MATRIX,
        distortion=DISTORTION,
        gripper_from_camera=_true_gripper_from_camera(),
        table_height_m=table_height_m,
        residuals={},
    )


def test_hand_vector_points_along_gripper_minus_z():
    """Guard the camera model above: the fingers extend along gripper -z."""
    kinematics = SO101Kinematics()
    tip = kinematics.forward(OVERVIEW_JOINTS_RAD)["position"]
    gripper = kinematics.gripper_pose(OVERVIEW_JOINTS_RAD)
    hand = gripper[:3, :3].T @ (tip - gripper[:3, 3])
    assert hand[2] < -0.09 and abs(hand[0]) < 0.02 and abs(hand[1]) < 0.02


def test_a_table_point_round_trips_through_its_pixel():
    kinematics = SO101Kinematics()
    camera = _calibration()
    joints = np.asarray(OVERVIEW_JOINTS_RAD)
    for target in ([0.30, 0.05, 0.0], [0.26, -0.06, 0.0], [0.33, 0.0, 0.0]):
        pixel = camera.project(target, joints, kinematics)
        assert pixel is not None
        hit = camera.table_point(tuple(pixel), joints, kinematics)
        np.testing.assert_allclose(hit["point"], target, atol=1e-6)


def test_a_raised_table_plane_moves_the_point_along_the_ray():
    kinematics = SO101Kinematics()
    joints = np.asarray(OVERVIEW_JOINTS_RAD)
    flat, raised = _calibration(0.0), _calibration(0.02)
    pixel = flat.project([0.30, 0.0, 0.0], joints, kinematics)

    low = flat.table_point(tuple(pixel), joints, kinematics)["point"]
    high = raised.table_point(tuple(pixel), joints, kinematics)["point"]

    assert high[2] == pytest.approx(0.02)
    # A higher plane meets the same ray closer to the camera.
    assert np.linalg.norm(high[:2]) < np.linalg.norm(low[:2])


@pytest.mark.parametrize(
    ("pixel", "message"),
    [((700.0, 100.0), "outside"), ((320.0, 0.0), "below the horizon")],
)
def test_unreliable_pixels_are_refused(pixel, message):
    kinematics = SO101Kinematics()
    joints = np.asarray(OVERVIEW_JOINTS_RAD)
    # Tilt the view up so the top row looks at the horizon.
    joints[3] -= 0.9
    with pytest.raises(ValueError, match=message):
        _calibration().table_point(pixel, joints, kinematics)


def _synthetic_views(
    board_origin: np.ndarray, *, jitter_m: float = 0.0, seed: int = 0
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Project a fixed chessboard into the views collection would take."""
    import cv2

    kinematics = SO101Kinematics()
    board = calibration.board_points(7, 5, 0.02)
    base_from_board = np.eye(4)
    base_from_board[:3, :3] = _rotation("z", 0.2)
    base_from_board[:3, 3] = board_origin
    truth = _true_gripper_from_camera()
    rng = np.random.default_rng(seed)
    joints_out, corners_out = [], []
    for joints in collection_poses(OVERVIEW_JOINTS_RAD, kinematics):
        board_pose = base_from_board.copy()
        board_pose[:3, 3] += rng.normal(0.0, jitter_m, 3) * [1, 1, 0]
        camera_from_board = (
            np.linalg.inv(kinematics.gripper_pose(joints) @ truth) @ board_pose
        )
        rvec, _ = cv2.Rodrigues(camera_from_board[:3, :3])
        pixels, _ = cv2.projectPoints(
            board, rvec, camera_from_board[:3, 3], CAMERA_MATRIX, DISTORTION
        )
        pixels = pixels.reshape(-1, 2)
        assert np.all(pixels >= 0) and np.all(pixels < IMAGE_SIZE), (
            "every synthetic view must see the whole board"
        )
        joints_out.append(joints)
        corners_out.append(pixels + rng.normal(0.0, 0.15, pixels.shape))
    return joints_out, corners_out, board


def test_solve_recovers_the_camera_and_locates_table_points():
    board_origin = np.array([0.27, 0.0, 0.003])
    joints, corners, board = _synthetic_views(board_origin)

    result = solve_calibration(joints, corners, image_size=IMAGE_SIZE, board=board)

    truth = _true_gripper_from_camera()
    np.testing.assert_allclose(
        result["gripper_from_camera"][:3, 3], truth[:3, 3], atol=2e-3
    )
    angle = math.degrees(
        math.acos(
            np.clip(
                (np.trace(truth[:3, :3].T @ result["gripper_from_camera"][:3, :3]) - 1)
                / 2,
                -1,
                1,
            )
        )
    )
    assert angle < 0.5
    assert result["residuals"]["board_height_m"] == pytest.approx(0.003, abs=2e-3)
    assert result["residuals"]["reprojection_px"] < 0.5

    solved = WristCalibration(
        path=Path("solved.yaml"),
        image_size=IMAGE_SIZE,
        camera_matrix=result["camera_matrix"],
        distortion=result["distortion"],
        gripper_from_camera=result["gripper_from_camera"],
        table_height_m=0.0,
        residuals=result["residuals"],
    )
    kinematics = SO101Kinematics()
    view = np.asarray(OVERVIEW_JOINTS_RAD)
    target = [0.29, 0.04, 0.0]
    pixel = _calibration().project(target, view, kinematics)
    located = solved.table_point(tuple(pixel), view, kinematics)["point"]
    assert np.linalg.norm(located[:2] - target[:2]) < 0.005


def test_solve_refuses_views_of_a_board_that_moved():
    joints, corners, board = _synthetic_views(
        np.array([0.27, 0.0, 0.003]), jitter_m=0.02, seed=3
    )
    with pytest.raises(ValueError, match="disagree about where the board is"):
        solve_calibration(joints, corners, image_size=IMAGE_SIZE, board=board)


def test_solve_needs_enough_views():
    joints, corners, board = _synthetic_views(np.array([0.27, 0.0, 0.003]))
    with pytest.raises(ValueError, match="at least"):
        solve_calibration(joints[:3], corners[:3], image_size=IMAGE_SIZE, board=board)


def test_collection_keeps_the_fingers_off_the_table():
    kinematics = SO101Kinematics()
    poses = collection_poses(OVERVIEW_JOINTS_RAD, kinematics)
    assert len(poses) >= calibration.MIN_SOLVE_SAMPLES
    for pose in poses:
        assert kinematics.forward(pose)["position"][2] >= (
            calibration.MIN_COLLECTION_TIP_HEIGHT_M
        )
    # A start low over the table leaves no pose that would sweep the board.
    low = np.asarray(OVERVIEW_JOINTS_RAD).copy()
    low[1] += 0.6
    assert all(
        kinematics.forward(pose)["position"][2]
        >= calibration.MIN_COLLECTION_TIP_HEIGHT_M
        for pose in collection_poses(low, kinematics)
    )


def _write(tmp_path: Path, **overrides) -> Path:
    values = {
        "image_size": IMAGE_SIZE,
        "camera_matrix": CAMERA_MATRIX,
        "distortion": DISTORTION,
        "gripper_from_camera": _true_gripper_from_camera(),
        "table_height_m": 0.001,
        "residuals": {"reprojection_px": 0.3},
    }
    values.update(overrides)
    return write_calibration(tmp_path / "wrist.yaml", **values)


def test_a_written_calibration_loads_back(tmp_path: Path):
    loaded = load_calibration(_write(tmp_path))
    assert loaded.image_size == IMAGE_SIZE
    np.testing.assert_allclose(loaded.camera_matrix, CAMERA_MATRIX)
    np.testing.assert_allclose(
        loaded.gripper_from_camera, _true_gripper_from_camera(), atol=1e-6
    )
    assert loaded.table_height_m == pytest.approx(0.001)


def test_writing_never_overwrites_a_calibration(tmp_path: Path):
    _write(tmp_path)
    with pytest.raises(FileExistsError):
        _write(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("version", 2, "version"),
        ("image_size", [640], "image_size"),
        ("camera_matrix", [[1, 0], [0, 1]], "camera_matrix"),
        ("distortion", [0.1, 0.2, 0.3], "distortion"),
        ("gripper_from_camera", np.diag([1.0, 1.0, -1.0, 1.0]).tolist(), "rigid"),
        ("table_height_m", 0.5, "table_height_m"),
    ],
)
def test_malformed_calibration_is_rejected(tmp_path: Path, field, value, message):
    path = _write(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw[field] = value
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=message):
        load_calibration(path)


def test_missing_calibration_file_is_reported(tmp_path: Path):
    with pytest.raises(ValueError, match="not found"):
        load_calibration(tmp_path / "absent.yaml")


def test_calibration_path_is_optional_and_relative_to_the_config(write_robot_config):
    assert get_wrist_calibration_path(write_robot_config()) is None
    path = write_robot_config(
        lambda c: c.update(perception={"wrist_calibration": "wrist.yaml"})
    )
    assert get_wrist_calibration_path(path) == path.resolve().parent / "wrist.yaml"


def test_misspelled_perception_key_is_rejected(fake_rlinf_so101, write_robot_config):
    from robots.so101.runtime_config import load_runtime_config

    path = write_robot_config(
        lambda c: c.update(perception={"wrist_calib": "wrist.yaml"})
    )
    with pytest.raises(ValueError, match="wrist_calib"):
        load_runtime_config(path, task_description="pick")


def _recorded_state(tmp_path: Path, joints, image_size=IMAGE_SIZE) -> EnvState:
    state = EnvState(tmp_path / "state")
    state.reset()
    with state.record_step(
        state=robot_state([*joints, 0.5]), command=None, result=None, elapsed_s=None
    ) as step:
        state.save(
            "wrist_raw.png",
            np.zeros((image_size[1], image_size[0], 3), np.uint8),
            step=step,
        )
    return state


def test_locate_pixel_reports_the_table_point_and_headings(tmp_path: Path):
    kinematics = SO101Kinematics()
    joints = np.asarray(OVERVIEW_JOINTS_RAD)
    camera = _calibration()
    target = np.array([0.30, 0.06, 0.0])
    pixel = camera.project(target, joints, kinematics)
    state = _recorded_state(tmp_path, joints)

    result = locate_pixel(
        float(pixel[0]),
        float(pixel[1]),
        state=state,
        calibration=camera,
        kinematics=kinematics,
    )

    data = result.data
    np.testing.assert_allclose(data["table_point_m"], target, atol=1e-3)
    # aim_pan to the reported heading puts the point in the arm's plane.
    aimed = joints.copy()
    aimed[0] = data["aim_pan_rad"]
    tip = kinematics.forward(aimed)["position"]
    axis = kinematics._chain[0].origin
    heading, offset = tip[:2] - axis[:2], target[:2] - axis[:2]
    assert abs(heading[0] * offset[1] - heading[1] * offset[0]) < 1e-4
    assert data["approach"]["reach_m"] == pytest.approx(
        float(np.linalg.norm(target[:2])), abs=1e-3
    )
    # The gripper-frame offset matches what move_delta would need.
    tip_now = kinematics.forward(joints)
    yaw = tip_now["yaw"]
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    dx, dy, dz = data["gripper_offset_m"]
    np.testing.assert_allclose(
        tip_now["position"] + dx * forward + dy * left + [0, 0, dz], target, atol=1e-3
    )
    assert len(result.images) == 1 and result.images[0][:4] == b"\x89PNG"


def test_locate_pixel_refuses_an_image_of_another_resolution(tmp_path: Path):
    state = _recorded_state(tmp_path, OVERVIEW_JOINTS_RAD, image_size=(320, 240))
    with pytest.raises(ValueError, match="recalibrate"):
        locate_pixel(
            100.0,
            100.0,
            state=state,
            calibration=_calibration(),
            kinematics=SO101Kinematics(),
        )


class _ToolkitEnv:
    def get_observation(self):
        return {
            "states": np.zeros(6, np.float32),
            "main_images": np.zeros((8, 8, 3), np.uint8),
            "task_descriptions": "pick",
        }

    def get_raw_frames(self):
        return {"wrist_1": np.zeros((8, 8, 3), np.uint8)}


def _toolkit_tool_names(tmp_path: Path, wrist_calibration) -> set[str]:
    from robots.so101.toolkit import SO101Toolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager

    toolkit = SO101Toolkit(
        runtime_kwargs={
            "env": _ToolkitEnv(),
            "model": None,
            "vla_instruction": "pick",
        },
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(root=tmp_path / "memory"),
        state_output_dir=tmp_path / "state",
        wrist_calibration=wrist_calibration,
    )
    try:
        return {tool.name for tool in toolkit.list_tools()}
    finally:
        toolkit.close()


def test_locate_pixel_is_offered_only_with_a_calibration(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path / "logs")
    assert "locate_pixel" not in _toolkit_tool_names(tmp_path / "plain", None)
    assert "locate_pixel" in _toolkit_tool_names(
        tmp_path / "calibrated", _calibration()
    )


def _ideal_grid(columns: int, rows: int, square_m: float) -> np.ndarray:
    return np.array(
        [[c * square_m, r * square_m, 0.0] for r in range(rows) for c in range(columns)]
    )


def test_measure_points_accepts_a_perfect_grid():
    grid = _ideal_grid(7, 5, 0.015)
    result = calibration.measure_points(grid, columns=7, rows=5, square_m=0.015)
    assert result["measured_square_mm"] == pytest.approx(15.0)
    assert abs(result["scale_error_pct"]) < 1e-6
    assert result["row_straightness_mm"] == pytest.approx(0.0, abs=1e-9)
    assert result["grid_angle_deg"] == pytest.approx(0.0, abs=1e-6)


def test_measure_points_reports_a_scale_error():
    grid = _ideal_grid(7, 5, 0.015) * 1.05
    result = calibration.measure_points(grid, columns=7, rows=5, square_m=0.015)
    assert result["scale_error_pct"] == pytest.approx(5.0, abs=0.01)
    assert result["measured_square_mm"] == pytest.approx(15.75, abs=0.01)


def test_measure_points_reports_a_bent_grid():
    grid = _ideal_grid(7, 5, 0.015)
    grid.reshape(5, 7, 3)[3, 3, 1] += 0.004  # bow one row's middle by 4 mm
    result = calibration.measure_points(grid, columns=7, rows=5, square_m=0.015)
    assert result["row_straightness_mm"] > 3.0


def test_measure_calibration_uses_the_calibrated_pixels():
    kinematics = SO101Kinematics()
    joints = np.asarray(OVERVIEW_JOINTS_RAD)
    camera = _calibration()
    grid = _ideal_grid(7, 5, 0.015)
    # Place the ideal grid where the camera can see it and project it.
    origin = np.array([0.28, -0.03, 0.0])
    pixels = np.array(
        [camera.project(origin + point, joints, kinematics) for point in grid]
    )
    located = np.array(
        [
            camera.table_point(tuple(pixel), joints, kinematics)["point"]
            for pixel in pixels
        ]
    )
    result = calibration.measure_points(located, columns=7, rows=5, square_m=0.015)
    assert result["scale_error_pct"] == pytest.approx(0.0, abs=0.5)
    assert result["row_straightness_mm"] < 1.0


def test_verify_rejects_a_samples_directory_without_an_env_endpoint():
    with pytest.raises(SystemExit) as exc_info:
        calibration.main(
            [
                "--verify",
                "--samples-dir",
                "saved-views",
                "--board-columns",
                "7",
                "--board-rows",
                "5",
                "--square-m",
                "0.02",
            ]
        )

    assert exc_info.value.code == 2
