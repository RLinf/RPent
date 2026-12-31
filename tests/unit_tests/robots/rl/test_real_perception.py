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

"""Offline surface estimation and hover previews on a raised circular rim."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robots.rl.envs.real_arx import RealArxRLPrimitives, RealDualArxRLPrimitives
from robots.rl.envs.real_arx_config import ArxEvaluation
from robots.rl.geometry import Coordinates
from robots.rl.perception import CameraCapture
from robots.rl.real_robot.run_real_franka import build_toolkit_from_config


@pytest.fixture
def plate():
    # A two-pixel rim supplies just over 5% of the depth samples. Eroding one
    # pixel loses the 95th percentile, and MAD rejection removes the entire rim.
    row, col = np.indices((160, 160))
    radius = np.hypot(row - 80, col - 80)
    mask = radius <= 60
    rgb = np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255
    depth = np.where(mask, np.where(radius >= 58, 0.570, 0.595), 0.600)
    calibration = {
        "intrinsic_K": [[600, 0, 80], [0, 600, 80], [0, 0, 1]],
        "extrinsic_cam2world": [
            [1, 0, 0, 0.35],
            [0, -1, 0, 0],
            [0, 0, -1, 0.6],
            [0, 0, 0, 1],
        ],
    }
    return (rgb, depth, calibration), mask


@pytest.fixture(params=["left", "right", "dual"])
def arx(request, plate):
    frame, mask = plate
    dual = request.param == "dual"
    arm = "left" if dual else request.param
    active = ("left", "right") if dual else (arm,)
    camera = "overview" if dual else "third_person"
    settings = ArxEvaluation.load(
        Path(__file__).resolve().parents[4] / "robots/rl/configs/real_arx.example.yaml"
    )
    reading = {
        "state": {
            "tcp_xyz_m": [0.2, 0, 0.1],
            "tcp_quaternion_xyzw": [0, 0, 0, 1],
            "gripper_position_rad": 5,
        },
        "gripper_open_rad": 5,
        "control": {"token": "open"},
    }
    previews = []

    def preview(side, reading, *, xyz):
        previews.append(xyz[2])
        return {"status": "ik_rejected" if xyz[2] > 0.11 else "prepared"}

    env = SimpleNamespace(
        active=active,
        views=(camera,),
        coordinates=Coordinates(np.zeros(3), np.eye(3), table_height_m=0.0),
        perception=settings.perception,
        motion=settings.motion,
        allow_motion=True,
        parallel_jaw_symmetry=False,
        capture_with_poses=lambda: ({camera: frame}, dict.fromkeys(active, reading)),
        observe=lambda side: reading,
        opening=lambda reading, state: 1.0,
        tcp_pose=lambda side, pose, **kwargs: (pose[:3, 3], pose[:3, :3]),
        wrist_pose=lambda side, target, tool, **kwargs: {"xyz": target},
        preview_pose=preview,
    )
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    cls = RealDualArxRLPrimitives if dual else RealArxRLPrimitives
    robot = cls(
        env=env,
        check_cancelled=lambda: None,
        sam3_client=SimpleNamespace(segment=lambda *a, **kw: detection),
    )
    robot.record_observation()
    return robot, detection, previews, arm if dual else None


def test_arx_partial_plate_center(arx):
    robot, detection, _, _ = arx
    detection.mask[:, 91:] = False
    result = robot.segment(prompt="plate").data
    projected = robot.back_project(mask_id=result["mask_id"]).data
    for surface in (result, projected):
        assert surface.get("center_method") == "circular_rim"
        np.testing.assert_allclose(surface["world_xyz"], [0.35, 0, 0.005], atol=0.001)


def test_arx_hover_clears_plate_rim(arx):
    robot, _, previews, arm = arx
    surface = robot.segment(prompt="plate").data
    result = robot.move_to(arm=arm, xyz=[0.35, 0, 0.15], orientation_rpy=[np.pi, 0, 0])
    assert result.data["error"] == "ik_rejected"
    assert previews == pytest.approx([0.15, 0.10])
    assert surface["top_z_m"] == pytest.approx(0.030)


@pytest.mark.parametrize("mode", ["single", "dual"])
def test_franka_filters_depth_edges(mode, plate):
    (rgb, depth, calibration), mask = plate
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    cfg = {
        "mode": mode,
        "t_right_from_left": {"xyz": [0, 0.6, 0], "quat_xyzw": [0, 0, 0, 1]},
    }
    with closing(
        build_toolkit_from_config(cfg, task="offline", dry_run=True, sam3_client=sam)
    ) as tk:
        robot = tk._primitives
        camera = "overview" if mode == "dual" else "third_person"
        # The low rim survives MAD alone. The wide central spike survives erosion alone.
        depth[depth == 0.570] = 0.585
        depth[65:95, 65:95] = 0.550
        robot.latest_snapshot.cameras[camera] = CameraCapture(
            rgb, rgb, calibration=calibration, depth_m=depth
        )
        surface = robot.segment(prompt="plate", camera=camera).data
        assert surface["top_z_m"] == pytest.approx(0.005)
