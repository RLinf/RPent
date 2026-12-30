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

"""Recorded RGB-D fixtures with explicit single-arm calibration."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from robots.franka.flash.common import fingerprint
from robots.franka.runtime_config import set_robot_config_path
from rpent.session import EnvState


@pytest.fixture
def franka_recording(tmp_path: Path):
    calibration = {}
    for name in ("external", "wrist"):
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "parameters": {
                        "eye_on_hand": name == "wrist",
                        "robot_base_frame": "fr3_link0",
                        "robot_effector_frame": "fr3_EE",
                    },
                    "transformation": {
                        "x": 0,
                        "y": 0,
                        "z": 0,
                        "qx": 0,
                        "qy": 0,
                        "qz": 0,
                        "qw": 1,
                    },
                }
            )
        )
        calibration[name] = str(path)
    config = tmp_path / "robot.yaml"
    config.write_text(yaml.safe_dump({"perception": {"calibration": calibration}}))
    set_robot_config_path(config)
    state = EnvState(tmp_path / "run")
    state.save("recording_fingerprint.json", fingerprint(), step=None)
    try:
        yield state
    finally:
        set_robot_config_path(None)


@pytest.fixture
def record_franka_rgbd(franka_recording):
    def record(depth, *, metadata=None, pose=None, ee_pose=None, command=None):
        state = franka_recording
        h, w = depth.shape
        camera = {
            "intrinsic_K": [[100, 0, w // 2], [0, 100, h // 2], [0, 0, 1]],
            "depth_aligned_to_color": True,
            **(metadata or {}),
        }
        if "rgb_size" in camera:
            rgb_w, rgb_h = camera["rgb_size"]
        else:
            rgb_w, rgb_h = camera.setdefault("output_resolution", [w, h])
        meta = {
            "depth_unit": "m",
            "observation_camera_map": {"main": "wrist_cam", "extra_0": "external_cam"},
            "cameras": {"wrist_cam": camera, "external_cam": camera},
        }
        raw = {"tcp_pose": pose or [0, 0, 0, 0, 0, 0, 1]}
        if ee_pose is not None:
            raw["ee_pose"] = ee_pose
        with state.record_step(
            state={"raw_base_state": raw},
            command=command,
            result={"ok": True} if command else None,
        ) as step:
            for name in ("wrist", "camera"):
                state.save(
                    f"{name}.png",
                    np.zeros((rgb_h, rgb_w, 3), dtype=np.uint8),
                    step=step,
                )
                state.save(f"{name}_depth.npy", depth, step=step)
            state.save("camera_meta.json", meta, step=step)
        return step

    return record
