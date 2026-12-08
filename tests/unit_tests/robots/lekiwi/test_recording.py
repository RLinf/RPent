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

"""Offline checks for timestamped stereo recording and PR #347 mapping handoff."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from components.tools.mapping.cli import init_template
from components.tools.mapping.prepare_stereo import prepare_stereo
from robots.lekiwi.recording import StereoRecording
from robots.lekiwi.stereo import StereoCalibration, camera_mount_transform

_ZED_VGA_CONF = """[LEFT_CAM_VGA]
fx = 264.0
fy = 264.5
cx = 336.0
cy = 188.0
k1 = -0.04
k2 = 0.01
p1 = 0.0005
p2 = -0.0005
k3 = 0.0

[RIGHT_CAM_VGA]
fx = 263.5
fy = 264.0
cx = 335.0
cy = 187.5
k1 = -0.035
k2 = 0.008
p1 = 0.0004
p2 = -0.0004
k3 = 0.0

[STEREO]
Baseline = 120.0
TY = 0.2
TZ = -0.1
RX_VGA = 0.004
CV_VGA = -0.003
RZ_VGA = 0.002
"""


def _record_pair(tmp_path: Path, monkeypatch) -> tuple[Path, Path, np.ndarray]:
    from robots.lekiwi import recording

    monkeypatch.setattr(recording.time, "time_ns", lambda: 1_700_000_000_000_000_000)
    monkeypatch.setattr(recording.time, "monotonic_ns", lambda: 10_000_000_000)
    monkeypatch.setattr(recording.time, "monotonic", lambda: 11.0)
    calibration = tmp_path / "zed.conf"
    calibration.write_text(_ZED_VGA_CONF, encoding="utf-8")
    image = np.zeros((376, 1344, 3), dtype=np.uint8)
    image[:, :672] = 31
    image[:, 672:] = 127

    def get_frame(*, timeout, max_age):
        capture.ending.set()
        return image

    camera = SimpleNamespace(
        camera_info=SimpleNamespace(resolution=(1344, 376)), get_frame=get_frame
    )
    capture = StereoRecording(
        camera,
        {
            "root": str(tmp_path / "recordings"),
            "calibration": str(calibration),
            "serial": "12345",
            "sample_fps": 5,
            "maximum_recording_seconds": 10,
        },
        "test",
    )
    capture.run()
    assert capture.state["phase"] == "recorded"
    assert capture.state["frames"] == 1
    return Path(capture.state["path"]), calibration, image


def test_recording_preserves_pair_pixels_and_exports_mapping_calibration(
    tmp_path, monkeypatch
):
    directory, calibration, image = _record_pair(tmp_path, monkeypatch)
    name = "1700000001.000000000.png"
    np.testing.assert_array_equal(
        cv2.imread(str(directory / "left" / name)), image[:, :672]
    )
    np.testing.assert_array_equal(
        cv2.imread(str(directory / "right" / name)), image[:, 672:]
    )
    metadata = json.loads((directory / "stereo.json").read_text(encoding="utf-8"))
    assert metadata["eye_size"] == [672, 376]
    assert metadata["timestamp_kind"] == "env_read_complete"
    assert (directory / metadata["calibration"]).read_text() == calibration.read_text()
    assert metadata["mapping_calibration"] == "stereo.yaml"
    exported = yaml.safe_load(
        (directory / metadata["mapping_calibration"]).read_text(encoding="utf-8")
    )
    assert exported["image_size"] == [672, 376]
    assert np.isclose(exported["T_m"][0], -0.12)


def test_recording_feeds_rpent_mapping_prepare_stereo_with_matching_mount(
    tmp_path, monkeypatch
):
    directory, calibration, _ = _record_pair(tmp_path, monkeypatch)
    prepared = tmp_path / "prepared"
    camera_pose = [0.12, 0.01, 0.11, 1.5, -2.0, 0.5]

    prepare_stereo(
        source=directory,
        output=prepared,
        calibration=directory / "stereo.yaml",
        camera_pose=camera_pose,
        timestamps_from_names=True,
    )

    assert (prepared / "pairs" / "1.0" / "im0.png").is_file()
    assert (prepared / "pairs" / "1.0" / "im1.png").is_file()
    assert (prepared / "camera.yaml").is_file()
    stereo_meta = json.loads((prepared / "stereo.json").read_text(encoding="utf-8"))
    assert stereo_meta["frames"] == ["1.0"]

    local_transform = [float(v) for v in stereo_meta["local_transform"].split()]
    np.testing.assert_allclose(local_transform[:3], camera_pose[:3])
    optical_to_body = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    mapping_rot = (
        Rotation.from_euler("xyz", local_transform[3:]).as_matrix() @ optical_to_body
    )
    cal = StereoCalibration(calibration, size=(672, 376))
    runtime_mount = camera_mount_transform(
        cal,
        geometry={
            "mount_xyz_m": camera_pose[:3],
            "mount_rpy_deg": camera_pose[3:],
        },
    )
    np.testing.assert_allclose(mapping_rot, runtime_mount[:3, :3], atol=1e-5)

    rgbd = tmp_path / "rgbd"
    (rgbd / "rgb").mkdir(parents=True)
    (rgbd / "depth").mkdir(parents=True)
    ini_path = tmp_path / "map-output" / "rtabmap.ini"
    init_template(
        kind="rtabmap",
        output=ini_path,
        rgbd=rgbd,
        prepared=prepared,
    )
    ini_text = ini_path.read_text(encoding="utf-8")
    assert f"localTransform={stereo_meta['local_transform']}" in ini_text
