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


"""Check stereo preparation, timestamps and metric RGB-D conversion."""

import json
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from components.tools.mapping import refine_depth
from components.tools.mapping.cli import init_template
from components.tools.mapping.cli import main as mapping_cli_main
from components.tools.mapping.prepare_stereo import prepare_stereo, stereo_frames
from components.tools.mapping.raft_to_rgbd import convert_depth

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "input with spaces"
    for side, value in (("left", 60), ("right", 180)):
        (source / side).mkdir(parents=True)
        for index in range(3):
            image = np.full((48, 64, 3), value + index, dtype=np.uint8)
            assert cv2.imwrite(str(source / side / f"{index:06d}.png"), image)
    raw = {
        "image_size": [64, 48],
        "left": {"K": [50, 0, 32, 0, 50, 24, 0, 0, 1], "D": [0] * 5},
        "right": {"K": [50, 0, 32, 0, 50, 24, 0, 0, 1], "D": [0] * 5},
        "R": np.eye(3).ravel().tolist(),
        "T_m": [-0.12, 0, 0],
    }
    calibration = tmp_path / "stereo.yaml"
    calibration.write_text(yaml.safe_dump(raw))
    return source, calibration


@pytest.mark.parametrize(
    "ordered_stems",
    [("1", "2", "9", "10"), ("10", "2", "frame10", "frame2")],
    ids=["numeric", "mixed-lexical"],
)
def test_stereo_frames_fps_order_and_timing(tmp_path, ordered_stems):
    for side, offset in (("left", 0), ("right", 100)):
        (tmp_path / side).mkdir()
        for index in reversed(range(len(ordered_stems))):
            path = tmp_path / side / f"{ordered_stems[index]}.png"
            image = np.full((2, 2, 3), offset + index, dtype=np.uint8)
            assert cv2.imwrite(str(path), image)

    frames = stereo_frames(tmp_path, fps=5)
    assert [(t, left[0, 0, 0], right[0, 0, 0]) for t, left, right in frames] == [
        (i * 200_000_000, i, 100 + i) for i in range(len(ordered_stems))
    ]


def test_home_relative_paths_and_output_guards(dataset, tmp_path, monkeypatch):
    source, calibration = dataset
    monkeypatch.chdir(tmp_path)
    root = Path("~") / os.path.relpath(tmp_path, Path.home())
    prepared = root / "prepared"
    options = {
        "source": root / source.name,
        "calibration": root / calibration.name,
        "camera_pose": [0, 0, 0.5, 0, 0, 0],
        "fps": 5,
    }
    with pytest.raises(ValueError, match="outside"):
        prepare_stereo(**options, output=source / "nested")
    prepare_stereo(**options, output=prepared)
    meta = json.loads((tmp_path / "prepared/stereo.json").read_text())
    flows = tmp_path / "flows"
    flows.mkdir()
    for name in meta["frames"]:
        np.save(flows / f"{name}.npy", np.full((48, 64), -4, np.float32))
    with pytest.raises(ValueError, match="outside"):
        convert_depth(
            source=prepared,
            flow_dir=root / "flows",
            output=tmp_path / "prepared/nested",
        )
    convert_depth(source=prepared, flow_dir=root / "flows", output=root / "rgbd")
    assert (tmp_path / "rgbd/depth/1.0.png").is_file()


def test_prepare_and_convert_official_flow(dataset, tmp_path):
    source, calibration = dataset
    for side in ("left", "right"):
        for index, stamp in enumerate(("0.2", "0", "0.12")):
            (source / side / f"{index:06d}.png").rename(source / side / f"{stamp}.png")
    prepared, flows, output = (
        tmp_path / name for name in ("prepared", "flows", "rgbd")
    )
    prepare_stereo(
        source=source,
        output=prepared,
        calibration=calibration,
        camera_pose=[0, 0, 0.5, 0, 0, 0],
        timestamps_from_names=True,
    )
    meta = json.loads((prepared / "stereo.json").read_text())
    assert meta["frames"] == ["1.0", "1.12", "1.2"]
    assert np.fromstring(meta["local_transform"], sep=" ") == pytest.approx(
        [0, 0, 0.5, 0, 0, 0]
    )
    flows.mkdir()
    for name in meta["frames"]:
        # Official RAFT flow is negative disparity: 50 px * 0.12 m / 4 px = 1.5 m.
        flow = np.full((48, 64), -4, np.float32)
        flow[0, :5] = [0, 4, float("nan"), float("inf"), -0.01]
        np.save(flows / f"{name}.npy", flow)
    convert_depth(source=prepared, flow_dir=flows, output=output)
    for side in ("rgb", "depth"):
        assert {p.name for p in (output / side).iterdir()} == {
            "1.00.png",
            "1.12.png",
            "1.20.png",
        }
    depth = cv2.imread(str(output / "depth/1.00.png"), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16
    assert depth[0, :5].tolist() == [0, 0, 0, 0, 0]
    assert np.all(depth[1:] == 1500)
    assert (prepared / "camera.yaml").read_bytes() == (
        output / "camera.yaml"
    ).read_bytes()


@pytest.mark.parametrize("baseline_tilt", [0, 5])
def test_persisted_mounting_pose(dataset, tmp_path, baseline_tilt):
    source, calibration = dataset
    raw = yaml.safe_load(calibration.read_text())
    tilt = np.deg2rad(baseline_tilt)
    # Parallel cameras with a tilted baseline require an image-plane rotation.
    raw["T_m"] = [-0.12 * np.cos(tilt), -0.12 * np.sin(tilt), 0]
    raw["T_m"] = [float(value) for value in raw["T_m"]]
    calibration.write_text(yaml.safe_dump(raw))
    prepared = tmp_path / "prepared"
    prepare_stereo(
        source=source,
        output=prepared,
        calibration=calibration,
        camera_pose=[0.2, -0.1, 0.5, 20, -10, 30],
        fps=5,
    )
    meta = json.loads((prepared / "stereo.json").read_text())
    pose = np.fromstring(meta["local_transform"], sep=" ")
    assert pose[:3] == pytest.approx([0.2, -0.1, 0.5])
    # Rectification rotates about the viewing axis: mechanical roll changes,
    # while pitch, yaw and the optical center remain fixed.
    assert pose[3:] == pytest.approx(np.deg2rad([20 + baseline_tilt, -10, 30]))


def test_video_frame_count_metadata_mismatch(dataset, tmp_path, caplog, monkeypatch):
    _, calibration = dataset
    video_path = tmp_path / "sbs.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (128, 48)
    )
    assert writer.isOpened()
    for index in range(3):
        left = np.full((48, 64, 3), 40 + index * 20, dtype=np.uint8)
        right = np.full((48, 64, 3), 160 + index * 20, dtype=np.uint8)
        writer.write(np.hstack([left, right]))
    writer.release()

    real_capture = cv2.VideoCapture

    class _OverreportingCapture:
        def __init__(self, path: str) -> None:
            self._inner = real_capture(path)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 30.0
            return self._inner.get(prop)

        def read(self):
            return self._inner.read()

        def release(self) -> None:
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", _OverreportingCapture)
    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    prepared = tmp_path / "prepared_video"
    with caplog.at_level(logging.WARNING, logger="rpent"):
        prepare_stereo(
            source=video_path,
            output=prepared,
            calibration=calibration,
            camera_pose=[0, 0, 0.5, 0, 0, 0],
        )
    meta = json.loads((prepared / "stereo.json").read_text())
    assert len(meta["frames"]) == 3
    assert (prepared / "camera.yaml").is_file()
    assert any("reported 30" in r.getMessage() for r in caplog.records)


def test_prerectified_stereo_preserves_intrinsics_and_upstream_rotation(tmp_path):
    source = tmp_path / "rectified"
    pattern = np.zeros((48, 64, 3), dtype=np.uint8)
    pattern[::2, ::2] = 255
    for side in ("left", "right"):
        (source / side).mkdir(parents=True)
        assert cv2.imwrite(str(source / side / "000000.png"), pattern)

    tilt = np.deg2rad(5.0)
    r_rect = [
        float(np.cos(tilt)),
        float(np.sin(tilt)),
        0.0,
        float(-np.sin(tilt)),
        float(np.cos(tilt)),
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    raw = {
        "image_size": [64, 48],
        "left": {"K": [60, 0, 32, 0, 50, 24, 0, 0, 1], "D": [0] * 5},
        "right": {"K": [60, 0, 32, 0, 50, 24, 0, 0, 1], "D": [0] * 5},
        "R": np.eye(3).ravel().tolist(),
        "R_rect": r_rect,
        "T_m": [-0.12, 0, 0],
    }
    calibration = tmp_path / "stereo.yaml"
    calibration.write_text(yaml.safe_dump(raw))

    prepared = tmp_path / "prepared"
    prepare_stereo(
        source=source,
        output=prepared,
        calibration=calibration,
        camera_pose=[0.2, -0.1, 0.5, 20, -10, 30],
        fps=5,
    )
    camera_text = (prepared / "camera.yaml").read_text()
    camera = yaml.safe_load(camera_text.split("---\n", 1)[1])
    assert camera["camera_matrix"]["data"] == pytest.approx(
        [60, 0, 32, 0, 50, 24, 0, 0, 1]
    )
    saved = cv2.imread(str(prepared / "pairs/1.0/im0.png"), cv2.IMREAD_COLOR)
    assert np.array_equal(saved, pattern)

    meta = json.loads((prepared / "stereo.json").read_text())
    pose = np.fromstring(meta["local_transform"], sep=" ")
    assert pose[:3] == pytest.approx([0.2, -0.1, 0.5])
    assert pose[3:] == pytest.approx(np.deg2rad([25, -10, 30]))


def test_init_template_and_cli_populate_rtabmap_ini(dataset, tmp_path):
    source, calibration = dataset
    stereo_out = tmp_path / "stereo_copy.yaml"
    assert (
        mapping_cli_main(
            ["init-template", "--kind", "stereo", "--output", str(stereo_out)]
        )
        == 0
    )
    assert "image_size:" in stereo_out.read_text()

    prepared = tmp_path / "prepared"
    assert (
        mapping_cli_main(
            [
                "prepare-stereo",
                "--input",
                str(source),
                "--calibration",
                str(calibration),
                "--camera-pose",
                "0.1",
                "0.2",
                "0.5",
                "15",
                "-10",
                "30",
                "--fps",
                "5",
                "--output",
                str(prepared),
            ]
        )
        == 0
    )
    meta = json.loads((prepared / "stereo.json").read_text())

    rgbd = tmp_path / "rgbd"
    ini_path = tmp_path / "new-map" / "rtabmap.ini"
    assert (
        mapping_cli_main(
            [
                "init-template",
                "--kind",
                "rtabmap",
                "--rgbd",
                str(rgbd),
                "--prepared",
                str(prepared),
                "--output",
                str(ini_path),
            ]
        )
        == 0
    )
    ini_text = ini_path.read_text()
    assert f"Rtabmap\\WorkingDirectory={ini_path.parent.resolve()}" in ini_text
    assert f"calibrationName={rgbd.resolve() / 'camera.yaml'}" in ini_text
    assert f"RGBDImages\\path_rgb={rgbd.resolve() / 'rgb'}" in ini_text
    assert f"RGBDImages\\path_depth={rgbd.resolve() / 'depth'}" in ini_text
    assert f"localTransform={meta['local_transform']}" in ini_text

    direct = tmp_path / "direct.ini"
    assert (
        mapping_cli_main(
            [
                "init-template",
                "--kind",
                "rtabmap",
                "--output",
                str(direct),
                "--camera-pose",
                "0.1",
                "0.2",
                "0.5",
                "15",
                "-10",
                "30",
            ]
        )
        == 0
    )
    pose = direct.read_text().split("localTransform=")[1].splitlines()[0]
    assert np.fromstring(pose, sep=" ") == pytest.approx(
        [0.1, 0.2, 0.5, *np.deg2rad([15, -10, 30])]
    )
    assert np.fromstring(pose, sep=" ") == pytest.approx(
        np.fromstring(meta["local_transform"], sep=" ")
    )

    with pytest.raises(FileExistsError):
        init_template(kind="stereo", output=stereo_out)


@pytest.mark.parametrize("content", ["image_size: [", "image_size: null"])
def test_stereo_calibration_cli_names_invalid_file(
    dataset, tmp_path, monkeypatch, caplog, content
):
    source, calibration = dataset
    calibration.write_text(content)
    output = tmp_path / "prepared"
    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    assert (
        mapping_cli_main(
            [
                "prepare-stereo",
                "--input",
                str(source),
                "--calibration",
                str(calibration),
                "--camera-pose",
                "0",
                "0",
                "0",
                "0",
                "0",
                "0",
                "--fps",
                "5",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert str(calibration) in caplog.text
    assert not output.exists()


@pytest.mark.parametrize(
    "data", ["{", '{"frames": [[]], "image_size": [64, 48], "fx_baseline": 6}']
)
def test_conversion_names_invalid_metadata(tmp_path, data):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "stereo.json").write_text(data)
    output = tmp_path / "rgbd"
    with pytest.raises(ValueError, match="stereo.json"):
        convert_depth(source=prepared, flow_dir=tmp_path / "flows", output=output)
    assert not output.exists()


def test_missing_calibration_fields_raise_value_error(dataset, tmp_path):
    source, calibration = dataset
    calibration.write_text(yaml.safe_dump({"image_size": [64, 48]}))
    with pytest.raises(ValueError, match="Invalid stereo calibration fields"):
        prepare_stereo(
            source=source,
            output=tmp_path / "prepared",
            calibration=calibration,
            camera_pose=[0, 0, 0.5, 0, 0, 0],
            fps=5,
        )


@pytest.fixture
def rgbd(tmp_path):
    source = tmp_path / "input rgbd"
    for side in ("rgb", "depth"):
        (source / side).mkdir(parents=True)
    (source / "camera.yaml").write_text(
        "%YAML:1.0\n---\nimage_width: 4\nimage_height: 2\n"
        "camera_matrix: !!opencv-matrix\n  rows: 3\n  cols: 3\n"
        "  data: [3, 0, 2, 0, 4, 1, 0, 0, 1]\n"
    )
    for index in (1, 2):
        name = f"{index}.00.png"
        bgr = np.full((2, 4, 3), [0, 127, 255], dtype=np.uint8)
        if index == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        depth = np.full((2, 4), index * 1000, dtype=np.uint16)
        depth[0, 0] = 0
        assert cv2.imwrite(str(source / "rgb" / name), bgr)
        assert cv2.imwrite(str(source / "depth" / name), depth)
    return source


@pytest.mark.parametrize("model", [None, "local/model.pt"])
def test_refine_depth_cli_preserves_rgbd_alignment(rgbd, tmp_path, monkeypatch, model):
    output = tmp_path / "refined"
    models = []

    def infer(rgb, meters):
        assert rgb.dtype == meters.dtype == np.float32
        assert rgb.shape == (2, 4, 3)
        np.testing.assert_allclose(rgb[0, 0], [1, 127 / 255, 0])
        assert meters[0, 0] == 0
        result = meters + 0.1236
        result[0] = [np.nan, np.inf, -1, 66]
        return result

    def load(model, intrinsics):
        models.append(model)
        np.testing.assert_allclose(intrinsics, [[0.75, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])
        return infer

    monkeypatch.setattr(refine_depth, "_load_refiner", load)
    args = ["refine-depth", "--input", str(rgbd), "--output", str(output)]
    if model:
        args.extend(["--model", model])
    assert mapping_cli_main(args) == 0
    assert models == [model or "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"]
    assert (output / "camera.yaml").read_bytes() == (rgbd / "camera.yaml").read_bytes()
    for index in (1, 2):
        name = f"{index}.00.png"
        assert (output / "rgb" / name).read_bytes() == (
            rgbd / "rgb" / name
        ).read_bytes()
        depth = cv2.imread(str(output / "depth" / name), cv2.IMREAD_UNCHANGED)
        assert depth.dtype == np.uint16
        assert depth.tolist() == [[0] * 4, [index * 1000 + 124] * 4]


def test_refine_depth_cli_reports_missing_model_dependency(
    rgbd, tmp_path, monkeypatch, caplog
):
    output = tmp_path / "refined"

    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    for name in ("torch", "xformers.ops"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "mdm", None)
    monkeypatch.delitem(sys.modules, "mdm.model.v2", raising=False)
    args = ["refine-depth", "--input", str(rgbd), "--output", str(output)]
    assert mapping_cli_main([*args, "--model", "local/model.pt"]) == 1
    assert "install --tool mapping_lingbot" in caplog.text
    assert not output.exists()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ("unpaired", "matching"),
        ("depth_type", "uint16 depth"),
        ("rgb_size", "uint8 RGB"),
        ("camera", "camera.yaml"),
    ],
)
def test_refine_depth_rejects_bad_inputs(rgbd, tmp_path, error, reason):
    output = tmp_path / "refined"
    if error == "unpaired":
        (rgbd / "depth/1.00.png").unlink()
    elif error == "depth_type":
        assert cv2.imwrite(str(rgbd / "depth/1.00.png"), np.zeros((2, 4), np.uint8))
    elif error == "rgb_size":
        assert cv2.imwrite(str(rgbd / "rgb/1.00.png"), np.zeros((4, 2, 3), np.uint8))
    else:
        (rgbd / "camera.yaml").write_text("image_width: 4")
    with pytest.raises(ValueError, match=reason):
        refine_depth.refine_depth(source=rgbd, output=output, model="model.pt")
    assert not output.exists()


@pytest.mark.parametrize("invalid", [np.zeros((2, 4)), np.ones((4, 2))])
def test_refine_depth_discards_partial_output(rgbd, tmp_path, monkeypatch, invalid):
    output = tmp_path / "refined"

    def infer(rgb, depth):
        return depth if depth[1, 0] == 1 else invalid

    monkeypatch.setattr(refine_depth, "_load_refiner", lambda model, intrinsics: infer)
    with pytest.raises(ValueError, match=r"2\.00\.png"):
        refine_depth.refine_depth(source=rgbd, output=output, model="model.pt")
    assert list(tmp_path.iterdir()) == [rgbd]


def test_refine_depth_protects_existing_data(rgbd, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        refine_depth.refine_depth(source=rgbd, output=output, model="model.pt")
    with pytest.raises(ValueError, match="outside"):
        refine_depth.refine_depth(source=rgbd, output=rgbd / "new", model="model.pt")
