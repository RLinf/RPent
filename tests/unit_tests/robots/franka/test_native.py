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

"""Offline checks of the native controller and observation boundary."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.franka.native.backend import NativeBackend
from robots.franka.native.cartesian import ObserverStop, run_native
from robots.franka.native.manual import operate, read_home
from robots.franka.native.server import NativeFacade
from robots.franka.native.tool_frames import pen_calibration


class Gripper:
    def __init__(self):
        self.target = 0
        self.obj = 3
        self.calls = []

    def checked_status(self):
        return {
            "gGTO": 1,
            "gOBJ": self.obj,
            "position_echo": self.target,
            "position": self.target,
            "fault": 0,
        }

    def _goto(self, target, speed, force):
        self.target = target
        self.calls.append(target)


def backend():
    raw = SimpleNamespace(
        O_T_EE=SimpleNamespace(matrix=np.eye(4)),
        F_T_EE=SimpleNamespace(matrix=np.eye(4)),
        q=np.zeros(7),
        dq=np.zeros(7),
        robot_mode="idle",
    )
    arm = SimpleNamespace(
        _robot=SimpleNamespace(state=raw),
        _franky=SimpleNamespace(RobotMode=SimpleNamespace(Idle="idle")),
        check_motion_state=lambda _: None,
    )
    arm.move_ee_motion = lambda matrix, duration, *, holding=False: raw
    cam = SimpleNamespace(
        live_frames=lambda: {"main_images": [1], "extra_view_images": [2]}
    )
    return NativeBackend(
        arm,
        Gripper(),
        cam,
        {
            "grasp_tcp_flange_xyz_m": [0, 0, 0.15],
            "gripper_speed_register": 32,
            "gripper_force_register": 32,
        },
        {
            "ee_pose_limit_min": [-1] * 3 + [-3.15] * 3,
            "ee_pose_limit_max": [1] * 3 + [3.15] * 3,
        },
    )


def test_native_tcp_roundtrip_and_workspace():
    env = backend()
    raw = env.arm._robot.state
    raw.F_T_EE.matrix[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    raw.F_T_EE.matrix[:3, 3] = [0.02, 0.03, 0.04]
    raw.O_T_EE.matrix[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    env.config["pen_offset_tcp_m"] = [0.01, 0, 0.08]
    state = env.reset()["robot_state"]["raw_base_state"]
    assert state["motion_reference"] == "pen_tip"
    assert state["ee_pose"] != state["tcp_pose"]
    expected = raw.O_T_EE.matrix[:3, :3] @ (
        raw.F_T_EE.matrix[:3, :3].T
        @ (np.array([0, 0, 0.15]) - raw.F_T_EE.matrix[:3, 3])
        + [0.01, 0, 0.08]
    )
    np.testing.assert_allclose(state["tcp_pose"][:3], expected)
    commands = []

    def move(cmd, duration, *, holding=False):
        commands.append(cmd)
        raw.O_T_EE.matrix = cmd.copy()
        return raw

    env.arm.move_ee_motion = move
    env.rotate_delta([0, 0, 0.3])
    np.testing.assert_allclose(
        env.get_robot_state()["raw_base_state"]["tcp_pose"][:3], expected, atol=1e-10
    )
    env.move_delta([0.1, 0, 0])
    np.testing.assert_allclose(
        env.get_robot_state()["raw_base_state"]["tcp_pose"][:3],
        expected + [0.1, 0, 0],
        atol=1e-10,
    )
    with pytest.raises(ValueError, match="workspace"):
        env.move_delta([2, 0, 0])
    assert len(commands) == 2


@pytest.mark.parametrize(
    ("opening", "obj", "success"),
    [(False, 2, True), (False, 3, False), (True, 3, True), (True, 1, False)],
)
def test_gripper_waits_for_its_echo(opening, obj, success):
    env = backend()
    target = 0 if opening else 255
    statuses = iter(
        [
            {"gGTO": 1, "position_echo": 255 - target, "gOBJ": obj},
            {"gGTO": 1, "position_echo": target, "gOBJ": 0},
            {"gGTO": 1, "position_echo": target, "gOBJ": obj},
        ]
    )
    env.gripper.checked_status = lambda: next(statuses)
    result = env.set_gripper(open=opening)
    assert result["ok"] is success
    assert result["gripper"]["position_echo"] == target
    assert env.gripper.calls == [target]


def test_live_rpc_during_motion_and_controlled_stop():
    env = backend()
    facade = NativeFacade(env)
    started, release = Event(), Event()

    def wait_for_stop(*_, holding=False):
        started.set()
        assert release.wait(3)
        if env.arm.observer_stop_requested():
            raise ObserverStop()
        pytest.fail("stop request did not reach active motion")

    env.arm.move_ee_motion = wait_for_stop
    with ThreadPoolExecutor(max_workers=2) as pool:
        motion = pool.submit(
            facade._dispatch, "env.move_delta", (), {"delta_xyz": [0.01, 0, 0]}
        )
        try:
            assert started.wait(2)
            assert pool.submit(facade._dispatch, "env.get_live_frames", (), {}).result(
                1
            )["main_images"] == [1]
            assert pool.submit(facade._dispatch, "env.abort_motion", (), {}).result(1)[
                "ok"
            ]
        finally:
            release.set()
        assert motion.result(1)["aborted"]


def test_franky_stop_motion_join_precedes_ack():
    raw = SimpleNamespace(robot_mode="idle", dq=[0] * 7)
    moves = []
    joins = []
    robot = SimpleNamespace(state=raw, is_in_control=True)
    robot.move = lambda cmd, asynchronous: moves.append(cmd)

    def join(timeout=None):
        joins.append(timeout)
        return timeout is None

    robot.join_motion = join

    def check(_):
        if moves:
            raise ObserverStop()

    with pytest.raises(ObserverStop):
        run_native(
            robot,
            "trajectory",
            check,
            "idle",
            observer_stop_motion=lambda: "controlled stop",
        )
    assert moves == ["trajectory", "controlled stop"]
    assert joins == [0.02, None]


def test_pen_file_must_match_controller_and_pad(tmp_path):
    config = {"robot_ip": "robot", "grasp_tcp_flange_xyz_m": [0, 0, 0.15]}
    path = tmp_path / "pen.json"
    path.write_text(json.dumps({**config, "result": {"offset_tcp_m": [0.01, 0, 0.08]}}))
    assert pen_calibration(path, config) == [0.01, 0, 0.08]
    with pytest.raises(ValueError, match="different controller"):
        pen_calibration(path, {**config, "robot_ip": "other"})
    with pytest.raises(ValueError, match="origins"):
        pen_calibration(path, {**config, "grasp_tcp_flange_xyz_m": [0, 0, 0.1]})


def test_native_camera_intrinsics_match_each_resolution():
    from robots.franka.native.cameras import NativeCameras

    yy, xx = np.indices((480, 640))
    depth = (yy * 640 + xx).astype(np.float32)
    rgb = np.zeros((480, 640, 3), np.uint8)
    _, sampled, meta = NativeCameras._sample(
        rgb, depth, [600, 500, 319.5, 239.5], [0] * 5
    )
    row, col = 147, 399
    assert (
        sampled[row, col]
        == depth[int((row + 0.5) * 480 / 512), int((col + 0.5) * 640 / 512)]
    )
    np.testing.assert_allclose(meta["intrinsic_K"][0], [480, 0, 255.5])
    np.testing.assert_allclose(meta["native_intrinsic_K"][1], [0, 500, 239.5])


def test_command_completion_reports_measured_error_and_latches_control_failure():
    env = backend()
    env.arm.move_ee_motion = lambda *_, holding=False: env.arm._robot.state
    result = env.move_delta([0.02, 0, 0])
    assert result["command_completed"] and not result["target_reached"]

    def fault(*_, holding=False):
        raise RuntimeError("controller reflex")

    env.arm.move_ee_motion = fault
    with pytest.raises(RuntimeError, match="controller reflex"):
        env.move_delta([0.01, 0, 0])
    with pytest.raises(RuntimeError, match="Prior native motion failed"):
        env.set_gripper(open=True)
    assert env.gripper.calls == []


def test_load_native_config_before_startup(tmp_path, monkeypatch):
    from pathlib import Path

    import yaml

    from robots.franka.native.server import load_config

    path = tmp_path / "native.yaml"
    cfg = yaml.safe_load(Path("robots/franka/config/example.yaml").read_text())
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="native.robot_urdf"):
        load_config(path, None, None)
    cfg["native"] = {
        "robot_urdf": "fr3.urdf",
        "orbbec_sdk": "sdk",
        "femto_bridge": "bridge",
        "grasp_tcp_flange_xyz_m": [0, 0, 0.15],
    }
    monkeypatch.setenv("HOME", str(tmp_path))
    pen = tmp_path / "pen.json"
    pen.write_text(
        json.dumps(
            {
                "grasp_tcp_flange_xyz_m": [0, 0, 0.15],
                "result": {"offset_tcp_m": [0, 0, 0.05]},
            }
        )
    )
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Pen mode"):
        load_config(path, pen, None)
    loaded, _ = load_config(path, Path("~/pen.json"), 0.25)
    assert loaded["pen_offset_tcp_m"] == [0, 0, 0.05]
    assert loaded["robot_urdf"] == tmp_path / "fr3.urdf"
    assert loaded["femto_rotation_deg"] == 0
    for rotation in (0, 180, 90, -180, False, 0.0, "180"):
        cfg["native"]["femto_rotation_deg"] = rotation
        path.write_text(yaml.safe_dump(cfg))
        if type(rotation) is int and rotation in (0, 180):
            assert load_config(path, None, None)[0]["femto_rotation_deg"] == rotation
        else:
            with pytest.raises(ValueError, match="femto_rotation_deg"):
                load_config(path, None, None)
    del cfg["native"]["femto_rotation_deg"]
    for key in ("default_force_threshold", "default_torque_threshold"):
        cfg["native"][key] = -1
        path.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match=key):
            load_config(path, None, None)
        del cfg["native"][key]


@pytest.mark.parametrize("gripper_action", [True, False])
def test_interrupt_while_gripper_is_settling(gripper_action):
    env = backend()
    env.gripper.obj = 0

    def abort(_):
        raise ObserverStop()

    env._wait_gripper = abort
    result = (
        env.set_gripper(open=False) if gripper_action else env.move_delta([0, 0, 0])
    )
    assert result == {"ok": False, "aborted": True, "status": "aborted"}


def test_rotation_crossing_pi_stays_within_interval():
    env = backend()
    raw = env.arm._robot.state
    raw.O_T_EE.matrix[:3, :3] = Rotation.from_euler("x", 3.13).as_matrix()
    env.workspace["ee_pose_limit_min"][3] = 3.0
    env.workspace["ee_pose_limit_max"][3] = 3.3
    env.arm.move_ee_motion = lambda *_, holding=False: raw
    assert env.rotate_delta([0.04, 0, 0])["ok"]
    with pytest.raises(ValueError, match="rotation"):
        env.rotate_delta([0.4, 0, 0])


def test_recording_cleanup_preserves_startup_error():
    from contextlib import ExitStack
    from functools import partial
    from io import BytesIO

    from robots.franka.native.cameras import NativeCameras

    encoder = SimpleNamespace(stdin=BytesIO(), wait=lambda **_: 1)
    with pytest.raises(OSError, match="camera missing"), ExitStack() as stack:
        stack.push(partial(NativeCameras._finish_encoder, encoder))
        raise OSError("camera missing")
    assert encoder.stdin.closed
    with pytest.raises(RuntimeError, match="encoder exited"):
        NativeCameras._finish_encoder(encoder, None, None, None)


def test_fault_trace_fallback_and_consecutive_samples(tmp_path, monkeypatch):
    import struct

    from robots.franka.native import fault_trace

    def denied(*_):
        raise PermissionError("raw socket")

    monkeypatch.setattr(fault_trace.socket, "socket", denied)
    trace = fault_trace.MotionTrace(tmp_path / "motion.jsonl", "localhost")
    payload = bytearray(1377)
    struct.pack_into("<Q", payload, 0, 7)
    one = fault_trace.decode_feedback(payload)
    struct.pack_into("<Q", payload, 0, 8)
    struct.pack_into("<f", payload, 708, 2)
    two = fault_trace.decode_feedback(payload)
    assert (
        fault_trace.summarize([one, two])["peak_abs_joint_jerk_rad_s3_J1_to_J7"][0]
        == 2000
    )
    assert trace.feedback() == ("sdk_poll_only", [])
    trace.write(RuntimeError("motion fault"), SimpleNamespace())
    assert json.loads(trace.motion_log.read_text())["event"] == "motion_fault_trace"
    trace.close()


@pytest.mark.parametrize(
    ("codec", "width", "height"), [(0, 4, 2), (1, 5, 3), (3, 5, 3), (2, 4, 2)]
)
def test_fisheye_decodes_bridge_frame(tmp_path, codec, width, height):
    from io import StringIO

    import cv2

    from robots.franka.native.fisheye import FisheyeCamera

    cam = FisheyeCamera({})
    cam.directory = tmp_path
    cam.process = SimpleNamespace(stdin=StringIO())
    if codec == 2:
        ok, jpeg = cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))
        assert ok
        data = jpeg.tobytes()
    else:
        size = (
            width * height * 2
            if codec == 0
            else width * height + 2 * (width // 2) * (height // 2)
        )
        data = bytes([128]) * size
    cam._wait = lambda path, _: path.write_bytes(
        f"{codec} {width} {height} {len(data)}\n".encode() + data
    )
    rgb = cam.capture()
    assert rgb.shape == (height, width, 3)
    assert np.allclose(rgb[..., 0], rgb[..., 2], atol=1)


@pytest.mark.parametrize("rotation", [0, 180])
@pytest.mark.parametrize("record", [False, True])
def test_femto_bridge_rotation(tmp_path, monkeypatch, rotation, record):
    from contextlib import ExitStack
    from unittest.mock import Mock

    from robots.franka.native.cameras import NativeCameras

    config = {
        "femto_bridge": tmp_path / "bridge",
        "orbbec_sdk": tmp_path,
        "camera_serial": "test",
        "femto_rotation_deg": rotation,
    }

    def spawn(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            return Mock()
        assert cmd[4:] == [
            "--mjpeg" if record else "--on-request",
            "--rotation-deg",
            str(rotation),
        ]
        raise OSError("mock bridge")

    monkeypatch.setattr("robots.franka.native.cameras.subprocess.Popen", spawn)
    with pytest.raises(OSError, match="mock bridge"), ExitStack() as stack:
        NativeCameras(config, stack, tmp_path / "video.mkv" if record else None)


@pytest.mark.parametrize("record", [False, True])
def test_observer_and_planner_share_one_femto_stream(tmp_path, monkeypatch, record):
    from contextlib import ExitStack
    from unittest.mock import Mock

    import cv2

    from robots.franka.native.cameras import NativeCameras

    config = {
        "femto_bridge": tmp_path / "bridge",
        "orbbec_sdk": tmp_path,
        "camera_serial": "test",
        "femto_rotation_deg": 0,
        "wrist_camera_type": "xvisio_fisheye",
    }
    stream = Mock()
    encoder = Mock()
    encoder.wait.return_value = 0
    processes = []

    def spawn(cmd, **kwargs):
        processes.append(cmd[0])
        return encoder if cmd[0] == "ffmpeg" else stream

    wrist = Mock()
    wrist.capture.return_value = np.zeros((8, 8, 3), np.uint8)
    monkeypatch.setattr("robots.franka.native.cameras.subprocess.Popen", spawn)
    monkeypatch.setattr(
        "robots.franka.native.fisheye.FisheyeCamera", lambda config: wrist
    )
    requests = []

    def publish():
        path = cameras.folder / "snapshot.request"
        token, *fields = path.read_text().split()
        path.unlink()
        requests.append(fields)
        folder = cameras.folder / token
        frame = np.full((8, 8, 3), len(requests) * 10, np.uint8)
        assert cv2.imwrite(str(folder / "femto.jpg"), frame)
        meta = {}
        if not fields:
            np.full((8, 8), 500, "<u2").tofile(folder / "femto_sdk_d2c_u16.bin")
            meta = {
                "color_intrinsics": [1, 1, 4, 4],
                "color_distortion": [],
                "d2c_scale_mm": 1,
            }
        (folder / "femto_native.json").write_text(json.dumps(meta))
        return None

    stream.poll.side_effect = publish
    with ExitStack() as stack:
        cameras = NativeCameras(
            config, stack, tmp_path / "demo.mkv" if record else None
        )
        env = backend()
        env.cameras = cameras
        facade = NativeFacade(env)
        first = env.get_observation()
        assert first["extra_view_depths"][0, 0, 0] == pytest.approx(0.5)
        metadata = cameras.meta
        with ThreadPoolExecutor(max_workers=2) as pool:
            frames = list(pool.map(lambda _: facade.get_live_frames(), range(3)))
        assert cameras.meta is metadata
        assert sorted(int(f["extra_view_images"][0, 0, 0, 0]) for f in frames) == [
            20,
            30,
            40,
        ]
        assert env.get_observation()["extra_view_images"][0, 0, 0, 0] == 50
        assert requests == [[], ["rgb"], ["rgb"], ["rgb"], []]
        assert processes == (["ffmpeg"] if record else []) + [str(tmp_path / "bridge")]
        stream.terminate.assert_not_called()
    stream.terminate.assert_called_once()


def test_femto_build_cache(tmp_path, monkeypatch):
    from pathlib import Path

    from robots.franka.native import cameras

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    lib = tmp_path / "lib/libOrbbecSDK.so"
    lib.parent.mkdir()
    lib.touch()
    builds = []

    def compile_bridge(cmd, *, check):
        assert check
        builds.append(cmd)
        binary = Path(cmd[-1])
        binary.touch(mode=0o755)

    monkeypatch.setattr(cameras.subprocess, "run", compile_bridge)
    bridge = cameras.femto_bridge(tmp_path)
    assert bridge.is_file() and cameras.femto_bridge(tmp_path) == bridge
    assert len(builds) == 1
    bridge.unlink()
    assert cameras.femto_bridge(tmp_path).is_file()
    assert len(builds) == 2


def test_native_template_without_prebuilt_bridge(tmp_path):
    from pathlib import Path

    import yaml

    from robots.franka.native.server import load_config

    cfg = yaml.safe_load(Path("robots/franka/config/native.yaml").read_text())
    cfg["native"].update(robot_urdf="fr3.urdf", grasp_tcp_flange_xyz_m=[0, 0, 0.15])
    cfg["robot"]["ip"] = "test"
    cfg["robot"]["end_effector"]["connection"] = "test"
    for device in cfg["cameras"]["devices"].values():
        device["serial"] = "123"
    cfg["workspace"].update(ee_pose_limit_min=[0] * 6, ee_pose_limit_max=[1] * 6)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    config, _ = load_config(path, None, None)
    assert "femto_bridge" not in config
    assert config["femto_rotation_deg"] == 0


def test_camera_check_reads_both_rpc_paths_without_reset(monkeypatch, capsys):
    import sys
    from unittest.mock import Mock, call

    from robots.franka.native import check_cameras

    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    frames = {"main_images": rgb, "extra_view_images": rgb[None]}
    client = Mock()
    client.call.side_effect = [
        dict(frames, extra_view_depths=np.ones((1, 512, 512))),
        frames,
    ]
    monkeypatch.setattr(check_cameras, "make_rpc_client", lambda _: client)
    monkeypatch.setattr(
        sys, "argv", ["check_cameras", "--env-endpoint", "http://localhost:9700"]
    )
    check_cameras.main()
    assert client.call.call_args_list == [
        call("env.get_observation", timeout_s=30),
        call("env.get_live_frames", timeout_s=10),
    ]
    assert capsys.readouterr().out.count("[OK]") == 2
    with pytest.raises(RuntimeError, match="depth"):
        check_cameras.check_frames(
            "planner", dict(frames, extra_view_depths=np.zeros((1, 512, 512)))
        )


@pytest.mark.parametrize(
    "action,obj,target", [("open", 3, 0), ("close", 2, 255), ("close", 3, 255)]
)
def test_manual_gripper(tmp_path, action, obj, target):
    env = backend()
    env.gripper.obj = obj
    path = tmp_path / "home.json"
    assert operate(env, "status", path)["fault"] == 0
    assert not env.gripper.calls
    assert operate(env, action, path)["position_echo"] == target
    assert env.gripper.calls == [target]


def test_manual_home(tmp_path, monkeypatch):
    env = backend()
    env.config["robot_ip"] = "test"
    env.arm.execution_bounds = np.tile([-1, 1], (7, 1))
    path = tmp_path / "home.json"
    operate(env, "save-home", path)
    with pytest.raises(FileExistsError):
        operate(env, "save-home", path)
    with pytest.raises(ValueError, match="another controller"):
        read_home(path, "other", env.arm.execution_bounds)
    robot = env.arm._robot
    robot.state.q = np.ones(7) * 0.2
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(SystemExit, match="Cancelled"):
        operate(env, "home", path)
    monkeypatch.setattr("builtins.input", lambda _: "HOME")
    api = env.arm._franky
    api.ReferenceType = SimpleNamespace(Absolute="absolute")
    api.RelativeDynamicsFactor = float
    api.JointMotion = lambda target, reference, dynamics: target
    robot.move = lambda target, asynchronous: setattr(robot.state, "q", target)
    robot.join_motion = lambda timeout: True
    assert operate(env, "home", path)["max_joint_error_rad"] == 0
    assert not env.gripper.calls
    robot.state.robot_mode = "move"
    with pytest.raises(RuntimeError, match="not idle"):
        operate(env, "home", path)
    robot.state.robot_mode = "idle"
    robot.state.O_T_EE.matrix[0, 3] = 2
    with pytest.raises(ValueError, match="workspace"):
        operate(env, "home", path)


def test_manual_legacy_home(tmp_path):
    path = tmp_path / "home.json"
    bounds = np.tile([-1, 1], (7, 1))
    for q in [[0] * 7, [0] * 6, [float("nan")] * 7, [2] * 7]:
        path.write_text(json.dumps({"q": q, "joint_unit": "rad"}))
        if q == [0] * 7:
            assert read_home(path, "test", bounds).tolist() == q
        else:
            with pytest.raises(ValueError):
                read_home(path, "test", bounds)


def test_parallel_jaw_180_symmetry_open_vs_holding_and_workspace_and_wrist():
    env = backend()
    raw = env.arm._robot.state
    commands = []

    def move(cmd, duration, *, holding=False):
        commands.append(cmd.copy())
        raw.O_T_EE.matrix = cmd.copy()
        return raw

    env.arm.move_ee_motion = move
    env.arm.execution_bounds = np.column_stack(
        [np.full(7, -2.8973), np.full(7, 2.8973)]
    )

    # 1) Open gripper (gOBJ=3): +2.8 rad (~160 deg) local-Z twist folds by pi to ~-0.34 rad.
    env.gripper.obj = 3
    res_open = env.rotate_delta([0, 0, 2.8])
    assert res_open["ok"] and res_open["symmetry_flipped"] is True
    executed_rot = Rotation.from_matrix(commands[-1][:3, :3])
    assert executed_rot.magnitude() < 0.4

    # 2) Holding object (gOBJ=2): never flips even on >100 deg twist.
    raw.O_T_EE.matrix = np.eye(4)
    env.gripper.obj = 2
    res_hold = env.rotate_delta([0, 0, 2.8])
    assert res_hold["ok"] and res_hold["symmetry_flipped"] is False
    assert Rotation.from_matrix(commands[-1][:3, :3]).magnitude() == pytest.approx(
        2.8, abs=1e-4
    )

    # 3) Near 90 deg with Joint 7 close to upper limit: flips to move away from limit.
    raw.O_T_EE.matrix = np.eye(4)
    raw.q = np.array([0, 0, 0, 0, 0, 0, 2.5], dtype=float)
    env.gripper.obj = 3
    res_wrist = env.rotate_delta([0, 0, np.pi / 2])
    assert res_wrist["ok"] and res_wrist["symmetry_flipped"] is True
    assert Rotation.from_matrix(commands[-1][:3, :3]).as_euler("xyz")[
        2
    ] == pytest.approx(-np.pi / 2, abs=1e-4)

    # 4) Narrow 180-deg yaw workspace (matching real FR3 [-0.83, 2.33] window):
    # target outside bounds is rescued via 180-deg flip when open.
    raw.O_T_EE.matrix = np.eye(4)
    raw.O_T_EE.matrix[:3, :3] = Rotation.from_euler(
        "xyz", [np.pi, 0.0, 0.5]
    ).as_matrix()
    raw.q = np.zeros(7)
    env.workspace["ee_pose_limit_min"][3:] = [3.05, -0.10, -0.83]
    env.workspace["ee_pose_limit_max"][3:] = [3.25, 0.10, 2.33]
    res_ws = env.move_pose(
        [0.05, 0.0, 0.15],
        quaternion_xyzw=Rotation.from_euler("xyz", [np.pi, 0.0, -2.0])
        .as_quat()
        .tolist(),
    )
    assert res_ws["ok"] and res_ws["symmetry_flipped"] is True
    assert len(commands) == 4


def test_obstructed_open_is_not_a_release():
    env = backend()
    env.gripper.checked_status = lambda: {
        "gGTO": 1,
        "position_echo": 0,
        "position": 40,
        "gOBJ": 1,
    }
    result = env.set_gripper(open=True)
    assert result["opening_obstructed"] and not result["ok"]


def test_driver_type_error_does_not_repeat_motion():
    env = backend()
    commands = []

    def fail(command, duration, *, holding=False):
        commands.append(command)
        raise TypeError("driver error")

    env.arm.move_ee_motion = fail
    with pytest.raises(TypeError, match="driver error"):
        env.move_delta([0.01, 0, 0])
    assert len(commands) == 1


def _waypoint_api(target):
    class FakeFranky:
        RobotMode = SimpleNamespace(Idle="idle", Move="move")
        ReferenceType = SimpleNamespace(Absolute="abs", Relative="rel")

        @staticmethod
        def Affine(mat):
            return mat

        @staticmethod
        def RobotPose(aff):
            return aff

        @staticmethod
        def CartesianState(pose):
            return pose

        Duration = int

        @staticmethod
        def CartesianWaypoint(state, ref, hold_target_duration=0):
            return state, ref, hold_target_duration

        @staticmethod
        def CartesianWaypointMotion(points, relative_dynamics_factor):
            first, last = points
            np.testing.assert_array_equal(first[0], np.eye(4))
            assert first[1:] == ("rel", 20)
            np.testing.assert_array_equal(last[0], target)
            assert last[1:] == ("abs", 0)
            return ("move", relative_dynamics_factor)

        @staticmethod
        def CartesianStopMotion(dyn):
            return ("stop", dyn)

    return FakeFranky


def test_observer_stop_dynamics():
    from robots.franka.native import cartesian

    target = np.eye(4)
    target[0, 3] = 0.4
    created_dynamics = []

    class FakeFranky(_waypoint_api(target)):
        @staticmethod
        def RelativeDynamicsFactor(val):
            created_dynamics.append(val)
            return val

    moves = []
    raw = SimpleNamespace(robot_mode="idle", dq=[0] * 7)
    robot = SimpleNamespace(state=raw, is_in_control=True)
    robot.move = lambda cmd, asynchronous: moves.append(cmd)
    robot.join_motion = lambda timeout=None: timeout is None
    arm = SimpleNamespace(_franky=FakeFranky, _robot=robot)

    def stop_immediately(_):
        if moves:
            raise ObserverStop("mid-act stop")

    with pytest.raises(ObserverStop):
        cartesian.move_cartesian(arm, target, 5.0, stop_immediately)

    # Normal motion uses 0.05; observer stop uses crisper >= 0.15 dynamics.
    assert created_dynamics == [0.05, 0.15]
    assert moves == [("move", 0.05), ("stop", 0.15)]


def test_decoupled_vel_acc_jerk_and_holding_dynamics():
    from robots.franka.native import cartesian

    captured = []

    target = np.eye(4)
    target[1, 3] = 0.1

    class FakeFranky3(_waypoint_api(target)):
        @staticmethod
        def RelativeDynamicsFactor(vel, acc, jerk):
            captured.append((vel, acc, jerk))
            return (vel, acc, jerk)

    raw = SimpleNamespace(robot_mode="idle", dq=[0] * 7)
    robot = SimpleNamespace(
        state=raw,
        is_in_control=False,
        move=lambda cmd, asynchronous: None,
        join_motion=lambda timeout=None: True,
    )
    arm = SimpleNamespace(_franky=FakeFranky3, _robot=robot)

    cartesian.move_cartesian(arm, target, 5.0, lambda _: None, holding=False)
    empty_vel, empty_acc, empty_jerk = captured[0]
    assert empty_acc < empty_vel and empty_jerk < empty_acc

    captured.clear()
    cartesian.move_cartesian(arm, target, 5.0, lambda _: None, holding=True)
    hold_vel, hold_acc, hold_jerk = captured[0]
    assert hold_vel < empty_vel and hold_acc < empty_acc and hold_jerk < empty_jerk
