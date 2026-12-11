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
    arm.move_ee_motion = lambda matrix, duration: raw
    cam = SimpleNamespace(
        capture=lambda: {"main_images": [1], "extra_view_images": [2]}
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

    def move(cmd, duration):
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

    def wait_for_stop(*_):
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
    env.arm.move_ee_motion = lambda *_: env.arm._robot.state
    result = env.move_delta([0.02, 0, 0])
    assert result["command_completed"] and not result["target_reached"]

    def fault(*_):
        raise RuntimeError("controller reflex")

    env.arm.move_ee_motion = fault
    with pytest.raises(RuntimeError, match="controller reflex"):
        env.move_delta([0.01, 0, 0])
    with pytest.raises(RuntimeError, match="Prior native motion failed"):
        env.set_gripper(open=True)
    assert env.gripper.calls == []
