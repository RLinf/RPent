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

"""Test ARX5 control and calibrated observations over loopback RPC with fake devices."""

import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.arx5 import cameras, hardware, motion, reset
from robots.arx5.camera_server import CameraFacade
from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.env_server import Arx5StatusFacade
from robots.arx5.observation import (
    ARMS,
    CAMERAS,
    ArxConfig,
    CameraFrame,
    Observation,
    PoseError,
    SnapshotClient,
    locate_surface,
)
from rpent.utils.daemon import pick_free_port
from rpent.utils.rpc import wait_for_ready


class Arm:
    arm_type = 0
    gripper_open = 5.0
    gripper_closed = 0.0

    def __init__(self, side):
        self.can_port = f"can-{side}"
        self.xyz = np.array([0.0, 0.0, 0.20])
        self.xyzrpy = np.zeros(3)
        self.opening = 5.0
        self.commands = []
        self.dispatched = threading.Event()

    def get_state(self):
        return SimpleNamespace(
            tcp_pose=np.r_[self.xyz, Rotation.from_euler("xyz", self.xyzrpy).as_quat()],
            arm_joint_position=self.read_joint_positions(),
            arm_joint_velocity=np.zeros(6),
            gripper_position=self.opening,
        )

    def read_joint_positions(self):
        return np.r_[self.xyz, self.xyzrpy]

    def command_joint_position(self, target, _duration):
        self.commands.append(target.copy())
        self.xyz, self.xyzrpy = target[:3], target[3:]
        self.dispatched.set()

    def command_gripper(self, values):
        self.opening = values[0]


class Model:
    q_min = np.full(6, -1.0)
    q_max = np.full(6, 1.0)

    def __init__(self, x_limit=1.0):
        self.x_limit = x_limit

    def ik(self, target, **_kwargs):
        return target, target[0] <= self.x_limit, 0.0

    def fk_xyzrpy(self, joints):
        return joints.copy()


def _motion(arm, model):
    return motion.Arx5Motion(arm, model, min_step_m=0.002)


@pytest.fixture
def clock(monkeypatch):
    timer = SimpleNamespace(now=0.0)

    def advance(dt):
        timer.now += dt

    timer.advance = advance
    for module in (motion, hardware):
        monkeypatch.setattr(module, "monotonic", lambda: timer.now)
    monkeypatch.setattr(motion, "sleep", advance)
    return timer


@pytest.mark.parametrize(
    "case", ["enabled", "disabled", "drift", "moving", "gap", "outside"]
)
def test_near_miss_requires_recheck(monkeypatch, clock, case):
    if case == "gap":
        monkeypatch.setattr(motion, "sleep", lambda dt: clock.advance(0.3))
    arm = Arm("left")
    read = arm.get_state

    def feedback():
        state = read()
        if case == "moving":
            state.arm_joint_velocity[0] = 0.10
        if case == "drift":
            state.tcp_pose[0] = clock.now * 0.0006
        return state

    monkeypatch.setattr(arm, "get_state", feedback)
    controller = motion.Arx5Motion(arm, Model(), early_recheck=case != "disabled")
    target = arm.xyz + [0.007 if case == "outside" else 0.0048, 0, 0]
    result = controller._execute(
        lambda: None, lambda _: False, goal=(target, Rotation.identity())
    )
    assert result["status"] == "not_reached" and not result["ok"]
    assert not result["control"]["ready"]
    assert controller.progress()["plateau"] is (case in {"enabled", "disabled"})
    assert 0.6 <= clock.now < 0.8 if case == "enabled" else clock.now >= 4
    assert not arm.commands


@pytest.mark.parametrize(
    "case", ["contact", "drift", "disabled", "short", "moved", "open"]
)
def test_early_contact_does_not_acknowledge_or_replay(monkeypatch, clock, case):
    arm = Arm("right")
    sent = []

    def command(values):
        sent.append(values[0])
        arm.opening = 4.9 if case == "short" else 2.5
        if case == "moved":
            arm.xyz[0] += 0.01

    def advance(dt):
        clock.advance(dt)
        if case == "drift":
            arm.opening -= 0.03 * dt

    monkeypatch.setattr(arm, "command_gripper", command)
    monkeypatch.setattr(motion, "sleep", advance)
    ctrl = _motion(arm, Model())
    result = ctrl.set_gripper(
        token=ctrl.control_state()["token"],
        mode="open" if case == "open" else "close",
        early_recheck=case != "disabled",
    )
    assert result["status"] == "not_reached" and not result["control"]["ready"]
    assert sent == [5.0 if case == "open" else 0.0]
    assert 0.6 <= clock.now < 0.8 if case == "contact" else clock.now >= 4
    if case == "contact":
        assert ctrl.progress()["plateau"]


@pytest.mark.parametrize(
    "case", ["partial", "far", "open", "drift", "closed", "disabled"]
)
def test_stationary_early_report_keeps_latch(monkeypatch, clock, case):
    arm = Arm("right")
    ctrl = _motion(arm, Model())

    def advance(dt):
        clock.advance(dt)
        if case == "drift":
            arm.opening -= 0.04 * dt

    monkeypatch.setattr(motion, "sleep", advance)
    if case in {"partial", "far"}:
        target = arm.xyz + [0.016 if case == "far" else 0.0093, 0, 0]
        result = ctrl._execute(
            lambda: None,
            lambda _: False,
            goal=(target, Rotation.identity()),
            early_recheck="partial",
        )
    else:

        def opened(values):
            arm.xyz[0] += 0.003
            arm.opening = 2.5 if case == "closed" else values[0]

        monkeypatch.setattr(arm, "command_gripper", opened)
        result = ctrl.set_gripper(
            token=ctrl.control_state()["token"],
            mode="open",
            early_recheck=case != "disabled",
        )
    assert not result["ok"] and result["status"] == "not_reached"
    assert not result["control"]["ready"]
    assert 0.6 <= clock.now < 0.8 if case in {"partial", "open"} else clock.now >= 4


@pytest.mark.parametrize(
    "case",
    ["stalled", "rebound", "normal", "legacy", "moving", "hold_failure", "unstable"],
)
def test_stall_replaces_pending_target_with_measured_joints(monkeypatch, clock, case):
    arm = Arm("right")
    ctrl = _motion(arm, Model())
    assert ctrl.limits()["hold_on_stall"]
    start = arm.read_joint_positions()
    goal = start.copy()
    goal[0] += 0.022
    read = arm.get_state
    hold_time = None

    def feedback():
        nonlocal hold_time
        if len(arm.commands) == 2:
            if hold_time is None:
                hold_time = clock.now
            if case == "rebound" and clock.now - hold_time >= 0.09:
                arm.xyz = start[:3] - [0.002, 0, 0]
        state = read()
        if case == "unstable" and hold_time is not None:
            state.arm_joint_velocity[0] = 0.12
        if case == "moving" and arm.commands:
            state.arm_joint_velocity[0] = 0.12
        return state

    def stream(plan):
        arm.commands.append(goal.copy())
        if case == "normal":
            arm.xyz = goal[:3].copy()
        clock.now += plan["duration_s"]

    monkeypatch.setattr(arm, "get_state", feedback)
    monkeypatch.setattr(ctrl, "_stream_path", stream)
    if case == "hold_failure":

        def failed_hold(*args):
            raise RuntimeError("hold failed")

        monkeypatch.setattr(arm, "command_joint_position", failed_hold)
    result = ctrl.move_interpolated_pose(
        token=ctrl.control_state()["token"],
        xyz=goal[:3].tolist(),
        early_recheck="partial" if case == "legacy" else "hold",
    )
    if case == "normal":
        assert result["ok"] and len(arm.commands) == 1
    elif case == "hold_failure":
        assert (
            result["status"] == "execution_unknown" and not result["control"]["ready"]
        )
    elif case == "unstable":
        assert result["status"] == "not_reached" and not result["control"]["ready"]
        assert result["feedback"]["joint_velocities_rad_s"][0] == 0.12
        with pytest.raises(RuntimeError, match="stationary hold"):
            ctrl.acknowledge_unsettled()
        assert not ctrl.control_state()["ready"] and len(arm.commands) == 2
    elif case in {"stalled", "rebound"}:
        assert result["hold_sent"] is True
        assert result["status"] == "not_reached" and ctrl.progress()["plateau"]
        np.testing.assert_allclose(arm.commands, [goal, start])
        expected = start[0] - (0.002 if case == "rebound" else 0)
        assert result["feedback"]["tcp_xyz_m"][0] == pytest.approx(expected)
        assert ctrl.acknowledge_unsettled()["ready"]
        assert len(arm.commands) == 2
    else:
        assert result["status"] == "not_reached" and len(arm.commands) == 1


def test_fingertip_clearance_uses_existing_fk_along_rotation(monkeypatch):
    arm, model = Arm("right"), Model()
    arm.xyz[2] = 0.169
    ctrl = _motion(arm, model)
    token = ctrl.control_state()["token"]
    samples = []
    monkeypatch.setattr(model, "fk_xyzrpy", lambda q: samples.append(q) or q.copy())
    turn = {
        "token": token,
        "xyz": arm.xyz.tolist(),
        "quaternion_xyzw": Rotation.from_euler("y", 0.6).as_quat().tolist(),
    }
    # The lowest corner is 9 mm high at the start and 14 mm at the end,
    # but dips to 4 mm partway through this turn.
    path = {
        "tips_j6": [[x, y, -0.16] for x in (-0.04, 0.04) for y in (-0.015, 0.015)],
        "table_normal": [0.0, 0.0, 1.0],
        "base_height_m": 0.0,
        "clearance_m": 0.008,
    }
    assert ctrl.preview_interpolated_pose(**turn)["status"] == "prepared"
    count = len(samples)
    samples.clear()
    assert (
        ctrl.preview_interpolated_pose(**turn, fingertip_path=path)["status"]
        == "fingertip_table_limit"
    )
    assert len(samples) == count > 0
    assert (
        ctrl.move_interpolated_pose(**turn, fingertip_path=path)["status"]
        == "fingertip_table_limit"
    )
    assert not arm.commands and ctrl.control_state()["token"] == token
    # Withdrawal after releasing below the margin must still be possible.
    arm.xyz[2] = 0.163
    assert (
        ctrl.preview_interpolated_pose(
            token=token, xyz=[0.0, 0.0, 0.20], fingertip_path=path
        )["status"]
        == "prepared"
    )


def test_linear_speed_limit_preserves_joint_cap_and_preview():
    arm = Arm("left")
    before = motion.read_state(arm)
    with pytest.raises(ValueError, match="path speed"):
        motion.Arx5Motion(arm, Model(), path_speed_m_s=0.081)
    ctrl = motion.Arx5Motion(arm, Model(), path_speed_m_s=0.080)
    assert ctrl.limits()["path_tcp_speed_m_s"] == 0.080
    assert ctrl.limits()["path_joint_speed_rad_s"] == 0.46
    for distance, turn in [(0.23, 0), (0.02, 0), (0.02, 0.8)]:
        xyz = [distance, 0, 0.20]
        q = Rotation.from_euler("x", turn).as_quat().tolist()
        plan = ctrl._plan_interpolated_pose(before, xyz, q)
        preview = ctrl.preview_interpolated_pose(
            token=ctrl.control_state()["token"], xyz=xyz, quaternion_xyzw=q
        )
        assert preview["duration_s"] == pytest.approx(plan["duration_s"])
        assert preview["goal_joint_margin_deg"] == pytest.approx(
            np.rad2deg(1.0 - max(distance, 0.20, turn))
        )
        ts = np.linspace(0, plan["duration_s"], 1001)
        phases = [motion._path_phase(t, plan["cruise_time"], plan["ramp"]) for t in ts]
        joints = plan["curve"](np.asarray(phases) / plan["speed_scale"])
        velocity = np.abs(np.diff(joints, axis=0)) / np.diff(ts)[:, None]
        assert np.max(velocity) <= 0.46 + 1e-9
        assert np.max(velocity[:, 0]) <= 0.080 + 1e-9
        if distance == 0.23:
            assert np.max(velocity[:, 0]) == pytest.approx(0.080)
        else:
            assert np.max(velocity[:, 0]) < 0.080
    assert not arm.commands


@pytest.mark.parametrize("side", ARMS)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("index", range(6))
def test_one_degree_allowance_only_for_home_start(side, sign, index):
    arm = Arm(side)
    ctrl = _motion(arm, Model())
    token = ctrl.control_state()["token"]
    home = arm.read_joint_positions().tolist()
    start = np.array(home)
    start[index] = sign * (1 + np.deg2rad(1))
    arm.xyz, arm.xyzrpy = start[:3], start[3:]
    preview = ctrl.preview_joint_home(token=token, home=home)
    np.testing.assert_allclose(preview["start_joints_rad"], start)
    assert preview["home_joints_rad"] == home
    assert (
        ctrl.preview_interpolated_pose(
            token=token, xyz=(arm.xyz + [0.01, 0, 0]).tolist()
        )["status"]
        == "joint_limit"
    )
    with pytest.raises(ValueError, match="home is outside"):
        ctrl.preview_joint_home(token=token, home=start.tolist())
    start[index] += sign * np.deg2rad(0.001)
    with pytest.raises(ValueError, match="start is outside"):
        ctrl.preview_joint_home(token=token, home=home)
    assert not arm.commands


def test_dense_preview_validates_full_path_before_command():
    arm = Arm("left")
    controller = _motion(arm, Model())
    token = controller.control_state()["token"]
    assert (
        controller.preview_interpolated_pose(token=token, xyz=[0.51, 0.0, 0.20])[
            "waypoints"
        ]
        == 30
    )
    assert (
        controller.move_delta(token=token, dxyz=[0.0019, 0.0, 0.0])["status"]
        == "below_minimum_translation"
    )
    assert controller.move_delta(token=token, dxyz=[0.15, 0.0, 0.0])["ok"]
    assert len(arm.commands) > 1
    assert arm.xyz == pytest.approx([0.15, 0, 0.20])
    bounded = _motion(arm, Model(x_limit=0.35))
    before = len(arm.commands)
    result = bounded.move_delta(
        token=bounded.control_state()["token"], dxyz=[0.50, 0.0, 0.0]
    )
    assert (result["status"], result["command_sent"], len(arm.commands)) == (
        "ik_rejected",
        False,
        before,
    )


def test_ik_recovery_reports_intermediate_not_goal():
    arm = Arm("left")
    controller = _motion(arm, Model(x_limit=0.06))
    token = controller.control_state()["token"]
    result = controller.move_interpolated_pose(
        token=token,
        xyz=[0.10, 0.0, 0.20],
        tool_offset=[0.12, 0.0, 0.0],
    )
    assert result["status"] == "completed_ik_half_step"
    assert result["goal_reached"] is False
    assert arm.xyz == pytest.approx([0.05, 0, 0.20])


@pytest.fixture
def station(monkeypatch):
    identity = np.eye(4).tolist()
    arms = {side: Arm(side) for side in ARMS}
    ports = {side: pick_free_port() for side in ARMS}
    camera_port = pick_free_port()
    config = ArxConfig.model_validate(
        {
            "camera_endpoint": f"http://127.0.0.1:{camera_port}",
            "arms": {
                side: {
                    "endpoint": f"http://127.0.0.1:{ports[side]}",
                    "table_from_base": identity,
                    "home_joints_rad": [0.0, 0.0, 0.3, 0.0, 0.0, 0.0],
                }
                for side in ARMS
            },
            "cameras": {
                camera: {
                    "serial": camera,
                    "size": [9, 9],
                    "parent_from_camera": identity,
                }
                for camera in CAMERAS
            },
        }
    )
    monkeypatch.setitem(
        sys.modules, "pyrealsense2", SimpleNamespace(stream=SimpleNamespace(color=1))
    )
    clients, threads = {}, []

    try:
        for side, arm in arms.items():
            facade = Arx5StatusFacade(
                arm,
                side,
                motion=_motion(arm, Model()),
                allow_joint_home=True,
            )
            thread = threading.Thread(
                target=facade.serve,
                kwargs={"transport": "http", "host": "127.0.0.1", "port": ports[side]},
                daemon=True,
            )
            thread.start()
            threads.append(thread)
            client = Arx5EnvClient(side, config.arms[side])
            clients[side] = client
            wait_for_ready(client.rpc, timeout_s=5)
        yield config, arms, clients
    finally:
        for client in clients.values():
            client.rpc.call("shutdown", kwargs={"release": True})
            client.close()
        for thread in threads:
            thread.join(timeout=5)


class StubCamera:
    def __init__(self, name):
        self.camera_info = SimpleNamespace(serial_number=name, fps=15)
        self.index = 0
        self.profile = SimpleNamespace(get_stream=lambda _: self)

    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return SimpleNamespace(fx=50, fy=50, ppx=4, ppy=4, model="none", coeffs=[0] * 5)

    def get_observation(self, **_kwargs):
        self.index += 1
        return {
            "frame": np.full((9, 9, 3), [3, 2, self.index], dtype=np.uint8),
            "depth": np.full((9, 9), 0.1 + (self.index - 1) * 0.001, dtype=np.float32),
        }


def test_surface_prefers_head_and_accepts_wrist_fallback(snapshots):
    snapshot = snapshots.capture()
    for depth, expected in ((0.3, "head"), (0, "left_wrist")):
        snapshot.frames["head"].depth_m = np.full_like(
            snapshot.frames["head"].depth_m, depth
        )
        result = locate_surface(
            snapshot, {"head": (4, 4), "left_wrist": (4, 4)}, "left_wrist"
        )
        assert result["depth_camera"] == expected
        assert result["xyz"] == pytest.approx([0.0, 0.0, 0.30])


@pytest.mark.parametrize("produces_fresh_frame", [True, False])
def test_post_action_camera_delivery(station, monkeypatch, produces_fresh_frame):
    # Host capture precedes delivery, even for a frame captured after the action.
    after = 100.0
    now = after + 0.001

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        cameras, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance)
    )

    delivered = []

    class BufferedCamera(StubCamera):
        def get_observation(self, *, timeout, max_age):
            captured = after - 0.001
            assert now - captured > max_age
            if produces_fresh_frame:
                captured = now
                advance(0.008)
                if now - captured <= max_age:
                    delivered.append(self.camera_info.serial_number)
                    return super().get_observation()
            raise TimeoutError("No eligible frame within timeout")

    devices = {name: BufferedCamera(name) for name in CAMERAS}
    if produces_fresh_frame:
        sample = cameras.capture_observation(devices, dict, after_s=after)
        assert list(sample["views"]) == delivered == list(CAMERAS)
    else:
        with pytest.raises(TimeoutError):
            cameras.capture_observation(devices, dict, after_s=after)
        assert not delivered


@pytest.mark.parametrize("case", ["recover", "frozen_depth", "frozen_rgb"])
def test_snapshot_retries_repeated_stream_once(station, monkeypatch, case):
    _, _, clients = station
    devices = {k: StubCamera(k) for k in CAMERAS}
    head = devices["head"]
    read = head.get_observation

    def sample(**kwargs):
        item = read(**kwargs)
        if case == "frozen_rgb":
            item["frame"].fill(1)
        elif case == "frozen_depth" or head.index == 2:
            item["depth"].fill(0.1)
        return item

    monkeypatch.setattr(head, "get_observation", sample)
    facade = CameraFacade(devices, clients)
    capture = facade._rpc["env.get_observation"]
    capture(views=["head"])
    if case == "frozen_rgb":
        with pytest.raises(RuntimeError, match="no new RGB"):
            capture(views=["head"], after_s=time.monotonic())
    else:
        result = capture(views=["head"], after_s=time.monotonic())
        assert set(result["poses"]) == set(ARMS)
        assert list(result["views"]) == ["head"]
        data = result["views"]["head"]["depth_m_zlib"]
        depth = np.frombuffer(zlib.decompress(data), "<f4")
        assert depth == pytest.approx(0.102 if case == "recover" else 0)
    assert [devices[k].index for k in CAMERAS] == [3, 0, 0]


@pytest.fixture
def snapshots(station):
    from urllib.parse import urlsplit

    config, _, clients = station
    port = urlsplit(config.camera_endpoint).port
    facade = CameraFacade({name: StubCamera(name) for name in CAMERAS}, clients)
    thread = threading.Thread(
        target=facade.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": port},
        daemon=True,
    )
    thread.start()
    client = SnapshotClient(config)
    try:
        wait_for_ready(client._camera, timeout_s=5)
        yield client
    finally:
        client._camera.call("shutdown")
        client.close()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert clients["right"].observe()["arm"] == "right"


def test_capture_service_roundtrip(snapshots):
    snapshot = snapshots.capture()
    assert tuple(snapshot.frames) == CAMERAS
    assert snapshot.frames["head"].depth_m[0, 0] == pytest.approx(0.1)
    assert snapshot.frames["head"].rgb[0, 0].tolist() == [1, 2, 3]
    assert snapshot.j6["left"]["tcp_xyz_m"] == pytest.approx([0, 0, 0.20])
    fresh = snapshots.capture(after_s=time.monotonic())
    assert fresh.observation_id != snapshot.observation_id
    assert fresh.j6["left"]["observed_at_s"] > snapshot.j6["left"]["observed_at_s"]


def test_observation_refreshes_after_single_arm_command(station, snapshots):
    _, arms, clients = station
    initial = snapshots.capture()
    result = clients["left"].command(
        "move_delta", initial.poses["left"], dxyz=[0.03, 0.0, 0.0]
    )
    assert result["ok"]
    fresh = snapshots.capture(after_s=result["feedback"]["observed_at_s"])
    assert fresh.observation_id != initial.observation_id
    assert fresh.j6["left"]["tcp_xyz_m"] == pytest.approx([0.03, 0.0, 0.20])
    assert fresh.j6["right"]["tcp_xyz_m"] == initial.j6["right"]["tcp_xyz_m"]
    assert not arms["right"].commands


def test_dual_reset_previews_both_arms_before_opening(station, tmp_path, monkeypatch):
    config, arms, _ = station
    for arm in arms.values():
        arm.opening = 1.0
    config.arms["left"].table_from_base[2][3] = 0.10
    config.arms["left"].home_joints_rad = None
    path = tmp_path / "station.yaml"
    path.write_text(config.model_dump_json())
    argv = ["reset", "--config", str(path), "--arm", "both"]
    pose = ["--tabletop", "0.05", "0", "0.35", "45"]
    monkeypatch.setattr(reset, "make_kinematics", lambda _: Model())
    monkeypatch.setattr(sys, "argv", argv + pose)
    reset.main()
    assert all(not arm.commands and arm.opening == 1.0 for arm in arms.values())

    monkeypatch.setattr(sys, "argv", argv + ["--execute"])
    with pytest.raises(ValueError, match="joint home for left"):
        reset.main()
    assert all(not arm.commands and arm.opening == 1.0 for arm in arms.values())

    monkeypatch.setattr(sys, "argv", argv + pose + ["--execute"])
    models = iter([Model(), Model(x_limit=0.01)])
    monkeypatch.setattr(reset, "make_kinematics", lambda _: next(models))
    with pytest.raises(ValueError, match="left cannot reach"):
        reset.main()
    assert all(not arm.commands and arm.opening == 1.0 for arm in arms.values())

    monkeypatch.setattr(reset, "make_kinematics", lambda _: Model())
    reset.main()
    for side, arm in arms.items():
        assert arm.opening == arm.gripper_open
        assert len(arm.commands) == 1
        assert arm.xyz == pytest.approx([0.05, 0, 0.25 if side == "left" else 0.35])
        assert arm.xyzrpy == pytest.approx([0, np.pi / 4, 0])


@pytest.mark.parametrize(
    ("j5", "dz", "accepted"),
    [
        (0.0164, 0.0, True),  # Small stationary residual seen on the right arm.
        (np.deg2rad(2.0), 0.0, True),
        (np.deg2rad(2.01), 0.0, False),  # TCP close, joint outside the reset limit.
        (0.0164, -0.004, False),  # J6 close, tool offset puts TCP outside 5 mm.
    ],
)
def test_reset_timeout_rechecks_joints_and_tcp_without_replay(
    station, tmp_path, monkeypatch, j5, dz, accepted
):
    config, arms, clients = station
    arm = arms["right"]
    command = arm.command_joint_position

    def stop_short(target, duration):
        command(target + np.array([0, 0, dz, 0, j5, 0]), duration)

    path = tmp_path / "station.yaml"
    path.write_text(config.model_dump_json())
    monkeypatch.setattr(arm, "command_joint_position", stop_short)
    monkeypatch.setattr(motion, "_SETTLE_TIMEOUT_S", 1.0)
    monkeypatch.setattr(reset, "make_kinematics", lambda _: Model())
    monkeypatch.setattr(
        sys, "argv", ["reset", "--config", str(path), "--arm", "right", "--execute"]
    )
    if accepted:
        reset.main()
    else:
        with pytest.raises(RuntimeError, match="not_reached"):
            reset.main()
        with pytest.raises(RuntimeError, match="controller is not ready"):
            reset.main()
    assert clients["right"].observe()["control"]["ready"] is accepted
    assert len(arm.commands) == 1
    assert not arms["left"].commands


def test_cancel_holds_active_arm_and_home_preview_sends_nothing(station):
    config, arms, clients = station
    client, arm = clients["right"], arms["right"]
    before = client.observe()
    token = before["control"]["token"]
    home = config.arms["right"].home_joints_rad
    preview = client.call(
        "preview_joint_home",
        token=token,
        home=home,
        table_from_base=config.arms["right"].table_from_base,
        tool_offset=list(config.j6_to_tcp_m),
    )
    assert preview["min_tcp_height_m"] == pytest.approx(0.20)
    assert not arm.commands
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.command, "move_delta", before, dxyz=[0.1, 0.0, 0.0])
        assert arm.dispatched.wait(2)
        progress = client.call("get_motion_progress", timeout_s=1)
        assert progress["phase"] in {"streaming", "near_target"}
        assert progress["motion_id"] and token not in str(progress)
        assert client.call("cancel", token=token)
        result = future.result(timeout=5)
    assert result["status"] == "operator_stopped"
    assert result["motion_id"] == progress["motion_id"]
    assert client.call("get_motion_progress")["phase"] == "operator_stopped"
    assert result["timing_ms"]["total"] >= result["timing_ms"]["stream"] > 0
    assert result["control"]["ready"]
    assert not client.call("cancel", token=token)


@pytest.mark.parametrize(
    "miss_m, angle_deg, speed, expected_ok",
    [
        (0.004, 0.0, 0.0, True),
        (0.005, 0.0, 0.0, True),
        (0.0, 3.0, 0.0, True),
        (0.006, 0.0, 0.0, False),
        (0.10, 0.0, 0.0, False),
        (0.0, 3.1, 0.0, False),
        (0.0, 0.0, 0.2, False),
    ],
)
def test_motion_timeout_rechecks_goal_before_unlock(
    station, monkeypatch, miss_m, angle_deg, speed, expected_ok
):
    config, arms, clients = station
    client = clients["left"]
    before = client.observe()
    blocked = {"ready": False, "token": None}
    unlocked = []

    def acknowledge(name):
        assert name == "acknowledge_unsettled"
        unlocked.append(name)
        return before["control"]

    read_feedback = client.observe

    def observe():
        sample = read_feedback()
        sample["state"]["joint_velocities_rad_s"][0] = speed
        if not unlocked:
            sample["control"] = blocked
        return sample

    monkeypatch.setattr(client, "observe", observe)
    monkeypatch.setattr(client, "call", acknowledge)
    target = np.array([0.12 + miss_m, 0, 0.20])
    orientation = Rotation.from_euler("x", angle_deg, degrees=True)
    offset = np.asarray(config.j6_to_tcp_m)

    def pose_reached(state):
        return PoseError.measure(state, target, orientation, offset).within_tolerance

    receipt = client.recheck(
        {
            "ok": False,
            "status": "not_reached",
            "command_sent": True,
            "control": blocked,
            "feedback": before["state"],
        },
        pose_reached=pose_reached,
        gripper_mode=None,
        opening_before=before["state"]["gripper_position_rad"],
        gripper_limits=(before["gripper_open_rad"], before["gripper_closed_rad"]),
    )
    assert len(unlocked) == int(expected_ok)
    assert receipt["ok"] is expected_ok
    assert receipt["status"] == (
        "completed_within_tolerance" if expected_ok else "not_reached"
    )
    assert not arms["left"].commands


@pytest.mark.parametrize("failure", [None, "before", "unlock", "after"])
def test_contact_recheck_transport_and_stationarity(station, monkeypatch, failure):
    _, arms, clients = station
    client = clients["left"]
    arms["left"].opening = 2.0
    before = client.observe()
    blocked = {"ready": False, "token": None}
    result = {
        "ok": False,
        "command_sent": True,
        "status": "not_reached",
        "control": blocked,
        "feedback": before["state"],
    }
    read = client.observe
    unlocked = []

    def observe():
        if failure == ("after" if unlocked else "before"):
            raise OSError("feedback lost")
        state = read()
        if not unlocked:
            state["control"] = blocked
        return state

    def acknowledge(name):
        assert name == "acknowledge_unsettled"
        unlocked.append(name)
        if failure == "unlock":
            raise OSError("reply lost")
        return before["control"]

    monkeypatch.setattr(client, "call", acknowledge)
    monkeypatch.setattr(client, "observe", observe)
    receipt = client.recheck(
        result,
        pose_reached=None,
        gripper_mode="close",
        opening_before=5.0,
        gripper_limits=(5.0, 0.0),
    )
    if failure == "before":
        assert not unlocked and receipt == result
    elif failure:
        assert receipt["status"] == "execution_unknown"
        assert (
            client.command("move_delta", before, dxyz=[0, 0, 0.03])["status"]
            == "execution_unknown"
        )
    else:
        assert receipt["ok"] and receipt["status"] == "stationary_contact"


def test_pre_cancelled_command_leaves_next_token_usable(station, monkeypatch):
    from rpent.tools.toolkit import _ToolOperation

    _, _, clients = station
    client = clients["right"]
    before = client.observe()
    operation = _ToolOperation(readonly=False, _condition=threading.Condition())
    operation.cancel_event.set()
    with monkeypatch.context() as patch:
        patch.setattr(
            "robots.arx5.env_client.current_tool_operation", lambda: operation
        )
        receipt = client.command("move_delta", before, dxyz=[0, 0, 0.03])
    assert receipt["status"] == "operator_cancelled" and not receipt["command_sent"]
    assert client.command("move_delta", before, dxyz=[0, 0, 0.03])["ok"]


def test_invalid_quaternion_rejected_before_dispatch():
    arm = Arm("left")
    controller = _motion(arm, Model())
    token = controller.control_state()["token"]
    with pytest.raises(ValueError, match="quaternion_xyzw must have unit length"):
        controller.move_interpolated_pose(
            token=token,
            xyz=[0.15, 0.0, 0.20],
            quaternion_xyzw=[0.0] * 4,
        )
    assert not arm.commands
    assert controller.control_state()["token"] == token


@pytest.fixture
def snapshot():
    frames = {}
    for name, offset in (("head", 0.0), ("left_wrist", 0.1), ("right_wrist", -0.1)):
        transform = np.eye(4)
        transform[0, 3] = offset
        frames[name] = CameraFrame(
            rgb=np.zeros((60, 100, 3), dtype=np.uint8),
            depth_m=np.ones((60, 100), dtype=np.float32),
            intrinsics={"fx": 100, "fy": 100, "cx": 50, "cy": 30, "coeffs": [0] * 5},
            table_from_camera=transform,
        )
    return Observation("snapshot", frames, {})


def test_table_projection_and_frame_images(snapshot):
    wrist = snapshot.frames["left_wrist"]
    xyz = wrist.deproject(40, 30)
    np.testing.assert_allclose(xyz, [0, 0, 1], atol=1e-8)
    np.testing.assert_allclose(wrist.project(xyz), [40, 30])
    assert wrist.project(np.array([0, 0, -1])) is None
    metadata, images = snapshot.images()
    assert [m["camera"] for m in metadata] == list(snapshot.frames)
    assert len(images) == 3 and all(img.startswith(b"\x89PNG") for img in images)


def test_surface_uses_consistent_depth(snapshot):
    pixels = {"left_wrist": (40, 30), "head": (50, 30)}
    result = locate_surface(snapshot, pixels, "left_wrist")
    assert result["found"] and result["depth_camera"] == "head"
    np.testing.assert_allclose(result["xyz"], [0, 0, 1])
    pixels["head"] = (90, 30)
    assert (
        locate_surface(snapshot, pixels, "left_wrist")["depth_camera"] == "left_wrist"
    )
    snapshot.frames["left_wrist"].depth_m[30, 40] = 0
    assert not locate_surface(snapshot, pixels, "left_wrist")["found"]
    assert not locate_surface(snapshot, {"head": (-1, 0)}, "head")["found"]
