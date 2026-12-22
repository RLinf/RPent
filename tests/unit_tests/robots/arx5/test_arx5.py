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

"""Test ARX5 through the native controller, loopback RPC and Lento toolkit."""

import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.arx5 import cameras, env_server, motion, reset
from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.env_server import Arx5StatusFacade
from robots.arx5.observation import (
    ARMS,
    CAMERAS,
    ArxConfig,
    SnapshotClient,
    ground_surface,
)
from robots.arx5.toolkit import Arx5Toolkit
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.inference.contracts import GroundResult
from rpent.stateless.history import project_call_result
from rpent.utils import logging as logging_module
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
    config = ArxConfig.model_validate(
        {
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
            "molmo_endpoint": "http://127.0.0.1:33683",
        }
    )
    from components.tools.rgbd import realsense

    monkeypatch.setattr(
        realsense,
        "realsense_color_intrinsics",
        lambda _camera: {
            "fx": 50,
            "fy": 50,
            "ppx": 4,
            "ppy": 4,
            "distortion_model": "none",
            "coeffs": [0] * 5,
        },
    )
    devices = {name: StubCamera(name) for name in CAMERAS}
    hub = cameras.CameraFrameHub(devices, config)
    clients, threads = {}, []

    def acquire(**kwargs):
        return cameras.capture_observation(
            devices,
            lambda: {"left": clients["left"].observe(), "right": facade.observe()},
            **kwargs,
        )

    try:
        for side, arm in arms.items():
            facade = Arx5StatusFacade(
                arm,
                side,
                motion=_motion(arm, Model()),
                allow_joint_home=True,
                get_observation=acquire if side == "right" else None,
                frame_hub=hub if side == "right" else None,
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

    depth_scale = 0.001

    @property
    def _latest_frame(self):
        return time.monotonic(), np.full((9, 9, 4), [3, 2, 1, 100], dtype=np.uint16)

    def get_observation(self, **_kwargs):
        color = [3, 2, 1 + CAMERAS.index(self.camera_info.serial_number)]
        return {
            "frame": np.full((9, 9, 3), color, dtype=np.uint8),
            "depth": np.full((9, 9), 0.1, dtype=np.float32),
        }


class Molmo:
    def ground_surface(self, _image, _query):
        return GroundResult(found=True, point_xy=(4.0, 4.0), image_size=(9, 9))

    def close(self):
        pass


def test_ground_prefers_head_and_accepts_wrist_fallback(station):
    config, _, clients = station
    snapshot = SnapshotClient(config, clients["right"]).capture()
    for depth, expected in ((0.3, "head"), (0, "left_wrist")):
        snapshot.frames["head"].depth_m = np.full_like(
            snapshot.frames["head"].depth_m, depth
        )
        result = ground_surface(snapshot, Molmo(), "block", "left_wrist")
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


def test_capture_service_roundtrip(station):
    config, _, clients = station
    client = SnapshotClient(config, clients["right"])
    snapshot = client.capture()
    assert tuple(snapshot.frames) == CAMERAS
    assert snapshot.frames["head"].depth_m[0, 0] == pytest.approx(0.1)
    assert snapshot.frames["head"].rgb[0, 0].tolist() == [1, 2, 3]
    assert snapshot.j6["left"]["tcp_xyz_m"] == pytest.approx([0, 0, 0.20])
    fresh = client.capture(after_s=time.monotonic())
    assert fresh.observation_id != snapshot.observation_id
    assert fresh.j6["left"]["observed_at_s"] > snapshot.j6["left"]["observed_at_s"]


@pytest.mark.parametrize(
    "use_worker",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.platform != "linux" or shutil.which("nono") is None,
                reason="RPent's native Python worker requires Linux and nono",
            ),
        ),
    ],
    ids=["toolkit", "native-worker"],
)
def test_native_code_policy_dispatches_and_refreshes_observation(
    station,
    tmp_path,
    monkeypatch,
    use_worker,
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    config, arms, clients = station
    snapshots = SnapshotClient(config, clients["right"])
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=snapshots,
        molmo=Molmo(),
        config=config,
        task_language="Move the left gripper above the block.",
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    policy = CodePolicyTools(toolkit, output_dir=tmp_path, exclude_tools=("observe",))
    try:
        initial = policy.execute_host_tool("observe", {})
        assert len(initial.images) == 3
        assert initial.data["state"]["task"] == "Move the left gripper above the block."
        assert (
            toolkit.execute_tool("ground", {"query": "block"}).data["observation_id"]
            == initial.data["state"]["observation_id"]
        )
        assert {
            "move_pose",
            "move_delta",
            "move_path",
            "set_gripper",
            "ground",
            "finish",
        } <= {tool.name for tool in policy.robot_tools()}
        # Expiry is pre-dispatch. The returned boundary is fresh for the retry.
        toolkit._snapshot.j6["left"]["observed_at_s"] -= 46
        stale = policy.execute_host_tool(
            "move_delta", {"arm": "left", "dxyz": [0, 0, 0.03]}
        )
        assert stale.is_error and not stale.execution_uncertain
        assert stale.data["command_sent"] is False and not arms["left"].commands
        assert stale.data["status"] == "stale_observation"
        assert stale.data["execution"]["ok"] is False
        assert (
            stale.data["state"]["observation_id"]
            != initial.data["state"]["observation_id"]
        )
        if use_worker:
            result = policy.execute_tool(
                "python",
                {"code": 'receipt = robo.move_pose(arm="left", xyz=[.15, 0., .20])'},
            )
            assert not result.is_error, result.data
            assert result.data["exception"] is None, result.data["exception"]
            receipt = policy.last_cell_calls[0]["result"]
        else:
            result = policy.execute_host_tool(
                "move_pose", {"arm": "left", "xyz": [0.15, 0.0, 0.20]}
            )
            assert not result.is_error, result.data
            receipt = result.data
        assert (
            receipt["state"]["observation_id"]
            != initial.data["state"]["observation_id"]
        )
        assert receipt["tool_result"]["status"] == "completed"
        for camera, frame in toolkit._snapshot.frames.items():
            np.testing.assert_array_equal(
                toolkit.state.load(f"{camera}.png"), frame.rgb
            )
        assert receipt["tool_result"]["timing_ms"]["settle"] >= 0
        boundary = toolkit.snapshot_observation_images()
        assert (
            toolkit.capture_live_observation_images()[0][0]["observation_id"]
            != boundary[0][0]["observation_id"]
        )
        assert toolkit.snapshot_observation_images() == boundary
        assert receipt["tool_result"]["goal_reached"] is True
        assert arms["left"].xyz[0] == pytest.approx(0.03)
        assert not arms["right"].commands
        rotate = policy.execute_host_tool(
            "move_delta", {"arm": "right", "rotation_vector_world": [0.0, 0.0, 0.05]}
        )
        assert not rotate.is_error, rotate.data
        # The next planner turn serializes the entire post-action observation.
        feedback = json.loads(json.dumps(rotate.data, allow_nan=False))
        assert feedback["tool_result"]["goal_reached"] is True
        assert rotate.data["state"]["arms"]["right"]["tcp_xyz"] == pytest.approx(
            [
                0.12,
                0.0,
                0.20,
            ]
        )
        # Exercise the public rotating delta path with only its midpoint reachable.
        monkeypatch.setattr(
            Model, "ik", lambda self, target, **kw: (target, target[0] <= 0.06, 0.0)
        )
        halfway = policy.execute_host_tool(
            "move_delta",
            {
                "arm": "right",
                "dxyz": [0.10, 0.0, 0.0],
                "rotation_vector_world": [0.0, 0.0, 0.1],
            },
        )
        assert halfway.data["tool_result"]["status"] == "completed_ik_half_step"
        assert halfway.data["tool_result"]["goal_reached"] is False
        assert "execution" not in halfway.data
        assert halfway.data["state"]["arms"]["right"]["tcp_xyz"] == pytest.approx(
            [
                0.17,
                0.0,
                0.20,
            ]
        )
    finally:
        policy.close()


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
        (0.0200, 0.0, False),  # TCP close, joint configuration outside 1 degree.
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
        assert client.call("cancel", token=token)
        result = future.result(timeout=5)
    assert result["status"] == "operator_stopped"
    assert result["control"]["ready"]
    assert not client.call("cancel", token=token)


@pytest.mark.parametrize(
    "miss_m, angle_deg, speed, expected_ok",
    [
        (0.004, 0.0, 0.0, True),
        (0.005, 0.0, 0.0, True),
        (0.0, 3.0, 0.0, True),
        (0.0, 3.1, 0.0, True),
        (0.015, 18.0, 0.0, True),
        (0.006, 0.0, 0.0, True),
        (0.015, 0.0, 0.0, True),
        (0.0151, 0.0, 0.0, False),
        (0.10, 0.0, 0.0, False),
        (0.0, 6.0, 0.0, True),
        (0.0, 6.1, 0.0, True),
        (0.0, 18.0, 0.0, True),
        (0.0, 18.1, 0.0, False),
        (0.005758, 1.668, 0.0, True),
        (0.0, 0.0, 0.2, False),
    ],
)
def test_motion_timeout_rechecks_goal_before_unlock(
    station, tmp_path, monkeypatch, miss_m, angle_deg, speed, expected_ok
):
    config, _, clients = station
    client = clients["left"]
    before = client.observe()
    status = before["control"]
    unlocked = []
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(config, clients["right"]),
        molmo=Molmo(),
        config=config,
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    try:

        def acknowledge(name):
            assert name == "acknowledge_unsettled"
            unlocked.append(name)
            return status

        read_feedback = client.observe

        def observe():
            sample = read_feedback()
            sample["state"]["joint_velocities_rad_s"][0] = speed
            return sample

        monkeypatch.setattr(client, "observe", observe)
        monkeypatch.setattr(client, "call", acknowledge)
        monkeypatch.setattr(
            client,
            "command",
            lambda *args, **kwargs: {
                "ok": False,
                "status": "not_reached",
                "command_sent": True,
                "control": status,
                "feedback": before["state"],
            },
        )
        receipt = toolkit._command(
            "left",
            "move_delta",
            before,
            target=np.array([0.12 + miss_m, 0, 0.20]),
            orientation=Rotation.from_euler("x", angle_deg, degrees=True),
        )
        assert bool(unlocked) == expected_ok
        assert receipt.data["ok"] == expected_ok
        arrived = expected_ok and miss_m <= 0.005 and angle_deg <= 3.0
        assert receipt.data["goal_reached"] == arrived
        if expected_ok:
            assert receipt.data["status"] == (
                "completed_within_tolerance" if arrived else "completed_with_pose_error"
            )
        assert receipt.execution_uncertain != expected_ok
        observed = toolkit.get_env_state(
            command={"action": "move_delta"}, result=receipt.to_dict(), elapsed_s=0.0
        )
        assert "execution" not in observed.data
    finally:
        toolkit.close()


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
    operation = _ToolOperation(False, True, threading.Condition())
    operation.cancel_event.set()
    with monkeypatch.context() as patch:
        patch.setattr(
            "robots.arx5.env_client.current_tool_operation", lambda: operation
        )
        receipt = client.command("move_delta", before, dxyz=[0, 0, 0.03])
    assert receipt["status"] == "operator_cancelled" and not receipt["command_sent"]
    assert client.command("move_delta", before, dxyz=[0, 0, 0.03])["ok"]


def test_toolkit_pre_dispatch_rejections_include_structured_status(
    station, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    config, arms, clients = station
    snapshots = SnapshotClient(config, clients["right"])
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=snapshots,
        molmo=Molmo(),
        config=config,
        task_language="Check pre-dispatch rejections.",
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    policy = CodePolicyTools(toolkit, output_dir=tmp_path, exclude_tools=("observe",))
    try:
        policy.execute_host_tool("observe", {})
        bad_quat = policy.execute_host_tool(
            "move_pose",
            {"arm": "left", "xyz": [0.15, 0.0, 0.20], "quaternion_xyzw": [0, 0, 0, 0]},
        )
        assert bad_quat.is_error and not bad_quat.execution_uncertain
        assert bad_quat.data["status"] == "invalid_quaternion"
        assert bad_quat.data["command_sent"] is False
        assert bad_quat.data["execution"]["ok"] is False

        small_delta = policy.execute_host_tool(
            "move_delta",
            {
                "arm": "left",
                "dxyz": [0.001, 0.0, 0.0],
                "rotation_vector_world": [0.0, 0.0, 0.05],
            },
        )
        assert small_delta.is_error and not small_delta.execution_uncertain
        assert small_delta.data["status"] == "below_minimum_translation"
        assert small_delta.data["command_sent"] is False
        assert small_delta.data["execution"]["ok"] is False
        assert not arms["left"].commands
    finally:
        toolkit.close()


@pytest.mark.parametrize("side", ARMS)
def test_live_rgb_depth_progress_during_motion(station, side):
    config, arms, clients = station
    client = clients[side]
    before = client.observe()
    snapshots = SnapshotClient(config, clients["right"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        moving = pool.submit(client.command, "move_delta", before, dxyz=[0.1, 0.0, 0.0])
        assert arms[side].dispatched.wait(2)
        try:
            metas, images = snapshots.live_images()
            assert all(im.startswith(b"\x89PNG") for im in images)
            assert [m["camera"] for m in metas] == list(CAMERAS)
            depth = snapshots.live_depth(metas[0]["observation_id"], "head")
            assert np.allclose(depth, 0.1)
            progress = client.call("get_motion_progress")
            assert progress["phase"] == "streaming"
            assert client.call("get_cached_state")["motion_id"] == progress["motion_id"]
            assert not moving.done()
        finally:
            assert client.call("cancel", token=before["control"]["token"])
        result = moving.result(timeout=5)
    assert result["status"] == "operator_stopped"
    assert result["motion_id"] == progress["motion_id"]
    assert client.call("get_motion_progress")["phase"] == "operator_stopped"


def test_live_depth_is_frame_bound_and_expires(station):
    config, _, _ = station
    config.live_observation.history_size = 1
    devices = {name: StubCamera(name) for name in CAMERAS}
    hub = cameras.CameraFrameHub(devices, config)
    old = hub.live()["observation_id"]
    hub.live()
    with pytest.raises(ValueError, match="Expired"):
        hub.depth(frame_id=old, camera="head")


@pytest.mark.parametrize(
    "case,expected",
    [
        ("knob", "stationary_contact"),
        ("empty", "completed"),
        ("drifting", "not_reached"),
        ("no_travel", "not_reached"),
        ("arm_shift", "not_reached"),
        ("partial_open", "not_reached"),
    ],
)
def test_gripper_waits_for_stable_contact(monkeypatch, case, expected):
    from robots.arx5 import hardware

    clock = [0.0]
    arm = Arm("right")
    if case == "partial_open":
        arm.opening = 0.0

    def advance(dt):
        clock[0] += dt
        if case == "drifting":
            arm.opening -= 0.10 * dt
        elif case == "knob" and clock[0] >= 0.4:
            arm.opening = 1.21

    def command(values):
        arm.opening = {"no_travel": 5.0, "empty": values[0]}.get(case, 1.5)
        if case == "arm_shift":
            arm.xyz[0] += 0.01

    monkeypatch.setattr(motion, "monotonic", lambda: clock[0])
    monkeypatch.setattr(hardware, "monotonic", lambda: clock[0])
    monkeypatch.setattr(motion, "sleep", advance)
    monkeypatch.setattr(arm, "command_gripper", command)
    controller = motion.Arx5Motion(arm, Model())
    result = controller.set_gripper(
        token=controller.control_state()["token"],
        mode="open" if case == "partial_open" else "close",
    )
    assert result["status"] == expected
    assert result["ok"] == result["control"]["ready"] == (expected != "not_reached")
    if case == "knob":
        assert 1.0 <= clock[0] < 1.3
        assert result["feedback"]["gripper_position_rad"] == 1.21
    elif expected == "not_reached":
        assert clock[0] >= motion._SETTLE_TIMEOUT_S


@pytest.mark.parametrize(
    "flags,enabled",
    [([], True), (["--early-recheck"], True), (["--no-early-recheck"], False)],
)
def test_motion_service_recheck_defaults(monkeypatch, tmp_path, flags, enabled):
    arm = Arm("right")
    monkeypatch.setattr(env_server, "open_arm", lambda **_: nullcontext(arm))
    monkeypatch.setattr(motion, "make_kinematics", lambda _: Model())
    limits = {}

    def serve(facade, **kwargs):
        limits.update(facade.observe()["motion_limits"])

    monkeypatch.setattr(Arx5StatusFacade, "serve", serve)
    env_server.main(
        [
            "--arm",
            "right",
            "--can-port",
            arm.can_port,
            "--port",
            "0",
            "--lock-dir",
            str(tmp_path),
            "--enable-motion",
            *flags,
        ]
    )
    assert limits["early_recheck"] is enabled
    assert limits["final_tcp_m"] == limits["final_j6_m"] == 0.015
    assert limits["final_angle_deg"] == 18.0
    assert limits["partial_recheck"] is enabled


@pytest.mark.parametrize("enabled,expected_time", [(True, 0.7), (False, 4.1)])
def test_stationary_near_miss_stays_blocked(monkeypatch, enabled, expected_time):
    clock = [10.0]
    monkeypatch.setattr(motion, "monotonic", lambda: clock[0])
    monkeypatch.setattr(motion, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    arm = Arm("left")
    controller = motion.Arx5Motion(arm, Model(), early_recheck=enabled)
    from robots.arx5 import hardware

    monkeypatch.setattr(hardware, "monotonic", lambda: clock[0])
    result = controller._execute(
        lambda: None,
        lambda _: False,
        goal=(arm.xyz + [0.004, 0, 0], Rotation.identity()),
        settle_window_s=0.1,
    )
    assert result["status"] == "not_reached"
    assert not result["control"]["ready"]
    assert controller.progress()["plateau"]
    assert clock[0] - 10 == pytest.approx(expected_time, abs=0.11)


def test_live_camera_requires_timestamped_cache():
    with pytest.raises(RuntimeError, match="head: .*timestamped frame cache"):
        cameras.CameraFrameHub({"head": object()}, SimpleNamespace())


def test_rlinf_camera_exposes_timestamped_cache():
    driver = pytest.importorskip("rlinf.robotics.parts.cameras")
    info = driver.CameraInfo(name="head", serial_number="offline", enable_depth=True)
    camera = driver.Camera.of(info)
    assert camera._latest_frame is None


@pytest.mark.parametrize("age", [-1, 1])
def test_live_camera_rejects_stale_or_future_cache(age):
    camera = StubCamera("head")
    stale = SimpleNamespace(
        camera_info=camera.camera_info,
        depth_scale=camera.depth_scale,
        _latest_frame=(time.monotonic() - age, camera._latest_frame[1]),
    )
    config = SimpleNamespace(
        live_observation=SimpleNamespace(history_size=1, max_age_s=0.25),
        cameras={"head": SimpleNamespace(size=(9, 9), serial="head")},
    )
    with pytest.raises(ValueError, match="stale"):
        cameras.CameraFrameHub({"head": stale}, config).live()


@pytest.mark.parametrize("case", ["drift", "moving", "gap", "outside", "angle"])
def test_early_recheck_rejects_unconfirmed_plateau(monkeypatch, case):
    arm = Arm("right")
    controller = motion.Arx5Motion(arm, Model())
    clock = [0.0]

    def feedback(_arm):
        return {
            "observed_at_s": clock[0],
            "joint_velocities_rad_s": [0.1 if case == "moving" else 0.0] * 6,
            "tcp_xyz_m": [
                0.007
                if case == "outside"
                else (0.0048 - clock[0] * 0.0006 if case == "drift" else 0.004),
                0,
                0,
            ],
            "tcp_quaternion_xyzw": [0, 0, 0, 1],
        }

    monkeypatch.setattr(motion, "read_state", feedback)
    monkeypatch.setattr(motion, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        motion,
        "sleep",
        lambda dt: clock.__setitem__(0, clock[0] + (0.3 if case == "gap" else dt)),
    )
    monkeypatch.setattr(motion, "_SETTLE_TIMEOUT_S", 1.5)
    settled, _ = controller._wait_for_settle(
        lambda _: False,
        0,
        goal=(
            np.zeros(3),
            Rotation.from_euler("x", 7 if case == "angle" else 0, degrees=True),
        ),
    )
    assert not settled and clock[0] >= 1.5
    assert not controller.progress()["plateau"]


@pytest.mark.parametrize("side", ARMS)
def test_observer_reads_live_frames_while_action_waits_for_receipt(
    station, tmp_path, monkeypatch, side
):
    config, arms, clients = station
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    entered, release = threading.Event(), threading.Event()
    settle = motion.Arx5Motion._wait_for_settle

    def pause(self, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return settle(self, *args, **kwargs)

    monkeypatch.setattr(motion.Arx5Motion, "_wait_for_settle", pause)
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(config, clients["right"]),
        molmo=Molmo(),
        config=config,
        only_arm=side,
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    other = "right" if side == "left" else "left"
    try:
        blocked = toolkit.execute_tool("set_gripper", {"arm": other, "mode": "close"})
        assert blocked.data["tool_result"]["status"] == "arm_disabled"
        assert arms[other].opening == 5
        reference = toolkit.snapshot_observation_images()
        order = ["head", f"{side}_wrist", f"{other}_wrist"]
        assert [v["camera"] for v in reference[0]] == order
        with ThreadPoolExecutor(max_workers=1) as pool:
            action = pool.submit(
                toolkit.execute_tool, "move_delta", {"arm": side, "dxyz": [0.01, 0, 0]}
            )
            try:
                assert entered.wait(3)
                live, images = toolkit.capture_live_observation_images()
                assert [v["camera"] for v in live] == order
                assert len(images) == 3
                assert live[0]["observation_id"] != reference[0][0]["observation_id"]
                assert toolkit.snapshot_observation_images() == reference
                assert not action.done()
            finally:
                release.set()
            result = action.result(timeout=5)
        assert result.data["tool_result"]["status"] == "completed"
        final, pngs = toolkit.snapshot_observation_images()
        assert result.data["state"]["observation_id"] == final[0]["observation_id"]
        assert final[0]["observation_id"] != reference[0][0]["observation_id"]
        assert [v["camera"] for v in final] == order
        assert len(set(pngs)) == len(order)
        for camera, png in zip(order, pngs, strict=True):
            assert toolkit.state.load_bytes(f"{camera}.png") == png
    finally:
        toolkit.close()


def test_toolkit_cancellation_stops_active_rpc_without_replay(
    station, tmp_path, monkeypatch
):
    config, arms, clients = station
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(config, clients["right"]),
        molmo=Molmo(),
        config=config,
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    calls = []
    send = clients["right"].command

    def count(name, *args, **kwargs):
        calls.append(name)
        return send(name, *args, **kwargs)

    monkeypatch.setattr(clients["right"], "command", count)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(
                toolkit.execute_tool,
                "move_delta",
                {"arm": "right", "dxyz": [0.1, 0, 0]},
            )
            assert arms["right"].dispatched.wait(3)
            toolkit.cancel_active_and_wait()
            task.result(timeout=5)
        assert (
            clients["right"].call("get_motion_progress")["phase"] == "operator_stopped"
        )
        assert calls == ["move_delta"]
        assert not arms["left"].commands
    finally:
        toolkit.close()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("angle, expected", [(0.0499, True), (0.0501, False)])
def test_cartesian_arrival_angle(side, angle, expected, monkeypatch):
    arm = Arm(side)
    controller = _motion(arm, Model())
    original = arm.command_joint_position

    def move_with_roll_error(target, duration):
        original(target, duration)
        arm.xyzrpy[0] += angle

    monkeypatch.setattr(arm, "command_joint_position", move_with_roll_error)
    monkeypatch.setattr(motion, "_SETTLE_TIMEOUT_S", 0.5)
    result = controller.move_delta(
        token=controller.control_state()["token"], dxyz=[0.01, 0, 0]
    )
    assert result["status"] == ("completed" if expected else "not_reached")
    assert not motion._pose_matches(
        motion.read_state(arm), arm.xyz, Rotation.identity()
    )


def test_final_recheck_and_legacy_station():
    from robots.arx5.observation import PoseError
    from robots.arx5.thresholds import BASELINE, from_observation

    assert from_observation({}) is BASELINE
    legacy = {"motion_limits": {"threshold_multiplier": 1}}
    assert from_observation(legacy, cartesian=True) is BASELINE
    limits = _motion(Arm("right"), Model()).limits()
    assert limits["early_recheck"] is True
    assert limits["arrival_rotation_rad"] == 0.05
    assert limits["final_angle_deg"] == 18.0
    fresh = from_observation({"motion_limits": limits}, cartesian=True)
    assert fresh.tracking_rad == 0.12
    assert fresh.lateness_s == 0.10
    assert fresh.stationary_rad_s == 0.08
    assert PoseError(0.015, 0.015, 18.0).within(fresh)
    assert not PoseError(0.0151, 0.015, 18.0).within(fresh)
    assert not PoseError(0.015, 0.0151, 18.0).within(fresh)
    assert not PoseError(0.015, 0.015, 18.1).within(fresh)
    previous = from_observation(
        {"motion_limits": {"final_angle_deg": 6.0}}, cartesian=True
    )
    miss = PoseError(0.005083, 0.003444, 0.928)
    assert miss.within(fresh) and not miss.within(previous)
    assert PoseError(0.005, 0.005, 6.0).within(previous)
    assert not PoseError(0.005, 0.005, 6.1).within(previous)
    partial = {"motion_limits": {"final_angle_deg": 18.0}}
    assert from_observation(partial, cartesian=True) is BASELINE
    assert from_observation({"motion_limits": limits}) is BASELINE
    assert not PoseError(0.006, 0.004, 2).within_tolerance


def test_home_residual_and_minimum_step():
    arm = Arm("left")
    ctrl = _motion(arm, Model())
    q = arm.read_joint_positions()
    goal = q.copy()
    goal[5] += np.deg2rad(1.027)
    token = ctrl.control_state()["token"]
    plan = ctrl.preview_joint_home(token=token, home=goal.tolist())
    assert not plan["already_home"]
    assert (
        ctrl.move_delta(token=token, dxyz=[0.0019, 0.0, 0.0])["status"]
        == "below_minimum_translation"
    )
    assert not arm.commands


@pytest.mark.parametrize(
    "tracking,late,accepted",
    [(0.11, 0.09, True), (0.13, 0.0, False), (0.0, 0.11, False)],
)
def test_stream_guard(monkeypatch, tracking, late, accepted):
    arm = Arm("left")
    ctrl = _motion(arm, Model())
    ticks = iter([0.0, 0.0, late])
    monkeypatch.setattr(motion, "monotonic", lambda: next(ticks, late))
    q = arm.read_joint_positions()
    expected = q.copy()
    expected[0] += tracking
    plan = {
        "duration_s": 0.03,
        "cruise_time": 0.02,
        "ramp": 0.01,
        "speed_scale": 1.0,
        "curve": lambda _: expected,
    }
    if accepted:
        ctrl._stream_path(plan)
        assert arm.commands[-1] == pytest.approx(expected)
    else:
        with pytest.raises(RuntimeError, match="timing or joint tracking"):
            ctrl._stream_path(plan)
        assert arm.commands[-1] == pytest.approx(q)


def test_independent_camera_service(station, monkeypatch):
    from robots.arx5.camera_server import CameraFacade

    config, _, clients = station
    port = pick_free_port()
    config.camera_endpoint = f"http://127.0.0.1:{port}"
    devices = {name: StubCamera(name) for name in CAMERAS}
    facade = CameraFacade(config, devices, clients)
    server = threading.Thread(
        target=facade.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": port},
        daemon=True,
    )
    server.start()
    snapshots = SnapshotClient(config, clients["right"])
    entered, release = threading.Event(), threading.Event()
    original = clients["right"].observe

    def delayed_pose():
        entered.set()
        assert release.wait(5)
        return original()

    monkeypatch.setattr(clients["right"], "observe", delayed_pose)
    monkeypatch.setattr(
        clients["right"], "call", lambda *a, **kw: pytest.fail("arm RPC")
    )
    try:
        wait_for_ready(snapshots._camera, timeout_s=5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(snapshots.capture)
            try:
                assert entered.wait(3)
                meta, images = snapshots.live_images()
                assert len(images) == 3
                depth = snapshots.live_depth(meta[0]["observation_id"], "head")
                assert depth[0, 0] == pytest.approx(0.1)
            finally:
                release.set()
            assert tuple(pending.result(timeout=5).frames) == CAMERAS
    finally:
        snapshots._camera.call("shutdown")
        snapshots.close()
        server.join(timeout=5)


def test_tracking_uses_calibrated_gripper_center():
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("y", -90, degrees=True).as_matrix()
    transform[:3, 3] = [0.1, 0.2, 0.3]
    config = motion.TrackingConfig(transform, np.array([0.12, 0, 0]), True)
    assert config.eligible(np.array([0.1, 0, 0]), 0)
    for delta in (None, [0, 0, 0.1], [-0.1, 0, 0], [0.16, 0, 0], [0.01, 0, 0]):
        assert not config.eligible(delta, 0)
    tracker = motion.PathTracking(config, Model(), False)
    q = np.zeros(6)
    actual = np.array([0, 0, 0, 0, 0, np.pi / 2])
    sample = tracker.sample(0, 0, q, actual)
    assert sample["reference_tcp_m"] == pytest.approx([0.1, 0.2, 0.42])
    assert sample["measured_tcp_m"] == pytest.approx([0.1, 0.32, 0.3])
    assert sample["z_lag_mm"] == pytest.approx(120)
    assert sample["angle_error_deg"] == pytest.approx(90)


@pytest.fixture
def run_lift(monkeypatch):
    from robots.arx5 import hardware

    def run(*, mode, opening=5.0, fault=None):
        arm = Arm("right")
        arm.opening = opening
        tracking = (
            motion.TrackingConfig(np.eye(4), np.zeros(3), mode == 2) if mode else None
        )
        ctrl = motion.Arx5Motion(arm, Model(), tracking=tracking)
        now = 0.0
        commands = []

        def advance(dt):
            nonlocal now
            now += dt
            goal = commands[-1][2]
            if fault == "stall":
                return
            arm.xyz += (goal[:3] - arm.xyz) * (1 - np.exp(-dt / 0.18))
            if fault == "drift":
                arm.xyz[0] = 0.006
            if fault == "cancel":
                ctrl.cancel_event.set()

        monkeypatch.setattr(hardware, "monotonic", lambda: now)
        monkeypatch.setattr(motion, "monotonic", lambda: now)
        monkeypatch.setattr(motion, "sleep", advance)
        arm.command_joint_position = lambda q, dt: commands.append(
            (
                now,
                dt,
                q.tolist(),
            )
        )
        motion_id = ctrl.begin_motion()
        result = ctrl.move_delta(
            token=ctrl.control_state()["token"], dxyz=[0.0, 0.0, 0.10]
        )
        trace = ctrl.last_tracking_trace()
        if mode:
            assert trace["motion_id"] == motion_id
            assert trace["tracking"] == result["tracking"]
            assert trace["samples"][-1] == ctrl.progress()["tracking_sample"]
            json.dumps(trace, allow_nan=False)
        else:
            assert not trace and "tracking" not in result
        return result, commands

    return run


def test_adaptive_lift_stays_on_checked_path(run_lift):
    baseline, original = run_lift(mode=0)
    recorded, observed = run_lift(mode=1)
    loaded, carrying = run_lift(mode=2, opening=1.0)
    paced, commands = run_lift(mode=2)
    assert baseline["ok"] and recorded["ok"] and loaded["ok"] and paced["ok"]
    assert original == observed == carrying
    assert not loaded["tracking"]["adaptive_lift"]
    assert 0 < paced["tracking"]["delay_ms"] <= 1000
    assert paced["tracking"]["peak_tcp_mm"] < recorded["tracking"]["peak_tcp_mm"]
    assert commands[-1][2] == pytest.approx(original[-1][2])
    assert np.all(np.diff([q[2] for _, _, q in commands]) >= -1e-9)
    assert all(dt > 0 and not any(q[:2] + q[3:]) for _, dt, q in commands)
    assert (
        paced["feedback"]["observed_at_s"]
        >= commands[-1][0] + commands[-1][1] + 0.1 - 1e-9
    )


@pytest.mark.parametrize("fault", ["stall", "drift", "cancel"])
def test_adaptive_lift_holds_without_retry(run_lift, fault):
    result, commands = run_lift(mode=2, fault=fault)
    assert not result["ok"]
    assert commands[-1][0] < 0.6
    assert commands[-1][2][2] < 0.205
    if fault == "cancel":
        assert result["status"] == "operator_stopped"
    else:
        assert "adaptive lift" in result["error"]
        assert not result["control"]["ready"]


def test_tracking_budget_is_finite():
    config = motion.TrackingConfig(np.eye(4), np.zeros(3), True)
    tracker = motion.PathTracking(config, Model(), True)
    with pytest.raises(RuntimeError, match="time budget"):
        for tick in range(60):
            q = np.array([0.0, 0.0, 0.001 * tick, 0.0, 0.0, 0.0])
            tracker.sample(0.04 * tick, 0.02 * tick, q + [0, 0, 0.007, 0, 0, 0], q)
            tracker.pace(0.04, 1.0)
    assert 0.95 <= tracker.delay_s <= 1.0


@pytest.mark.parametrize(
    "use_worker, turn_deg",
    [
        (False, 0),
        (False, 12.5),
        pytest.param(
            True,
            0,
            marks=pytest.mark.skipif(
                sys.platform != "linux" or shutil.which("nono") is None,
                reason="Linux nono worker required",
            ),
        ),
    ],
)
def test_shortfall_holds_and_replans_without_replaying(
    station, tmp_path, monkeypatch, use_worker, turn_deg
):
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    config, arms, clients = station
    arm = arms["left"]
    send = arm.command_joint_position

    def obstruct(target, duration):
        send(target, duration)
        arm.xyz = arm.xyz.copy()
        arm.xyz[0] = min(arm.xyz[0], 0.02)
        if turn_deg:
            arm.xyzrpy = arm.xyzrpy.copy()
            arm.xyzrpy[0] = min(arm.xyzrpy[0], np.deg2rad(turn_deg / 2))

    monkeypatch.setattr(arm, "command_joint_position", obstruct)
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(config, clients["right"]),
        molmo=Molmo(),
        config=config,
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    policy = CodePolicyTools(toolkit, output_dir=tmp_path, exclude_tools=("observe",))
    try:
        initial = policy.execute_host_tool("observe", {})
        if use_worker:
            cell = policy.execute_tool(
                "python",
                {
                    "code": 'r = robo.move_pose(arm="left", xyz=[.16,0.,.20])\nrobo.set_gripper(arm="right",mode="close")'
                },
            )
            assert not cell.execution_uncertain
            assert len(policy.last_cell_calls) == 1, cell.data
            assert "Replan" in cell.data["exception"]["message"]
            projected = project_call_result(policy.last_cell_calls[0])["result"]
            assert projected["replan_required"]
            assert projected["tool_result"]["goal_reached"] is False
            receipt = policy.last_cell_calls[0]["result"]
        else:
            args = {"arm": "left", "dxyz": [0.04, 0.0, 0.0]}
            if turn_deg:
                args["rotation_vector_world"] = [np.deg2rad(turn_deg), 0.0, 0.0]
            result = policy.execute_host_tool("move_delta", args)
            assert not result.execution_uncertain, result.data
            receipt = result.data
        assert receipt["status"] == "partial" and receipt["replan_required"]
        native = receipt["tool_result"]
        assert native["status"] == "stationary_partial" and native["hold_sent"]
        assert not native["ok"] and not native["goal_reached"]
        assert native["tcp_error_mm"] == pytest.approx(20.0)
        assert native["orientation_error_deg"] == pytest.approx(turn_deg / 2)
        assert arm.commands[-1][3] == pytest.approx(np.deg2rad(turn_deg / 2))
        assert receipt["state"]["arms"]["left"]["controller_ready"]
        assert (
            initial.data["state"]["observation_id"]
            != receipt["state"]["observation_id"]
        )
        assert len(receipt["images"]) == 3
        assert all(
            view["observation_id"] == receipt["state"]["observation_id"]
            for view in receipt["images"]
        )
        assert arm.commands[-1][0] == pytest.approx(0.02)
        assert arms["right"].opening == 5.0
        count = len(arm.commands)
        for method, kwargs in (
            ("move_delta", {"dxyz": [0.02, 0.0, 0.0]}),
            ("set_gripper", {"mode": "close"}),
        ):
            blocked = policy.execute_host_tool(method, {"arm": "left", **kwargs})
            assert blocked.data["tool_result"]["status"] == "blocked_path"
        assert len(arm.commands) == count and arm.opening == 5.0
        if use_worker:
            again = policy.execute_tool(
                "python", {"code": 'robo.move_delta(arm="left",dxyz=[-.02,0.,0.])'}
            )
            assert again.data["exception"] is None
        else:
            policy.execute_host_tool(
                "move_delta", {"arm": "left", "dxyz": [-0.02, 0.0, 0.0]}
            )
        assert arm.xyz[0] == pytest.approx(0.0)
    finally:
        policy.close()


@pytest.mark.parametrize(
    "failure",
    [
        "no_progress",
        "off_path",
        "off_arc",
        "slip",
        "missing_hold",
        "drift",
        "stale",
        "after_ack",
    ],
)
def test_unverified_shortfall_stops_execution(station, tmp_path, monkeypatch, failure):
    config, arms, clients = station
    client = clients["left"]
    before = client.observe()
    toolkit = Arx5Toolkit(
        clients=clients,
        snapshots=SnapshotClient(config, clients["right"]),
        molmo=Molmo(),
        config=config,
        output_dir=tmp_path,
        dashboard_events=NullDashboardEventSink(),
    )
    arm = arms["left"]
    arm.xyz[0] = 0 if failure == "no_progress" else 0.02
    if failure == "off_path":
        arm.xyz[1] = 0.013
    if failure == "off_arc":
        arm.xyzrpy[0] = np.deg2rad(10)
    if failure == "slip":
        arm.opening -= 0.04
    feedback = client.observe()["state"]
    blocked = {"ready": False, "token": None}
    acknowledged = []
    read = client.observe

    def observe():
        current = read()
        if not acknowledged:
            current["control"] = blocked
        if failure == "stale":
            current["state"]["observed_at_s"] = feedback["observed_at_s"]
        if failure == "drift" or (failure == "after_ack" and acknowledged):
            current["state"]["tcp_xyz_m"][0] += 0.004
        return current

    def acknowledge(name, *, motion_id):
        assert name == "acknowledge_unsettled" and motion_id == "test"
        acknowledged.append(name)
        return before["control"]

    monkeypatch.setattr(client, "observe", observe)
    monkeypatch.setattr(client, "call", acknowledge)
    monkeypatch.setattr(
        client,
        "command",
        lambda *args, **kwargs: {
            "ok": False,
            "status": "not_reached",
            "motion_id": "test",
            "command_sent": True,
            "hold_sent": failure != "missing_hold",
            "feedback": feedback,
            "control": blocked,
        },
    )
    try:
        result = toolkit._command(
            "left",
            "move_delta",
            before,
            target=np.array([0.16, 0, 0.2]),
            orientation=Rotation.identity(),
        )
        assert result.execution_uncertain and not result.data.get("replan_required")
        assert bool(acknowledged) == (failure == "after_ack")
        assert result.data["status"] == (
            "execution_unknown" if acknowledged else "not_reached"
        )
    finally:
        toolkit.close()
