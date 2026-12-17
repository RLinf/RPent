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
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.infra.inference.contracts import GroundResult
from robots.arx5 import cameras, motion, reset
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

    def get_observation(self, **_kwargs):
        return {
            "frame": np.full((9, 9, 3), [3, 2, 1], dtype=np.uint8),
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
        (0.006, 0.0, 0.0, False),
        (0.10, 0.0, 0.0, False),
        (0.0, 3.1, 0.0, False),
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
        assert receipt.data["goal_reached"] == expected_ok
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
