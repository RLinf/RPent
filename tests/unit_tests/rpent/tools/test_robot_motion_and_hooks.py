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

"""Contract tests for MotionToolProvider, EpisodeHooks, unified action_contract, and runtime client cleanup."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots.runtime import close_runtime_clients
from rpent.session import EnvState
from rpent.tools import EpisodeHooks, Toolkit, ToolResult, tool
from rpent.tools.execution import ToolCancelled
from rpent.tools.motion import servo_move_to
from rpent.tools.robot import (
    MOTION_ACTION_CONTRACT,
    ArmSpec,
    CalibratedFrame,
    DiskSnapshotStore,
    InMemoryObservationStore,
    MotionToolProvider,
    ObservationToolProvider,
    RobotSnapshot,
)


class _SyntheticRobot:
    spec = ArmSpec(
        arms=("default",),
        control_frame="sim_ee",
        dof_mode="3dof",
        max_steps_per_move=20,
        position_tol_m=0.01,
    )

    def __init__(self, check_cancelled: Callable[[], None] = lambda: None) -> None:
        self._pos = np.array([0.0, 0.0, 0.2], dtype=np.float64)
        self._grip = 1.0
        self._step = 0
        self._done = False
        self._check_cancelled = check_cancelled

    def capture(self) -> RobotSnapshot:
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        depth = np.ones((4, 4), dtype=np.float32)
        frame_head = CalibratedFrame(
            camera="head",
            step=0,
            world_frame_id="synthetic_world",
            rgb=rgb,
            depth_m=depth,
            intrinsics=np.eye(3, dtype=np.float64),
            camera_to_world=np.eye(4, dtype=np.float64),
            role="primary",
            is_primary=True,
        )
        frame_wrist = CalibratedFrame(
            camera="wrist",
            step=0,
            world_frame_id="synthetic_world",
            rgb=rgb,
            depth_m=depth,
            intrinsics=np.eye(3, dtype=np.float64),
            camera_to_world=np.eye(4, dtype=np.float64),
            role="wrist",
            is_primary=False,
        )
        return RobotSnapshot(
            step=self._step,
            proprio={
                "eef_position": self._pos.tolist(),
                "gripper_opening": self._grip,
            },
            frames={"head": frame_head, "wrist": frame_wrist},
            terminated=self._done,
            success=self._done,
        )

    def get_eef_pose(self, arm: str = "default") -> tuple[np.ndarray, None]:
        del arm
        return self._pos.copy(), None

    def step_cartesian(
        self,
        delta_xyz: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        del arm
        self._check_cancelled()
        self._pos = self._pos + np.clip(delta_xyz, -0.05, 0.05)
        if gripper is not None:
            self._grip = float(gripper)
        self._step += 1

    def set_gripper(
        self, value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        del arm
        self._check_cancelled()
        self._grip = float(value)
        self._step += steps
        return {"steps": steps, "gripper_opening": self._grip}

    def is_done(self) -> bool:
        return self._done


def test_motion_zero_step_gripper_6dof_bimanual_bounded_intent_and_dedup() -> None:
    """Zero-step gripper, 6-DoF PoseArmDriver, coordinated bimanual, BoundedMotionDriver, and servo dedup."""
    import rpent.tools.motion.move_to as legacy_move_to
    from rpent.spatial.orientation import rotmat_to_rotvec, rpy_to_rotmat

    assert legacy_move_to.servo_move_to is servo_move_to

    robot = _SyntheticRobot()
    motion_3dof = MotionToolProvider(arm=robot, gripper=robot)
    res_zero = motion_3dof.move_to([0.0, 0.0, 0.2], gripper=0.0, max_steps=10)
    assert res_zero.data["reached"] is True
    assert res_zero.data["steps"] >= 1
    assert res_zero.data["action_contract"] == MOTION_ACTION_CONTRACT
    assert robot._grip == 0.0

    with pytest.raises(ValueError, match="Unknown arm"):
        MotionToolProvider(arm=robot, arm_name="nonexistent")

    # 6-DoF PoseArmDriver
    class _SixDofRobot:
        spec = ArmSpec(
            arms=("default",),
            control_frame="panda_ee",
            dof_mode="6dof",
            max_steps_per_move=20,
            position_tol_m=0.005,
            rotation_tol_rad=0.02,
        )

        def __init__(self) -> None:
            self.pos = np.array([0.0, 0.0, 0.3], dtype=np.float64)
            self.rot = np.eye(3, dtype=np.float64)
            self.grip = 1.0

        def get_eef_pose(self, arm: str = "default") -> tuple[np.ndarray, np.ndarray]:
            del arm
            return self.pos.copy(), self.rot.copy()

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "default",
            gripper: float | None = None,
        ) -> None:
            del arm
            self.pos = self.pos + np.clip(delta_xyz, -0.05, 0.05)
            if gripper is not None:
                self.grip = float(gripper)

        def step_pose(
            self,
            delta_xyz: np.ndarray,
            delta_rotvec: np.ndarray,
            *,
            arm: str = "default",
            gripper: float | None = None,
        ) -> None:
            del arm
            self.pos = self.pos + np.clip(delta_xyz, -0.05, 0.05)
            angle = float(np.linalg.norm(delta_rotvec))
            if angle > 1e-9:
                step_ang = min(angle, 0.4)
                axis = delta_rotvec / angle
                k = np.array(
                    [
                        [0.0, -axis[2], axis[1]],
                        [axis[2], 0.0, -axis[0]],
                        [-axis[1], axis[0], 0.0],
                    ]
                )
                delta_r = (
                    np.eye(3)
                    + np.sin(step_ang) * k
                    + (1.0 - np.cos(step_ang)) * (k @ k)
                )
                self.rot = delta_r @ self.rot
            if gripper is not None:
                self.grip = float(gripper)

        def is_done(self) -> bool:
            return False

    class _SimpleHooks:
        def capture(
            self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
        ) -> ToolResult:
            del command, result, elapsed_s
            return ToolResult(data={"obs": True})

        def initial_observation(self) -> ToolResult | None:
            return None

        def episode_status(self) -> dict[str, Any] | None:
            return None

        def solved(self) -> bool:
            return False

    arm6 = _SixDofRobot()
    tk6 = Toolkit(memory=None, include_common_tools=False, hooks=_SimpleHooks())
    tk6.mount(MotionToolProvider(arm=arm6, include_move_delta=True))
    try:
        decl6 = tk6.get_tool("move_to")
        assert decl6 is not None
        assert "6-DoF" in decl6.description
        assert "target_rpy" in decl6.input_schema["properties"]
        out6 = tk6.execute_tool(
            "move_to",
            {
                "target_xyz": [0.05, 0.0, 0.3],
                "target_rpy": [0.0, 0.0, 0.5],
                "gripper": 0.2,
            },
        )
        assert not out6.is_error
        # Unified action_contract stamped at top-level even on observation_mode="auto" success.
        assert out6.data["action_contract"] == MOTION_ACTION_CONTRACT
        tr6 = out6.data["tool_result"]
        assert tr6["reached"] is True
        assert tr6["action_contract"] == MOTION_ACTION_CONTRACT
        assert tr6["rotation_error_rad"] < 0.02
        assert (
            np.linalg.norm(
                rotmat_to_rotvec(rpy_to_rotmat([0.0, 0.0, 0.5]) @ arm6.rot.T)
            )
            < 0.02
        )
        assert arm6.grip == 0.2
    finally:
        tk6.close()

    # Coordinated bimanual driver
    class _BimanualRobot:
        spec = ArmSpec(
            arms=("left", "right"),
            control_frame="dual_ee",
            dof_mode="3dof",
            max_steps_per_move=15,
            position_tol_m=0.01,
        )

        def __init__(self) -> None:
            self.pos = {
                "left": np.array([-0.2, 0.0, 0.3], dtype=np.float64),
                "right": np.array([0.2, 0.0, 0.3], dtype=np.float64),
            }
            self.ticks = 0

        def get_eef_pose(self, arm: str = "left") -> tuple[np.ndarray, None]:
            return self.pos[arm].copy(), None

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "left",
            gripper: float | None = None,
        ) -> None:
            raise AssertionError("CoordinatedArmDriver must use step_arms()")

        def step_arms(self, commands: Any) -> None:
            self.ticks += 1
            for arm_name, (delta_xyz, _rot, _grip) in commands.items():
                self.pos[arm_name] = self.pos[arm_name] + np.clip(
                    delta_xyz, -0.05, 0.05
                )

        def set_gripper(
            self, value: float, *, arm: str = "left", steps: int = 10
        ) -> dict[str, Any]:
            return {"arm": arm, "gripper": value, "steps": steps}

        def is_done(self) -> bool:
            return False

    dual = _BimanualRobot()
    tk_dual = Toolkit(memory=None, include_common_tools=False, hooks=_SimpleHooks())
    tk_dual.mount(MotionToolProvider(arm=dual, gripper=dual))
    try:
        assert [t.name for t in tk_dual.list_tools()] == ["move_to", "set_gripper"]
        res_dual = tk_dual.execute_tool(
            "move_to",
            {
                "targets": [
                    {"arm": "left", "target_xyz": [-0.15, 0.0, 0.3]},
                    {"arm": "right", "target_xyz": [0.15, 0.0, 0.3]},
                ]
            },
        )
        assert not res_dual.is_error
        assert res_dual.data["action_contract"] == MOTION_ACTION_CONTRACT
        assert res_dual.data["tool_result"]["reached"] is True
        assert dual.ticks == 1
        assert tk_dual.execute_tool(
            "move_to",
            {"targets": [{"arm": "center", "target_xyz": [0.0, 0.0, 0.3]}]},
        ).is_error
    finally:
        tk_dual.close()

    # Multi-arm driver without CoordinatedArmDriver fails fast.
    class _MissingCoord:
        spec = ArmSpec(arms=("left", "right"), dof_mode="3dof")

        def get_eef_pose(self, arm: str = "left") -> tuple[np.ndarray, None]:
            del arm
            return np.zeros(3), None

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "left",
            gripper: float | None = None,
        ) -> None:
            del delta_xyz, arm, gripper

        def is_done(self) -> bool:
            return False

    with pytest.raises(TypeError, match="CoordinatedArmDriver"):
        MotionToolProvider(arm=_MissingCoord())

    # BoundedMotionDriver dispatches one server-side bounded intent.
    class _ServerBoundedRobot:
        spec = ArmSpec(arms=("default",), control_frame="server_ee", dof_mode="3dof")

        def __init__(self) -> None:
            self.intent_calls = 0

        def get_eef_pose(self, arm: str = "default") -> tuple[np.ndarray, None]:
            del arm
            return np.zeros(3), None

        def step_cartesian(
            self,
            delta_xyz: np.ndarray,
            *,
            arm: str = "default",
            gripper: float | None = None,
        ) -> None:
            raise AssertionError("BoundedMotionDriver must bypass step_cartesian()")

        def execute_move_to(
            self,
            target_xyz: np.ndarray,
            *,
            arm: str = "default",
            target_rotmat: np.ndarray | None = None,
            gripper: float | None = None,
            max_steps: int = 100,
            position_tol_m: float = 0.005,
            rotation_tol_rad: float = 0.02,
            convergence: Any = None,
        ) -> dict[str, Any]:
            del (
                arm,
                target_rotmat,
                gripper,
                max_steps,
                position_tol_m,
                rotation_tol_rad,
                convergence,
            )
            self.intent_calls += 1
            return {
                "status": "reached",
                "reached": True,
                "final_xyz": target_xyz.tolist(),
                "distance_m": 0.0,
                "steps": 4,
                "stop_reason": None,
            }

        def is_done(self) -> bool:
            return False

    bounded = _ServerBoundedRobot()
    res_bounded = MotionToolProvider(arm=bounded).move_to([0.2, 0.1, 0.3], gripper=0.5)
    assert bounded.intent_calls == 1
    assert res_bounded.data["reached"] is True
    assert res_bounded.data["action_contract"] == MOTION_ACTION_CONTRACT


def test_action_contract_unified_across_success_error_cancel_and_preserve_false() -> (
    None
):
    """action_contract appears at top level on both success and failure even when preserve_result=False."""

    class _Hooks:
        def capture(
            self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
        ) -> ToolResult:
            del command, result, elapsed_s
            return ToolResult(data={"step": 1})

        def initial_observation(self) -> ToolResult | None:
            return None

        def episode_status(self) -> dict[str, Any] | None:
            return None

        def solved(self) -> bool:
            return False

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=False,
        action_contract="rpent.custom.v1",
    )
    def ok_move() -> ToolResult:
        return ToolResult(data={"ok": True})

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=False,
        action_contract="rpent.custom.v1",
    )
    def failing_move() -> ToolResult:
        raise RuntimeError("driver crashed")

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=False,
        action_contract="rpent.custom.v1",
    )
    def cancelled_move() -> ToolResult:
        raise ToolCancelled("stopped")

    tk = Toolkit(memory=None, include_common_tools=False, hooks=_Hooks())
    tk.add_tools((ok_move, failing_move, cancelled_move))
    try:
        ok = tk.execute_tool("ok_move", {})
        assert not ok.is_error
        assert ok.data["action_contract"] == "rpent.custom.v1"

        err = tk.execute_tool("failing_move", {})
        assert err.is_error
        assert err.execution_uncertain is True
        assert err.data["action_contract"] == "rpent.custom.v1"

        can = tk.execute_tool("cancelled_move", {})
        assert can.is_error
        assert can.data["code"] == "tool_cancelled"
        assert can.data["action_contract"] == "rpent.custom.v1"
    finally:
        tk.close()


def test_episode_hooks_capture_initial_state_and_image_delivery(tmp_path) -> None:
    """ObservationToolProvider implements EpisodeHooks and integrates cleanly with Toolkit(hooks=...)."""
    events: list[Any] = []

    class _Sink:
        enabled = True

        def emit(self, event: Any) -> None:
            events.append(event)

    robot = _SyntheticRobot()
    env_state = EnvState(tmp_path / "disk")
    disk_store = DiskSnapshotStore(env_state, cameras=("head", "wrist"))
    obs = ObservationToolProvider(disk_store, source=robot, include_observe=True)
    assert isinstance(obs, EpisodeHooks)

    tk = Toolkit(
        dashboard_events=_Sink(),
        state=env_state,
        memory=None,
        image_delivery="primary_only",
        hooks=obs,
    )
    tk.mount(obs)
    tk.mount(MotionToolProvider(arm=robot, gripper=robot))
    try:
        step0 = tk.capture_initial_state()
        assert len(events) == 1
        assert [meta.camera for _, meta in step0.iter_images()] == ["head"]

        init = tk.initial_observation()
        assert init is not None
        assert [meta.camera for _, meta in init.iter_images()] == ["head"]
        assert tk.solved() is False
        assert tk.episode_status() == {
            "done": False,
            "terminated": False,
            "truncated": False,
            "success": False,
        }

        # observe() has observation_mode="full" so it returns both cameras even under primary_only.
        observed = tk.execute_tool("observe", {})
        assert not observed.is_error
        assert [meta.camera for _, meta in observed.iter_images()] == ["head", "wrist"]
    finally:
        tk.close()


def test_close_runtime_clients_and_metaworld_borrows_clients(tmp_path) -> None:
    """Runtime owns client close() in reverse order; MetaWorld providers borrow clients without closing them."""
    order: list[str] = []

    class _Client:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail
            self.close_count = 0

        def close(self) -> None:
            self.close_count += 1
            order.append(self.name)
            if self.fail:
                raise RuntimeError(f"{self.name} boom")

    c1 = _Client("env")
    c2 = _Client("wam", fail=True)
    c3 = _Client("sam3")
    errors = close_runtime_clients(
        {
            "env_client": c1,
            "dup_env": c1,
            "wam_client": c2,
            "sam3_client": c3,
            "plain_str": "ignore",
            "none_val": None,
        }
    )
    assert order == ["sam3", "wam", "env"]
    assert c1.close_count == 1
    assert c2.close_count == 1
    assert c3.close_count == 1
    assert len(errors) == 1 and "wam_client" in errors[0]

    # MetaWorld toolkit borrows env_client & wam_client: toolkit.close() must NOT close them.
    from robots.metaworld.adapter import build_metaworld_toolkit

    obs_dict = {
        "rgb": np.zeros((4, 4, 3), np.uint8),
        "depth": np.ones((4, 4), np.float32),
        "eef_position": [0.0, 0.0, 0.1],
        "gripper_opening": 1.0,
        "instruction": "reach",
        "steps": 0,
        "terminated": False,
        "truncated": False,
        "camera": {
            "intrinsics": np.eye(3).tolist(),
            "position_world": [0.0, 0.0, 1.0],
            "rotation_world_from_camera": np.eye(3).tolist(),
            "clip_range": [0.05, 50.0],
        },
    }
    env = Mock()
    env.last_obs = obs_dict
    env.get_obs.return_value = obs_dict
    env.is_success.return_value = False
    wam = Mock()
    wam.predict = Mock()
    wam.reset = Mock()
    wam.is_stateless = True

    tk = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env, "wam_client": wam},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
        in_memory=True,
    )
    assert "wam_act" in {t.name for t in tk.list_tools()}
    tk.close()
    env.close.assert_not_called()
    wam.close.assert_not_called()


def test_dashboard_state_unwraps_motion_tool_result(tmp_path) -> None:
    """DashboardState surfaces reached/status/distance_m/steps from MotionToolProvider's tool_result."""
    from robots.metaworld.robot_spec import METAWORLD_DASHBOARD_SPEC
    from rpent.dashboard.events import RunStartedEvent
    from rpent.dashboard.state import DashboardState
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path)
    state = DashboardState(output_dir=tmp_path, dashboard_spec=METAWORLD_DASHBOARD_SPEC)
    state.shared_services_ready()
    state.submit_input("/rpent-task reach-v3 0")
    claimed = state.wait_for_task(timeout=0)
    assert claimed is not None
    state.emit(RunStartedEvent())

    store = InMemoryObservationStore(cameras=("head", "wrist"))
    robot = _SyntheticRobot()
    obs = ObservationToolProvider(store, source=robot)
    tk = Toolkit(memory=None, include_common_tools=False, hooks=obs)
    tk.mount(obs)
    tk.mount(MotionToolProvider(arm=robot, gripper=robot))
    tk.capture_initial_state()
    state.bind_toolkit(tk)
    state.set_planner_activity("idle", accepting_input=True)
    try:
        res = state.execute_primitive(
            "move_to", {"target_xyz": [0.05, 0.0, 0.2], "max_steps": 5}
        )
        assert not res.is_error
        assert res.data["tool_result"]["reached"] is True
        state.submit_input("continue")
        msg = state.claim_next_pending_message()
        assert msg is not None
        assert '"reached": true' in msg.text
        assert '"status": "reached"' in msg.text
        assert '"distance_m": 0.0' in msg.text
        assert '"steps": 1' in msg.text
    finally:
        tk.close()


def test_review_regressions_runtime_motion_image_delivery_and_action_contract(
    tmp_path,
) -> None:
    """F1/F3/F8/F12/F13/F15 regressions across runtime client teardown, MotionToolProvider, media, and Toolkit."""
    from rpent.components.env.client import BaseEnvClient
    from rpent.tools.media import CameraMetadata

    # F1: close_runtime_clients must skip BaseEnvClient subclasses (e.g. RoboDojoEnvClient).
    class _FakeBorrowedEnvClient(BaseEnvClient):
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _FakeModelClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    borrowed_env = _FakeBorrowedEnvClient()
    model_client = _FakeModelClient()
    assert (
        close_runtime_clients({"env": borrowed_env, "wam_client": model_client}) == []
    )
    assert borrowed_env.closed is False
    assert model_client.closed is True

    # F3 & F15: MotionToolProvider __init__ validation, yaw_only single get_eef_pose, zero-step orientation drift,
    # and multi-arm schema tightening (Literal arms, no target_rpy on 3-DoF, duplicate arms & NaN rejected pre-handler).
    class _BoundedYawOnly:
        spec = ArmSpec(arms=("default",), dof_mode="yaw_only")

        def get_eef_pose(self, arm: str = "default"):
            del arm
            return np.zeros(3), None

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper

        def execute_move_to(self, target_xyz, **kwargs):
            del target_xyz, kwargs
            return {"status": "reached", "reached": True, "steps": 1}

        def is_done(self) -> bool:
            return False

    with pytest.raises(TypeError, match="PoseArmDriver"):
        MotionToolProvider(arm=_BoundedYawOnly())

    class _YawArm:
        spec = ArmSpec(
            arms=("default",),
            control_frame="yaw_ee",
            dof_mode="yaw_only",
            max_steps_per_move=10,
            position_tol_m=0.01,
            rotation_tol_rad=0.05,
        )

        def __init__(self) -> None:
            self.pos = np.zeros(3, dtype=np.float64)
            self.rot = np.eye(3, dtype=np.float64)
            self.pose_reads = 0

        def get_eef_pose(self, arm: str = "default"):
            del arm
            self.pose_reads += 1
            return self.pos.copy(), self.rot.copy()

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper

        def step_pose(self, delta_xyz, delta_rotvec, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper
            # Rotate about Z by step angle.
            ang = float(np.clip(delta_rotvec[2], -0.5, 0.5))
            c, s = float(np.cos(ang)), float(np.sin(ang))
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            self.rot = rz @ self.rot

        def is_done(self) -> bool:
            return False

    yaw_arm = _YawArm()
    yaw_provider = MotionToolProvider(arm=yaw_arm)
    yaw_tool = yaw_provider.tools()[0]
    assert "yaw_error_rad" in yaw_tool.description
    assert "rotation_error_rad" not in yaw_tool.description
    yaw_res = yaw_provider.move_to_yaw([0.0, 0.0, 0.0], target_yaw=0.2, max_steps=5)
    assert yaw_res.data["reached"] is True
    # 2 iterations (initial read + post-step reached read) => exactly 2 reads, not 4.
    assert yaw_arm.pose_reads == 2

    # Zero-step gripper actuation causing orientation drift on 6-DoF must be detected.
    class _Drifting6Dof:
        spec = ArmSpec(
            arms=("default",),
            control_frame="panda_ee",
            dof_mode="6dof",
            max_steps_per_move=10,
            position_tol_m=0.01,
            rotation_tol_rad=0.05,
        )

        def __init__(self) -> None:
            self.rot = np.eye(3, dtype=np.float64)

        def get_eef_pose(self, arm: str = "default"):
            del arm
            return np.zeros(3, dtype=np.float64), self.rot.copy()

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper

        def step_pose(self, delta_xyz, delta_rotvec, *, arm="default", gripper=None):
            del delta_xyz, delta_rotvec, arm, gripper
            # Simulate wrist twisting 0.5 rad when closing gripper at rest.
            c, s = float(np.cos(0.5)), float(np.sin(0.5))
            self.rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

        def is_done(self) -> bool:
            return False

    drift_res = MotionToolProvider(arm=_Drifting6Dof()).move_to_6dof(
        [0.0, 0.0, 0.0], target_rpy=[0.0, 0.0, 0.0], gripper=0.0, max_steps=10
    )
    assert drift_res.data["reached"] is False
    assert drift_res.data["stop_reason"] == "gripper_drift"
    assert drift_res.data["rotation_error_rad"] > 0.4

    # Multi-arm 3-DoF schema omits target_rpy, constrains arm to Literal, rejects duplicate/NaN pre-handler.
    class _Dual3Dof:
        spec = ArmSpec(arms=("left", "right"), dof_mode="3dof", max_steps_per_move=10)

        def get_eef_pose(self, arm: str = "left"):
            del arm
            return np.zeros(3), None

        def step_cartesian(self, delta_xyz, *, arm="left", gripper=None):
            del delta_xyz, arm, gripper

        def step_arms(self, commands):
            del commands

        def set_gripper(self, value: float, *, arm: str = "left", steps: int = 10):
            return {"steps": steps, "gripper_opening": value}

        def is_done(self) -> bool:
            return False

    with pytest.raises(ValueError, match="include_move_delta"):
        MotionToolProvider(arm=_Dual3Dof(), include_move_delta=True)

    tk_dual = Toolkit(memory=None, include_common_tools=False)
    tk_dual._capture_observations = False
    tk_dual.mount(MotionToolProvider(arm=_Dual3Dof(), gripper=_Dual3Dof()))
    move_decl = tk_dual.get_tool("move_to")
    grip_decl = tk_dual.get_tool("set_gripper")
    assert move_decl is not None and grip_decl is not None
    arm_target_props = move_decl.input_schema["$defs"]["ArmTarget"]["properties"]
    assert arm_target_props["arm"]["enum"] == ["left", "right"]
    assert "target_rpy" not in arm_target_props
    assert grip_decl.input_schema["properties"]["arm"]["enum"] == ["left", "right"]
    assert "ArmSpec" not in grip_decl.input_schema["properties"]["arm"]["description"]

    # Duplicate arm, unknown arm, and NaN fail validation before handler: 0 budget used, execution_uncertain=False.
    for bad_args in (
        {
            "targets": [
                {"arm": "left", "target_xyz": [0.0, 0.0, 0.0]},
                {"arm": "left", "target_xyz": [0.0, 0.0, 0.0]},
            ]
        },
        {"targets": [{"arm": "center", "target_xyz": [0.0, 0.0, 0.0]}]},
        {"targets": [{"arm": "left", "target_xyz": [float("nan"), 0.0, 0.0]}]},
    ):
        err = tk_dual.execute_tool("move_to", bad_args)
        assert err.is_error
        assert err.execution_uncertain is False
    assert tk_dual.tool_calls_used == 0
    tk_dual.close()

    # F8 + F12 + F13: data["cameras"] reconciled under primary_only, native+observed filtered once,
    # action_contract preserved on empty data={} & serialization error, capture_initial_state rejects closed toolkit.
    png1 = b"\x89PNG\r\n\x1a\n" + b"1" * 16
    png2 = b"\x89PNG\r\n\x1a\n" + b"2" * 16

    class _ObsHooks:
        def capture(self, *, command, result, elapsed_s) -> ToolResult:
            del command, result, elapsed_s
            return ToolResult.from_images(
                data={"cameras": ["head", "wrist"]},
                images=[
                    (
                        png1,
                        CameraMetadata(
                            camera="head", step=0, image_shape=(4, 4), is_primary=True
                        ),
                    ),
                    (
                        png2,
                        CameraMetadata(
                            camera="wrist", step=0, image_shape=(4, 4), is_primary=False
                        ),
                    ),
                ],
            )

        def initial_observation(self) -> ToolResult | None:
            return None

        def episode_status(self) -> dict[str, Any] | None:
            return None

        def solved(self) -> bool:
            return False

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract="rpent.test.v1",
    )
    def empty_action() -> ToolResult:
        return ToolResult(data={})

    @tool(
        readonly=False,
        lock_group="robot",
        observation_mode="auto",
        preserve_result=True,
        action_contract="rpent.test.v1",
    )
    def extra_obs_action() -> ToolResult:
        return ToolResult.from_images(
            data={"cameras": ["aux"]},
            images=[
                (
                    png2,
                    CameraMetadata(
                        camera="aux", step=0, image_shape=(4, 4), is_primary=False
                    ),
                )
            ],
        )

    @tool(
        readonly=True,
        lock_group=None,
        observation_mode="none",
        action_contract="rpent.test.v1",
    )
    def nan_result() -> ToolResult:
        return ToolResult(data={"bad": float("nan")})

    tk_img = Toolkit(
        memory=None,
        include_common_tools=False,
        image_delivery="primary_only",
        hooks=_ObsHooks(),
    )
    tk_img.add_tools((empty_action, extra_obs_action, nan_result))
    try:
        res_empty = tk_img.execute_tool("empty_action", {})
        assert res_empty.data["action_contract"] == "rpent.test.v1"
        assert "tool_result" not in res_empty.data
        assert res_empty.data["cameras"] == ["head"]
        assert [meta.camera for _, meta in res_empty.iter_images()] == ["head"]

        res_extra = tk_img.execute_tool("extra_obs_action", {})
        # Single-pass primary_only across native+observed emits ONLY the primary image (not 2).
        assert [meta.camera for _, meta in res_extra.iter_images()] == ["head"]
        assert res_extra.data["tool_result"]["cameras"] == []
        assert res_extra.data["cameras"] == ["head"]

        res_nan = tk_img.execute_tool("nan_result", {})
        assert res_nan.is_error
        assert res_nan.data["code"] == "tool_result_serialization_failed"
        assert res_nan.data["action_contract"] == "rpent.test.v1"
    finally:
        tk_img.close()

    with pytest.raises(ToolCancelled):
        tk_img.capture_initial_state()


def test_blocking_and_minor_review_regressions_f17_to_f24() -> None:
    """F22/F23/F17/F18/F19/F20/F24 regressions: LingBot/Sam3/Molmo close, per-arm stall, observe guard, batch contracts."""
    from types import SimpleNamespace

    from components.models.lingbot.client import LingBotVLAClient
    from components.models.molmo.client import MolmoClient
    from components.models.sam3.client import Sam3Client
    from rpent.code_policy.toolkit import CodePolicyTools

    # F22: LingBotVLAClient (unopened + opened), Sam3Client, and MolmoClient close cleanly via close_runtime_clients.
    lingbot_unopened = LingBotVLAClient("127.0.0.1", 8000)
    assert close_runtime_clients({"vla_client": lingbot_unopened}) == []

    lingbot_opened = LingBotVLAClient("127.0.0.1", 8000)
    ws_closed: list[bool] = []
    lingbot_opened._transport._policy = SimpleNamespace(
        _ws=SimpleNamespace(close=lambda: ws_closed.append(True))
    )
    sam3_rpc = Mock()
    molmo_rpc = Mock()
    errors = close_runtime_clients(
        {
            "vla_client": lingbot_opened,
            "sam3_client": Sam3Client(sam3_rpc),
            "molmo_client": MolmoClient(molmo_rpc),
        }
    )
    assert errors == []
    assert ws_closed == [True]
    assert lingbot_opened._transport._policy is None
    sam3_rpc.close.assert_called_once()
    molmo_rpc.close.assert_called_once()

    # F23: Coordinated dual-arm move must NOT false-stall when one arm converges while the other's error rises.
    class _OpposingDualRobot:
        spec = ArmSpec(
            arms=("left", "right"),
            dof_mode="3dof",
            max_steps_per_move=25,
            position_tol_m=0.01,
        )

        def __init__(self) -> None:
            self.step_idx = 0
            self.pos = {
                "left": np.array([0.24, 0.0, 0.0], dtype=np.float64),
                "right": np.array([0.10, 0.0, 0.0], dtype=np.float64),
            }

        def get_eef_pose(self, arm: str = "left"):
            return self.pos[arm].copy(), None

        def step_cartesian(self, delta_xyz, *, arm="left", gripper=None):
            del delta_xyz, arm, gripper

        def step_arms(self, commands):
            del commands
            self.step_idx += 1
            if self.step_idx <= 8:
                # Left converges by 0.02m/step while right temporarily drifts away by 0.02m/step
                # (net sum unchanged => scalar-sum stall check falsely tripped at step 8).
                self.pos["left"][0] = max(0.0, self.pos["left"][0] - 0.02)
                self.pos["right"][0] += 0.02
            else:
                self.pos["left"][0] = max(0.0, self.pos["left"][0] - 0.02)
                self.pos["right"][0] = max(0.0, self.pos["right"][0] - 0.06)

        def is_done(self) -> bool:
            return False

    dual_oppose = _OpposingDualRobot()
    res_oppose = MotionToolProvider(arm=dual_oppose).move_to_multi(
        [
            {"arm": "left", "target_xyz": [0.0, 0.0, 0.0]},
            {"arm": "right", "target_xyz": [0.0, 0.0, 0.0]},
        ],
        max_steps=25,
    )
    assert res_oppose.data["reached"] is True
    assert res_oppose.data["stop_reason"] is None

    # F17: ObservationToolProvider(include_observe=True, source=None) fails fast in __init__.
    store = InMemoryObservationStore(cameras=("head", "wrist"))
    with pytest.raises(ValueError, match="ObservationSource"):
        ObservationToolProvider(store, source=None, include_observe=True)

    # F20: yaw_only + include_move_delta publishes 3-DoF description on move_delta without yaw_error_rad.
    class _YawDeltaArm:
        spec = ArmSpec(arms=("default",), dof_mode="yaw_only", max_steps_per_move=10)

        def get_eef_pose(self, arm: str = "default"):
            del arm
            return np.zeros(3), np.eye(3)

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper

        def step_pose(self, delta_xyz, delta_rotvec, *, arm="default", gripper=None):
            del delta_xyz, delta_rotvec, arm, gripper

        def is_done(self) -> bool:
            return False

    yaw_tools = {
        t.name: t
        for t in MotionToolProvider(arm=_YawDeltaArm(), include_move_delta=True).tools()
    }
    assert "yaw_error_rad" in yaw_tools["move_to"].description
    assert "yaw_error_rad" not in yaw_tools["move_delta"].description
    assert "3-DoF" in yaw_tools["move_delta"].description

    # F18: CodePolicyTools._read_observation_tool honors exclusive observe tool scheduling.
    robot = _SyntheticRobot()
    obs = ObservationToolProvider(store, source=robot, include_observe=True)
    tk_obs = Toolkit(memory=None, include_common_tools=False, hooks=obs)
    tk_obs.mount(obs)
    cp_obs = CodePolicyTools(tk_obs)
    read_obs = cp_obs._read_observation_tool()
    assert read_obs is not None and read_obs[0] == "observe"
    assert not read_obs[1].is_error
    cp_obs.close()
    tk_obs.close()

    # F19 & F24: action_contract stamped on ToolValidationError, ToolLimitExceeded, and readonly_batch errors.
    @tool(
        readonly=True,
        lock_group="robot",
        observation_mode="none",
        parallel_batchable=True,
        action_contract="rpent.contract.v1",
    )
    def checked_query(x: int) -> ToolResult:
        return ToolResult(data={"x": x})

    tk_c = Toolkit(memory=None, include_common_tools=False)
    tk_c.add_tool(checked_query)
    val_err = tk_c.execute_tool("checked_query", {"x": "not_int"})
    assert val_err.is_error and val_err.data["action_contract"] == "rpent.contract.v1"

    tk_c.set_tool_budget(1)
    assert not tk_c.execute_tool("checked_query", {"x": 1}).is_error
    lim_err = tk_c.execute_tool("checked_query", {"x": 2})
    assert lim_err.data["code"] == "tool_limit"
    assert lim_err.data["action_contract"] == "rpent.contract.v1"

    batch_out = tk_c.execute_readonly_batch(
        [("checked_query", {"x": "bad"}), ("checked_query", {"x": 3})]
    )
    assert batch_out[0].is_error
    assert batch_out[0].data["action_contract"] == "rpent.contract.v1"
    assert batch_out[1].data["code"] == "tool_limit"
    assert batch_out[1].data["action_contract"] == "rpent.contract.v1"
    tk_c.close()


def test_coordinated_multi_arm_drift_recovery_and_edge_invariants() -> None:
    """Per-arm stall windows allow drifted arms to recover, and direct calls reject invalid inputs."""

    class _DriftDualArm:
        spec = ArmSpec(
            arms=("left", "right"),
            dof_mode="3dof",
            max_steps_per_move=30,
            position_tol_m=0.005,
        )

        def __init__(self) -> None:
            self.step_count = 0
            self.left = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            self.right = np.array([0.10, 0.0, 0.0], dtype=np.float64)

        def get_eef_pose(self, arm: str = "default"):
            return (self.left.copy() if arm == "left" else self.right.copy()), None

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            raise NotImplementedError

        def step_arms(self, commands) -> None:
            self.step_count += 1
            self.right += np.clip(commands["right"][0], -0.01, 0.01)
            if self.step_count == 7:
                self.left = np.array([0.03, 0.0, 0.0], dtype=np.float64)
            else:
                self.left += np.clip(commands["left"][0], -0.005, 0.005)

        def is_done(self) -> bool:
            return False

    mp = MotionToolProvider(arm=_DriftDualArm())
    res = mp.move_to_multi(
        [
            {"arm": "left", "target_xyz": [0.0, 0.0, 0.0]},
            {"arm": "right", "target_xyz": [0.0, 0.0, 0.0]},
        ],
        max_steps=30,
    )
    assert res.data["reached"] is True
    assert res.data["stop_reason"] is None

    # Direct Python call with empty targets must reject instead of returning reached=True.
    with pytest.raises(ValueError, match="at least one"):
        mp.move_to_multi([], max_steps=5)

    # 6-DoF coordinated zero-step gripper re-check raises RuntimeError if rotation becomes None.
    class _NoneRotAfterGripDualArm:
        spec = ArmSpec(arms=("left", "right"), dof_mode="6dof", max_steps_per_move=10)

        def __init__(self) -> None:
            self.stepped = False

        def get_eef_pose(self, arm: str = "default"):
            del arm
            return np.zeros(3, dtype=np.float64), (
                None if self.stepped else np.eye(3, dtype=np.float64)
            )

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            raise NotImplementedError

        def step_arms(self, commands) -> None:
            del commands
            self.stepped = True

        def is_done(self) -> bool:
            return False

    mp_6dof = MotionToolProvider(arm=_NoneRotAfterGripDualArm())
    with pytest.raises(RuntimeError, match="rotation=None"):
        mp_6dof.move_to_multi(
            [
                {
                    "arm": "left",
                    "target_xyz": [0.0, 0.0, 0.0],
                    "target_rpy": [0.0, 0.0, 0.0],
                    "gripper": 0.0,
                }
            ],
            max_steps=5,
        )

    # Direct Python move_to_yaw rejects non-finite and boolean target_yaw before stepping.
    class _YawGuardArm:
        spec = ArmSpec(arms=("default",), dof_mode="yaw_only", max_steps_per_move=5)

        def __init__(self) -> None:
            self.steps = 0

        def get_eef_pose(self, arm: str = "default"):
            del arm
            return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)

        def step_cartesian(self, delta_xyz, *, arm="default", gripper=None):
            del delta_xyz, arm, gripper

        def step_pose(self, delta_xyz, delta_rotvec, *, arm="default", gripper=None):
            del delta_xyz, delta_rotvec, arm, gripper
            self.steps += 1

        def is_done(self) -> bool:
            return False

    yaw_arm = _YawGuardArm()
    mp_yaw = MotionToolProvider(arm=yaw_arm)
    for bad_yaw in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="target_yaw"):
            mp_yaw.move_to_yaw([0.0, 0.0, 0.0], target_yaw=bad_yaw, max_steps=5)
    assert yaw_arm.steps == 0


def _step_rotmat(
    rot: np.ndarray, rotvec: np.ndarray, max_ang: float = 0.3
) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle <= 1e-9:
        return rot
    step_ang = min(angle, max_ang)
    ax = rotvec / angle
    k = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return (np.eye(3) + np.sin(step_ang) * k + (1.0 - np.cos(step_ang)) * (k @ k)) @ rot


class _FakePoseArm:
    """Configurable single-arm driver covering 3dof, yaw_only, and 6dof servo tests."""

    def __init__(
        self,
        spec: ArmSpec,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        step_pos: float = 0.05,
        step_ang: float = 0.3,
        drift_on_zero_step: bool = False,
        done: bool = False,
    ) -> None:
        self.spec = spec
        self.pos = np.array(pos, dtype=np.float64)
        self.rot = np.eye(3, dtype=np.float64)
        self.grip = 1.0
        self.step_pos = step_pos
        self.step_ang = step_ang
        self.drift_on_zero_step = drift_on_zero_step
        self.done = done

    def get_eef_pose(self, arm: str = "default"):
        del arm
        return self.pos.copy(), (
            None if self.spec.dof_mode == "3dof" else self.rot.copy()
        )

    def step_cartesian(self, delta_xyz, *, arm="default", gripper=None) -> None:
        del arm
        if self.step_pos > 0:
            self.pos = self.pos + np.clip(delta_xyz, -self.step_pos, self.step_pos)
        if gripper is not None:
            self.grip = float(gripper)

    def step_pose(
        self, delta_xyz, delta_rotvec, *, arm="default", gripper=None
    ) -> None:
        del arm
        if self.drift_on_zero_step and np.linalg.norm(delta_xyz) == 0.0:
            self.pos = self.pos + np.array([0.05, 0.0, 0.0])
        elif self.step_pos > 0:
            self.pos = self.pos + np.clip(delta_xyz, -self.step_pos, self.step_pos)
        if self.step_ang > 0:
            self.rot = _step_rotmat(self.rot, delta_rotvec, self.step_ang)
        if gripper is not None:
            self.grip = float(gripper)

    def is_done(self) -> bool:
        return self.done


class _FakeDualArm:
    """Configurable coordinated dual-arm driver for 3dof/6dof convergence tests."""

    def __init__(
        self,
        spec: ArmSpec,
        *,
        init_pos: float = 0.0,
        step_fn: Callable[[_FakeDualArm, Any], None] | None = None,
        done: bool = False,
    ) -> None:
        self.spec = spec
        self.pos = {
            a: np.array([init_pos, 0.0, 0.0], dtype=np.float64) for a in spec.arms
        }
        self.rot = {a: np.eye(3, dtype=np.float64) for a in spec.arms}
        self.step_count = 0
        self._step_fn = step_fn
        self.done = done

    def get_eef_pose(self, arm: str = "left"):
        return self.pos[arm].copy(), (
            None if self.spec.dof_mode == "3dof" else self.rot[arm].copy()
        )

    def step_cartesian(self, delta_xyz, *, arm="left", gripper=None) -> None:
        raise AssertionError("CoordinatedArmDriver must use step_arms")

    def step_arms(self, commands: Any) -> None:
        self.step_count += 1
        if self._step_fn is not None:
            self._step_fn(self, commands)
            return
        for arm_name, (delta_xyz, delta_rotvec, _grip) in commands.items():
            self.pos[arm_name] = self.pos[arm_name] + np.clip(delta_xyz, -0.05, 0.05)
            if delta_rotvec is not None:
                self.rot[arm_name] = _step_rotmat(self.rot[arm_name], delta_rotvec, 0.3)

    def is_done(self) -> bool:
        return self.done


def test_motion_layering_and_arm_spec_validation() -> None:
    """Motion servo primitives live solely in rpent.tools.motion.move_to with strict DAG and input validation."""
    import subprocess
    import sys

    import rpent.tools.motion.move_to as move_to_mod
    import rpent.tools.robot as robot_pkg
    import rpent.tools.robot.motion as robot_motion_mod
    from rpent.tools.motion.move_to import ServoConvergence

    for sym_name in (
        "ServoConvergence",
        "ServoResult",
        "positive_finite",
        "servo_move_to",
    ):
        assert getattr(move_to_mod, sym_name).__module__ == "rpent.tools.motion.move_to"
        assert not hasattr(robot_pkg, sym_name)
    assert robot_motion_mod.MotionToolProvider is MotionToolProvider

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rpent.tools.motion.move_to; assert 'rpent.tools.robot' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    with pytest.raises(TypeError, match="ServoConvergence"):
        ArmSpec(convergence="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="settle_rot_speed"):
        ArmSpec(dof_mode="3dof", convergence=ServoConvergence(settle_rot_speed=0.05))
    for bad in (True, False, "0.01", b"0.01"):
        with pytest.raises(ValueError, match="position_tol_m"):
            ArmSpec(position_tol_m=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="rotation_tol_rad"):
            ArmSpec(rotation_tol_rad=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="settle_pos_speed"):
            ServoConvergence(settle_pos_speed=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="settle_rot_speed"):
            ServoConvergence(settle_rot_speed=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stall_pos_progress"):
            ServoConvergence(stall_pos_progress=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stall_rot_progress"):
            ServoConvergence(stall_rot_progress=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stall_pos_progress"):
        ServoConvergence(stall_pos_progress="bad")  # type: ignore[arg-type]
    norm_conv = ServoConvergence(
        settle_pos_speed=np.float32(0.01),
        settle_rot_speed=np.float32(0.02),
        stall_pos_progress=np.int64(0),
        stall_rot_progress=np.float32(0.005),
    )
    assert type(norm_conv.settle_pos_speed) is float
    assert type(norm_conv.settle_rot_speed) is float
    assert type(norm_conv.stall_pos_progress) is float
    assert type(norm_conv.stall_rot_progress) is float


def test_arm_spec_convergence_across_single_bounded_and_multi_arm() -> None:
    """ArmSpec.convergence applies across 3dof, yaw_only, BoundedMotionDriver, and coordinated multi-arm moves."""
    from rpent.spatial.orientation import rpy_to_rotmat
    from rpent.tools.motion.move_to import ServoConvergence

    # 3-DoF custom stall_steps=2 stops after 2 ticks instead of default 8.
    stuck = _FakePoseArm(
        ArmSpec(
            dof_mode="3dof",
            max_steps_per_move=20,
            position_tol_m=0.01,
            convergence=ServoConvergence(stall_steps=2, stall_pos_progress=0.005),
        ),
        step_pos=0.0,
    )
    stuck_res = (
        MotionToolProvider(arm=stuck).move_to([0.5, 0.0, 0.0], max_steps=20).data
    )
    assert (
        stuck_res["reached"] is False
        and stuck_res["stop_reason"] == "stalled"
        and stuck_res["steps"] == 2
    )

    # yaw_only with settle_rot_speed honors convergence on yaw moves and strips it on position-only/delta.
    yaw_mp = MotionToolProvider(
        arm=_FakePoseArm(
            ArmSpec(
                dof_mode="yaw_only",
                max_steps_per_move=10,
                position_tol_m=0.01,
                rotation_tol_rad=0.05,
                convergence=ServoConvergence(settle_rot_speed=0.05, stall_steps=3),
            ),
            step_ang=0.4,
        ),
        include_move_delta=True,
    )
    yaw_rot = yaw_mp.move_to_yaw([0.0, 0.0, 0.0], target_yaw=0.3, max_steps=10).data
    assert yaw_rot["reached"] is True and yaw_rot["steps"] >= 2
    assert (
        yaw_mp.move_to_yaw([0.03, 0.0, 0.0], target_yaw=None, max_steps=10).data[
            "reached"
        ]
        is True
    )
    assert yaw_mp.move_delta([0.02, 0.0, 0.0], max_steps=10).data["reached"] is True

    # BoundedMotionDriver resolves current xyz on target_xyz=None and receives convergence.
    b6_conv = ServoConvergence(
        settle_pos_speed=0.002, settle_rot_speed=0.03, stall_steps=5
    )
    seen: dict[str, Any] = {}

    class _Bounded6Dof(_FakePoseArm):
        def execute_move_to(
            self,
            target_xyz,
            *,
            arm="default",
            target_rotmat=None,
            gripper=None,
            max_steps=100,
            position_tol_m=0.005,
            rotation_tol_rad=0.02,
            convergence=None,
        ) -> dict[str, Any]:
            del arm, gripper, max_steps, position_tol_m, rotation_tol_rad
            seen.update(xyz=target_xyz.copy(), rot=target_rotmat, conv=convergence)
            return {
                "status": "reached",
                "reached": True,
                "final_xyz": target_xyz.tolist(),
                "distance_m": 0.0,
                "steps": 2,
                "stop_reason": None,
            }

    b6_mp = MotionToolProvider(
        arm=_Bounded6Dof(
            ArmSpec(dof_mode="6dof", max_steps_per_move=20, convergence=b6_conv),
            pos=(0.3, 0.4, 0.5),
        )
    )
    assert b6_mp.move_to_6dof(target_rpy=[0.0, 0.0, 0.6]).data["reached"] is True
    np.testing.assert_allclose(seen["xyz"], [0.3, 0.4, 0.5])
    np.testing.assert_allclose(seen["rot"], rpy_to_rotmat([0.0, 0.0, 0.6]))
    assert seen["conv"] == b6_conv
    b6_mp.move_to_6dof(target_xyz=[0.3, 0.4, 0.5])
    assert seen["conv"].settle_rot_speed is None

    # BoundedMotionDriver orientation-only move checks cancellation again after get_eef_pose().
    cancel_state = {"after_pose": False, "dispatched": False}

    class _CancelDuringPoseBounded(_Bounded6Dof):
        def get_eef_pose(self, arm: str = "default"):
            cancel_state["after_pose"] = True
            return super().get_eef_pose(arm)

        def execute_move_to(self, *args, **kwargs):
            cancel_state["dispatched"] = True
            return super().execute_move_to(*args, **kwargs)

    def _cancel_after_pose() -> None:
        if cancel_state["after_pose"]:
            raise ToolCancelled("cancelled during pose read")

    with pytest.raises(ToolCancelled, match="pose read"):
        MotionToolProvider(
            arm=_CancelDuringPoseBounded(
                ArmSpec(dof_mode="6dof", max_steps_per_move=10), pos=(0.1, 0.2, 0.3)
            ),
            check_cancelled=_cancel_after_pose,
        ).move_to_6dof(target_rpy=[0.0, 0.0, 0.2])
    assert cancel_state["dispatched"] is False

    # Multi-arm 3-DoF: stall_steps=None disables stall and settle_pos_speed requires settling tick.
    def _delayed_jump(arm: _FakeDualArm, commands: Any) -> None:
        del commands
        if arm.step_count == 11:
            for a in arm.pos:
                arm.pos[a] = np.zeros(3, dtype=np.float64)

    slow_dual = _FakeDualArm(
        ArmSpec(
            arms=("left", "right"),
            dof_mode="3dof",
            max_steps_per_move=20,
            position_tol_m=0.005,
            convergence=ServoConvergence(settle_pos_speed=0.002, stall_steps=None),
        ),
        init_pos=0.02,
        step_fn=_delayed_jump,
    )
    slow_res = (
        MotionToolProvider(arm=slow_dual)
        .move_to_multi(
            [
                {"arm": "left", "target_xyz": [0.0, 0.0, 0.0]},
                {"arm": "right", "target_xyz": [0.0, 0.0, 0.0]},
            ],
            max_steps=20,
        )
        .data
    )
    assert slow_res["reached"] is True and slow_res["steps"] == 12

    # Multi-arm 6-DoF: settle_rot_speed works on mixed (rotating + position-only) and all position-only moves.
    dual6_mp = MotionToolProvider(
        arm=_FakeDualArm(
            ArmSpec(
                arms=("left", "right"),
                dof_mode="6dof",
                max_steps_per_move=15,
                position_tol_m=0.01,
                rotation_tol_rad=0.05,
                convergence=ServoConvergence(settle_rot_speed=0.05, stall_steps=4),
            )
        )
    )
    mixed = dual6_mp.move_to_multi(
        [
            {
                "arm": "left",
                "target_xyz": [0.0, 0.0, 0.0],
                "target_rpy": [0.0, 0.0, 0.25],
            },
            {"arm": "right", "target_xyz": [0.03, 0.0, 0.0]},
        ],
        max_steps=15,
    ).data
    assert mixed["reached"] is True and mixed["steps"] >= 2
    assert (
        dual6_mp.move_to_multi(
            [
                {"arm": "left", "target_xyz": [0.02, 0.0, 0.0]},
                {"arm": "right", "target_xyz": [0.05, 0.0, 0.0]},
            ],
            max_steps=15,
        ).data["reached"]
        is True
    )


def test_6dof_orientation_only_and_zero_step_gripper_when_done() -> None:
    """Orientation-only 6-DoF holds xyz, validates pre-handler, and zero-step gripper honors is_done()."""
    from rpent.spatial.orientation import rotmat_to_rotvec, rpy_to_rotmat
    from rpent.tools.base import ToolRefusedError
    from rpent.tools.motion.move_to import ServoConvergence

    arm6 = _FakePoseArm(
        ArmSpec(
            control_frame="panda_ee",
            dof_mode="6dof",
            max_steps_per_move=20,
            position_tol_m=0.005,
            rotation_tol_rad=0.02,
            convergence=ServoConvergence(
                settle_pos_speed=0.01, settle_rot_speed=0.05, stall_steps=4
            ),
        ),
        pos=(0.15, -0.25, 0.40),
    )
    mp6 = MotionToolProvider(arm=arm6)
    captures: list[int] = []
    hooks = SimpleNamespace(
        capture=lambda **_: (
            captures.append(1) or ToolResult(data={"obs": len(captures)})
        ),
        initial_observation=lambda: None,
        episode_status=lambda: None,
        solved=lambda: False,
    )
    tk6 = Toolkit(memory=None, include_common_tools=False, hooks=hooks)
    tk6.mount(mp6)
    try:
        for bad_payload in (
            {},
            {"target_xyz": None, "target_rpy": None},
            {"target_rpy": [0.0, 0.0, 0.4], "extra": 1},
        ):
            err = tk6.execute_tool("move_to", bad_payload)
            assert err.is_error and err.execution_uncertain is False
            assert err.data["action_contract"] == MOTION_ACTION_CONTRACT
        assert tk6.tool_calls_used == 0 and captures == []

        with pytest.raises(ToolRefusedError, match="target_xyz"):
            mp6.move_to_6dof()

        rot_only = tk6.execute_tool(
            "move_to", {"target_rpy": [0.0, 0.0, 0.4], "gripper": 0.3}
        )
        tr = rot_only.data["tool_result"]
        assert not rot_only.is_error and tr["reached"] is True and tr["steps"] >= 3
        np.testing.assert_allclose(tr["final_xyz"], [0.15, -0.25, 0.40], atol=1e-5)
        assert tr["rotation_error_rad"] < 0.02 and arm6.grip == 0.3
        assert (
            np.linalg.norm(
                rotmat_to_rotvec(rpy_to_rotmat([0.0, 0.0, 0.4]) @ arm6.rot.T)
            )
            < 0.02
        )

        # Position-only 6-DoF strips settle_rot_speed and still honors settle_pos_speed.
        pos_only = tk6.execute_tool("move_to", {"target_xyz": [0.20, -0.25, 0.40]})
        assert not pos_only.is_error and pos_only.data["tool_result"]["reached"] is True
        assert pos_only.data["tool_result"]["steps"] >= 2

        # Zero-step orientation-only gripper actuation detects position drift from held xyz.
        arm6.drift_on_zero_step = True
        drift = mp6.move_to_6dof(
            target_xyz=None, target_rpy=[0.0, 0.0, 0.4], gripper=0.0, max_steps=10
        ).data
        assert (
            drift["reached"] is False
            and drift["stop_reason"] == "gripper_drift"
            and drift["distance_m"] > 0.04
        )
    finally:
        tk6.close()

    # Zero-step gripper request when is_done() is already True reports episode_ended (single & multi-arm).
    done_single = _SyntheticRobot()
    done_single._done = True
    single_out = (
        MotionToolProvider(arm=done_single, gripper=done_single)
        .move_to([0.0, 0.0, 0.2], gripper=0.0, max_steps=5)
        .data
    )
    assert (
        single_out["reached"] is False
        and single_out["status"] == single_out["stop_reason"] == "episode_ended"
    )
    assert done_single._grip == 1.0

    done_dual = _FakeDualArm(
        ArmSpec(arms=("left", "right"), dof_mode="3dof", max_steps_per_move=10),
        step_fn=lambda *_: (_ for _ in ()).throw(
            AssertionError("step_arms must not run")
        ),
        done=True,
    )
    dual_out = (
        MotionToolProvider(arm=done_dual)
        .move_to_multi(
            [{"arm": "left", "target_xyz": [0.0, 0.0, 0.0], "gripper": 0.0}],
            max_steps=5,
        )
        .data
    )
    assert (
        dual_out["reached"] is False
        and dual_out["status"] == dual_out["stop_reason"] == "episode_ended"
    )

    # Zero-step gripper returning steps=0 reports episode_ended if done, or gripper_not_actuated otherwise.
    class _ZeroStepGripper:
        def __init__(self, arm: _SyntheticRobot, *, end_episode: bool) -> None:
            self._arm = arm
            self._end_episode = end_episode

        def set_gripper(
            self, gripper: float, *, arm: str = "default", steps: int = 10
        ) -> dict[str, Any]:
            del gripper, arm, steps
            if self._end_episode:
                self._arm._done = True
            return {"steps": 0}

    zero_done_arm = _SyntheticRobot()
    zero_done_out = (
        MotionToolProvider(
            arm=zero_done_arm,
            gripper=_ZeroStepGripper(zero_done_arm, end_episode=True),
        )
        .move_to([0.0, 0.0, 0.2], gripper=0.0, max_steps=5)
        .data
    )
    assert (
        zero_done_out["reached"] is False
        and zero_done_out["status"] == zero_done_out["stop_reason"] == "episode_ended"
        and zero_done_out["steps"] == 0
    )

    zero_live_arm = _SyntheticRobot()
    zero_live_out = (
        MotionToolProvider(
            arm=zero_live_arm,
            gripper=_ZeroStepGripper(zero_live_arm, end_episode=False),
        )
        .move_to([0.0, 0.0, 0.2], gripper=0.0, max_steps=5)
        .data
    )
    assert (
        zero_live_out["reached"] is False
        and zero_live_out["status"] == "not_reached"
        and zero_live_out["stop_reason"] == "gripper_not_actuated"
        and zero_live_out["steps"] == 0
    )

    # Zero-step gripper actuation enforces settle_pos_speed/settle_rot_speed even within tolerance.
    class _JoltAtRestArm(_FakePoseArm):
        def step_pose(
            self,
            delta_xyz: np.ndarray,
            delta_rotvec: np.ndarray,
            *,
            arm: str = "default",
            gripper: float | None = None,
        ) -> None:
            del delta_xyz, delta_rotvec, arm, gripper
            self.pos = self.pos + np.array([0.004, 0.0, 0.0], dtype=np.float64)
            self.rot = rpy_to_rotmat([0.0, 0.0, 0.04]) @ self.rot

    jolt_single = _JoltAtRestArm(
        ArmSpec(
            dof_mode="3dof",
            position_tol_m=0.01,
            max_steps_per_move=10,
            convergence=ServoConvergence(settle_pos_speed=0.002),
        ),
        pos=(0.0, 0.0, 0.0),
    )
    jolt_single_out = (
        MotionToolProvider(arm=jolt_single)
        .move_to([0.0, 0.0, 0.0], gripper=0.0, max_steps=10)
        .data
    )
    assert (
        jolt_single_out["reached"] is False
        and jolt_single_out["stop_reason"] == "gripper_drift"
        and jolt_single_out["distance_m"] < 0.01
    )

    jolt_rot_arm = _JoltAtRestArm(
        ArmSpec(
            dof_mode="6dof",
            position_tol_m=0.05,
            rotation_tol_rad=0.1,
            max_steps_per_move=10,
            convergence=ServoConvergence(settle_rot_speed=0.02),
        ),
        pos=(0.0, 0.0, 0.0),
    )
    jolt_rot_out = (
        MotionToolProvider(arm=jolt_rot_arm)
        .move_to_6dof(
            target_xyz=[0.0, 0.0, 0.0],
            target_rpy=[0.0, 0.0, 0.0],
            gripper=0.0,
            max_steps=10,
        )
        .data
    )
    assert (
        jolt_rot_out["reached"] is False
        and jolt_rot_out["stop_reason"] == "gripper_drift"
        and jolt_rot_out["rotation_error_rad"] < 0.1
    )

    def _jolt_dual(arm: _FakeDualArm, commands: Any) -> None:
        del commands
        arm.pos["left"] = arm.pos["left"] + np.array(
            [0.004, 0.0, 0.0], dtype=np.float64
        )

    jolt_dual = _FakeDualArm(
        ArmSpec(
            arms=("left", "right"),
            dof_mode="3dof",
            position_tol_m=0.01,
            max_steps_per_move=10,
            convergence=ServoConvergence(settle_pos_speed=0.002),
        ),
        step_fn=_jolt_dual,
    )
    jolt_dual_out = (
        MotionToolProvider(arm=jolt_dual)
        .move_to_multi(
            [{"arm": "left", "target_xyz": [0.0, 0.0, 0.0], "gripper": 0.0}],
            max_steps=10,
        )
        .data
    )
    assert (
        jolt_dual_out["reached"] is False
        and jolt_dual_out["stop_reason"] == "gripper_drift"
        and jolt_dual_out["arms"]["left"]["distance_m"] < 0.01
    )
