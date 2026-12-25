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

"""Offline contracts for RoboCasa live-task VLA execution."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from components.models.rldx.server import _normalize_legacy_processor_geometry
from components.sim.robocasa.env_server import DEFAULT_CAMS, RoboCasaEnvFacade
from components.tools.flywheel.flywheel import select_vla_segments
from components.tools.flywheel.reader import iter_trajectories, read_array
from robots.robocasa.env_client import RoboCasaEnvClient
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robocasa.prompt_bundle import code_system_prompt, system_prompt
from robots.robocasa.toolkit import RoboCasaToolkit, _capture_robocasa_call
from rpent.components.env.action_spec import box_action_spec
from rpent.components.env.facade import BaseEnvFacade
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.utils import format_prompt
from rpent.session import EnvState, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture
from rpent.tools import Toolkit, ToolResult, iter_tools
from rpent.tools.direct_action import direct_action_tool
from rpent.utils.rpc import RpcError


class _RecordingRldx:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        prompt: str,
        max_chunks: int,
        n_action_steps: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "prompt": prompt,
                "max_chunks": max_chunks,
                "n_action_steps": n_action_steps,
                **kwargs,
            }
        )
        return {"ok": True, "prompt": prompt, "status": "cap"}


def _fake_primitives(task_language: str) -> tuple[RoboCasaPrimitives, _RecordingRldx]:
    rldx = _RecordingRldx()
    primitives = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
    primitives.env = SimpleNamespace(
        current_raw_obs={"language": task_language},
        get_task_language=lambda: task_language,
    )
    primitives._rldx = rldx
    primitives._vla_desync = True
    primitives._recording = False
    primitives.record_frame = lambda: None
    return primitives, rldx


def test_prompt_requires_live_task_language_and_fresh_geometry(tmp_path: Path) -> None:
    rendered = format_prompt(
        system_prompt(),
        variables={
            "task_name": "OpenDrawer",
            "reference_tag": "OpenDrawer_s0",
            "memory_profile": "hf",
            "memory_dir": str(tmp_path / "results"),
        },
    )

    assert "live `task_language` verbatim" in rendered
    assert "never shorten/paraphrase" in rendered
    assert "only after two consecutive zero-contact" in rendered
    assert "rldx_skill" in rendered
    assert all(
        name in rendered for name in ("move_pose", "move_torso", "move_base_relative")
    )
    assert "previous episode" in rendered
    assert "{{" not in rendered
    for prompt in (rendered, format_prompt(code_system_prompt())):
        assert "positive lateral moves left (+Y)" in prompt


def test_vla_tool_schema_hides_historical_prompt_override() -> None:
    vla_specs = {
        spec.name: spec
        for spec in iter_tools(RoboCasaPrimitives)
        if spec.name.startswith("rldx_")
    }

    assert set(vla_specs) == {"rldx_skill", "rldx_arm"}
    for spec in vla_specs.values():
        schema = spec.input_schema
        assert schema["required"] == ["prompt"]
        assert "use_prompt" not in schema["properties"]
        assert "complete live task_language" in spec.description


def test_vla_always_uses_live_task_language_and_preserves_continuity() -> None:
    task_language = "Pick the squash up and place it in the microwave."
    primitives, rldx = _fake_primitives(task_language)

    first = primitives.rldx_skill(
        prompt="Pick the squash up.",
        use_prompt=True,
        max_chunks=3,
    ).data
    second = primitives.rldx_arm(
        prompt="Place it in the microwave.",
        use_prompt=True,
        max_chunks=4,
    ).data

    assert [call["prompt"] for call in rldx.calls] == [task_language, task_language]
    assert rldx.calls[0]["force_reset"] is True
    assert rldx.calls[1]["force_reset"] is False
    assert primitives._vla_desync is False
    assert first["effective_prompt"] == task_language
    assert first["effective_max_chunks"] == 3
    assert first["prompt_overridden"] is True
    assert first["requested_prompt"] == "Pick the squash up."
    assert second["effective_prompt"] == task_language
    assert second["effective_max_chunks"] == 4
    assert second["prompt_overridden"] is True


def test_environment_max_chunks_locks_the_formal_protocol(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "40")

    result = primitives.rldx_skill(prompt=task_language, max_chunks=70).data

    assert rldx.calls[0]["max_chunks"] == 40
    assert result["effective_max_chunks"] == 40


def test_ordinary_robocasa_keeps_default_max_chunks_at_70(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)
    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)

    result = primitives.rldx_skill(prompt=task_language).data

    assert rldx.calls[0]["max_chunks"] == 70
    assert result["effective_max_chunks"] == 70


def test_environment_locks_all_formal_rldx_runtime_values(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "40")
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RLDX_SETTLE_PATIENCE", "999")

    result = primitives.rldx_skill(
        prompt=task_language,
        max_chunks=2,
        n_action_steps=1,
        settle_patience=2,
    ).data

    assert rldx.calls[0]["max_chunks"] == 40
    assert rldx.calls[0]["n_action_steps"] == 8
    assert rldx.calls[0]["settle_patience"] == 999
    assert result["effective_max_chunks"] == 40
    assert result["effective_n_action_steps"] == 8
    assert result["effective_settle_patience"] == 999


def test_invalid_vla_budgets_return_errors_without_executing_rldx(
    monkeypatch,
) -> None:
    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)
    monkeypatch.delenv("RLDX_ACTION_STEPS_PER_CHUNK", raising=False)
    monkeypatch.delenv("RLDX_SETTLE_PATIENCE", raising=False)

    for arguments, parameter in (
        ({"max_chunks": 0}, "max_chunks"),
        ({"n_action_steps": 0}, "n_action_steps"),
        ({"settle_patience": 0}, "settle_patience"),
    ):
        primitives, rldx = _fake_primitives("Open the left drawer.")

        result = primitives.rldx_skill(
            prompt="Open the left drawer.",
            **arguments,
        ).data

        assert result == {
            "error": f"{parameter} must be positive; VLA was not executed"
        }
        assert rldx.calls == []


def test_matching_vla_prompt_is_reported_without_override() -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)

    result = primitives.rldx_skill(prompt=task_language, use_prompt=False).data

    assert rldx.calls[0]["prompt"] == task_language
    assert result["effective_prompt"] == task_language
    assert result["prompt_overridden"] is False
    assert "requested_prompt" not in result


def test_vla_does_not_run_without_environment_task_language() -> None:
    primitives, rldx = _fake_primitives("")

    result = primitives.rldx_skill(prompt="atomic fallback", use_prompt=True).data

    assert "task language is unavailable" in result["error"]
    assert rldx.calls == []
    assert primitives._vla_desync is True


def test_legacy_rldx_processor_null_geometry_uses_release_defaults(monkeypatch) -> None:
    processor = SimpleNamespace(
        image_max_area=None,
        image_resize_m=None,
        random_crop_fraction=None,
        random_rotation_angle=None,
        color_jitter_params=None,
    )
    calls = []

    def fake_build(candidate):
        calls.append((candidate.image_max_area, candidate.image_resize_m))
        return "train-transform", "eval-transform"

    monkeypatch.setattr(
        "components.models.rldx.server._build_processor_image_transforms",
        fake_build,
    )

    assert _normalize_legacy_processor_geometry(processor) is True
    assert processor.image_max_area == 65536
    assert processor.image_resize_m == 32
    assert processor.train_image_transform == "train-transform"
    assert processor.eval_image_transform == "eval-transform"
    assert calls == [(65536, 32)]


def test_current_rldx_processor_geometry_is_not_rebuilt(monkeypatch) -> None:
    processor = SimpleNamespace(image_max_area=131072, image_resize_m=64)

    def unexpected_build(candidate):
        raise AssertionError(f"unexpected transform rebuild for {candidate!r}")

    monkeypatch.setattr(
        "components.models.rldx.server._build_processor_image_transforms",
        unexpected_build,
    )

    assert _normalize_legacy_processor_geometry(processor) is False
    assert processor.image_max_area == 131072
    assert processor.image_resize_m == 64


class _Backend:
    action_dim = 12

    def __init__(self):
        self.executed = []
        self.reset_count = 0
        self.observation_reads = 0
        self.fail_at = None
        self.obs = {
            key: np.zeros(size)
            for key, size in (
                ("robot0_eef_pos", 3),
                ("robot0_eef_quat", 4),
                ("robot0_gripper_qpos", 2),
                ("robot0_base_pos", 3),
                ("robot0_base_quat", 4),
                ("robot0_base_to_eef_pos", 3),
                ("robot0_base_to_eef_quat", 4),
            )
        }

    def reset(self):
        self.reset_count += 1
        self.executed.clear()
        for value in self.obs.values():
            value.fill(0)
        self.obs["robot0_base_quat"][3] = 1.0
        return self.obs

    def _get_observations(self):
        self.observation_reads += 1
        return self.obs

    def step(self, action):
        self.executed.append(action.copy())
        count = len(self.executed)
        for value in self.obs.values():
            value.fill(count)
        if count == self.fail_at:
            raise RuntimeError("native step failed")
        return self.obs, float(count), False, {"count": count}

    def _check_success(self):
        return False

    def get_ep_meta(self):
        return {"lang": "Open the left drawer."}

    def render_camera(self, camera_name, height, width, depth=False):
        assert not depth
        rows = np.arange(height, dtype=np.uint8) + 10 * len(self.executed)
        return np.broadcast_to(rows[:, None, None], (height, width, 3)).copy()


class _VLA:
    def __init__(self):
        self.inputs = []

    def get_modality_config(self):
        return {"video_delta_indices": [-2, 0], "hist_maxlen": 3}

    def predict(self, obs, options):
        self.inputs.append((deepcopy(obs), deepcopy(options)))
        return {
            "action.end_effector_position": np.full((1, 4, 3), 0.25),
            "action.end_effector_rotation": np.full((1, 4, 3), 0.1),
            "action.gripper_close": np.array([[[0.2], [0.8], [0.4], [0.6]]]),
            "action.base_motion": np.tile([0.8, -0.8, 0.2, -0.2], (1, 4, 1)),
            "action.control_mode": np.full((1, 4, 1), 0.2),
        }


@pytest.fixture
def facade(monkeypatch):
    for name in (
        "RLDX_RESET_SEED",
        "RLDX_VIDEO_DIR",
        "RLDX_MAX_CHUNKS",
        "RLDX_ACTION_STEPS_PER_CHUNK",
        "RLDX_SETTLE_PATIENCE",
    ):
        monkeypatch.delenv(name, raising=False)
    facade = RoboCasaEnvFacade.__new__(RoboCasaEnvFacade)
    facade.env = _Backend()
    facade.cameras = DEFAULT_CAMS
    facade.camera_h = facade.camera_w = 4
    facade._meta = {"camera_h": 4, "camera_w": 4}
    facade.render_camera = facade.env.render_camera
    facade.grasp_contact = lambda: (False, None)
    facade.reassemble_env_action = lambda action: action
    facade.get_action_spec = lambda: {
        "default": box_action_spec(-np.ones(12), np.ones(12), "test action")
    }
    BaseEnvFacade.__init__(facade)
    return facade


def _primitives(env, tmp_path):
    primitives = RoboCasaPrimitives(env, tmp_path, 4, _VLA(), allow_reset=False)
    skill = primitives._rldx
    skill.VLA_OBS_RES = 4
    # Stand in for the optional RoboCasa converter; keep the skill's conversion call.
    skill._unmap = lambda fields: np.concatenate(
        [
            np.where(value >= 0.5, 1.0, -1.0)
            if key in ("action.gripper_close", "action.control_mode")
            else value
            for key, value in fields.items()
        ]
    )
    return primitives


@pytest.mark.parametrize(
    ("transport", "mode"),
    [
        ("socket", "capture"),
        ("http", "unwrapped"),
    ],
)
def test_robocasa_tools_capture_executed_actions_and_rldx_history(
    facade, transport, make_server_and_client, tmp_path, monkeypatch, mode
):
    state = EnvState(tmp_path)
    recording = mode == "capture"
    planner = None
    if recording:
        state.start_task(
            instruction="Open the left drawer.", config=Payload("test", {})
        )
        planner = state.register_planner(backend="api")
    monkeypatch.setattr("rpent.utils.templates.get_output_dir", lambda: tmp_path)
    toolkit = Toolkit(
        state=state,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    monkeypatch.setattr(
        toolkit, "get_env_state", lambda **kw: ToolResult(data=kw["result"])
    )

    def invoke(name, arguments):
        capture = None
        if recording:
            tool_id = state.register_tool_call(
                planner_id=planner, name=name, arguments=Payload("json", arguments)
            )
            capture = ToolCallCapture(state, tool_id)
        with capture.bind() if capture else nullcontext():
            result = toolkit.execute_tool(name, arguments).data
        assert "error" not in result
        return result

    with make_server_and_client(facade, transport) as rpc:
        client = RoboCasaEnvClient(rpc, expected_meta=facade._meta)
        env = (
            client
            if mode == "unwrapped"
            else CapturingEnvClient(
                client, state, capture_call=partial(_capture_robocasa_call, client)
            )
        )
        primitives = _primitives(env, tmp_path)
        assert primitives._rldx.env is env
        toolkit.add_tools(iter_tools(primitives))
        toolkit.add_tool(
            direct_action_tool(env.action_specs, primitives.execute_action)
        )
        invoke("set_gripper", {"steps": 1})
        result = invoke(
            "rldx_arm",
            {
                "prompt": "Open it",
                "max_chunks": 2,
                "n_action_steps": 2,
                "base_clip": 0.1,
                "settle_patience": 99,
            },
        )
        assert result["steps_applied"] == 4
        assert result["effective_prompt"] == "Open the left drawer."
        invoke("release", {"steps": 1})
        invoke("execute_action", {"values": [0.2] * 12})
        np.testing.assert_array_equal(client.last_obs["robot0_eef_pos"], [7] * 3)
        assert "images" not in client.last_obs
    assert facade.env.reset_count == 2
    assert len(facade.env.executed) == 7
    assert facade.env.observation_reads == 0
    np.testing.assert_allclose(facade.env.executed[1][7:11], [0.1, -0.1, 0.1, -0.1])
    assert [a[6] for a in facade.env.executed[1:5]] == [-1, 1, -1, 1]
    inputs = primitives._rldx._vla_client.inputs
    assert len(inputs) == 2
    for index, (observation, options) in enumerate(inputs):
        assert options == {"reset_memory": [index == 0]}
        assert observation["annotation.human.task_description"] == [
            "Open the left drawer."
        ]
        for camera in DEFAULT_CAMS:
            history = observation[f"video.{camera}"]
            assert history.shape == (1, 2, 4, 4, 3)
            for frame, count in enumerate((1, 1 + index * 2)):
                np.testing.assert_array_equal(
                    history[0, frame, :, 0, 0], np.arange(4)[::-1] + count * 10
                )
        for key, value in observation.items():
            if key.startswith("state."):
                np.testing.assert_array_equal(value, np.full_like(value, 1 + index * 2))
    if not recording:
        assert state.action_records() == state.prediction_records() == []
        assert not (tmp_path / "trajectories").exists()
        return

    state.end_task(status="completed", stop_reason="finish")
    root = state.save_planner_trajectory()
    trajectory = next(iter_trajectories(root))
    actions = trajectory["actions"]
    assert [a["source"] for a in actions] == ["tool_computed"] + ["vla"] * 4 + [
        "tool_computed",
        "direct",
    ]
    for index, (action, executed) in enumerate(
        zip(actions, facade.env.executed, strict=True)
    ):
        native = read_array(root, action["action"]["data"])
        assert native.dtype == np.float64
        np.testing.assert_array_equal(native, executed)
        before = action["before_observation"]["payload"]["data"]
        np.testing.assert_array_equal(
            read_array(root, before["robot0_eef_pos"]), [index] * 3
        )
        for camera in DEFAULT_CAMS:
            image = read_array(root, before["images"][camera])
            np.testing.assert_array_equal(
                image[:, 0, 0], np.arange(4)[::-1] + index * 10
            )
    first, second = trajectory["predictions"]
    assert first["instruction"] == second["instruction"] == "Open the left drawer."
    assert first["action_ids"] == [a["action_id"] for a in actions[1:3]]
    assert second["action_ids"] == [a["action_id"] for a in actions[3:5]]


def _install_arm_backend(env, monkeypatch):
    """Expose a TCP that rotates by 0.04 rad per step independently of raw observations."""
    arm = SimpleNamespace(
        name="OSC_POSE",
        input_type="delta",
        input_ref_frame="base",
        impedance_mode="fixed",
        origin_ori=Rotation.from_euler("z", np.pi / 2).as_matrix(),
        input_min=-np.ones(6),
        input_max=np.ones(6),
        output_min=-np.array([0.05] * 3 + [0.5] * 3),
        output_max=np.array([0.05] * 3 + [0.5] * 3),
    )
    controller = SimpleNamespace(
        name="HYBRID_MOBILE_BASE",
        part_controllers={"right": arm},
        _action_split_indexes={
            "right": (0, 6),
            "right_gripper": (6, 7),
            "base": (7, 10),
            "torso": (10, 11),
        },
    )
    env.robots = [
        SimpleNamespace(composite_controller=controller, eef_site_id={"right": 0})
    ]
    env.sim = SimpleNamespace(
        model=SimpleNamespace(_model=object()),
        data=SimpleNamespace(qpos=env.obs["robot0_eef_pos"], qvel=np.zeros(3)),
    )

    def forward(model, data):
        assert data is not env.sim.data
        data.site_xpos = np.array([[0, 0, 0.8]])
        data.site_xmat = (
            Rotation.from_euler("x", data.qpos[0] * 0.04).as_matrix().reshape(1, 9)
        )

    monkeypatch.setitem(
        sys.modules,
        "mujoco",
        SimpleNamespace(
            MjData=lambda model: SimpleNamespace(qpos=np.zeros(3), qvel=np.zeros(3)),
            mj_forward=forward,
        ),
    )
    return arm


def _install_mobile_backend(env, monkeypatch):
    """Supply Omron joint and actuator data at the simulator boundary."""
    _install_arm_backend(env, monkeypatch)
    mj = sys.modules["mujoco"]
    mj.mjtJoint = SimpleNamespace(mjJNT_SLIDE=2, mjJNT_HINGE=3)
    mj.mjtTrn = SimpleNamespace(mjTRN_JOINT=0)
    robot = env.robots[0]
    names = ["joint_mobile_forward", "joint_mobile_side", "joint_mobile_yaw"]
    robot.robot_model = SimpleNamespace(
        naming_prefix="robot0_",
        base=SimpleNamespace(naming_prefix=""),
        base_actuators=names,
    )

    class LegacyMobileBaseJointVelocityController:
        impedance_mode = "fixed"
        input_min, input_max = -1, 1
        control_freq = 20
        init_ori = np.eye(3)
        joint_names = names

    parts = robot.composite_controller.part_controllers
    parts["base"] = LegacyMobileBaseJointVelocityController()
    parts["torso"] = SimpleNamespace(
        name="JOINT_POSITION",
        input_type="delta",
        impedance_mode="fixed",
        position_limits=np.array([[0.02], [0.36]]),
        input_min=np.array([-1]),
        input_max=np.array([1]),
        output_min=np.array([-0.05]),
        output_max=np.array([0.05]),
    )
    joints = {name: SimpleNamespace(id=i) for i, name in enumerate(names)}
    joints["joint_torso_height"] = SimpleNamespace(
        name="joint_torso_height", type=[2], limited=[True], range=[0.0, 0.34]
    )
    bias = np.zeros((3, 10))
    bias[:, 2] = -1000
    env.sim.model._model = SimpleNamespace(
        joint=joints.__getitem__,
        actuator=joints.__getitem__,
        jnt_axis=np.eye(3),
        jnt_type=np.array([2, 2, 3]),
        jnt_dofadr=np.arange(3),
        dof_damping=np.zeros(3),
        dof_frictionloss=np.full(3, 250.0),
        actuator_trnid=np.arange(3)[:, None],
        actuator_trntype=np.zeros(3),
        actuator_biasprm=bias,
        actuator_gainprm=-bias[:, 2:3],
        actuator_gear=np.tile([1, 0, 0, 0, 0, 0], (3, 1)),
        actuator_ctrlrange=np.tile([-1.0, 1.0], (3, 1)),
    )
    arm_forward = mj.mj_forward

    def forward(model, data):
        arm_forward(model, data)
        data.xaxis = np.eye(3)
        height = 0.1 + 0.005 * data.qpos[0]
        data.body = {
            "base": SimpleNamespace(xmat=np.eye(3)),
            "robot0_link0": SimpleNamespace(
                xpos=np.array([0, 0, height]), xmat=np.eye(3)
            ),
        }.__getitem__
        measured = {name: SimpleNamespace(qvel=[0.0]) for name in names}
        measured["joint_mobile_yaw"].xanchor = np.array([data.qpos[0] * 0.01, 0, 0])
        measured["joint_torso_height"] = SimpleNamespace(qpos=[height])
        data.joint = measured.__getitem__

    mj.mj_forward = forward
    return parts


def test_mobile_state_limits_and_drive_validation_precede_execution(
    facade, monkeypatch
):
    parts = _install_mobile_backend(facade.env, monkeypatch)
    original = facade.env.sim.data.qpos.copy()
    assert facade.get_motion_state("torso")["limits_m"] == [0.02, 0.34]
    assert facade.get_motion_state("base")["state"]["xyyaw"] == [0, 0, 0]
    parts["torso"].input_type = "absolute"
    with pytest.raises(ValueError, match="fixed delta torso"):
        facade.get_motion_state("torso")
    facade.env.sim.model._model.actuator_gear[0, 0] = -1
    with pytest.raises(ValueError, match="velocity drive"):
        facade.get_motion_state("base")
    np.testing.assert_array_equal(facade.env.sim.data.qpos, original)
    assert not facade.env.executed


def test_arm_state_requires_qualified_osc_scaling_and_layout(facade, monkeypatch):
    arm = _install_arm_backend(facade.env, monkeypatch)
    arm.output_max[4] = 0.0
    with pytest.raises(ValueError, match="symmetric outputs"):
        facade.get_arm_control_state()
    facade.env.action_dim = 11
    with pytest.raises(ValueError, match="12-channel layout"):
        facade.get_arm_control_state()
    assert not facade.env.executed


def test_pose_motion_reads_fresh_frame_and_last_step_over_http(
    facade, make_server_and_client, tmp_path, monkeypatch
):
    arm = _install_arm_backend(facade.env, monkeypatch)
    with make_server_and_client(facade, "http") as rpc:
        client = RoboCasaEnvClient(rpc, expected_meta=facade._meta)
        prim = _primitives(client, tmp_path)
        for frame, command in [("base", [0, -0.12, 0]), ("world", [0.12, 0, 0])]:
            arm.input_ref_frame = frame
            client.reset()
            result = prim.move_delta(
                rotation_vector_world=[0.06, 0, 0], ori_tol=0.025, max_steps=1
            ).data
            assert result["reached"] and result["steps"] == 1
            assert result["orientation_error_rad"] == pytest.approx(0.02)
            assert result["eef"] == [0, 0, 0.8]
            np.testing.assert_array_equal(client.eef_pos, [1, 1, 1])
            np.testing.assert_allclose(facade.env.executed[0][3:6], command, atol=1e-12)
        arm.input_type = "absolute"
        with pytest.raises(RpcError, match="fixed delta OSC"):
            prim.move_delta(rotation_vector_world=[0.1, 0, 0])
        assert len(facade.env.executed) == 1


@pytest.mark.parametrize("signal", ["success", "done", "truncated"])
@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("set_gripper", {"steps": 5}),
        ("move_base", {"forward": 0.4, "steps": 15}),
        ("rotate_pitch", {"n": 12}),
        ("move_to", {"xyz": [0.1, 0, 0]}),
        ("move_delta", {"rotation_vector_world": [0.2, 0, 0]}),
        (
            "move_pose",
            {"quaternion_xyzw": Rotation.from_euler("x", 0.2).as_quat().tolist()},
        ),
        ("move_torso", {"delta_m": 0.04}),
        ("move_base_relative", {"relative_delta": [0.1, 0, 0]}),
    ],
)
def test_manual_motion_separates_episode_end_from_task_success(
    facade, make_server_and_client, tmp_path, monkeypatch, signal, tool_name, arguments
):
    _install_mobile_backend(facade.env, monkeypatch)
    native_step = facade.env.step

    def step(action):
        obs, reward, _, info = native_step(action)
        ended = len(facade.env.executed) == 2
        info["TimeLimit.truncated"] = ended and signal == "truncated"
        return obs, reward, ended and signal == "done", info

    facade.env.step = step
    facade.env._check_success = lambda: (
        signal == "success" and len(facade.env.executed) == 2
    )
    monkeypatch.setattr("rpent.utils.templates.get_output_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "robots.robocasa.tools._save_observation_artifacts", lambda *_: None
    )
    with make_server_and_client(facade, "socket") as rpc:
        client = RoboCasaEnvClient(rpc, expected_meta=facade._meta)
        toolkit = RoboCasaToolkit(
            runtime_kwargs={"env_client": client, "workdir": tmp_path, "hi_res": False},
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "memory"),
            state_output_dir=tmp_path,
        )
        state = toolkit.state
        state.start_task(instruction="Open drawer", config=Payload("test", {}))
        tool_id = state.register_tool_call(
            planner_id=state.register_planner(backend="api"),
            name=tool_name,
            arguments=Payload("json", arguments),
        )
        with ToolCallCapture(state, tool_id).bind():
            observation = toolkit.execute_tool(tool_name, arguments).data
        result = observation["log"]["result"]
        assert result["episode_terminal"]
        actions = state.action_records()
        snapshot = observation["state"]
        assert snapshot["torso_position_m"] == pytest.approx(0.11)
        assert snapshot["torso_limits_m"] == [0.02, 0.34]
        assert snapshot["tcp_position_world_m"] == [0, 0, 0.8]
        np.testing.assert_allclose(
            snapshot["tcp_quaternion_xyzw"], Rotation.from_euler("x", 0.08).as_quat()
        )
        if tool_name == "move_to":
            assert not result["reached"] and result["move_status"] == "episode_ended"
            assert all("arm_pose" not in a.result.data["info"] for a in actions)
        elif tool_name in {"move_delta", "move_pose"}:
            assert not result["reached"] and result["move_status"] == "episode_ended"
            assert result["orientation_error_rad"] == pytest.approx(0.12)
            assert all("arm_pose" in a.result.data["info"] for a in actions)
        elif tool_name in {"move_torso", "move_base_relative"}:
            assert not result["reached"] and result["move_status"] == "episode_ended"
            assert all("mobile_state" in a.result.data["info"] for a in actions)
            if tool_name == "move_torso":
                assert result["position_error_m"] == pytest.approx(0.03)
            else:
                assert result["position_error_m"] == pytest.approx(0.08)
        else:
            assert not result["completed"]
            assert all("arm_pose" not in a.result.data["info"] for a in actions)
        assert result["steps"] == len(actions) == len(facade.env.executed) == 2
        assert [a.result.data["info"]["task_success"] for a in actions] == [
            False,
            signal == "success",
        ]
        assert toolkit._primitives.recorded_frame_count() == 2
        assert (
            observation["success"]
            is observation["robocasa_terminated"]
            is (signal == "success")
        )
        assert toolkit.execute_tool("release", {}).data["log"]["result"]["steps"] == 0
        assert len(facade.env.executed) == 2
        client.reset()
        assert not client.motion_stopped
        _, _, _, info = client.step(np.zeros(12))
        assert not {"task_success", "arm_pose", "mobile_state"}.intersection(info)


@pytest.mark.parametrize("pose", [False, True])
def test_manual_motion_does_not_retry_a_failed_step(
    facade, make_server_and_client, tmp_path, monkeypatch, pose
):
    if pose:
        _install_arm_backend(facade.env, monkeypatch)
    with make_server_and_client(facade, "http") as rpc:
        client = RoboCasaEnvClient(rpc, expected_meta=facade._meta)
        primitives = _primitives(client, tmp_path)
        facade.env.fail_at = 2
        with pytest.raises(RpcError, match="native step failed"):
            if pose:
                primitives.move_delta(rotation_vector_world=[0.2, 0, 0])
            else:
                primitives.set_gripper(steps=5)
        assert len(facade.env.executed) == 2
        np.testing.assert_array_equal(client.eef_pos, [1, 1, 1])


def test_robocasa_failed_step_keeps_prior_steps_and_ends_prediction_scope(
    facade, make_server_and_client, tmp_path
):
    state = EnvState(tmp_path)
    state.start_task(
        instruction="Open drawer",
        config=Payload("test", {"arguments": {"robot_name": "robocasa"}}),
    )
    tool_id = state.register_tool_call(
        planner_id=state.register_planner(backend="api"),
        name="rldx_skill",
        arguments=Payload("json", {}),
    )
    capture = ToolCallCapture(state, tool_id)
    with make_server_and_client(facade, "http") as rpc:
        client = RoboCasaEnvClient(rpc, expected_meta=facade._meta)
        env = CapturingEnvClient(
            client, state, capture_call=partial(_capture_robocasa_call, client)
        )
        primitives = _primitives(env, tmp_path)
        facade.env.fail_at = 2
        with capture.bind():
            with pytest.raises(RpcError, match="native step failed"):
                primitives._rldx.run("Open drawer", max_chunks=1, n_action_steps=3)
            assert capture.prediction_id is None
            assert len(state.action_records()) == 1
            assert state.prediction_records()[0].action_ids == ["A1"]
            np.testing.assert_array_equal(
                client.last_obs["robot0_base_to_eef_pos"], np.full(3, 1)
            )
            np.testing.assert_array_equal(
                facade.env.obs["robot0_base_to_eef_pos"], np.full(3, 2)
            )
            primitives._rldx.run("Open drawer", max_chunks=1, n_action_steps=2)
            env.step(np.zeros(12))
    first, recovered, following, last = state.action_records()
    assert first.source == "vla" and last.source == "tool_computed"
    assert recovered.before_observation_id != first.after_observation_id
    before = state.get_observation(recovered.before_observation_id).payload
    assert before.data is None
    assert before.completeness == "partial"
    assert before.missing[""].reason == "capture_failed"
    assert following.before_observation_id == recovered.after_observation_id
    np.testing.assert_array_equal(
        state.get_observation(following.before_observation_id).payload.data[
            "robot0_base_to_eef_pos"
        ],
        np.full(3, 3),
    )
    state.end_task(
        status="completed",
        stop_reason="finish",
        result=Payload("test", {"environment_success": True}),
    )
    trajectory = next(iter_trajectories(state.save_planner_trajectory()))
    selected = select_vla_segments(trajectory)
    assert [
        (item["start_index"], item["stop_index"]) for item in selected["segments"]
    ] == [
        (0, 1),
        (2, 3),
    ]
    assert [item["action_id"] for item in selected["rejected"]] == [recovered.action_id]
