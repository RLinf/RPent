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

from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.models.rldx.server import _normalize_legacy_processor_geometry
from components.sim.robocasa.env_server import DEFAULT_CAMS, RoboCasaEnvFacade
from components.tools.flywheel.flywheel import select_vla_segments
from components.tools.flywheel.reader import iter_trajectories, read_array
from robots.robocasa.env_client import RoboCasaEnvClient
from robots.robocasa.primitives import RoboCasaPrimitives
from robots.robocasa.prompt_bundle import system_prompt
from robots.robocasa.rldx_skill import RLDXSkill
from robots.robocasa.toolkit import _capture_robocasa_call
from rpent.components.env.action_spec import box_action_spec
from rpent.components.env.facade import BaseEnvFacade
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.prompt.utils import format_prompt
from rpent.session import EnvState, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture
from rpent.tools import Toolkit, ToolResult, iter_tools
from rpent.tools.direct_action import direct_action_tool
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.utils.rpc import RpcError


class _RecordingRldx:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.desync: bool = True

    def run(
        self,
        prompt: str,
        max_chunks: int,
        n_action_steps: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        effective_reset = bool(kwargs.get("force_reset")) or self.desync
        self.desync = False
        self.calls.append(
            {
                "prompt": prompt,
                "max_chunks": max_chunks,
                "n_action_steps": n_action_steps,
                **kwargs,
                "force_reset": effective_reset,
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
    assert "previous episode" in rendered
    assert "{{" not in rendered


def test_vla_tool_schema_hides_historical_prompt_override() -> None:
    vla_specs = {
        tool.name: tool
        for tool in iter_tools(RoboCasaPrimitives)
        if tool.requires_action_model
    }

    assert set(vla_specs) == {"rldx_skill", "rldx_arm"}
    for spec in vla_specs.values():
        assert spec.requires_action_model is True
        schema = spec.input_schema
        assert schema["required"] == ["prompt"]
        assert "use_prompt" not in schema["properties"]
        assert schema["properties"]["max_chunks"]["minimum"] == 1
        assert schema["properties"]["max_chunks"]["maximum"] == 200
        assert schema["properties"]["max_chunks"]["default"] == 70
        assert "complete live task_language" in spec.description


def test_vla_always_uses_live_task_language_and_preserves_continuity() -> None:
    task_language = "Pick the squash up and place it in the microwave."
    primitives, rldx = _fake_primitives(task_language)

    first = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=3,
        use_prompt=True,
        prompt="Pick the squash up.",
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )
    second = primitives.run_rldx_skill(
        base_clip=0.1,
        max_chunks=4,
        use_prompt=True,
        prompt="Place it in the microwave.",
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )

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

    result = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=70,
        use_prompt=None,
        prompt=task_language,
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )

    assert rldx.calls[0]["max_chunks"] == 40
    assert result["effective_max_chunks"] == 40


def test_ordinary_robocasa_keeps_default_max_chunks_at_70(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)
    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)

    result = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=70,
        use_prompt=None,
        prompt=task_language,
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )

    assert rldx.calls[0]["max_chunks"] == 70
    assert result["effective_max_chunks"] == 70


def test_environment_locks_all_formal_rldx_runtime_values(monkeypatch) -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "40")
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "8")
    monkeypatch.setenv("RLDX_SETTLE_PATIENCE", "999")

    result = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=2,
        use_prompt=None,
        prompt=task_language,
        force_reset=False,
        n_action_steps=1,
        settle_patience=2,
        settle_eps=0.012,
    )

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

        result = primitives.run_rldx_skill(
            base_clip=None,
            use_prompt=None,
            prompt="Open the left drawer.",
            force_reset=False,
            settle_eps=0.012,
            **{
                "max_chunks": 70,
                "n_action_steps": 8,
                "settle_patience": 999,
                **arguments,
            },
        )

        assert result == {
            "error": f"{parameter} must be positive; VLA was not executed"
        }
        assert rldx.calls == []


def test_matching_vla_prompt_is_reported_without_override() -> None:
    task_language = "Open the left drawer."
    primitives, rldx = _fake_primitives(task_language)

    result = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=70,
        use_prompt=False,
        prompt=task_language,
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )

    assert rldx.calls[0]["prompt"] == task_language
    assert result["effective_prompt"] == task_language
    assert result["prompt_overridden"] is False
    assert "requested_prompt" not in result


def test_vla_does_not_run_without_environment_task_language() -> None:
    primitives, rldx = _fake_primitives("")

    result = primitives.run_rldx_skill(
        base_clip=None,
        max_chunks=70,
        use_prompt=True,
        prompt="atomic fallback",
        force_reset=False,
        n_action_steps=8,
        settle_patience=999,
        settle_eps=0.012,
    )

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
    is_stateless: bool = False

    def __init__(self):
        self.inputs = []

    def reset(self) -> None:
        pass

    def get_modality_config(self):
        return {"video_delta_indices": [-2, 0], "hist_maxlen": 3}

    def predict(self, obs, options=None):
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
        "default": box_action_spec(-np.ones(12), np.ones(12))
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
        action_model_available=True,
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
        for definition in iter_tools(primitives):
            if not definition.requires_action_model:
                toolkit.add_tool(definition)
        toolkit.mount(primitives.action_model)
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


def _make_driver_env(*, success_on_call: int | None = None, static: bool = False):
    counts = {"steps": 0, "checks": 0}
    raw_obs = {
        "language": "Open the left drawer.",
        "robot0_gripper_qpos": np.array([0.02, -0.02], dtype=np.float32),
        "robot0_base_pos": np.zeros(3, dtype=np.float32),
        "robot0_base_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_base_to_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_base_to_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }

    def step(action):
        del action
        counts["steps"] += 1
        if not static:
            raw_obs["robot0_base_to_eef_pos"] = np.full(
                3, float(counts["steps"]), dtype=np.float32
            )

    def check_success():
        counts["checks"] += 1
        return success_on_call is not None and counts["checks"] >= success_on_call

    return SimpleNamespace(
        current_raw_obs=raw_obs,
        eef_pos=np.zeros(3, dtype=np.float64),
        gripper_qpos=np.array([0.02, -0.02], dtype=np.float64),
        step=step,
        check_success=check_success,
        get_task_language=lambda: "Open the left drawer.",
        render_camera=lambda name, height, width: np.zeros(
            (height, width, 3), dtype=np.uint8
        ),
        grasp_contact=lambda: (False, None),
        reassemble_env_action=lambda action: action,
    )


def _wire_fake_unmap(skill: RLDXSkill) -> None:
    skill.VLA_OBS_RES = 4
    skill._unmap = lambda fields: np.concatenate(
        [
            np.where(value >= 0.5, 1.0, -1.0)
            if key in ("action.gripper_close", "action.control_mode")
            else value
            for key, value in fields.items()
        ]
    )


def _make_wired_primitives(env: Any, vla: Any) -> RoboCasaPrimitives:
    primitives = RoboCasaPrimitives.__new__(RoboCasaPrimitives)
    primitives.env = env
    primitives.action_model = ActionModelProvider(
        "robocasa.rldx",
        primitives.rldx_skill,
        primitives.rldx_arm,
        model=vla,
        env=env,
    )
    primitives._rldx = RLDXSkill(
        env, vla_client=vla, action_model=primitives.action_model
    )
    _wire_fake_unmap(primitives._rldx)
    primitives._vla_desync = True
    primitives._recording = False
    primitives.record_frame = lambda: None
    return primitives


def test_rldx_status_outcomes(monkeypatch) -> None:
    for name in (
        "RLDX_MAX_CHUNKS",
        "RLDX_ACTION_STEPS_PER_CHUNK",
        "RLDX_SETTLE_PATIENCE",
        "RLDX_VIDEO_DIR",
    ):
        monkeypatch.delenv(name, raising=False)

    # 1. Settled outcome via rldx_skill (base_clip=None)
    env_settled = _make_driver_env(static=True)
    vla_settled = _VLA()
    primitives_settled = _make_wired_primitives(env_settled, vla_settled)
    assert primitives_settled.rldx_skill.requires_action_model is True
    assert primitives_settled.rldx_skill.preserve_result is False
    assert primitives_settled.rldx_arm.requires_action_model is True
    assert primitives_settled.rldx_arm.preserve_result is False

    out_settled = primitives_settled.rldx_skill(
        prompt="short", max_chunks=5, n_action_steps=2, settle_patience=2
    ).data
    assert out_settled["ok"] is True
    assert out_settled["status"] == "settled"
    assert out_settled["chunks"] == 2
    assert out_settled["steps_applied"] == 4
    assert out_settled["base_clip"] is None
    assert out_settled["effective_prompt"] == "Open the left drawer."
    assert out_settled["prompt_overridden"] is True
    assert out_settled["requested_prompt"] == "short"
    for key in (
        "grasped",
        "grasp_detected",
        "grasp_contact",
        "held_apart",
        "grasp_obj",
        "gripper_qpos",
        "peak_lift",
        "base_drift",
    ):
        assert key in out_settled
    assert [opts["reset_memory"] for _, opts in vla_settled.inputs] == [[True], [False]]

    # 2. Success outcome via rldx_arm (base_clip=0.1 default)
    env_success = _make_driver_env(success_on_call=2)
    vla_success = _VLA()
    primitives_success = _make_wired_primitives(env_success, vla_success)
    out_success = primitives_success.rldx_arm(
        prompt="Open the left drawer.",
        max_chunks=5,
        n_action_steps=2,
        settle_patience=99,
    ).data
    assert out_success["status"] == "success"
    assert out_success["chunks"] == 2
    assert out_success["steps_applied"] == 4
    assert out_success["base_clip"] == 0.1
    assert out_success["prompt_overridden"] is False


def test_rldx_clears_frames_on_error(monkeypatch) -> None:
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    env = _make_driver_env()

    def boom(action):
        del action
        raise RuntimeError("step exploded")

    env.step = boom
    vla = _VLA()
    primitives = _make_wired_primitives(env, vla)
    with pytest.raises(RuntimeError, match="step exploded"):
        primitives.rldx_skill(
            prompt="Open the left drawer.", max_chunks=2, n_action_steps=2
        )
    assert primitives._rldx._frames is None


def test_rldx_applies_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("RLDX_MAX_CHUNKS", "1")
    monkeypatch.setenv("RLDX_ACTION_STEPS_PER_CHUNK", "3")
    monkeypatch.setenv("RLDX_SETTLE_PATIENCE", "99")
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)

    env = _make_driver_env(static=True)
    vla = _VLA()
    primitives = _make_wired_primitives(env, vla)
    out = primitives.rldx_skill(
        prompt="Open the left drawer.",
        max_chunks=5,
        n_action_steps=1,
        settle_patience=1,
    ).data
    assert out["status"] == "cap"
    assert out["chunks"] == 1
    assert out["steps_applied"] == 3
    assert out["effective_max_chunks"] == 1
    assert out["effective_n_action_steps"] == 3
    assert out["effective_settle_patience"] == 99


def test_rldx_preserves_desync_and_last_prompt_on_pre_reset_failure(
    monkeypatch, tmp_path: Path
) -> None:
    from rpent.tools import ToolPreExecutionError
    from rpent.tools.toolkit import ToolCancelled

    monkeypatch.delenv("RLDX_MAX_CHUNKS", raising=False)
    monkeypatch.delenv("RLDX_ACTION_STEPS_PER_CHUNK", raising=False)
    monkeypatch.delenv("RLDX_SETTLE_PATIENCE", raising=False)
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)

    env = _make_driver_env(static=True)
    vla = _VLA()
    primitives = _make_wired_primitives(env, vla)
    primitives._rldx._last_prompt = "previous task"

    # 1. Invalid max_chunks > 200 rejected by tool schema before execution.
    tk = Toolkit(
        state=EnvState(tmp_path),
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "mem"),
        action_model_available=True,
    )
    tk.mount(primitives.action_model)
    rejected = tk.execute_tool(
        "rldx_skill", {"prompt": "Open the left drawer.", "max_chunks": 201}
    )
    assert rejected.is_error
    assert primitives._vla_desync is True
    assert primitives._rldx._last_prompt == "previous task"

    # 2. Pre-step ToolPreExecutionError / ToolCancelled inside predict preserves both.
    orig_predict = vla.predict
    for exc in (
        ToolCancelled("cancelled"),
        ToolPreExecutionError("predict failed", code="action_model_predict_failed"),
    ):
        vla.predict = lambda obs, options=None, _exc=exc: (_ for _ in ()).throw(_exc)
        with pytest.raises(type(exc)):
            primitives.rldx_skill(
                prompt="Open the left drawer.", max_chunks=2, n_action_steps=2
            )
        assert primitives._vla_desync is True
        assert primitives._rldx._last_prompt == "previous task"

    # 3. Stateless predict error wraps as ToolPreExecutionError; stateful propagates.
    vla.is_stateless = True
    vla.predict = lambda obs, options=None: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(ToolPreExecutionError, match="boom"):
        primitives.rldx_skill(prompt="Open the left drawer.", max_chunks=1)
    assert primitives._vla_desync is True
    vla.is_stateless = False
    with pytest.raises(RuntimeError, match="boom"):
        primitives.rldx_skill(prompt="Open the left drawer.", max_chunks=1)

    # 4. Subsequent healthy call triggers reset and clears _vla_desync.
    vla.predict = orig_predict
    out = primitives.rldx_skill(
        prompt="Open the left drawer.", max_chunks=1, n_action_steps=2
    ).data
    assert out["ok"] is True
    assert primitives._vla_desync is False
    assert primitives._rldx._last_prompt == "Open the left drawer."
    assert vla.inputs[0][1]["reset_memory"] == [True]


def test_rldx_empty_actions_reports_not_ok(monkeypatch) -> None:
    monkeypatch.delenv("RLDX_VIDEO_DIR", raising=False)
    env = _make_driver_env(static=True)
    vla = _VLA()
    primitives = _make_wired_primitives(env, vla)
    primitives._rldx._unmap = lambda _fields: np.zeros(12)
    orig_predict = vla.predict

    def empty_predict(obs, options=None):
        pred = orig_predict(obs, options)
        return {k: v[:, :0] for k, v in pred.items()}

    vla.predict = empty_predict
    out = primitives._rldx.run("Open the left drawer.", max_chunks=2, n_action_steps=2)
    assert out["ok"] is False
    assert out["status"] == "empty_actions"
    assert out["chunks"] == 0
    assert out["steps_applied"] == 0


def test_rldx_reset_falls_back_to_vla_client_without_action_model() -> None:
    reset_calls = 0

    class _ResetVLA:
        def reset(self) -> None:
            nonlocal reset_calls
            reset_calls += 1

    skill = RLDXSkill(_make_driver_env(), vla_client=_ResetVLA(), action_model=None)
    skill.reset()
    assert reset_calls == 1
