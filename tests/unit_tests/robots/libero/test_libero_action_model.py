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

"""Unit tests for LIBERO's ActionModelDriver and ActionModelProvider migration."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robots.libero import toolkit as libero_toolkit
from robots.libero.tools import LiberoActionModelDriver, LiberoPrimitives
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture
from rpent.tools.base import ToolPreExecutionError
from rpent.tools.robot.action_model import ActionModelProvider
from rpent.tools.robot.capabilities import ActionModelDriver


def _obs(z: float, grip: float, *, desc: str = "task") -> dict:
    states = np.zeros(8, dtype=np.float32)
    states[2] = z
    states[6] = grip / 2.0
    states[7] = -grip / 2.0
    return {
        "main_images": np.zeros((4, 4, 3), dtype=np.uint8),
        "wrist_images": np.zeros((4, 4, 3), dtype=np.uint8),
        "states": states,
        "task_descriptions": desc,
    }


class _SeqEnv:
    def __init__(self, obs_seq: list[dict], *, term_at: int | None = None) -> None:
        self.obs_seq = obs_seq
        self.term_at = term_at
        self.idx = 0
        self.terminated = False
        self.truncated = False
        self.return_all_frames = False
        self.last_obs = obs_seq[0]

    def reset(self) -> tuple[dict, dict]:
        self.idx = 0
        self.terminated = False
        self.truncated = False
        self.last_obs = self.obs_seq[0]
        return self.last_obs, {}

    def raw_obs(self) -> dict:
        return self.last_obs

    def chunk_step(self, actions, *, return_all_frames=None):
        self.idx = min(self.idx + 1, len(self.obs_seq) - 1)
        self.last_obs = self.obs_seq[self.idx]
        if self.term_at is not None and self.idx >= self.term_at:
            self.terminated = True
        obs_out = (
            [self.last_obs]
            if (return_all_frames or self.return_all_frames)
            else self.last_obs
        )
        return (
            obs_out,
            np.zeros(len(actions)),
            np.full(len(actions), self.terminated),
            np.zeros(len(actions), dtype=bool),
            [{} for _ in actions],
        )


def test_driver_satisfies_protocol_and_copies_observation():
    env = _SeqEnv([_obs(0.2, 0.08, desc="native")])
    primitives = LiberoPrimitives(
        env=env,
        model=SimpleNamespace(predict=lambda obs: np.zeros((2, 7))),
        sam3_client=SimpleNamespace(),
        check_cancelled=lambda: None,
    )
    primitives.reset()
    driver = LiberoActionModelDriver(primitives)
    assert isinstance(driver, ActionModelDriver)

    policy_obs = driver.get_policy_observation()
    assert policy_obs["extra_view_images"] is None
    assert "extra_view_images" not in primitives._last_obs
    policy_obs["task_descriptions"] = "override"
    assert primitives._last_obs["task_descriptions"] == "native"
    assert isinstance(driver.prediction_scope(policy_obs), nullcontext)


def test_inference_failure_records_empty_prediction_action_ids(tmp_path):
    state = EnvState(tmp_path)
    state.start_task(instruction="pick", config=Payload(format="test", data={}))
    tool_call_id = state.register_tool_call(
        planner_id=state.register_planner(backend="api"),
        name="pi0_doubled",
        arguments=Payload(format="json", data={"prompt": "turn knob"}),
    )
    env = _SeqEnv([_obs(0.2, 0.08)])
    capturing = CapturingEnvClient(
        env, state, capture_call=partial(libero_toolkit._capture_libero_call, env)
    )
    model = SimpleNamespace(
        predict=Mock(side_effect=RuntimeError("boom")), is_stateless=False
    )
    primitives = LiberoPrimitives(
        env=capturing,
        model=model,
        sam3_client=SimpleNamespace(),
        check_cancelled=lambda: None,
    )
    primitives.reset()
    with (
        ToolCallCapture(state, tool_call_id).bind(),
        pytest.raises(RuntimeError, match="boom"),
    ):
        primitives.pi0_doubled("turn knob", max_chunks=2)
    assert len(state.prediction_records()) == 1
    assert state.prediction_records()[0].action_ids == []
    assert state.action_records() == []


def test_pi0_pick_early_stops_with_diagnostics_and_clears_state():
    obs_seq = [
        _obs(0.25, 0.08),
        _obs(0.10, 0.08),  # descent 0.15 >= 0.10
        _obs(0.18, 0.03),  # ascent 0.08 >= 0.05 and closed (0.03 < 0.06)
        _obs(0.30, 0.03),  # should never execute
    ]
    env = _SeqEnv(obs_seq)
    model = SimpleNamespace(
        predict=lambda obs: np.zeros((2, 7), dtype=np.float32), is_stateless=True
    )
    primitives = LiberoPrimitives(
        env=env,
        model=model,
        sam3_client=SimpleNamespace(),
        check_cancelled=lambda: None,
    )
    primitives.reset()

    result = primitives.pi0_pick("pick up the bowl", max_chunks=6).data
    assert result["name"] == "pick"
    assert result["success"] is True
    assert result["chunks_used"] == 2
    assert result["chunks_executed"] == 2
    assert result["steps_executed"] == 4
    assert result["max_chunks"] == 6
    assert result["stop_reason"] == "stopped"
    assert result["stop_detail"] == "grasp_detected"
    assert result["diagnostics"]["descent_done"] is True
    assert result["diagnostics"]["descent_m"] == 0.15
    assert result["diagnostics"]["post_min_ascent_m"] == 0.08
    assert env.idx == 2

    # Subsequent call starts with a fresh tracker (no stale grasp_detected).
    env.reset()
    model.predict = Mock(side_effect=RuntimeError("mid-call fail"))
    with pytest.raises(ToolPreExecutionError, match="mid-call fail"):
        primitives.pi0_doubled("push drawer", max_chunks=1)
    assert primitives._action_driver.current_call() is None


def test_toolkit_mounts_action_model_providers_by_policy_kind(tmp_path, monkeypatch):
    monkeypatch.setattr("rpent.tools.toolkit.substitute", lambda value: value)
    monkeypatch.setattr(
        libero_toolkit.libero_tools,
        "dump_state",
        lambda *args, **kwargs: SimpleNamespace(step_idx=0, terminated=False),
    )
    for policy_kind, expected_tools in (
        ("vla", {"pi0_pick", "pi0_doubled"}),
        ("wam", {"wam_act"}),
    ):
        env = _SeqEnv([_obs(0.2, 0.08)])
        model = SimpleNamespace(
            predict=lambda obs: np.zeros((2, 7), dtype=np.float32),
            reset=lambda: None,
            is_stateless=False,
        )
        tk = libero_toolkit.LiberoToolkit(
            runtime_kwargs={
                "env": env,
                "model": model,
                "sam3_client": SimpleNamespace(),
            },
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / f"mem_{policy_kind}"),
            state_output_dir=tmp_path / f"state_{policy_kind}",
            policy_kind=policy_kind,
        )
        am_providers = [p for p in tk.providers if isinstance(p, ActionModelProvider)]
        assert len(am_providers) == len(expected_tools)
        mounted_names = {t.name for p in am_providers for t in p.tools()}
        assert mounted_names == expected_tools
        provider_names = {
            name for p in am_providers for name in tk.provider_tool_names(p)
        }
        assert provider_names == expected_tools
        tool_names = {t.name for t in tk.list_tools()}
        assert expected_tools <= tool_names
        assert tool_names.isdisjoint(
            {"pi0_pick", "pi0_doubled", "wam_act"} - expected_tools
        )


def test_stop_recording_preserves_mounted_action_driver_binding():
    obs_seq = [
        _obs(0.25, 0.08),
        _obs(0.10, 0.08),  # descent 0.15 >= 0.10
        _obs(0.18, 0.03),  # ascent 0.08 >= 0.05 and closed (0.03 < 0.06)
    ]
    env = _SeqEnv(obs_seq)
    model = SimpleNamespace(
        predict=lambda obs: np.zeros((2, 7), dtype=np.float32), is_stateless=True
    )
    primitives = LiberoPrimitives(
        env=env,
        model=model,
        sam3_client=SimpleNamespace(),
        check_cancelled=lambda: None,
    )
    primitives.reset()
    providers = primitives.action_model_providers()
    tools_by_name = {t.name: t for p in providers for t in p.tools()}

    primitives.start_recording()
    first = tools_by_name["pi0_pick"](prompt="pick up the bowl", max_chunks=4).data
    assert first["success"] is True
    assert first["stop_detail"] == "grasp_detected"
    assert first["chunks_used"] == 2

    primitives.stop_recording()
    for provider in providers:
        assert provider._driver is primitives._action_driver

    primitives.reset()
    second = tools_by_name["pi0_pick"](prompt="pick up the bowl", max_chunks=4).data
    assert second["success"] is True
    assert second["stop_detail"] == "grasp_detected"
    assert second["chunks_used"] == 2
    assert env.idx == 2

    primitives.reset()
    doubled = tools_by_name["pi0_doubled"](prompt="push drawer", max_chunks=1).data
    assert doubled["chunks_used"] == 1
    assert primitives._action_driver.current_call() is None
