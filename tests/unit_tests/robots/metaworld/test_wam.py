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

"""Model contracts and bounded execution without simulator dependencies."""

from collections.abc import Mapping
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from components.sim.metaworld.control import METAWORLD_CONTROL
from components.sim.metaworld.wam_client import MetaWorldWAMClient
from robots.metaworld.adapter import build_metaworld_toolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.robot import (
    ActionModelDriver,
    ChunkOutcome,
    EpisodeState,
)
from rpent.tools.toolkit import ToolCancelled
from tests.unit_tests.robots.metaworld.test_contracts import adapter_harness


class FakeWamClient:
    """Minimal typed client stub implementing ``ActionModelClient`` and ``is_stateless``."""

    def __init__(
        self,
        *,
        uses_sessions: bool = False,
        actions: np.ndarray | None = None,
        error: Exception | None = None,
    ) -> None:
        self.model_meta: dict[str, Any] = {"uses_sessions": uses_sessions}
        self._actions = (
            np.zeros((2, 4), dtype=np.float32) if actions is None else actions
        )
        self._error = error
        self.predict_calls: list[Mapping[str, Any]] = []
        self.closed = False

    @property
    def is_stateless(self) -> bool:
        return not self.model_meta["uses_sessions"]

    def predict(self, observation: Mapping[str, Any]) -> Mapping[str, Any]:
        self.predict_calls.append(observation)
        if self._error is not None:
            raise self._error
        return {"actions": self._actions}

    def close(self) -> None:
        self.closed = True


def _make_toolkit(env, *, wam_client: Any = None):
    return build_metaworld_toolkit(
        runtime_kwargs={"env_client": env, "wam_client": wam_client}
        if wam_client is not None
        else {"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        in_memory=True,
    )


def metadata(*, uses_sessions: bool = False) -> dict[str, Any]:
    return {
        "control": dict(METAWORLD_CONTROL),
        "camera_roles": ["primary"],
        "state_schema": {"eef_position": 3, "gripper_opening": 1},
        "chunk_size": None,
        "uses_sessions": uses_sessions,
    }


def observation() -> dict[str, Any]:
    return {
        "rgb": np.zeros((3, 4, 3), np.uint8),
        "depth": np.ones((3, 4), np.float32),
        "eef_position": [0.0, 0.0, 0.0],
        "gripper_opening": 0.5,
        "instruction": "reach",
        "steps": 0,
        "terminated": False,
        "truncated": False,
        "camera": {
            "clip_range": [0.01, 100],
            "intrinsics": np.eye(3).tolist(),
            "position_world": [0, 0, 0],
            "rotation_world_from_camera": np.eye(3).tolist(),
        },
    }


def test_adapter_conforms_to_action_model_driver_and_episode_state():
    adapter, _, _, _ = adapter_harness()
    assert isinstance(adapter, ActionModelDriver)
    assert adapter.episode_state() == EpisodeState(terminated=False, truncated=False)
    assert adapter.is_done() is False

    adapter.obs["terminated"] = True
    assert adapter.episode_state() == EpisodeState(terminated=True, truncated=False)
    assert adapter.is_done() is True

    adapter.obs["terminated"] = False
    adapter.obs["truncated"] = True
    assert adapter.episode_state() == EpisodeState(terminated=False, truncated=True)
    assert adapter.is_done() is True


@pytest.mark.parametrize(
    ("chunk", "expected_grip"),
    [
        (np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 1.0]]), 1.0),
        ([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.1, -1.0]], -1.0),
    ],
)
def test_execute_action_chunk_syncs_gripper_and_polls_cancel_once(chunk, expected_grip):
    adapter, motion, env, check_cancelled = adapter_harness()
    events: list[str] = []

    def record_cancel() -> None:
        events.append("cancel")

    def record_step(action):
        events.append("step")
        return adapter.obs, 0.0, False, False, {}

    check_cancelled.side_effect = record_cancel
    env.step.side_effect = record_step

    outcome = adapter.execute_action_chunk(chunk)
    assert isinstance(outcome, ChunkOutcome)
    assert outcome.steps_executed == 2
    assert outcome.terminated is False
    assert outcome.truncated is False
    assert events == ["cancel", "step", "cancel", "step"]

    env.step.reset_mock()
    motion.move_to([0.2, 0.0, 0.0], gripper=None, max_steps=2)
    assert env.step.call_count == 2
    for call in env.step.call_args_list:
        assert call.args[0][3] == expected_grip


@pytest.mark.parametrize(
    ("flag", "terminated", "truncated"),
    [
        ("terminated", True, False),
        ("truncated", False, True),
    ],
)
def test_execute_action_chunk_stops_on_episode_end(flag, terminated, truncated):
    adapter, _, env, _ = adapter_harness()
    obs = observation()
    adapter.obs = obs
    env.last_obs = obs

    def step(action):
        obs[flag] = True
        return obs, 0.0, terminated, truncated, {}

    env.step.side_effect = step
    outcome = adapter.execute_action_chunk(np.zeros((3, 4), dtype=np.float32))
    assert outcome.steps_executed == 1
    assert outcome.terminated is terminated
    assert outcome.truncated is truncated
    assert env.step.call_count == 1


def test_execute_action_chunk_already_done_returns_zero_steps():
    adapter, _, env, _ = adapter_harness()
    adapter.obs["terminated"] = True
    outcome = adapter.execute_action_chunk(np.zeros((2, 4), dtype=np.float32))
    assert outcome.steps_executed == 0
    assert outcome.terminated is True
    assert outcome.truncated is False
    env.step.assert_not_called()


def test_adapter_bind_cancel_cancels_mid_chunk():
    adapter, _, env, old_cancel = adapter_harness()
    steps = 0

    def step(action):
        nonlocal steps
        steps += 1
        return adapter.obs, 0.0, False, False, {}

    def cancel_after_first() -> None:
        if steps >= 1:
            raise ToolCancelled("mid-chunk cancel")

    env.step.side_effect = step
    adapter.bind_cancel(Mock(side_effect=cancel_after_first))

    with pytest.raises(ToolCancelled, match="mid-chunk cancel"):
        adapter.execute_action_chunk(np.zeros((4, 4), dtype=np.float32))
    assert old_cancel.call_count == 0
    assert env.step.call_count == 1


@pytest.mark.parametrize(
    "change",
    [
        {"control": {**METAWORLD_CONTROL, "embodiment": "libero_7d"}},
        {"camera_roles": ["wrist"]},
        {"state_schema": {"joint_positions": 7}},
        {"joint_target_history_shape": (2, 4)},
    ],
)
def test_rejects_incompatible_worker_before_prediction(change):
    rpc = Mock()
    rpc.call.return_value = {**metadata(), **change}
    with pytest.raises(ValueError):
        MetaWorldWAMClient(rpc)
    assert rpc.call.call_count == 1


@pytest.mark.parametrize(
    ("uses_sessions", "expected_stateless"),
    [(False, True), (True, False)],
)
def test_wam_client_uses_sessions_and_is_stateless(uses_sessions, expected_stateless):
    rpc = Mock()
    rpc.call.return_value = metadata(uses_sessions=uses_sessions)
    model = MetaWorldWAMClient(rpc)
    assert model.uses_sessions is uses_sessions
    assert model.is_stateless is expected_stateless


@pytest.mark.parametrize("bad_value", [None, "false", 0])
def test_wam_client_non_bool_uses_sessions_rejected(bad_value):
    rpc = Mock()
    rpc.call.return_value = {**metadata(), "uses_sessions": bad_value}
    with pytest.raises(ValueError, match="uses_sessions"):
        MetaWorldWAMClient(rpc)


def test_wam_client_missing_uses_sessions_rejected():
    meta = metadata()
    del meta["uses_sessions"]
    rpc = Mock()
    rpc.call.return_value = meta
    with pytest.raises(ValueError, match="uses_sessions"):
        MetaWorldWAMClient(rpc)


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((2, 7)),
        np.zeros((0, 4)),
        np.full((2, 4), np.nan),
        np.full((2, 4), 1.000001),
    ],
)
def test_rejects_bad_chunk_before_any_step(actions):
    rpc = Mock()
    rpc.call.side_effect = [metadata(uses_sessions=False), {"actions": actions}]
    model = MetaWorldWAMClient(rpc)
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = Mock(return_value=obs)
    tk = _make_toolkit(env, wam_client=model)
    try:
        env.get_obs.reset_mock()
        res = tk.execute_tool("wam_act", {})
        assert res.is_error
        assert "success" not in res.data
        assert res.data["code"] == "action_model_predict_failed"
        assert isinstance(res.data["error"], str)
        assert res.execution_uncertain is False
        assert env.get_obs.call_count == 1
        assert res.images == []
        env.step.assert_not_called()
    finally:
        tk.close()


def test_stateful_wam_predict_error_propagates_as_uncertain():
    rpc = Mock()
    rpc.call.side_effect = [
        metadata(uses_sessions=True),
        {"actions": np.zeros((2, 7))},
    ]
    model = MetaWorldWAMClient(rpc)
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = Mock(return_value=obs)
    tk = _make_toolkit(env, wam_client=model)
    try:
        res = tk.execute_tool("wam_act", {})
        assert res.is_error
        assert res.execution_uncertain is True
        env.step.assert_not_called()
    finally:
        tk.close()


def test_chunks_refresh_observations_and_stop_at_terminal():
    rpc = Mock()
    rpc.call.side_effect = [metadata(), {"actions": np.zeros((3, 4))}]
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    def step(action):
        obs["terminated"] = True
        return obs, 0.0, True, False, {}

    env.step.side_effect = step
    tk = _make_toolkit(env, wam_client=MetaWorldWAMClient(rpc))
    try:
        res = tk.execute_tool("wam_act", {"max_chunks": 3})
        assert not res.is_error
        tool_result = res.data["tool_result"]
        assert tool_result["steps_executed"] == 1
        assert tool_result["chunks_executed"] == 1
        assert tool_result["terminated"] is True
        assert tool_result["truncated"] is False
        assert tool_result["stop_reason"] == "episode_ended"
        assert "success" not in tool_result
        assert env.step.call_count == 1
        request = rpc.call.call_args.kwargs["args"][0]
        assert request["images"]["primary"].shape == (3, 4, 3)
        assert request["state"]["gripper_opening"].shape == (1,)
        assert set(request["state"]) == {"eef_position", "gripper_opening"}
        assert request["instruction"] == "reach"
    finally:
        tk.close()
    rpc.close.assert_not_called()


def test_build_metaworld_toolkit_gates_action_model_and_enforces_no_prompt():
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    tk_no_am = _make_toolkit(env)
    try:
        assert tk_no_am.get_tool("wam_act") is None
    finally:
        tk_no_am.close()

    rpc = Mock()
    rpc.call.side_effect = [
        metadata(uses_sessions=False),
        {"actions": np.zeros((2, 4))},
    ]
    wam = MetaWorldWAMClient(rpc)
    tk_with_am = _make_toolkit(env, wam_client=wam)
    try:
        decl = tk_with_am.get_tool("wam_act")
        assert decl is not None
        assert decl.requires_action_model is True
        assert "prompt" not in decl.input_schema["properties"]
        assert decl.input_schema["properties"]["max_chunks"]["minimum"] == 1
        assert decl.input_schema["properties"]["max_chunks"]["maximum"] == 20

        for bad_args in ({"prompt": "reach"}, {"max_chunks": 0}, {"max_chunks": 21}):
            rejected = tk_with_am.execute_tool("wam_act", bad_args)
            assert rejected.is_error
        env.step.assert_not_called()

        res = tk_with_am.execute_tool("wam_act", {})
        assert not res.is_error
        tool_result = res.data["tool_result"]
        assert tool_result["chunks_executed"] == 1
        assert tool_result["steps_executed"] == 2
        assert tool_result["terminated"] is False
        assert tool_result["truncated"] is False
        assert tool_result["stop_reason"] == "max_chunks"
        assert "success" not in tool_result
    finally:
        tk_with_am.close()
    rpc.close.assert_not_called()


def test_wam_act_stateless_and_stateful_predict_failures():
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = Mock(return_value=obs)

    stateless_fail = FakeWamClient(uses_sessions=False, error=RuntimeError("boom"))
    tk_stateless = _make_toolkit(env, wam_client=stateless_fail)
    try:
        env.get_obs.reset_mock()
        res = tk_stateless.execute_tool("wam_act", {})
        assert res.is_error
        assert "success" not in res.data
        assert res.execution_uncertain is False
        assert res.data["code"] == "action_model_predict_failed"
        assert isinstance(res.data["error"], str)
        assert "boom" in res.data["error"]
        assert env.get_obs.call_count == 1
        assert res.images == []
        env.step.assert_not_called()
    finally:
        tk_stateless.close()
    assert stateless_fail.closed is False

    stateful_fail = FakeWamClient(uses_sessions=True, error=RuntimeError("stateful"))
    tk_stateful = _make_toolkit(env, wam_client=stateful_fail)
    try:
        env.get_obs.reset_mock()
        res = tk_stateful.execute_tool("wam_act", {})
        assert res.is_error
        assert res.execution_uncertain is True
        assert env.get_obs.call_count == 2
        env.step.assert_not_called()
    finally:
        tk_stateful.close()
    assert stateful_fail.closed is False


@pytest.mark.parametrize("already_ended", [True, False])
def test_wam_act_skips_predict_when_episode_already_or_newly_ended(already_ended):
    _, _, env, _ = adapter_harness()
    live_obs = observation()
    ended_obs = observation()
    ended_obs["terminated"] = True
    env.last_obs = ended_obs if already_ended else live_obs
    env.get_obs = lambda: ended_obs if already_ended else live_obs

    wam = FakeWamClient(uses_sessions=False)
    tk = _make_toolkit(env, wam_client=wam)
    try:
        if not already_ended:
            # Initial capture saw live_obs; swap so get_policy_observation discovers termination.
            env.get_obs = lambda: ended_obs
        res = tk.execute_tool("wam_act", {"max_chunks": 2})
        assert not res.is_error
        tool_result = res.data["tool_result"]
        assert tool_result["chunks_executed"] == 0
        assert tool_result["steps_executed"] == 0
        assert tool_result["terminated"] is True
        assert tool_result["truncated"] is False
        assert tool_result["stop_reason"] == "episode_ended"
        assert not wam.predict_calls
        env.step.assert_not_called()
    finally:
        tk.close()
    assert wam.closed is False


def test_wam_act_toolkit_cancel_before_predict_and_mid_chunk():
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    # Cancel before predict via toolkit scheduler
    wam = FakeWamClient(uses_sessions=False, actions=np.zeros((4, 4), dtype=np.float32))
    tk = _make_toolkit(env, wam_client=wam)
    try:

        def cancel_during_obs():
            # cancel_active_and_wait() would deadlock inside the active tool callback.
            tk._scheduler.cancel()
            return obs

        env.get_obs = cancel_during_obs
        res = tk.execute_tool("wam_act", {"max_chunks": 1})
        assert res.is_error
        assert res.data["code"] == "tool_cancelled"
        assert res.data["interrupted"] is True
        assert not wam.predict_calls
        env.step.assert_not_called()
    finally:
        tk.close()
    assert wam.closed is False

    # Cancel mid-chunk via adapter.bind_cancel(toolkit.raise_if_cancelled)
    env.get_obs = lambda: obs
    wam_mid = FakeWamClient(
        uses_sessions=False, actions=np.zeros((4, 4), dtype=np.float32)
    )
    tk_mid = _make_toolkit(env, wam_client=wam_mid)
    try:

        def cancel_on_first_step(action):
            # cancel_active_and_wait() would deadlock inside the active tool callback.
            tk_mid._scheduler.cancel()
            return obs, 0.0, False, False, {}

        env.step.side_effect = cancel_on_first_step
        res = tk_mid.execute_tool("wam_act", {"max_chunks": 1})
        assert res.is_error
        assert res.data["code"] == "tool_cancelled"
        assert res.data["interrupted"] is True
        assert env.step.call_count == 1
    finally:
        tk_mid.close()
    assert wam_mid.closed is False


@pytest.mark.parametrize("bad_uses_sessions", ["<missing>", None, 0, "false"])
def test_connect_probe1_invalid_uses_sessions_closes_once(
    monkeypatch: pytest.MonkeyPatch, bad_uses_sessions: Any
) -> None:
    meta = metadata()
    if bad_uses_sessions == "<missing>":
        del meta["uses_sessions"]
    else:
        meta["uses_sessions"] = bad_uses_sessions

    rpc = Mock()
    rpc.call.return_value = meta
    make_rpc = Mock(return_value=rpc)
    wait_ready = Mock()
    monkeypatch.setattr("rpent.utils.rpc.make_rpc_client", make_rpc)
    monkeypatch.setattr("rpent.utils.rpc.wait_for_ready", wait_ready)

    with pytest.raises(ValueError, match="uses_sessions"):
        MetaWorldWAMClient.connect("http://127.0.0.1:9999")

    make_rpc.assert_called_once_with("http://127.0.0.1:9999")
    rpc.close.assert_called_once()


@pytest.mark.parametrize("bad_uses_sessions", ["<missing>", None, 0, False])
def test_connect_probe2_invalid_uses_sessions_closes_both_without_reset(
    monkeypatch: pytest.MonkeyPatch, bad_uses_sessions: Any
) -> None:
    from rpent.utils.rpc import RpcError

    rpc1 = Mock()
    rpc1.call.side_effect = RpcError("wam.get_model_meta", "requires a bound session")

    meta2 = metadata()
    if bad_uses_sessions == "<missing>":
        del meta2["uses_sessions"]
    else:
        meta2["uses_sessions"] = bad_uses_sessions
    rpc2 = Mock()
    rpc2.call.return_value = meta2

    make_rpc = Mock(side_effect=[rpc1, rpc2])
    wait_ready = Mock()
    monkeypatch.setattr("rpent.utils.rpc.make_rpc_client", make_rpc)
    monkeypatch.setattr("rpent.utils.rpc.wait_for_ready", wait_ready)

    with pytest.raises(ValueError, match="uses_sessions"):
        MetaWorldWAMClient.connect("http://127.0.0.1:9999")

    assert make_rpc.call_count == 2
    assert make_rpc.call_args_list[1].kwargs == {"enable_sessions": True}
    rpc1.close.assert_called_once()
    rpc2.close.assert_called_once()
    assert rpc2.call.call_count == 1
