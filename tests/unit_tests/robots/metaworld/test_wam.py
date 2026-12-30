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
from unittest.mock import Mock, patch

import numpy as np
import pytest

from components.sim.metaworld.control import METAWORLD_CONTROL
from components.sim.metaworld.wam_client import MetaWorldWAMClient
from robots.metaworld.adapter import (
    build_metaworld_toolkit,
    build_metaworld_wam_provider,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.toolkit import ToolCancelled
from tests.unit_tests.robots.metaworld.test_contracts import adapter_harness


class FakeWamClient:
    """Minimal typed client stub implementing MetaWorld's WAM client protocol."""

    def __init__(
        self,
        *,
        uses_sessions: Any = False,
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


def metadata(*, uses_sessions: bool = False):
    return {
        "control": dict(METAWORLD_CONTROL),
        "camera_roles": ["primary"],
        "state_schema": {"eef_position": 3, "gripper_opening": 1},
        "chunk_size": None,
        "uses_sessions": uses_sessions,
    }


def observation():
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


def test_build_metaworld_wam_provider_requires_client():
    adapter, _, _, _ = adapter_harness()
    with pytest.raises(ValueError, match="wam_act requires --am-endpoint"):
        build_metaworld_wam_provider(adapter, None)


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
        with patch.object(tk, "get_env_state", wraps=tk.get_env_state) as spy_capture:
            res = tk.execute_tool("wam_act", {})
        assert res.is_error
        assert "success" not in res.data
        assert res.data["code"] == "action_model_predict_failed"
        assert isinstance(res.data["error"], str)
        assert res.execution_uncertain is False
        assert spy_capture.call_count == 0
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
    adapter, _, env, _ = adapter_harness()
    provider = build_metaworld_wam_provider(
        adapter, model, check_cancelled=adapter.check_cancelled
    )
    env.get_obs = Mock(return_value=observation())
    with pytest.raises(ValueError):
        provider.tools()[0]()
    env.step.assert_not_called()


@pytest.mark.parametrize("uses_sessions", [None, "false", 0])
def test_non_bool_uses_sessions_rejected(uses_sessions):
    adapter, _, _, _ = adapter_harness()
    wam = FakeWamClient(uses_sessions=uses_sessions)
    with pytest.raises(ValueError, match="uses_sessions"):
        build_metaworld_wam_provider(adapter, wam)


def test_missing_uses_sessions_rejected():
    adapter, _, _, _ = adapter_harness()
    wam = FakeWamClient()
    del wam.model_meta["uses_sessions"]
    with pytest.raises(ValueError, match="uses_sessions"):
        build_metaworld_wam_provider(adapter, wam)


def test_already_terminated_episode_reports_terminated_without_predicting():
    wam = FakeWamClient(uses_sessions=False)
    adapter, _, env, _ = adapter_harness()
    obs = observation()
    obs["terminated"] = True
    env.last_obs = obs
    env.get_obs = lambda: obs
    adapter.obs = obs
    provider = build_metaworld_wam_provider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    res = provider.tools()[0](max_chunks=2)
    assert res.data["chunks_executed"] == 0
    assert res.data["steps_executed"] == 0
    assert res.data["terminated"] is True
    assert res.data["truncated"] is False
    assert res.data["stop_reason"] == "episode_ended"
    assert not wam.predict_calls
    env.step.assert_not_called()


def test_post_policy_observation_termination_skips_predict():
    wam = FakeWamClient(uses_sessions=False)
    adapter, _, env, _ = adapter_harness()
    live_obs = observation()
    ended_obs = observation()
    ended_obs["terminated"] = True
    adapter.obs = live_obs
    env.last_obs = live_obs
    env.get_obs = lambda: ended_obs
    provider = build_metaworld_wam_provider(adapter, wam)
    res = provider.tools()[0](max_chunks=2)
    assert res.data["chunks_executed"] == 0
    assert res.data["steps_executed"] == 0
    assert res.data["terminated"] is True
    assert res.data["truncated"] is False
    assert res.data["stop_reason"] == "episode_ended"
    assert not wam.predict_calls
    env.step.assert_not_called()


def test_chunks_refresh_observations_and_stop_at_terminal():
    rpc = Mock()
    rpc.call.side_effect = [metadata(), {"actions": np.zeros((3, 4))}]
    adapter, _, env, _ = adapter_harness()
    provider = build_metaworld_wam_provider(
        adapter, MetaWorldWAMClient(rpc), check_cancelled=adapter.check_cancelled
    )
    obs = observation()
    env.get_obs = lambda: obs

    def step(action):
        obs["terminated"] = True
        return obs, 0, True, False, {}

    env.step.side_effect = step
    res = provider.tools()[0](max_chunks=3)
    assert res.data["steps_executed"] == 1
    assert res.data["chunks_executed"] == 1
    assert res.data["terminated"] is True
    assert res.data["truncated"] is False
    assert res.data["stop_reason"] == "episode_ended"
    assert "success" not in res.data
    assert env.step.call_count == 1
    request = rpc.call.call_args.kwargs["args"][0]
    assert request["images"]["primary"].shape == (3, 4, 3)
    assert request["state"]["gripper_opening"].shape == (1,)
    assert set(request["state"]) == {"eef_position", "gripper_opening"}
    assert request["instruction"] == "reach"


def test_chunks_stop_at_truncated():
    wam = FakeWamClient(uses_sessions=False, actions=np.zeros((3, 4), dtype=np.float32))
    adapter, _, env, _ = adapter_harness()
    provider = build_metaworld_wam_provider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    obs = observation()
    env.get_obs = lambda: obs

    def step(action):
        obs["truncated"] = True
        return obs, 0, False, True, {}

    env.step.side_effect = step
    res = provider.tools()[0](max_chunks=3)
    assert res.data["steps_executed"] == 1
    assert res.data["chunks_executed"] == 1
    assert res.data["terminated"] is False
    assert res.data["truncated"] is True
    assert res.data["stop_reason"] == "episode_ended"
    assert len(wam.predict_calls) == 1
    assert env.step.call_count == 1


def test_wam_checks_cancellation_before_predicting():
    adapter, _, env, check_cancelled = adapter_harness()
    wam = FakeWamClient(uses_sessions=False)
    provider = build_metaworld_wam_provider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    check_cancelled.side_effect = ToolCancelled("stop")
    with pytest.raises(ToolCancelled):
        provider.tools()[0]()
    assert not wam.predict_calls
    env.step.assert_not_called()


def test_wam_checks_cancellation_between_steps_in_chunk():
    rpc = Mock()
    rpc.call.side_effect = [metadata(), {"actions": np.zeros((4, 4))}]
    adapter, _, env, check_cancelled = adapter_harness()
    obs = observation()
    env.get_obs = lambda: obs

    steps_taken = 0

    def step(action):
        nonlocal steps_taken
        steps_taken += 1
        return obs, 0, False, False, {}

    def cancel_after_first_step():
        if steps_taken >= 1:
            raise ToolCancelled("mid-chunk cancel")

    env.step.side_effect = step
    check_cancelled.side_effect = cancel_after_first_step
    provider = build_metaworld_wam_provider(
        adapter, MetaWorldWAMClient(rpc), check_cancelled=check_cancelled
    )
    with pytest.raises(ToolCancelled, match="mid-chunk cancel"):
        provider.tools()[0](max_chunks=1)
    assert env.step.call_count == 1


@pytest.mark.parametrize("pass_explicit", [False, True])
def test_wam_single_check_cancelled_per_step_no_double_call(pass_explicit):
    adapter, _, env, check_cancelled = adapter_harness()
    obs = observation()
    env.get_obs = lambda: obs
    events: list[str] = []

    def record_cancel() -> None:
        events.append("cancel")

    def record_step(action):
        events.append("step")
        return obs, 0, False, False, {}

    check_cancelled.side_effect = record_cancel
    env.step.side_effect = record_step
    wam = FakeWamClient(uses_sessions=False, actions=np.zeros((3, 4), dtype=np.float32))
    provider = build_metaworld_wam_provider(
        adapter,
        wam,
        check_cancelled=adapter.check_cancelled if pass_explicit else None,
    )
    res = provider.tools()[0](max_chunks=1)
    assert res.data["steps_executed"] == 3
    assert res.data["chunks_executed"] == 1
    assert res.data["stop_reason"] == "max_chunks"
    step_indices = [idx for idx, ev in enumerate(events) if ev == "step"]
    assert len(step_indices) == 3
    # Between consecutive steps, check_cancelled runs exactly once (inside adapter._step).
    for prev_idx, next_idx in zip(step_indices[:-1], step_indices[1:], strict=True):
        assert events[prev_idx + 1 : next_idx] == ["cancel"]


def test_wam_bind_cancel_after_provider_creation_uses_new_callback():
    adapter, _, env, old_cancel = adapter_harness()
    obs = observation()
    env.get_obs = lambda: obs
    events: list[str] = []

    def record_step(action):
        events.append("step")
        return obs, 0, False, False, {}

    env.step.side_effect = record_step
    wam = FakeWamClient(uses_sessions=False, actions=np.zeros((3, 4), dtype=np.float32))
    provider = build_metaworld_wam_provider(adapter, wam)

    new_cancel = Mock(side_effect=lambda: events.append("new_cancel"))
    adapter.bind_cancel(new_cancel)

    res = provider.tools()[0](max_chunks=1)
    assert res.data["steps_executed"] == 3
    assert old_cancel.call_count == 0
    step_indices = [idx for idx, ev in enumerate(events) if ev == "step"]
    assert len(step_indices) == 3
    for prev_idx, next_idx in zip(step_indices[:-1], step_indices[1:], strict=True):
        assert events[prev_idx + 1 : next_idx] == ["new_cancel"]

    # Abort raised by the newly bound callback propagates without stepping.
    env.step.reset_mock()
    new_cancel.side_effect = ToolCancelled("late bind cancel")
    with pytest.raises(ToolCancelled, match="late bind cancel"):
        provider.tools()[0](max_chunks=1)
    assert old_cancel.call_count == 0
    env.step.assert_not_called()


def test_wam_act_syncs_gripper_hold_for_subsequent_move_to():
    """Bug #1: closing gripper inside wam_act must be preserved by move_to(gripper=None)."""
    rpc = Mock()
    # MetaWorld action[3] = +1.0 closes the Sawyer gripper.
    rpc.call.side_effect = [
        metadata(),
        {"actions": np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 1.0]])},
    ]
    adapter, motion, env, _ = adapter_harness()
    obs = observation()
    env.get_obs = lambda: obs
    provider = build_metaworld_wam_provider(
        adapter, MetaWorldWAMClient(rpc), check_cancelled=adapter.check_cancelled
    )

    res = provider.tools()[0](max_chunks=1)
    assert res.data["steps_executed"] == 2
    env.step.reset_mock()

    motion.move_to([0.2, 0.0, 0.0], gripper=None, max_steps=2)
    assert env.step.call_count == 2
    for call in env.step.call_args_list:
        assert call.args[0][3] == 1.0


def test_build_metaworld_toolkit_gates_action_model_and_enforces_no_prompt():
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    # Without wam_client (--no-am): wam_act is absent
    tk_no_am = _make_toolkit(env)
    try:
        assert tk_no_am.get_tool("wam_act") is None
    finally:
        tk_no_am.close()

    # With wam_client: wam_act mounted, no prompt param allowed, borrowed client not closed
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

        # Extra prompt argument and out-of-bounds max_chunks rejected before stepping
        for bad_args in ({"prompt": "reach"}, {"max_chunks": 0}, {"max_chunks": 21}):
            rejected = tk_with_am.execute_tool("wam_act", bad_args)
            assert rejected.is_error
        env.step.assert_not_called()

        # Valid call executes 2 steps and surfaces canonical tool_result fields
        res = tk_with_am.execute_tool("wam_act", {"max_chunks": 1})
        assert not res.is_error
        assert res.data["tool_result"]["steps_executed"] == 2
        assert res.data["tool_result"]["chunks_executed"] == 1
        assert res.data["tool_result"]["terminated"] is False
        assert res.data["tool_result"]["truncated"] is False
        assert res.data["tool_result"]["stop_reason"] == "max_chunks"
        assert "success" not in res.data["tool_result"]
    finally:
        tk_with_am.close()
    rpc.close.assert_not_called()


def test_wam_act_omitting_max_chunks_defaults_to_single_chunk():
    _, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    wam = FakeWamClient(uses_sessions=False, actions=np.zeros((2, 4), dtype=np.float32))
    tk = _make_toolkit(env, wam_client=wam)
    try:
        res = tk.execute_tool("wam_act", {})
        assert not res.is_error
        assert res.data["tool_result"]["chunks_executed"] == 1
        assert res.data["tool_result"]["steps_executed"] == 2
        assert res.data["tool_result"]["terminated"] is False
        assert res.data["tool_result"]["truncated"] is False
        assert res.data["tool_result"]["stop_reason"] == "max_chunks"
        assert len(wam.predict_calls) == 1
        assert env.step.call_count == 2
    finally:
        tk.close()
    assert wam.closed is False


def test_provider_tools_schema_and_toolkit_stateless_stateful_failures():
    adapter, _, env, _ = adapter_harness()
    obs = observation()
    env.last_obs = obs
    env.get_obs = lambda: obs

    # Inspect schema directly through provider.tools()
    stateless_fail = FakeWamClient(uses_sessions=False, error=RuntimeError("boom"))
    provider = build_metaworld_wam_provider(adapter, stateless_fail)
    assert not hasattr(provider, "act")
    tools = provider.tools()
    assert len(tools) == 1
    assert tools[0].name == "wam_act"
    assert "prompt" not in tools[0].input_schema["properties"]
    assert tools[0].input_schema["properties"]["max_chunks"]["minimum"] == 1
    assert tools[0].input_schema["properties"]["max_chunks"]["maximum"] == 20

    # Stateless 0-step predict failure returns flat error with execution_uncertain=False
    tk_stateless = _make_toolkit(env, wam_client=stateless_fail)
    try:
        with patch.object(
            tk_stateless, "get_env_state", wraps=tk_stateless.get_env_state
        ) as spy_capture:
            res = tk_stateless.execute_tool("wam_act", {})
        assert res.is_error
        assert "success" not in res.data
        assert res.execution_uncertain is False
        assert res.data["code"] == "action_model_predict_failed"
        assert isinstance(res.data["error"], str)
        assert "boom" in res.data["error"]
        assert spy_capture.call_count == 0
        env.step.assert_not_called()
    finally:
        tk_stateless.close()
    assert stateless_fail.closed is False

    # Stateful (uses_sessions=True) predict failure surfaces execution_uncertain=True
    stateful_fail = FakeWamClient(uses_sessions=True, error=RuntimeError("stateful"))
    tk_stateful = _make_toolkit(env, wam_client=stateful_fail)
    try:
        res = tk_stateful.execute_tool("wam_act", {})
        assert res.is_error
        assert res.execution_uncertain is True
        env.step.assert_not_called()
    finally:
        tk_stateful.close()
    assert stateful_fail.closed is False


def test_wam_act_via_toolkit_episode_end_and_cancel():
    _, _, env, _ = adapter_harness()
    obs = observation()
    obs["terminated"] = True
    env.last_obs = obs
    env.get_obs = lambda: obs

    wam = FakeWamClient(uses_sessions=False)
    tk = _make_toolkit(env, wam_client=wam)
    try:
        res = tk.execute_tool("wam_act", {"max_chunks": 2})
        assert not res.is_error
        assert res.data["tool_result"]["chunks_executed"] == 0
        assert res.data["tool_result"]["steps_executed"] == 0
        assert res.data["tool_result"]["terminated"] is True
        assert res.data["tool_result"]["truncated"] is False
        assert res.data["tool_result"]["stop_reason"] == "episode_ended"
        assert not wam.predict_calls
        env.step.assert_not_called()
    finally:
        tk.close()
    assert wam.closed is False

    # Cancellation during execute_tool reports tool_cancelled without stepping
    live_obs = observation()
    env.last_obs = live_obs
    env.get_obs = lambda: live_obs
    cancel_wam = FakeWamClient(uses_sessions=False, error=ToolCancelled("stop now"))
    tk_cancel = _make_toolkit(env, wam_client=cancel_wam)
    try:
        res = tk_cancel.execute_tool("wam_act", {"max_chunks": 1})
        assert res.is_error
        assert res.data["code"] == "tool_cancelled"
        assert res.data["interrupted"] is True
        env.step.assert_not_called()
    finally:
        tk_cancel.close()
    assert cancel_wam.closed is False
