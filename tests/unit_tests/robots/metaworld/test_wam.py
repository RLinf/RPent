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

from unittest.mock import Mock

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
    adapter, _, env, _ = adapter_harness()
    provider = build_metaworld_wam_provider(
        adapter, model, check_cancelled=adapter.check_cancelled
    )
    env.get_obs = Mock(return_value=observation())
    res = provider.act()
    assert res.is_error
    assert res.data["code"] == "action_model_predict_failed"
    assert res.data["steps_executed"] == 0
    assert res.execution_uncertain is False
    env.step.assert_not_called()


@pytest.mark.parametrize("uses_sessions", [True, None])
def test_stateful_or_unknown_wam_predict_error_propagates_as_uncertain(uses_sessions):
    rpc = Mock()
    rpc.call.side_effect = [
        metadata(uses_sessions=uses_sessions),
        {"actions": np.zeros((2, 7))},
    ]
    model = MetaWorldWAMClient(rpc)
    adapter, _, env, _ = adapter_harness()
    provider = build_metaworld_wam_provider(
        adapter, model, check_cancelled=adapter.check_cancelled
    )
    env.get_obs = Mock(return_value=observation())
    with pytest.raises(ValueError):
        provider.act()
    env.step.assert_not_called()


def test_already_terminated_episode_reports_terminated_without_predicting():
    wam = Mock()
    adapter, _, env, _ = adapter_harness()
    obs = observation()
    obs["terminated"] = True
    env.get_obs = lambda: obs
    provider = build_metaworld_wam_provider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    res = provider.act(max_chunks=2)
    assert res.data["chunks_executed"] == 0
    assert res.data["steps_executed"] == 0
    assert res.data["terminated"] is True
    assert res.data["truncated"] is False
    assert res.data["stop_reason"] == "episode_ended"
    wam.predict.assert_not_called()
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
    res = provider.act(max_chunks=3)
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


def test_wam_checks_cancellation_before_predicting():
    adapter, _, env, check_cancelled = adapter_harness()
    wam = Mock()
    provider = build_metaworld_wam_provider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    check_cancelled.side_effect = ToolCancelled("stop")
    with pytest.raises(ToolCancelled):
        provider.act()
    wam.predict.assert_not_called()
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
        provider.act(max_chunks=1)
    assert env.step.call_count == 1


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

    res = provider.act(max_chunks=1)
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

    # Without wam_client (--no-am): wam_act absent and action_model_available=False
    tk_no_am = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        in_memory=True,
    )
    try:
        assert tk_no_am.get_tool("wam_act") is None
        assert tk_no_am._action_model_available is False
    finally:
        tk_no_am.close()

    # With wam_client: wam_act mounted, no prompt param allowed, borrowed client not closed
    rpc = Mock()
    rpc.call.side_effect = [
        metadata(uses_sessions=False),
        {"actions": np.zeros((2, 4))},
    ]
    wam = MetaWorldWAMClient(rpc)
    tk_with_am = build_metaworld_toolkit(
        runtime_kwargs={"env_client": env, "wam_client": wam},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        in_memory=True,
    )
    try:
        decl = tk_with_am.get_tool("wam_act")
        assert decl is not None
        assert decl.requires_action_model is True
        assert "prompt" not in decl.input_schema["properties"]

        # Extra prompt argument rejected before executing any step
        rejected = tk_with_am.execute_tool("wam_act", {"prompt": "reach"})
        assert rejected.is_error
        env.step.assert_not_called()

        # Valid call executes 2 steps and surfaces canonical tool_result fields
        res = tk_with_am.execute_tool("wam_act", {"max_chunks": 1})
        assert not res.is_error
        assert res.data["tool_result"]["steps_executed"] == 2
        assert res.data["tool_result"]["chunks_executed"] == 1
        assert "success" not in res.data["tool_result"]
    finally:
        tk_with_am.close()
    rpc.close.assert_not_called()
