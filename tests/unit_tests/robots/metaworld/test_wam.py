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
from robots.metaworld.adapter import MetaWorldWamProvider
from tests.unit_tests.robots.metaworld.test_contracts import adapter_harness


def metadata():
    return {
        "control": dict(METAWORLD_CONTROL),
        "camera_roles": ["primary"],
        "state_schema": {"eef_position": 3, "gripper_opening": 1},
        "chunk_size": None,
        "uses_sessions": False,
    }


def observation():
    return {
        "rgb": np.zeros((3, 4, 3), np.uint8),
        "eef_position": [0.0, 0.0, 0.0],
        "gripper_opening": 0.5,
        "instruction": "reach",
        "terminated": False,
        "truncated": False,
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
    rpc.call.side_effect = [metadata(), {"actions": actions}]
    model = MetaWorldWAMClient(rpc)
    adapter, _, env, _ = adapter_harness()
    provider = MetaWorldWamProvider(
        adapter, model, check_cancelled=adapter.check_cancelled
    )
    env.get_obs = Mock(return_value=observation())
    with pytest.raises(ValueError):
        provider.wam_act()
    env.step.assert_not_called()


def test_chunks_refresh_observations_and_stop_at_terminal():
    rpc = Mock()
    rpc.call.side_effect = [metadata(), {"actions": np.zeros((3, 4))}]
    adapter, _, env, _ = adapter_harness()
    provider = MetaWorldWamProvider(
        adapter, MetaWorldWAMClient(rpc), check_cancelled=adapter.check_cancelled
    )
    obs = observation()
    env.get_obs = lambda: obs

    def step(action):
        obs["terminated"] = True
        return obs, 0, True, False, {}

    env.step.side_effect = step
    assert provider.wam_act(max_chunks=3).data["steps"] == 1
    assert env.step.call_count == 1
    request = rpc.call.call_args.kwargs["args"][0]
    assert request["images"]["primary"].shape == (3, 4, 3)
    assert request["state"]["gripper_opening"].shape == (1,)
    assert set(request["state"]) == {"eef_position", "gripper_opening"}
    assert request["instruction"] == "reach"


def test_wam_checks_cancellation_before_predicting():
    from rpent.tools.toolkit import ToolCancelled

    adapter, _, env, check_cancelled = adapter_harness()
    wam = Mock()
    provider = MetaWorldWamProvider(
        adapter, wam, check_cancelled=adapter.check_cancelled
    )
    check_cancelled.side_effect = ToolCancelled("stop")
    with pytest.raises(ToolCancelled):
        provider.wam_act()
    wam.predict.assert_not_called()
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
    provider = MetaWorldWamProvider(
        adapter, MetaWorldWAMClient(rpc), check_cancelled=adapter.check_cancelled
    )

    res = provider.wam_act(max_chunks=1)
    assert res.data["steps"] == 2
    env.step.reset_mock()

    motion.move_to([0.2, 0.0, 0.0], gripper=None, max_steps=2)
    assert env.step.call_count == 2
    for call in env.step.call_args_list:
        assert call.args[0][3] == 1.0
