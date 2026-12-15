# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MetaWorld WAM client contract validation and bounded execution."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from components.sim.metaworld.control import METAWORLD_CONTROL
from components.sim.metaworld.wam_client import MetaWorldWAMClient
from rpent.tools.toolkit import ToolCancelled

from .conftest import (
    make_metaworld_toolkit,
    make_wam_metadata,
    make_wam_observation,
)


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
    rpc.call.return_value = {**make_wam_metadata(), **change}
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
def test_rejects_bad_chunk_before_any_step(tmp_path, actions):
    rpc = Mock()
    rpc.call.side_effect = [make_wam_metadata(), {"actions": actions}]
    model = MetaWorldWAMClient(rpc)
    tk = make_metaworld_toolkit(tmp_path, wam_client=model)
    tk.env.get_obs = Mock(return_value=make_wam_observation())
    with pytest.raises(ValueError):
        tk.wam_act()
    tk.env.step.assert_not_called()


def test_chunks_refresh_observations_and_stop_at_terminal(tmp_path):
    rpc = Mock()
    rpc.call.side_effect = [make_wam_metadata(), {"actions": np.zeros((3, 4))}]
    tk = make_metaworld_toolkit(tmp_path, wam_client=MetaWorldWAMClient(rpc))
    obs = make_wam_observation()
    tk.env.get_obs = lambda: obs

    def step(action):
        obs["terminated"] = True
        return obs, 0, True, False, {}

    tk.env.step.side_effect = step
    assert tk.wam_act(max_chunks=3).data["steps"] == 1
    assert tk.env.step.call_count == 1
    request = rpc.call.call_args.kwargs["args"][0]
    assert request["images"]["primary"].shape == (3, 4, 3)
    assert request["state"]["gripper_opening"].shape == (1,)
    assert set(request["state"]) == {"eef_position", "gripper_opening"}
    assert request["instruction"] == "reach"


def test_wam_checks_cancellation_before_predicting(tmp_path, monkeypatch):
    wam = Mock()
    tk = make_metaworld_toolkit(tmp_path, wam_client=wam)
    monkeypatch.setattr(
        tk, "raise_if_cancelled", Mock(side_effect=ToolCancelled("stop"))
    )
    with pytest.raises(ToolCancelled):
        tk.wam_act()
    wam.predict.assert_not_called()
    tk.env.step.assert_not_called()
