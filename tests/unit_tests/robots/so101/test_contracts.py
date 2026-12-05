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

"""Offline tests for the SO-101 wire contract."""

from __future__ import annotations

import numpy as np
import pytest

from robots.so101.contracts import (
    MAX_JOINT_DELTA_RAD,
    env_meta,
    robot_state,
    validate_actions,
    validate_gripper,
    validate_joint_delta,
    validate_joint_target,
)


def test_env_meta_matches_rlinf_layout():
    meta = env_meta()
    assert meta["rlinf_task_id"] == "SO101ReachEnv-v1"
    assert meta["action_dim"] == meta["state_dim"] == 6
    assert meta["joint_names"][0] == "shoulder_pan"
    assert len(meta["joint_names"]) == 5
    assert meta == env_meta()


def test_joint_delta_accepts_the_limit_and_rejects_beyond_it():
    delta = [MAX_JOINT_DELTA_RAD, -MAX_JOINT_DELTA_RAD, 0.0, 0.01, 0.0]
    np.testing.assert_allclose(validate_joint_delta(delta), delta)
    with pytest.raises(ValueError, match="elbow_flex"):
        validate_joint_delta([0.0, 0.0, MAX_JOINT_DELTA_RAD + 0.01, 0.0, 0.0])


@pytest.mark.parametrize(
    "values", [[0.0] * 4, [0.0] * 6, [0.0, 0.0, float("nan"), 0.0, 0.0]]
)
def test_joint_vectors_reject_bad_shape_and_non_finite(values):
    with pytest.raises(ValueError, match="SO-101 joint"):
        validate_joint_delta(values)
    with pytest.raises(ValueError, match="SO-101 joint"):
        validate_joint_target(values)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("inf")])
def test_gripper_must_stay_in_unit_range(value):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_gripper(value)
    assert validate_gripper(0.0) == 0.0
    assert validate_gripper(1) == 1.0


def test_action_chunks_are_batched_and_shape_checked():
    assert validate_actions(np.zeros(6)).shape == (1, 6)
    assert validate_actions(np.zeros((20, 6))).dtype == np.float32
    with pytest.raises(ValueError, match=r"\[N, 6\]"):
        validate_actions(np.zeros((20, 7)))
    with pytest.raises(ValueError, match="finite"):
        validate_actions(np.full((2, 6), np.nan))


def test_robot_state_names_one_state_vector():
    state = robot_state(np.arange(6, dtype=np.float32))
    assert state["joint_names"][-1] == "wrist_roll"
    assert state["joint_position"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert state["gripper_position"] == 5.0
    with pytest.raises(ValueError, match=r"\(6,\)"):
        robot_state(np.zeros(5))
