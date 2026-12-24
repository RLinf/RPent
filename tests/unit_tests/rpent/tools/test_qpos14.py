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

"""Contracts for partial updates to dual-arm targets."""

import numpy as np
import pytest

from rpent.tools.move_to.qpos14 import apply_qpos_update, normalize_qpos_updates


@pytest.mark.parametrize(
    "updates, error, message",
    [
        ([], ValueError, "at least one update"),
        ({"arm": "left"}, ValueError, "at least one update"),
        ([None], TypeError, "must be a mapping"),
        ([{"arm": "left", "arm_qpos": [0], "gripper": 1}], ValueError, "arm_qpos"),
    ],
)
def test_invalid_structure_precedes_gripper_validation(updates, error, message):
    with pytest.raises(error, match=message):
        normalize_qpos_updates(updates, validate_gripper=lambda _: pytest.fail())


def test_partial_updates_write_only_the_specified_joints_and_grippers():
    checked = []
    updates = normalize_qpos_updates(
        [
            {"arm": "left", "gripper": "0.25"},
            {"arm": "right", "arm_qpos": [4] * 6},
            {"arm": "left", "arm_qpos": [5] * 6, "gripper": 0.5},
        ],
        validate_gripper=checked.append,
    )
    assert checked == [0.25, 0.5]
    action = np.arange(14, dtype=float)
    apply_qpos_update(action, updates[0])
    np.testing.assert_array_equal(action, [*range(6), 0.25, *range(7, 14)])
    apply_qpos_update(action, updates[1])
    np.testing.assert_array_equal(action, [*range(6), 0.25, *([4] * 6), 13])
    apply_qpos_update(action, updates[2])
    np.testing.assert_array_equal(action, [*([5] * 6), 0.5, *([4] * 6), 13])
