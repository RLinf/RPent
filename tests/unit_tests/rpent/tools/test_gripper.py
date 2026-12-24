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

"""Offline CPU contracts for ``rpent.tools.move_to``."""

import pytest

from rpent.tools.move_to.gripper import resolve_gripper_args, signed_opening


@pytest.mark.parametrize(
    ("command", "expected"),
    [(-1, 1.0), (-0.5, 0.75), (0, 0.23), ("hold", 0.23), (0.5, 0.25), (1, 0.0)],
)
def test_signed_opening_uses_the_supplied_hold_reference(command, expected):
    assert signed_opening(command, previous=0.23) == expected


@pytest.mark.parametrize("command", [-1.01, 1.01, float("nan")])
def test_signed_opening_rejects_invalid_commands(command):
    with pytest.raises(ValueError, match="gripper"):
        signed_opening(command, previous=0.4)


def test_gripper_defaults_distinguish_zero_opening_from_zero_command():
    assert resolve_gripper_args(
        arm="left", default_arm="right", val=0.0, gripper=None, steps=None
    ) == ("left", 10)
    assert resolve_gripper_args(
        arm=None, default_arm="right", val=None, gripper=0.0, steps=None
    ) == ("right", 5)
    assert resolve_gripper_args(
        arm="right", default_arm="left", val=None, gripper=-1.0, steps=12
    ) == ("right", 12)


@pytest.mark.parametrize(
    ("arm", "val", "gripper", "reason"),
    [
        ("left", None, None, "exactly one"),
        ("right", 0, 0, "exactly one"),
        (None, 0, None, "explicit arm"),
    ],
)
def test_gripper_argument_conflicts(arm, val, gripper, reason):
    with pytest.raises(ValueError, match=reason):
        resolve_gripper_args(
            arm=arm, default_arm="left", val=val, gripper=gripper, steps=None
        )
