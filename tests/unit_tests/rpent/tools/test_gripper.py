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


@pytest.mark.parametrize(
    ("val", "gripper", "steps", "expected"),
    [
        (0.0, None, None, 17),
        (None, 0.0, None, 3),
        (None, -1.0, 12, 12),
        (1.0, None, 2, 2),
    ],
)
def test_gripper_step_defaults_come_from_the_caller(val, gripper, steps, expected):
    assert (
        resolve_gripper_args(
            val=val, gripper=gripper, steps=steps, native_steps=17, signed_steps=3
        )
        == expected
    )


@pytest.mark.parametrize(("val", "gripper"), [(None, None), (0, 0)])
def test_gripper_requires_one_command_even_with_explicit_steps(val, gripper):
    with pytest.raises(ValueError, match="exactly one"):
        resolve_gripper_args(
            val=val, gripper=gripper, steps=1, native_steps=17, signed_steps=3
        )
