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

"""Offline CPU contracts for ``rpent.tools.motion.gripper``."""

from __future__ import annotations

import numpy as np
import pytest

from rpent.tools.motion import GripperServoResult, servo_gripper


def test_servo_gripper_settles_and_passes_within_tolerance_flag() -> None:
    readings = iter([1.0, 0.4, 0.05, 0.05, 0.05])
    steps: list[tuple[float, bool]] = []

    result = servo_gripper(
        0.0,
        read_opening=lambda: next(readings),
        step_gripper=lambda error, within: steps.append((error, within)),
        max_steps=10,
        opening_tol=0.08,
        settle_steps=2,
        settle_opening=0.01,
    )
    assert isinstance(result, GripperServoResult)
    assert result.reached and result.status == "reached" and result.stop_reason is None
    assert result.steps_used == len(steps) == 4
    assert result.opening == pytest.approx(0.05)
    assert result.opening_error == pytest.approx(-0.05)
    assert [within for _, within in steps] == [False, False, True, True]


def test_servo_gripper_handles_metric_openings_and_blocked_close() -> None:
    # Metric 0.08 m stroke: closing stops as blocked when stalled on an object.
    close_steps = 0

    def step_close(error: float, within: bool) -> None:
        nonlocal close_steps
        close_steps += 1
        assert error < 0 and not within

    blocked = servo_gripper(
        0.0,
        read_opening=lambda: 0.035,
        step_gripper=step_close,
        max_steps=10,
        opening_tol=0.004,
        settle_steps=2,
        settle_opening=0.001,
    )
    assert not blocked.reached
    assert blocked.status == "not_reached" and blocked.stop_reason == "blocked"
    assert blocked.steps_used == close_steps == 2

    # Opening never triggers "blocked"; it runs until max_steps.
    open_steps = 0

    def step_open(error: float, within: bool) -> None:
        nonlocal open_steps
        open_steps += 1
        assert error > 0 and not within

    capped = servo_gripper(
        0.08,
        read_opening=lambda: 0.035,
        step_gripper=step_open,
        max_steps=4,
        opening_tol=0.004,
        settle_steps=2,
        settle_opening=0.001,
    )
    assert not capped.reached
    assert capped.status == "not_reached" and capped.stop_reason == "max_steps"
    assert capped.steps_used == open_steps == 4


def test_servo_gripper_priority_defaults_and_validation() -> None:
    # Default settle_steps=0 reaches immediately and takes priority over episode end.
    immediate = servo_gripper(
        0.5,
        read_opening=lambda: 0.52,
        step_gripper=pytest.fail,
        max_steps=0,
        opening_tol=0.05,
        is_done=lambda: True,
    )
    assert immediate.reached and immediate.status == "reached"
    assert immediate.stop_reason is None and immediate.steps_used == 0

    ended = servo_gripper(
        0.0,
        read_opening=lambda: 0.8,
        step_gripper=pytest.fail,
        max_steps=5,
        opening_tol=0.05,
        is_done=lambda: True,
    )
    assert not ended.reached
    assert ended.status == "episode_ended" and ended.stop_reason == "episode_ended"
    assert ended.steps_used == 0

    # settle_steps=0 disables blocked-stall detection even when closing does not move.
    no_settle = servo_gripper(
        0.0,
        read_opening=lambda: 0.4,
        step_gripper=lambda *_: None,
        max_steps=2,
        opening_tol=0.05,
    )
    assert no_settle.status == "not_reached" and no_settle.stop_reason == "max_steps"
    assert no_settle.steps_used == 2

    with pytest.raises(TypeError, match="opening_tol"):
        servo_gripper(
            0.0,
            read_opening=pytest.fail,
            step_gripper=pytest.fail,
            max_steps=1,
        )

    for kwargs, match in (
        (
            {"target_opening": True, "max_steps": 1, "opening_tol": 0.05},
            "target_opening",
        ),
        (
            {"target_opening": np.bool_(True), "max_steps": 1, "opening_tol": 0.05},
            "target_opening",
        ),
        (
            {"target_opening": np.nan, "max_steps": 1, "opening_tol": 0.05},
            "target_opening",
        ),
        ({"target_opening": 0.5, "max_steps": -1, "opening_tol": 0.05}, "max_steps"),
        ({"target_opening": 0.5, "max_steps": True, "opening_tol": 0.05}, "max_steps"),
        ({"target_opening": 0.5, "max_steps": 1, "opening_tol": 0}, "opening_tol"),
        ({"target_opening": 0.5, "max_steps": 1, "opening_tol": True}, "opening_tol"),
        (
            {
                "target_opening": 0.5,
                "max_steps": 1,
                "opening_tol": 0.05,
                "settle_steps": -1,
            },
            "settle_steps",
        ),
        (
            {
                "target_opening": 0.5,
                "max_steps": 1,
                "opening_tol": 0.05,
                "settle_steps": 2,
            },
            "settle_opening is required",
        ),
        (
            {
                "target_opening": 0.5,
                "max_steps": 1,
                "opening_tol": 0.05,
                "settle_opening": -0.1,
            },
            "settle_opening",
        ),
        (
            {
                "target_opening": 0.5,
                "max_steps": 1,
                "opening_tol": 0.05,
                "settle_steps": 2,
                "settle_opening": np.bool_(True),
            },
            "settle_opening",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            servo_gripper(
                read_opening=pytest.fail,
                step_gripper=pytest.fail,
                **kwargs,
            )

    with pytest.raises(ValueError, match="measured gripper opening"):
        servo_gripper(
            0.5,
            read_opening=lambda: float("nan"),
            step_gripper=pytest.fail,
            max_steps=2,
            opening_tol=0.05,
        )
