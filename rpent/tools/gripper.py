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

"""Closed-loop check-first controller for continuous grippers."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and greater than zero, got {value!r}")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and greater than zero, got {value!r}")
    return number


@dataclass(frozen=True)
class GripperServoResult:
    """Measured gripper opening and stop state after ``servo_gripper`` completes.

    ``stop_reason`` is unset only when ``status == "reached"``.
    """

    status: Literal["reached", "not_reached", "episode_ended"]
    opening: float
    opening_error: float
    steps_used: int
    stop_reason: Literal["episode_ended", "max_steps", "blocked"] | None = None

    @property
    def reached(self) -> bool:
        """Whether the gripper reached ``opening_tol`` and satisfied settle checks."""
        return self.status == "reached"


def servo_gripper(
    target_opening: float,
    *,
    read_opening: Callable[[], float],
    step_gripper: Callable[[float, bool], None],
    max_steps: int,
    opening_tol: float,
    settle_steps: int = 0,
    settle_opening: float | None = None,
    is_done: Callable[[], bool] | None = None,
) -> GripperServoResult:
    """Drive a continuous gripper check-first until reached, blocked, or capped.

    All opening values (``target_opening``, ``read_opening()``,
    ``opening_tol``, and ``settle_opening``) share the caller's units (for
    example normalized ``[0, 1]`` or metres), with larger values meaning a
    wider opening.

    ``step_gripper`` receives ``(opening_error, within_tolerance)`` where
    ``opening_error = target_opening - current_opening``. When
    ``settle_steps > 0``, ``settle_opening`` must be supplied in the same
    units: arrival requires ``settle_steps`` consecutive steps whose opening
    changed by less than ``settle_opening``, and a closing command
    (``opening_error < 0``) that stalls for ``settle_steps`` outside
    ``opening_tol`` stops with ``status="not_reached"`` and
    ``stop_reason="blocked"``. Arrival takes priority if the episode ends on
    the same step.
    """
    if isinstance(target_opening, (bool, np.bool_)):
        raise ValueError(f"target_opening must be finite, got {target_opening!r}")
    target = float(target_opening)
    if not np.isfinite(target):
        raise ValueError(f"target_opening must be finite, got {target_opening!r}")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError(f"max_steps must be a non-negative integer, got {max_steps!r}")
    opening_tol = _positive_finite(opening_tol, "opening_tol")
    if type(settle_steps) is not int or settle_steps < 0:
        raise ValueError(
            f"settle_steps must be a non-negative integer, got {settle_steps!r}"
        )
    settle_tol: float | None = None
    if settle_opening is not None:
        settle_tol = _positive_finite(settle_opening, "settle_opening")
    elif settle_steps > 0:
        raise ValueError("settle_opening is required when settle_steps > 0")

    previous = 0.0
    still = 0
    reason: Literal["episode_ended", "max_steps", "blocked"] | None = None
    for steps in itertools.count():
        current = float(read_opening())
        if not np.isfinite(current):
            raise ValueError(
                f"measured gripper opening must be finite, got {current!r}"
            )
        error = target - current
        if steps > 0 and settle_tol is not None:
            still = still + 1 if abs(current - previous) < settle_tol else 0
        previous = current
        settled = still >= settle_steps
        within = abs(error) <= opening_tol
        if within and settled:
            break
        if is_done is not None and is_done():
            reason = "episode_ended"
            break
        if steps >= max_steps:
            reason = "max_steps"
            break
        if settle_steps > 0 and settled and error < 0:
            reason = "blocked"
            break
        step_gripper(error, within)

    status: Literal["reached", "not_reached", "episode_ended"] = (
        "reached"
        if reason is None
        else "episode_ended"
        if reason == "episode_ended"
        else "not_reached"
    )
    return GripperServoResult(
        status=status,
        opening=current,
        opening_error=error,
        steps_used=steps,
        stop_reason=reason,
    )
