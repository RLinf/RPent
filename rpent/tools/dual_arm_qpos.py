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

"""Joint updates for two six-joint arms with one gripper value per arm."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def normalize_qpos_updates(
    updates: Any, *, validate_gripper: Callable[[float], None]
) -> list[dict[str, Any]]:
    """Validate a full waypoint batch before the caller can issue any commands.

    Each update addresses one arm. The caller supplies the gripper limits
    and error messages for its controller.
    """
    if not isinstance(updates, list) or not updates:
        raise ValueError("qpos updates must contain at least one update")
    normalized = []
    for update in updates:
        if not isinstance(update, dict):
            raise TypeError("qpos update must be a mapping")
        arm = update.get("arm")
        if arm not in ("left", "right"):
            raise ValueError("arm must be 'left' or 'right'")
        joints = update.get("arm_qpos")
        gripper = update.get("gripper")
        if joints is None and gripper is None:
            raise ValueError("qpos update must set arm_qpos and/or gripper")
        item: dict[str, Any] = {"arm": arm}
        if joints is not None:
            arm_qpos = np.asarray(joints, dtype=np.float64)
            if arm_qpos.shape != (6,) or not np.isfinite(arm_qpos).all():
                raise ValueError("arm_qpos must be finite and have shape (6,)")
            item["arm_qpos"] = arm_qpos
        if gripper is not None:
            value = float(gripper)
            validate_gripper(value)
            item["gripper"] = value
        normalized.append(item)
    return normalized


def apply_qpos_update(action: np.ndarray, update: dict[str, Any]) -> None:
    """Apply a normalized update to a 14-element action in place.

    The left arm comes first. Each arm has six joint targets followed by
    one gripper value.
    """
    offset = 0 if update["arm"] == "left" else 7
    if "arm_qpos" in update:
        action[offset : offset + 6] = update["arm_qpos"]
    if "gripper" in update:
        action[offset + 6] = update["gripper"]
