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

"""Pad and pen TCPs share the controller EE orientation."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def pen_calibration(path: Path, config: dict[str, Any]) -> list[float]:
    """Load the solved pen offset and verify its controller and pad origin."""
    record = json.loads(path.expanduser().read_text())
    if record.get("robot_ip", config.get("robot_ip")) != config.get("robot_ip"):
        raise ValueError("Pen calibration belongs to a different controller")
    offset = np.asarray((record.get("result") or {}).get("offset_tcp_m"), dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError(
            "Calibration must contain a solved, finite offset_tcp_m in metres"
        )
    if record.get("grasp_tcp_flange_xyz_m") != config["grasp_tcp_flange_xyz_m"]:
        raise ValueError(
            "Pen calibration and deployment use different gripper TCP origins"
        )
    return offset.tolist()


def ee_to_grasp_tcp(
    flange_to_ee: np.ndarray,
    flange_tcp_xyz: Sequence[float],
    pen_offset: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute the active pad or pen transform in controller EE axes."""
    flange_to_ee = np.asarray(flange_to_ee, dtype=float)
    transform = np.eye(4)
    transform[:3, 3] = flange_to_ee[:3, :3].T @ (
        np.asarray(flange_tcp_xyz, dtype=float) - flange_to_ee[:3, 3]
    )
    # Pad and pen frames share the EE axes. The calibration is expressed in those axes.
    if pen_offset is not None:
        transform[:3, 3] += pen_offset
    return transform
