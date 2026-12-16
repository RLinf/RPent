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

"""Measure TCP tracking in the table frame and pace checked, empty lifts."""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from bimanual.core.kinematics import Kinematics


@dataclass(frozen=True)
class TrackingConfig:
    """Use the station calibration without opening a camera or a second CAN client."""

    table_from_base: np.ndarray
    offset: np.ndarray
    adaptive_lift: bool = False

    def eligible(self, delta: np.ndarray | None, opening_error: float) -> bool:
        """Restrict pacing to open-gripper, upward move_delta commands."""
        if not self.adaptive_lift or delta is None or not abs(opening_error) <= 0.1:
            return False
        x, y, z = self.table_from_base[:3, :3] @ delta
        return bool(np.hypot(x, y) < 1e-6 and 0.02 - 1e-9 <= z <= 0.15 + 1e-9)


class PathTracking:
    """One bounded stream. The reference is the current phase, never the lookahead."""

    def __init__(self, config: TrackingConfig, model: Kinematics, adaptive: bool):
        self.config = config
        self.model = model
        self.adaptive = adaptive
        self.samples: list[dict] = []
        self.delay_s = 0.0
        self._anchor: tuple[float, float] | None = None

    def _tcp(self, joints: np.ndarray) -> tuple[np.ndarray, Rotation]:
        pose = self.model.fk_xyzrpy(joints)
        if not np.isfinite(pose).all():
            raise ValueError("Invalid FK during ARX5 tracking")
        rotation = Rotation.from_euler("xyz", pose[3:])
        center = pose[:3] + rotation.apply(self.config.offset)
        table = self.config.table_from_base
        return table[:3, :3] @ center + table[:3, 3], rotation

    def sample(
        self, stamp: float, elapsed: float, expected: np.ndarray, joints: np.ndarray
    ) -> dict:
        """Record feedback before issuing the next target, in metres and seconds."""
        reference, rotation = self._tcp(expected)
        actual, measured = self._tcp(joints)
        error = (reference - actual) * 1000
        sample = {
            "sample_s": stamp,
            "reference_s": elapsed,
            "reference_joints_rad": expected.tolist(),
            "measured_joints_rad": joints.tolist(),
            "reference_tcp_m": reference.tolist(),
            "measured_tcp_m": actual.tolist(),
            "tcp_error_mm": float(np.linalg.norm(error)),
            "z_lag_mm": float(error[2]),
            "xy_error_mm": float(np.linalg.norm(error[:2])),
            "angle_error_deg": degrees((rotation * measured.inv()).magnitude()),
            "max_joint_error_rad": float(np.max(np.abs(expected - joints))),
        }
        self.samples.append(sample)
        return sample

    def pace(self, interval: float, remaining: float) -> None:
        """Reduce phase speed only. Never catch up, extrapolate or retry a stalled lift."""
        sample = self.samples[-1]
        lag = sample["z_lag_mm"]
        if (
            sample["tcp_error_mm"] > 10
            or sample["xy_error_mm"] > 5
            or sample["angle_error_deg"] > 3
        ):
            raise RuntimeError("ARX5 adaptive lift exceeded its tracking envelope")
        # Compare against a fixed position anchor, so encoder noise cannot
        # reset the stall timer. Never resume a stopped trajectory here.
        z = sample["measured_tcp_m"][2]
        if lag <= 3 or self._anchor is None or z > self._anchor[1] + 0.00025:
            self._anchor = (sample["sample_s"], z)
        elif sample["sample_s"] - self._anchor[0] > 0.25:
            raise RuntimeError("ARX5 adaptive lift stopped advancing")
        # Ignore normal following error. Slow earlier in the final 300 ms.
        deadband = 2.0 + min(1.0, remaining / 0.30)
        slowdown = min(0.5, max(0.0, (lag - deadband) / 6.0))
        extra = interval * slowdown
        if self.delay_s + extra > 1.0:
            raise RuntimeError("ARX5 adaptive lift exhausted its time budget")
        self.delay_s += extra

    def summary(self) -> dict:
        """Keep the planner receipt compact even for long paths."""
        errors = np.asarray([s["tcp_error_mm"] for s in self.samples])
        return {
            "adaptive_lift": self.adaptive,
            "samples": len(self.samples),
            "delay_ms": self.delay_s * 1000,
            "peak_tcp_mm": float(errors.max()),
            "rms_tcp_mm": float(np.sqrt(np.mean(errors**2))),
            "peak_angle_deg": max(s["angle_error_deg"] for s in self.samples),
        }
