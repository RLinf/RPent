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

"""Shared sliding-window stall detectors for closed-loop arm and mobile-base motions."""

from __future__ import annotations

import math

import numpy as np


class PoseStallDetector:
    """Detect stalled 6-DoF or 3-DoF TCP motion over a sliding control-step window."""

    def __init__(
        self,
        *,
        window: int = 25,
        min_steps: int = 30,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.01,
    ) -> None:
        if int(window) < 1:
            raise ValueError(f"window must be >= 1, got {window!r}")
        if int(min_steps) < 0:
            raise ValueError(f"min_steps must be >= 0, got {min_steps!r}")
        if not math.isfinite(float(pos_tol_m)) or float(pos_tol_m) < 0.0:
            raise ValueError(f"pos_tol_m must be finite and >= 0, got {pos_tol_m!r}")
        if not math.isfinite(float(rot_tol_rad)) or float(rot_tol_rad) < 0.0:
            raise ValueError(
                f"rot_tol_rad must be finite and >= 0, got {rot_tol_rad!r}"
            )
        self.window = int(window)
        self.min_steps = int(min_steps)
        self.pos_tol_m = float(pos_tol_m)
        self.rot_tol_rad = float(rot_tol_rad)
        self._pos_hist: list[np.ndarray] = []
        self._rot_hist: list[np.ndarray | None] = []

    def record(self, pos_xyz: np.ndarray, rot_matrix: np.ndarray | None = None) -> None:
        """Append the TCP position, and its rotation matrix when tracked, for one step."""
        self._pos_hist.append(np.asarray(pos_xyz, dtype=float).copy())
        self._rot_hist.append(
            None if rot_matrix is None else np.asarray(rot_matrix, dtype=float).copy()
        )

    def is_stalled(self) -> bool:
        """Return whether the pose moved less than both tolerances over the window."""
        if len(self._pos_hist) <= self.min_steps or len(self._pos_hist) <= self.window:
            return False
        d_pos = float(
            np.linalg.norm(self._pos_hist[-1] - self._pos_hist[-(self.window + 1)])
        )
        if not (d_pos < self.pos_tol_m):
            return False
        cur_r = self._rot_hist[-1]
        prev_r = self._rot_hist[-(self.window + 1)]
        if cur_r is not None and prev_r is not None:
            if not (np.isfinite(cur_r).all() and np.isfinite(prev_r).all()):
                return False
            from scipy.spatial.transform import Rotation

            d_ang = float(Rotation.from_matrix(cur_r @ prev_r.T).magnitude())
            if not (d_ang < self.rot_tol_rad):
                return False
        return True


class PlanarStallDetector:
    """Detect stalled planar mobile-base motion ``(x, y, travelled_yaw)``."""

    def __init__(
        self,
        *,
        window: int = 25,
        min_steps: int = 30,
        pos_tol_m: float = 0.004,
        yaw_tol_rad: float = 0.015,
    ) -> None:
        if int(window) < 1:
            raise ValueError(f"window must be >= 1, got {window!r}")
        if int(min_steps) < 0:
            raise ValueError(f"min_steps must be >= 0, got {min_steps!r}")
        if not math.isfinite(float(pos_tol_m)) or float(pos_tol_m) < 0.0:
            raise ValueError(f"pos_tol_m must be finite and >= 0, got {pos_tol_m!r}")
        if not math.isfinite(float(yaw_tol_rad)) or float(yaw_tol_rad) < 0.0:
            raise ValueError(
                f"yaw_tol_rad must be finite and >= 0, got {yaw_tol_rad!r}"
            )
        self.window = int(window)
        self.min_steps = int(min_steps)
        self.pos_tol_m = float(pos_tol_m)
        self.yaw_tol_rad = float(yaw_tol_rad)
        self._hist: list[np.ndarray] = []

    def record(self, x: float, y: float, yaw: float) -> None:
        """Append the base position and travelled yaw for one step."""
        self._hist.append(np.array([float(x), float(y), float(yaw)], dtype=float))

    def is_stalled(self) -> bool:
        """Return whether the base moved less than both tolerances over the window."""
        if len(self._hist) <= self.min_steps or len(self._hist) <= self.window:
            return False
        cur = self._hist[-1]
        prev = self._hist[-(self.window + 1)]
        d_xy = float(np.linalg.norm(cur[:2] - prev[:2]))
        d_yaw = abs(float(cur[2] - prev[2]))
        return bool(d_xy < self.pos_tol_m and d_yaw < self.yaw_tol_rad)
