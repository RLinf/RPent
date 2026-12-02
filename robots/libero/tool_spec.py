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

"""LIBERO declarative tool specs and ``move_to`` runtime adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from components.tools.move_to import MoveToSpec


def _noop() -> None:
    """No-op default cancellation callback."""


class LiberoServoAdapter:
    """Adapt a LIBERO environment to ``ServoMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] = _noop,
        get_position: Callable[[], np.ndarray] | None = None,
        step_env: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Bind a LIBERO environment and optional primitive hooks."""
        self._env = env
        self._check_cancelled = check_cancelled
        self._get_position = get_position
        self._step_env = step_env

    def prepare(self, *, gripper: float | str | None) -> None:
        """No-op pre-servo hook; LIBERO requires no online calibration."""
        del gripper

    def get_position(self) -> np.ndarray:
        """Return the latest end-effector position ``[x, y, z]``."""
        if self._get_position is not None:
            return np.asarray(self._get_position(), dtype=np.float32)
        return np.asarray(self._env.last_obs["states"], dtype=np.float32)[:3]

    def get_orientation(self) -> np.ndarray:
        """Return the current end-effector quaternion in LIBERO ``xyzw`` order."""
        return np.asarray(self._env.raw_obs()["robot0_eef_quat"], dtype=np.float64)

    def is_done(self) -> bool:
        """Return whether LIBERO has signaled episode termination or truncation."""
        return bool(self._env.terminated or self._env.truncated)

    def step_towards(
        self,
        step_dxyz: np.ndarray,
        *,
        step_dyaw: float | None,
        action_scale: float,
        yaw_action_scale: float,
        gripper: float | str | None,
    ) -> None:
        """Send one 7-D OSC_POSE delta action to LIBERO."""
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(step_dxyz / action_scale, -1.0, 1.0)
        if step_dyaw is not None:
            action[5] = float(np.clip(step_dyaw / yaw_action_scale, -1.0, 1.0))
        if gripper is None:
            action[6] = -1.0
        else:
            grip_val = float(gripper)
            if not np.isfinite(grip_val):
                raise ValueError(f"gripper must be finite, got {gripper!r}")
            action[6] = grip_val
        if self._step_env is not None:
            self._step_env(action)
        else:
            self._env.step(action)

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary."""
        self._check_cancelled()

    def diagnostics(self) -> dict[str, Any]:
        """Expose LIBERO episode termination flags."""
        return {
            "terminated": self._env.terminated,
            "truncated": self._env.truncated,
        }


def bind_move_to_adapter(
    *,
    env: Any,
    check_cancelled: Callable[[], None] = _noop,
    get_position: Callable[[], np.ndarray] | None = None,
    step_env: Callable[[np.ndarray], None] | None = None,
) -> LiberoServoAdapter:
    """Build a :class:`LiberoServoAdapter` for ``LiberoPrimitives`` or standalone use."""
    return LiberoServoAdapter(
        env=env,
        check_cancelled=check_cancelled,
        get_position=get_position,
        step_env=step_env,
    )


def replay_libero_actions(env: Any, actions: Sequence[dict[str, Any]]) -> None:
    """Replay recorded ``libero.action`` entries via batched ``chunk_step``."""
    if not actions:
        return
    vectors: list[np.ndarray] = []
    for item in actions:
        fmt = item.get("format")
        if fmt != "libero.action":
            raise ValueError(f"expected 'libero.action', got {fmt!r}")
        vectors.append(np.asarray(item["data"], dtype=np.float32))
    batch_size = 64
    for start in range(0, len(vectors), batch_size):
        if env.terminated or env.truncated:
            break
        batch = np.stack(vectors[start : start + batch_size], axis=0)
        env.chunk_step(batch, return_all_frames=False)


LIBERO_MOVE_TO_SPEC = MoveToSpec(
    mode="servo",
    arms=(),
    frame_id="world",
    quat_order="xyzw",
    orientation_mode="yaw",
    pos_tol_m=0.012,
    rot_tol_rad=0.02,
    max_steps=80,
    step_clip_m=0.025,
    yaw_step_clip_rad=0.1,
    action_scale=0.05,
    yaw_action_scale=0.10,
    bind_adapter=bind_move_to_adapter,
    replay_actions=replay_libero_actions,
    scene_arg_keys=("suite", "task", "seed", "libero_type", "max_episode_steps"),
    obs_eef_xyz_path=("states",),
)


def get_tool_specs() -> dict[str, Any]:
    """Return LIBERO's declarative tool specs."""
    return {"move_to": LIBERO_MOVE_TO_SPEC}
