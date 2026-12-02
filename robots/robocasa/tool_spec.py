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

"""RoboCasa declarative tool specs and ``move_to`` runtime adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from components.tools.move_to import MoveToSpec


def _noop() -> None:
    """No-op default cancellation callback."""


def resolve_robocasa_gripper(
    env: Any, gripper: float | str | None, target_q: float
) -> float:
    """Return the PandaOmron gripper command, servoing to ``target_q`` for ``'hold'``."""
    if isinstance(gripper, str) or gripper is None:
        cur = float(env.gripper_qpos[0])
        return float(np.clip(60.0 * (cur - target_q), -1.0, 1.0))
    grip_val = float(gripper)
    if not np.isfinite(grip_val):
        raise ValueError(f"gripper must be finite, got {gripper!r}")
    return float(np.clip(grip_val, -1.0, 1.0))


def calibrate_pos_jacobian(
    env: Any,
    *,
    gripper: float,
    check_cancelled: Callable[[], None] = _noop,
    step_env: Callable[[np.ndarray], None] | None = None,
) -> np.ndarray:
    """Probe the 3 arm axes to estimate ``world_dpos ~= J @ action_xyz``."""
    cols: list[np.ndarray] = []
    for axis in range(3):
        p0 = np.asarray(env.eef_pos, dtype=np.float64).copy()
        action = np.zeros(12, dtype=np.float64)
        action[11] = -1.0
        action[axis] = 0.4
        action[6] = gripper
        for _ in range(3):
            check_cancelled()
            if step_env is not None:
                step_env(action)
            else:
                env.step(action)
        cols.append((np.asarray(env.eef_pos, dtype=np.float64) - p0) / (0.4 * 3))
    return np.stack(cols, axis=1)


class RoboCasaServoAdapter:
    """Adapt a RoboCasa environment to ``ServoMotionAdapter``."""

    def __init__(
        self,
        *,
        env: Any,
        check_cancelled: Callable[[], None] = _noop,
        step_env: Callable[[np.ndarray], None] | None = None,
        get_pos_jac: Callable[[], np.ndarray | None] | None = None,
        set_pos_jac: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Bind a RoboCasa environment and optional primitive or Jacobian hooks."""
        self._env = env
        self._check_cancelled = check_cancelled
        self._step_env = step_env
        self._get_pos_jac = get_pos_jac
        self._set_pos_jac = set_pos_jac
        self._pos_jac: np.ndarray | None = None
        self._target_q: float | None = None

    def _resolve_target_q(self) -> float:
        """Return the hold-width target for the current move, initializing lazily."""
        if self._target_q is None:
            self._target_q = float(self._env.gripper_qpos[0])
        return self._target_q

    def prepare(self, *, gripper: float | str | None) -> None:
        """Snapshot the carry-safe gripper width and calibrate the online Jacobian."""
        self._target_q = float(self._env.gripper_qpos[0])
        self._ensure_jac_inv(gripper)

    def get_position(self) -> np.ndarray:
        """Return the current world-frame end-effector position ``[x, y, z]``."""
        return np.asarray(self._env.eef_pos, dtype=np.float64)

    def get_orientation(self) -> np.ndarray:
        """Return the current end-effector quaternion in robosuite ``xyzw`` order."""
        return np.asarray(self._env.eef_quat, dtype=np.float64)

    def is_done(self) -> bool:
        """RoboCasa runs with ``ignore_done=True``; servoing runs to arrival or budget."""
        return False

    def _ensure_jac_inv(self, gripper: float | str | None) -> np.ndarray:
        """Return the cached pseudoinverse position Jacobian, calibrating if needed."""
        jac = self._get_pos_jac() if self._get_pos_jac is not None else self._pos_jac
        if jac is None:
            grip_val = resolve_robocasa_gripper(
                self._env, gripper, self._resolve_target_q()
            )
            jac = calibrate_pos_jacobian(
                self._env,
                gripper=grip_val,
                check_cancelled=self._check_cancelled,
                step_env=self._step_env,
            )
            if self._set_pos_jac is not None:
                self._set_pos_jac(jac)
            else:
                self._pos_jac = jac
        return np.linalg.pinv(jac)

    def step_towards(
        self,
        step_dxyz: np.ndarray,
        *,
        step_dyaw: float | None,
        action_scale: float,
        yaw_action_scale: float,
        gripper: float | str | None,
    ) -> None:
        """Map a world-frame delta through the online Jacobian and step PandaOmron."""
        del step_dyaw, action_scale, yaw_action_scale
        jac_inv = self._ensure_jac_inv(gripper)
        action = np.zeros(12, dtype=np.float64)
        action[11] = -1.0
        action[0:3] = np.clip(jac_inv @ step_dxyz, -1.0, 1.0)
        action[6] = resolve_robocasa_gripper(
            self._env, gripper, self._resolve_target_q()
        )
        if self._step_env is not None:
            self._step_env(action)
        else:
            self._env.step(action)

    def check_cancelled(self) -> None:
        """Check the owning tool cancellation boundary."""
        self._check_cancelled()

    def diagnostics(self) -> dict[str, Any]:
        """Expose current gripper finger width for tool results."""
        return {"gripper_qpos": round(float(self._env.gripper_qpos[0]), 4)}


def bind_move_to_adapter(
    *,
    env: Any,
    check_cancelled: Callable[[], None] = _noop,
    step_env: Callable[[np.ndarray], None] | None = None,
    get_pos_jac: Callable[[], np.ndarray | None] | None = None,
    set_pos_jac: Callable[[np.ndarray], None] | None = None,
) -> RoboCasaServoAdapter:
    """Build a :class:`RoboCasaServoAdapter` for ``RoboCasaPrimitives`` or standalone use."""
    return RoboCasaServoAdapter(
        env=env,
        check_cancelled=check_cancelled,
        step_env=step_env,
        get_pos_jac=get_pos_jac,
        set_pos_jac=set_pos_jac,
    )


def replay_robocasa_actions(env: Any, actions: Sequence[dict[str, Any]]) -> None:
    """Replay recorded 12-D ``robocasa.action`` entries via ``env.step``."""
    for item in actions:
        fmt = item.get("format")
        if fmt != "robocasa.action":
            raise ValueError(f"expected 'robocasa.action', got {fmt!r}")
        env.step(np.asarray(item["data"], dtype=np.float64))


ROBOCASA_MOVE_TO_SPEC = MoveToSpec(
    mode="servo",
    arms=(),
    frame_id="world",
    quat_order="xyzw",
    orientation_mode="none",
    pos_tol_m=0.012,
    rot_tol_rad=0.02,
    max_steps=200,
    step_clip_m=0.02,
    step_norm="l2",
    action_scale=0.05,
    bind_adapter=bind_move_to_adapter,
    replay_actions=replay_robocasa_actions,
    respawn_env_per_case=True,
    scene_arg_keys=("task_name", "split", "seed"),
    obs_eef_xyz_path=("robot0_eef_pos",),
)


def get_tool_specs() -> dict[str, Any]:
    """Return RoboCasa's declarative tool specs."""
    return {"move_to": ROBOCASA_MOVE_TO_SPEC}
