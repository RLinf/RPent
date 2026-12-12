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

"""Agent-side RPC client for BEHAVIOR."""

from collections.abc import Sequence
from threading import Lock
from typing import Any

import numpy as np

from rpent.components.env.client import BaseEnvClient

# R1Pro's 61-value evaluation observation expresses both hands in the base frame.
EEF_XYZ = {"left": slice(17, 20), "right": slice(42, 45)}
FINGER_POS = {"left": slice(24, 26), "right": slice(49, 51)}


class BehaviorEnvClient(BaseEnvClient):
    """Keep the latest confirmed observation and episode status."""

    execution_unknown = True
    terminated = truncated = False

    def __init__(
        self,
        client,
        *,
        expected_meta: dict,
        reset_on_connect: bool = True,
        slot: int = 0,
        instance_id: int | None = None,
    ) -> None:
        self._slot = slot
        self._instance_id = instance_id
        self.scene_views: dict[int, dict] = {}
        self.scene_lock = Lock()
        self.scene_snapshot = None
        self.image_lock = Lock()
        self.last_image_step = -1
        self.gripper_commands: np.ndarray | None = None
        super().__init__(
            client, expected_meta=expected_meta, reset_on_connect=reset_on_connect
        )

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset the scene and cache the observation separately from info."""
        self.execution_unknown = True
        self.last_obs, self.last_info = self._client.call(
            "env.reset",
            kwargs={"slot": self._slot, "instance_id": self._instance_id},
            timeout_s=self._TIMEOUT_S["env.reset"],
        )
        self.gripper_commands = None
        with self.scene_lock:
            self.scene_views.clear()
            self.scene_snapshot = None
        with self.image_lock:
            self.last_image_step = -1
        self.terminated = self.truncated = self.execution_unknown = False
        return self.last_obs, self.last_info

    def get_task_language(self) -> str:
        """Read the task instruction for this client's environment slot."""
        return self._client.call(
            "env.get_task_language",
            kwargs={"slot": self._slot},
            timeout_s=self._TIMEOUT_S["default"],
        )

    def get_scene_state(self, *, refresh: bool = False):
        """Reuse the slot's confirmed snapshot unless a fresh observation is requested."""
        with self.scene_lock:
            if self.execution_unknown:
                raise RuntimeError("Reset before querying an unconfirmed episode.")
            if refresh:
                self.scene_snapshot = None
            if self.scene_snapshot is None:
                self.scene_snapshot = self._client.call(
                    "env.get_scene_state", kwargs={"slot": self._slot}, timeout_s=120
                )
            return self.scene_snapshot

    def solve_tcp_ik(
        self,
        state: np.ndarray,
        arm: str,
        base_pose_world: Sequence[float] | np.ndarray,
        xyz_world: Sequence[float] | np.ndarray,
        rpy_world_deg: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray | None, float | None]:
        """Solve a measured or candidate arm configuration in the simulator runtime."""
        joints, residual = self._client.call(
            "env.solve_tcp_ik",
            args=(state, arm, base_pose_world, xyz_world, rpy_world_deg),
            timeout_s=120,
        )
        return joints, residual

    def chunk_step(
        self, flat_actions: np.ndarray, *, return_all_frames: bool = False
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit one action block and retain only confirmed episode state."""
        if self.execution_unknown or self.terminated or self.truncated:
            raise RuntimeError("Reset BEHAVIOR before submitting another action block.")
        if return_all_frames:
            raise ValueError(
                "BEHAVIOR RPC returns the final frame of each action block."
            )

        self.execution_unknown = True
        with self.scene_lock:
            self.scene_snapshot = None
        result = self._client.call(
            "env.chunk_step",
            args=(flat_actions,),
            kwargs={"slot": self._slot},
            timeout_s=self._TIMEOUT_S["env.chunk_step"],
        )
        info = result[-1]
        executed = info.get("executed_actions")
        if executed is None:  # Older servers omit the applied block length.
            self.gripper_commands = None
            return tuple(result)
        reported = np.asarray(executed)
        if reported.shape != (1,) or reported.dtype.kind not in "iu":
            raise ValueError(
                f"Expected one integer executed action count, got {executed!r}."
            )
        count = int(reported[0])
        if not 0 <= count <= len(flat_actions):
            raise ValueError(f"Invalid executed action count: {count}")
        info["executed_actions"] = count
        if count:
            self.gripper_commands = np.asarray(flat_actions)[count - 1, [14, 22]].copy()
        self.last_obs, _, self.terminated, self.truncated, self.last_info = result
        self.execution_unknown = False
        return tuple(result)
