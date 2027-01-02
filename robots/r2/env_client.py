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

"""Agent-side RPC client for the Robbyant R2 Rubik's Cube environment."""

from __future__ import annotations

from typing import Any

import numpy as np

from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc import RpcClient


class R2EnvClient(BaseEnvClient):
    """Remote client forwarding explicit R2 Rubik's Cube operations over RPC."""

    _TIMEOUT_S: dict[str, float] = {
        **BaseEnvClient._TIMEOUT_S,
        "env.observe": 60.0,
        "env.diagnose": 30.0,
        "env.recover_robot": 120.0,
        "env.move_to_start": 120.0,
        "env.handoff_cube": 600.0,
        "env.pickup_cube": 600.0,
        "env.recenter_cube": 90.0,
        "env.normalize_posture": 120.0,
        "env.compile_moves": 30.0,
        "env.apply_moves": 600.0,
        "env.twist_top": 120.0,
        "env.twist_side": 120.0,
        "env.switch_holder": 120.0,
        "env.reorient_handoff": 150.0,
        "env.get_hud_frames": 60.0,
        "env.request_stop": 10.0,
    }

    def __init__(
        self,
        client: RpcClient,
        *,
        expected_meta: dict[str, Any],
        reset_on_connect: bool = False,
    ) -> None:
        super().__init__(
            client,
            expected_meta=expected_meta,
            reset_on_connect=reset_on_connect,
        )
        self.server_meta = dict(expected_meta)
        self.last_obs: dict[str, Any] | None = None

    def observe(
        self, *, refresh_pose: bool = False, force_register: bool = False
    ) -> dict[str, Any]:
        """Capture a synchronized robot, camera, HUD, and cube state snapshot."""
        obs = self._client.call(
            "env.observe",
            kwargs={"refresh_pose": refresh_pose, "force_register": force_register},
            timeout_s=self._TIMEOUT_S["env.observe"],
        )
        self.last_obs = obs
        return obs

    def diagnose(self) -> dict[str, Any]:
        """Read controller health and dual-arm FK/TCP diagnostics."""
        return self._client.call(
            "env.diagnose",
            timeout_s=self._TIMEOUT_S["env.diagnose"],
        )

    def recover_robot(self) -> dict[str, Any]:
        """Execute tiered hardware fault recovery and re-assert holder clamping."""
        return self._client.call(
            "env.recover_robot",
            timeout_s=self._TIMEOUT_S["env.recover_robot"],
        )

    def move_to_start(self) -> dict[str, Any]:
        """Move both R2 arms safely to the collision-free start pose."""
        return self._client.call(
            "env.move_to_start",
            timeout_s=self._TIMEOUT_S["env.move_to_start"],
        )

    def handoff_cube(
        self,
        *,
        move_start_first: bool = False,
        settle_after_grip_s: float = 0.0,
    ) -> dict[str, Any]:
        """Clamp the cube in the holding gripper and sense its initial 6D pose."""
        return self._client.call(
            "env.handoff_cube",
            kwargs={
                "move_start_first": move_start_first,
                "settle_after_grip_s": float(settle_after_grip_s),
            },
            timeout_s=self._TIMEOUT_S["env.handoff_cube"],
        )

    def pickup_cube(self) -> dict[str, Any]:
        """Run four-stage autonomous tabletop visual pickup."""
        return self._client.call(
            "env.pickup_cube",
            timeout_s=self._TIMEOUT_S["env.pickup_cube"],
        )

    def recenter_cube(self) -> dict[str, Any]:
        """Run visual pad-slip recentering toward the nominal hold center."""
        return self._client.call(
            "env.recenter_cube",
            timeout_s=self._TIMEOUT_S["env.recenter_cube"],
        )

    def normalize_posture(self) -> dict[str, Any]:
        """Normalize a tilted holding posture back to horizontal hold."""
        return self._client.call(
            "env.normalize_posture",
            timeout_s=self._TIMEOUT_S["env.normalize_posture"],
        )

    def compile_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Preview 96-state DP compiled operations and post-state without motion."""
        return self._client.call(
            "env.compile_moves",
            args=(moves,),
            kwargs={"allow_opposite_commute": allow_opposite_commute},
            timeout_s=self._TIMEOUT_S["env.compile_moves"],
        )

    def apply_moves(
        self, moves: str | list[str], *, allow_opposite_commute: bool = True
    ) -> dict[str, Any]:
        """Compile and execute Singmaster moves closed-loop on R2."""
        return self._client.call(
            "env.apply_moves",
            args=(moves,),
            kwargs={"allow_opposite_commute": allow_opposite_commute},
            timeout_s=self._TIMEOUT_S["env.apply_moves"],
        )

    def twist_top(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the current world ``+Z`` top face."""
        return self._client.call(
            "env.twist_top",
            args=(int(quarter_turns),),
            timeout_s=self._TIMEOUT_S["env.twist_top"],
        )

    def twist_side(self, quarter_turns: int = -1) -> dict[str, Any]:
        """Twist the outer ``-Y``/``+Y`` side face."""
        return self._client.call(
            "env.twist_side",
            args=(int(quarter_turns),),
            timeout_s=self._TIMEOUT_S["env.twist_side"],
        )

    def switch_holder(self) -> dict[str, Any]:
        """Transfer the cube hold to the opposite gripper in place."""
        return self._client.call(
            "env.switch_holder",
            timeout_s=self._TIMEOUT_S["env.switch_holder"],
        )

    def reorient_handoff(
        self, axis: str = "y", quarter_turns: int = 1
    ) -> dict[str, Any]:
        """Rotate the whole cube 90 degrees and hand off."""
        return self._client.call(
            "env.reorient_handoff",
            kwargs={"axis": axis, "quarter_turns": int(quarter_turns)},
            timeout_s=self._TIMEOUT_S["env.reorient_handoff"],
        )

    def get_hud_frames(self) -> list[np.ndarray]:
        """Fetch accumulated 2x2 HUD frames for episode video export."""
        return self._client.call(
            "env.get_hud_frames",
            timeout_s=self._TIMEOUT_S["env.get_hud_frames"],
        )

    def request_stop(self) -> dict[str, Any]:
        """Request an immediate joint hold on the R2 controller."""
        return self._client.call(
            "env.request_stop",
            timeout_s=self._TIMEOUT_S["env.request_stop"],
        )
