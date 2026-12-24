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

"""Franka env client forwarding explicit methods over an RPC transport."""

from __future__ import annotations

from typing import Any

import numpy as np

from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc import RpcClient


class FrankaEnvClient(BaseEnvClient):
    """Remote client for one RLinf-backed Franka environment."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "default": 30.0,
        "env.reset": 180.0,
        "env.move_delta": 120.0,
        "env.rotate_delta": 120.0,
        "env.move_pose": 120.0,
        "env.set_gripper": 120.0,
        "env.set_gripper_width": 120.0,
        "env.chunk_step": 300.0,
    }

    def __init__(self, client: RpcClient, *, reset_on_connect: bool = True) -> None:
        self._client = client
        self._last_states: np.ndarray | None = None
        self.meta = self._client.call(
            "env.get_env_meta", timeout_s=self._TIMEOUT_S["default"]
        )
        if reset_on_connect:
            self.reset()

    def reset(self) -> dict[str, Any]:
        result = self._client.call("env.reset", timeout_s=self._TIMEOUT_S["env.reset"])
        self.last_obs = result
        self._remember_states(result.get("states"))
        return result

    def _remember_states(self, states: Any) -> None:
        if states is not None:
            self._last_states = states

    def get_robot_state(self) -> dict[str, Any]:
        robot_state = self._client.call(
            "env.get_robot_state", timeout_s=self._TIMEOUT_S["default"]
        )
        if self._last_states is not None:
            robot_state["wrapped_state_vector"] = self._last_states
        return robot_state

    def get_observation(self) -> dict[str, Any]:
        observation = self._client.call(
            "env.get_observation", timeout_s=self._TIMEOUT_S["default"]
        )
        if "states" not in observation and self._last_states is not None:
            observation["states"] = self._last_states
        self._remember_states(observation.get("states"))
        self.last_obs = observation
        return observation

    def get_camera_meta(self) -> dict[str, Any] | None:
        return self._client.call(
            "env.get_camera_meta",
            timeout_s=self._TIMEOUT_S["default"],
        )

    def move_delta(self, delta_xyz: np.ndarray | list[float]) -> dict[str, Any]:
        result = self._client.call(
            "env.move_delta",
            kwargs={"delta_xyz": np.asarray(delta_xyz, dtype=np.float32)},
            timeout_s=self._TIMEOUT_S["env.move_delta"],
        )
        self._remember_states(result.get("states"))
        return result

    def rotate_delta(self, delta_rpy: np.ndarray | list[float]) -> dict[str, Any]:
        result = self._client.call(
            "env.rotate_delta",
            kwargs={"delta_rpy": np.asarray(delta_rpy, dtype=np.float32)},
            timeout_s=self._TIMEOUT_S["env.rotate_delta"],
        )
        self._remember_states(result.get("states"))
        return result

    def set_gripper(self, *, open: bool) -> dict[str, Any]:
        result = self._client.call(
            "env.set_gripper",
            kwargs={"open": bool(open)},
            timeout_s=self._TIMEOUT_S["env.set_gripper"],
        )
        self._remember_states(result.get("states"))
        return result

    def set_gripper_width(self, *, width_m: float) -> dict[str, Any]:
        result = self._client.call(
            "env.set_gripper_width",
            kwargs={"width_m": float(width_m)},
            timeout_s=self._TIMEOUT_S["env.set_gripper_width"],
        )
        self._remember_states(result.get("states"))
        return result

    def move_native_pose(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send an absolute pad-centre pose to the standalone arm."""
        from robots.franka.native.waypoint_protocol import (
            WAYPOINT_PROTOCOL,
            waypoint_protocol_error,
        )

        if error := waypoint_protocol_error(self.meta):
            raise RuntimeError(error)
        result = self._client.call(
            "env.move_native_pose",
            kwargs={"request": {**request, "waypoint_protocol": WAYPOINT_PROTOCOL}},
            timeout_s=self._TIMEOUT_S["env.move_pose"],
        )
        if result.get("controller_fault"):
            raise RuntimeError(result["controller_fault"])
        if not result["ok"] and not result.get("aborted"):
            raise RuntimeError(result["error"])
        return result

    def move_pose(
        self,
        target_pose_xyzw: np.ndarray | list[float],
        *,
        pos_tolerance_m: float | None = None,
        rot_tolerance_rad: float | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "target_pose_xyzw": np.asarray(target_pose_xyzw, dtype=np.float32)
        }
        if pos_tolerance_m is not None:
            kw["pos_tolerance_m"] = float(pos_tolerance_m)
        if rot_tolerance_rad is not None:
            kw["rot_tolerance_rad"] = float(rot_tolerance_rad)
        if timeout_s is not None:
            kw["timeout_s"] = float(timeout_s)
        result = self._client.call(
            "env.move_pose",
            kwargs=kw,
            timeout_s=self._TIMEOUT_S["env.move_pose"],
        )
        self._remember_states(result.get("states"))
        return result

    def chunk_step(
        self,
        actions: np.ndarray,
        *,
        return_all_frames: bool = False,
    ) -> dict[str, Any]:
        result = self._client.call(
            "env.chunk_step",
            kwargs={
                "actions": np.asarray(actions, dtype=np.float32),
                "return_all_frames": bool(return_all_frames),
            },
            timeout_s=self._TIMEOUT_S["env.chunk_step"],
        )
        observation = result.get("observation")
        if isinstance(observation, list) and observation:
            self._remember_states(observation[-1].get("states"))
        elif isinstance(observation, dict):
            self._remember_states(observation.get("states"))
        return result
