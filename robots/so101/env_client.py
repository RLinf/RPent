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

"""SO-101 env client forwarding explicit methods over an RPC transport."""

from __future__ import annotations

from typing import Any

import numpy as np

from robots.so101.contracts import JOINT_NAMES, env_meta
from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc import RpcClient, RpcError


class SO101ChunkExecutionError(RpcError):
    """A chunk failed after at least one action reached the robot."""

    def __init__(
        self,
        message: str,
        *,
        steps_executed: int,
        observation: Any = None,
    ) -> None:
        super().__init__("env.chunk_step", message)
        self.steps_executed = int(steps_executed)
        self.observation = observation


class SO101EnvClient(BaseEnvClient):
    """Remote client for one RLinf-backed SO-101 environment."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "default": 30.0,
        "env.reset": 180.0,
        "env.go_to_rest": 180.0,
        "env.move_joint_delta": 60.0,
        "env.goto_joints": 60.0,
        "env.set_gripper": 30.0,
        "env.chunk_step": 300.0,
    }

    def __init__(self, client: RpcClient, *, reset_on_connect: bool = True) -> None:
        self._joint_limits: tuple[np.ndarray, np.ndarray] | None = None
        super().__init__(
            client, expected_meta=env_meta(), reset_on_connect=reset_on_connect
        )

    def _remember(self, result: dict[str, Any]) -> dict[str, Any]:
        observation = result.get("observation")
        if isinstance(observation, list) and observation:
            self.last_obs = observation[-1]
        elif isinstance(observation, dict):
            self.last_obs = observation
        return result

    def reset(self) -> dict[str, Any]:
        """Reset the environment and return its first observation."""
        observation = self._client.call(
            "env.reset", timeout_s=self._TIMEOUT_S["env.reset"]
        )
        if isinstance(observation, dict) and observation.get("error"):
            raise ValueError(str(observation["error"]))
        self.last_obs = observation
        return self.last_obs

    def get_observation(self) -> dict[str, Any]:
        """Read the current joints and main camera without moving the arm."""
        observation = self._client.call(
            "env.get_observation", timeout_s=self._TIMEOUT_S["default"]
        )
        if isinstance(observation, dict) and observation.get("error"):
            # A camera/observation failure is a tool refusal, not a transport
            # failure: surface it without killing the env server.
            raise ValueError(str(observation["error"]))
        self.last_obs = observation
        return self.last_obs

    def get_robot_state(self) -> dict[str, Any]:
        """Return joint names, joint positions, and the gripper opening."""
        state = self._client.call(
            "env.get_robot_state", timeout_s=self._TIMEOUT_S["default"]
        )
        if isinstance(state, dict) and state.get("error"):
            raise ValueError(str(state["error"]))
        limits = state.get("joint_limits") if isinstance(state, dict) else None
        if isinstance(limits, dict):
            low = np.asarray(limits["low"], dtype=np.float64)
            high = np.asarray(limits["high"], dtype=np.float64)
            if low.shape == high.shape == (len(JOINT_NAMES),):
                self._joint_limits = (low, high)
        return state

    def get_camera_meta(self, camera_name: str | None = None) -> dict[str, Any]:
        """Return the camera names and output resolutions.

        Args:
            camera_name: One camera such as ``wrist_1``; omit for every camera.
        """
        meta = self._client.call(
            "env.get_camera_meta", timeout_s=self._TIMEOUT_S["default"]
        )
        if isinstance(meta, dict) and meta.get("error"):
            raise ValueError(str(meta["error"]))
        if camera_name is None:
            return meta
        cameras = meta["cameras"]
        if camera_name not in cameras:
            raise ValueError(
                f"unknown SO-101 camera {camera_name!r}; choices are {sorted(cameras)}"
            )
        return cameras[camera_name]

    def get_raw_frames(self) -> dict[str, np.ndarray]:
        """Return each camera's latest native-resolution BGR frame by name."""
        frames = self._client.call(
            "env.get_raw_frames", timeout_s=self._TIMEOUT_S["default"]
        )
        return {
            name: np.asarray(frame, dtype=np.uint8) for name, frame in frames.items()
        }

    def move_joint_delta(self, delta_rad: np.ndarray | list[float]) -> dict[str, Any]:
        """Move the five arm joints by a bounded amount in radians."""
        return self._remember(
            self._client.call(
                "env.move_joint_delta",
                args=(np.asarray(delta_rad, dtype=np.float64),),
                timeout_s=self._TIMEOUT_S["env.move_joint_delta"],
            )
        )

    def goto_joints(
        self, qpos_rad: np.ndarray | list[float], *, gripper: float | None = None
    ) -> dict[str, Any]:
        """Servo the five arm joints to absolute targets in radians."""
        target = np.asarray(qpos_rad, dtype=np.float64)
        if self._joint_limits is None:
            # Report a limit refusal here so the worker does not have to reject
            # the target over RPC.
            self.get_robot_state()
        if self._joint_limits is not None:
            low, high = self._joint_limits
            outside = (target < low) | (target > high)
            if outside.any():
                names = [JOINT_NAMES[index] for index in np.flatnonzero(outside)]
                raise ValueError(
                    f"SO-101 joint target {target.tolist()} is outside the "
                    f"model limits [{low.tolist()}, {high.tolist()}] for {names}"
                )
        return self._remember(
            self._client.call(
                "env.goto_joints",
                args=(target,),
                kwargs={"gripper": None if gripper is None else float(gripper)},
                timeout_s=self._TIMEOUT_S["env.goto_joints"],
            )
        )

    def set_gripper(self, position: float) -> dict[str, Any]:
        """Move the gripper to an opening in ``0..1`` while holding the joints."""
        return self._remember(
            self._client.call(
                "env.set_gripper",
                args=(float(position),),
                timeout_s=self._TIMEOUT_S["env.set_gripper"],
            )
        )

    def go_to_rest(self) -> dict[str, Any]:
        """Move the arm to the configured rest pose."""
        return self._remember(
            self._client.call(
                "env.go_to_rest", timeout_s=self._TIMEOUT_S["env.go_to_rest"]
            )
        )

    def chunk_step(
        self, actions: np.ndarray, *, return_all_frames: bool = False
    ) -> dict[str, Any]:
        """Execute an absolute ``[N, 6]`` action chunk."""
        result = self._client.call(
            "env.chunk_step",
            args=(np.asarray(actions, dtype=np.float32),),
            kwargs={"return_all_frames": bool(return_all_frames)},
            timeout_s=self._TIMEOUT_S["env.chunk_step"],
        )
        if isinstance(result, dict) and result.get("error"):
            steps = int(result.get("steps_executed") or 0)
            observation = result.get("observation")
            if steps > 0:
                self._remember(result)
                raise SO101ChunkExecutionError(
                    str(result["error"]),
                    steps_executed=steps,
                    observation=observation,
                )
            raise ValueError(str(result["error"]))
        return self._remember(result)
