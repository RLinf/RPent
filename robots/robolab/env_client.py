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

"""RPC client for one RoboLab episode."""

from __future__ import annotations

from typing import Any

import numpy as np

from rpent.components.env.client import BaseEnvClient


class RoboLabEnvClient(BaseEnvClient):
    """Use the shared environment RPC routes and expose native episode status."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 300.0,
        "env.step": 120.0,
        "env.chunk_step": 600.0,
    }

    def __init__(self, client: Any, *, expected_meta: dict[str, Any]) -> None:
        self._motion: dict | None = None
        super().__init__(client, expected_meta=expected_meta)

    def reset(self) -> dict[str, Any]:
        """A successful reset establishes a known episode and motion protocol."""
        self._motion_unknown = True
        obs = super().reset()
        version = obs.pop("_rpent_droid_motion", None)
        if version is not None and (type(version) is not int or version != 1):
            raise ValueError(f"Expected DROID motion protocol 1, got {version!r}")
        self.supports_droid_motion = version == 1
        self._motion = None
        self.terminated = self.truncated = False
        self.last_info: dict[str, Any] = {}
        self._motion_unknown = False
        return obs

    def _check_known(self) -> None:
        if self._motion_unknown:
            raise RuntimeError("RoboLab execution state unknown; reset required")

    def _before_step(self) -> None:
        self._check_known()
        if self.terminated or self.truncated:
            raise RuntimeError("RoboLab episode has ended")
        self._motion = None
        self._motion_unknown = True

    def _after_step(self, result: tuple) -> tuple:
        self.terminated = bool(result[2])
        self.truncated = bool(result[3])
        self.last_info = dict(result[4])
        self._motion_unknown = False
        return result

    def step(self, flat_action: Any) -> tuple:
        self._before_step()
        return self._after_step(super().step(flat_action))

    def chunk_step(
        self, flat_actions: Any, *, return_all_frames: bool = False
    ) -> tuple:
        self._before_step()
        return self._after_step(
            super().chunk_step(flat_actions, return_all_frames=return_all_frames)
        )

    def get_status(self) -> dict[str, Any]:
        return self._client.call("env.get_status", timeout_s=self._TIMEOUT_S["default"])

    def motion_state(self) -> dict:
        """Read the measured state paired with the last acknowledged observation."""
        self._check_known()
        if self._motion is None:
            state = self._client.call(
                "env.motion_state", timeout_s=self._TIMEOUT_S["default"]
            )
            _validate_motion(state)
            self._motion = state
        return self._motion

    def solve_ik(
        self, xyz: list, quaternion_xyzw: list, *, expected_state_id: str
    ) -> dict:
        """Request a single IK candidate without stepping the robot."""
        self._check_known()
        plan = self._client.call(
            "env.solve_ik",
            kwargs={
                "xyz": xyz,
                "quaternion_xyzw": quaternion_xyzw,
                "expected_state_id": expected_state_id,
            },
            timeout_s=self._TIMEOUT_S["default"],
        )
        if type(plan["ok"]) is not bool:
            raise ValueError("Expected a boolean IK decision")
        if plan["state_id"] != expected_state_id:
            self._motion_unknown = True
            if plan["ok"] or plan["reason"] != "stale_state":
                raise RuntimeError("IK response belongs to a different state")
        if plan["ok"]:
            _array(plan["joint_positions_rad"], (7,))
        return plan

    def apply_joint_target(self, action: list, *, state: dict) -> dict:
        """Only a verified reply unlocks the next write or snapshot."""
        self._check_known()
        self._motion_unknown = True
        reply = self._client.call(
            "env.apply_joint_target",
            args=(action,),
            kwargs={"expected_state_id": state["state_id"]},
            timeout_s=self._TIMEOUT_S["env.step"],
        )
        accepted, count = reply["accepted"], reply["executed_steps"]
        if (
            type(accepted) is not bool
            or type(count) is not int
            or count != int(accepted)
        ):
            raise ValueError("Expected a zero-step refusal or one-step acknowledgement")
        after = reply["state"]
        _validate_motion(after)
        if accepted:
            if (
                after["episode_id"] != state["episode_id"]
                or after["control_steps"] != state["control_steps"] + 1
                or after["state_id"] == state["state_id"]
            ):
                raise RuntimeError(
                    "DROID acknowledgement does not match the requested step"
                )
            obs = reply["obs"]
            _array(obs["states"], (8,))
            for field in ("main_images", "wrist_images", "task_descriptions"):
                if field not in obs:
                    raise ValueError(f"DROID step observation missing {field}")
            self.last_obs = obs
        elif after["state_id"] != state["state_id"]:
            # A different writer advanced the environment. No matching observation.
            return reply
        self._motion = after
        self.last_info = dict(after["task_status"])
        self.terminated = self.last_info["terminated"]
        self.truncated = self.last_info["truncated"]
        self._motion_unknown = False
        return reply


def _array(value, shape):
    array = np.asarray(value)
    if (
        array.shape != shape
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"invalid RoboLab measurement, expected finite {shape}")
    return array


def _validate_motion(raw):
    if not isinstance(raw, dict) or not all(
        isinstance(raw.get(k), str) and raw[k] for k in ("episode_id", "state_id")
    ):
        raise ValueError("invalid RoboLab motion identity")
    if type(raw.get("control_steps")) is not int or raw["control_steps"] < 0:
        raise ValueError("invalid RoboLab motion counter")
    robot = raw["robot"]
    _array(robot["arm_joint_positions_rad"], (7,))
    _array(robot["eef_position_world_m"], (3,))
    quaternion = _array(robot["eef_quaternion_xyzw"], (4,))
    if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-5):
        raise ValueError("invalid measured TCP orientation")
    _array(robot["gripper_joint_positions_rad"], (1,))
    limits = _array(raw["arm_limits_rad"], (7, 2))
    if (limits[:, 0] >= limits[:, 1]).any():
        raise ValueError("invalid native joint limits")
    if raw["gripper_target_native"] is not None and (
        type(raw["gripper_target_native"]) is not int
        or raw["gripper_target_native"] not in (0, 1)
    ):
        raise ValueError("invalid native gripper target")
    status = raw["task_status"]
    if any(type(status.get(k)) is not bool for k in ("terminated", "truncated")):
        raise ValueError("invalid native termination")
