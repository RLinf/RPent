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

"""Dual-Franka env client forwarding explicit methods over an RPC transport."""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from robots.dual_franka.origin_video import CAMERA_VIDEOS
from robots.franka.env_client import FrankaEnvClient
from robots.franka.native.waypoint_protocol import (
    WAYPOINT_PROTOCOL,
    waypoint_protocol_error,
)
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcClient

_logger = get_logger("dual_franka_recording")
_MOTION_TIMEOUT_S = 120.0
_RECOVERY_TIMEOUT_S = 240.0


class DualFrankaEnvClient(FrankaEnvClient):
    """Remote client for one RLinf-backed dual-Franka environment."""

    def __init__(self, client: RpcClient, *, reset_on_connect: bool = True) -> None:
        super().__init__(client, reset_on_connect=False)
        if not reset_on_connect and self.meta.get("explicit_reset_only") is not True:
            raise RuntimeError(
                "operator-mediated reset requires a dual-Franka env server advertising "
                "explicit_reset_only=True; upgrade/restart the external server"
            )
        if reset_on_connect:
            self.reset()

    @contextmanager
    def record_origin(self, output_dir: Path) -> Iterator[None]:
        """Record the rig's three local color streams for the duration of a task."""
        if not self.meta.get("supports_origin_recording"):
            raise RuntimeError(
                "--record-origin requires the updated local dual-Franka RPC server. "
                "Restart it before starting the task."
            )
        directory = output_dir.resolve()
        for name in CAMERA_VIDEOS.values():
            if (directory / name).exists():
                raise FileExistsError(f"Refusing to replace {directory / name}")
        marker = directory / f".origin-{uuid.uuid4().hex}"
        with marker.open("x") as file:
            file.write(str(os.getpid()))

        def update(enabled: bool) -> dict[str, Any]:
            response = self._client.call(
                "env.set_origin_recording",
                kwargs={"marker": str(marker), "enabled": enabled},
                timeout_s=35,
            )
            if not response["ok"]:
                raise RuntimeError(f"Origin recording failed: {response['error']}")
            return response["videos"]

        try:
            update(True)
            try:
                yield
            finally:
                failed = sys.exc_info()[0] is not None
                try:
                    videos = update(False)
                    for name, info in videos.items():
                        if info["stale_frames"]:
                            _logger.warning("%s repeated stale frames: %s", name, info)
                    _logger.info("Finalized origin videos in %s: %s", directory, videos)
                except Exception:
                    if not failed:
                        raise
                    _logger.exception(
                        "Could not finalize origin videos after task error"
                    )
        finally:
            marker.unlink(missing_ok=True)

    def get_observation(self) -> dict[str, Any]:
        observation = self._client.call(
            "env.get_observation", timeout_s=self._TIMEOUT_S["default"]
        )
        if "states" not in observation:
            raise RuntimeError(
                "Dual-Franka server must return live states; restart the updated server"
            )
        self._remember_states(observation["states"])
        return observation

    def move_delta(
        self, arm: str, delta_xyz: np.ndarray | list[float]
    ) -> dict[str, Any]:
        result = self._client.call(
            "env.move_delta",
            kwargs={
                "arm": str(arm),
                "delta_xyz": np.asarray(delta_xyz, dtype=np.float32),
            },
            timeout_s=_MOTION_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result

    def rotate_delta(
        self, arm: str, delta_rpy: np.ndarray | list[float]
    ) -> dict[str, Any]:
        result = self._client.call(
            "env.rotate_delta",
            kwargs={
                "arm": str(arm),
                "delta_rpy": np.asarray(delta_rpy, dtype=np.float32),
            },
            timeout_s=_MOTION_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result

    def set_gripper(self, arm: str, *, open: bool) -> dict[str, Any]:
        result = self._client.call(
            "env.set_gripper",
            kwargs={"arm": str(arm), "open": bool(open)},
            timeout_s=_MOTION_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result

    def set_gripper_width(self, arm: str, *, width_m: float) -> dict[str, Any]:
        result = self._client.call(
            "env.set_gripper_width",
            kwargs={"arm": str(arm), "width_m": float(width_m)},
            timeout_s=_MOTION_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result

    def move_native_pose(self, arm: str, request: dict[str, Any]) -> dict[str, Any]:
        """Execute one Waypoint pad-centre target in the active arm's base frame."""
        if error := waypoint_protocol_error(self.meta, arm):
            raise RuntimeError(error)
        result = self._client.call(
            "env.move_native_pose",
            kwargs={
                "arm": arm,
                "request": {**request, "waypoint_protocol": WAYPOINT_PROTOCOL},
            },
            timeout_s=_MOTION_TIMEOUT_S,
        )
        if not result["ok"] and not result.get("aborted"):
            raise RuntimeError(result["error"])
        return result

    def move_pose(
        self,
        arm: str,
        target_pose_xyzw: np.ndarray | list[float],
        *,
        pos_tolerance_m: float | None = None,
        rot_tolerance_rad: float | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "arm": str(arm),
            "target_pose_xyzw": np.asarray(target_pose_xyzw, dtype=np.float32),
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
            timeout_s=_MOTION_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result

    def recover_joint_posture(
        self, *, reason: str = "", return_to_start: bool = True
    ) -> dict[str, Any]:
        result = self._client.call(
            "env.recover_joint_posture",
            kwargs={
                "reason": str(reason),
                "return_to_start": bool(return_to_start),
            },
            timeout_s=_RECOVERY_TIMEOUT_S,
        )
        self._remember_states(result.get("states"))
        return result
