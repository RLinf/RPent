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

"""Serve ARX5 telemetry from a process that owns one SDK connection."""

from __future__ import annotations

import argparse
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

from robots.arx5.hardware import open_arm, read_state
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
from rpent.utils.rpc.rpc_facade import RpcFacade

if TYPE_CHECKING:
    from rlinf.robotics.parts.arms.arx5 import ARX5Arm

    from robots.arx5.motion import Arx5Motion


class Arx5StatusFacade(MainThreadServeMixin, RpcFacade):
    """Serve ARX5 status and explicitly enabled operator commands."""

    def __init__(
        self,
        arm: ARX5Arm,
        side: Literal["left", "right"],
        *,
        motion: Arx5Motion | None = None,
        allow_joint_home: bool = False,
    ) -> None:
        super().__init__()
        self._motion = motion
        self._arm = arm
        self._command_lock = Lock()
        self._active_token: str | None = None
        self._cancelled_token: str | None = None
        self._metadata = {
            "schema": "rpent.arx5.status.v1",
            "robot": "arx5",
            "arm": side,
            "can_port": arm.can_port,
            "arm_type": arm.arm_type,
            "tcp_frame": f"{side}_sdk_zero",
            "gripper_open_rad": arm.gripper_open,
            "gripper_closed_rad": arm.gripper_closed,
        }
        self._rpc.update(
            {"env.get_env_meta": self.get_env_meta, "env.observe": self.observe}
        )

        if motion is not None:
            self._rpc.update(
                {
                    "env.move_interpolated_pose": self._cancellable(
                        motion.move_interpolated_pose
                    ),
                    "env.preview_interpolated_pose": motion.preview_interpolated_pose,
                    "env.move_delta": self._cancellable(motion.move_delta),
                    "env.move_path": self._cancellable(motion.move_path),
                    "env.set_gripper": self._cancellable(motion.set_gripper),
                    "env.acknowledge_unsettled": motion.acknowledge_unsettled,
                }
            )

        if allow_joint_home:
            if motion is None:
                raise ValueError("Joint home requires a motion-enabled service")
            self._metadata["joint_home_enabled"] = True
            self._rpc.update(
                {
                    "env.preview_joint_home": motion.preview_joint_home,
                    "env.move_joint_home": self._cancellable(motion.move_joint_home),
                }
            )

    def _cancellable(self, command):
        @wraps(command)
        def invoke(*, token, **kwargs):
            motion = self._motion
            with self._command_lock:
                self._active_token = token
                if token == self._cancelled_token:
                    motion.cancel_event.set()
            try:
                return command(token=token, **kwargs)
            finally:
                with self._command_lock:
                    self._active_token = None
                    if self._cancelled_token == token:
                        self._cancelled_token = None
                    motion.cancel_event.clear()

        return invoke

    def _dispatch_main_thread(
        self, method: str, args: tuple, kwargs: dict, *, session_id: str | None = None
    ) -> Any:
        # Signal only the matching command. The SDK hold runs on the motion thread.
        if method == "env.cancel":
            token = kwargs["token"]
            with self._command_lock:
                if not isinstance(token, str) or self._motion is None:
                    return False
                if token == self._active_token:
                    self._motion.cancel_event.set()
                    return True
                if token == self._motion.control_state()["token"]:
                    self._cancelled_token = token
                    return True
                return False
        return super()._dispatch_main_thread(
            method, args, kwargs, session_id=session_id
        )

    def _builtin_dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        if (
            method == "shutdown"
            and self._motion is not None
            and kwargs.get("release") is not True
        ):
            raise ValueError("Motion service shutdown requires an explicit release")
        return super()._builtin_dispatch(method, args, kwargs)

    def get_env_meta(self) -> dict[str, str | int | float | bool]:
        """Return the identity and TCP reference frame of the selected arm."""
        return dict(self._metadata)

    def observe(self) -> dict[str, Any]:
        """Read current feedback on the thread that owns the SDK connection."""
        observation = {**self._metadata, "state": read_state(self._arm)}
        if self._motion is not None:
            observation["control"] = self._motion.control_state()
            observation["motion_limits"] = self._motion.limits()
        return observation


def main(argv: list[str] | None = None) -> None:
    """Start an operator-owned, loopback-only telemetry service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    parser.add_argument("--can-port", required=True, help="SocketCAN interface name.")
    parser.add_argument("--arm-type", type=int, choices=(0, 2), default=0)
    parser.add_argument(
        "--lock-dir",
        type=Path,
        required=True,
        help="Existing directory shared by processes that claim ARX5 interfaces.",
    )
    parser.add_argument("--port", type=int, required=True, help="Local HTTP port.")
    parser.add_argument(
        "--enable-motion", action="store_true", help="Enable bounded operator commands."
    )
    parser.add_argument(
        "--enable-joint-home",
        action="store_true",
        help="Enable operator joint-space reset commands.",
    )
    parser.add_argument(
        "--max-step-m",
        type=float,
        help="Maximum TCP translation per command when motion is enabled.",
    )
    workspace = parser.add_mutually_exclusive_group()
    workspace.add_argument(
        "--workspace-radius-m",
        type=float,
        help="Radius around the session anchor for checked TCP paths.",
    )
    workspace.add_argument(
        "--no-workspace-radius",
        action="store_true",
        help="Disable the session anchor radius while preserving per-command limits.",
    )
    parser.add_argument(
        "--min-step-m", type=float, help="Minimum translation for this motion session."
    )
    parser.add_argument(
        "--max-rotation-deg",
        type=float,
        help="Maximum TCP rotation per command in degrees.",
    )
    args = parser.parse_args(argv)
    if args.enable_joint_home and not args.enable_motion:
        parser.error("--enable-joint-home requires --enable-motion")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    if args.enable_motion:
        from robots.arx5.motion import (
            DEFAULT_MAX_ROTATION_RAD,
            MAX_ROTATION_RAD,
            MAX_STEP_M,
            MAX_WORKSPACE_RADIUS_M,
            Arx5Motion,
            make_kinematics,
        )

        max_step = 0.50 if args.max_step_m is None else args.max_step_m
        if not 0 < max_step <= MAX_STEP_M:
            parser.error(f"--max-step-m must be in (0, {MAX_STEP_M}]")
        if (
            args.workspace_radius_m is not None
            and not 0 < args.workspace_radius_m <= MAX_WORKSPACE_RADIUS_M
        ):
            parser.error(
                f"--workspace-radius-m must be in (0, {MAX_WORKSPACE_RADIUS_M}]"
            )
        min_step = 0.002 if args.min_step_m is None else args.min_step_m
        if not 0 <= min_step <= max_step:
            parser.error("--min-step-m must be between zero and --max-step-m")
        from math import degrees, radians

        max_rotation = (
            DEFAULT_MAX_ROTATION_RAD
            if args.max_rotation_deg is None
            else radians(args.max_rotation_deg)
        )
        if not 0 < max_rotation <= MAX_ROTATION_RAD:
            parser.error(
                f"--max-rotation-deg must be in (0, {degrees(MAX_ROTATION_RAD):g}]"
            )
        kinematics = make_kinematics(args.arm_type)
    elif args.no_workspace_radius or any(
        v is not None
        for v in (
            args.min_step_m,
            args.max_step_m,
            args.workspace_radius_m,
            args.max_rotation_deg,
        )
    ):
        parser.error("Motion bounds require --enable-motion")

    with open_arm(
        can_port=args.can_port, arm_type=args.arm_type, lock_dir=args.lock_dir
    ) as arm:
        motion = (
            Arx5Motion(
                arm,
                kinematics,
                max_step_m=max_step,
                min_step_m=min_step,
                workspace_radius_m=args.workspace_radius_m,
                limit_workspace=not args.no_workspace_radius,
                max_rotation_rad=max_rotation,
            )
            if args.enable_motion
            else None
        )
        Arx5StatusFacade(
            arm, args.arm, motion=motion, allow_joint_home=args.enable_joint_home
        ).serve(transport="http", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
