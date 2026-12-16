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
from contextlib import ExitStack, closing
from functools import partial, wraps
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from robots.arx5.hardware import open_arm, read_state
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
from rpent.utils.rpc.rpc_facade import RpcFacade

if TYPE_CHECKING:
    from collections.abc import Callable

    from rlinf.robotics.parts.arms.arx5 import ARX5Arm

    from robots.arx5.cameras import CameraFrameHub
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
        get_observation: Callable[..., dict] | None = None,
        frame_hub: CameraFrameHub | None = None,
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

        self._concurrent = {}
        if frame_hub is not None:
            self._concurrent.update(
                {
                    "env.get_live_frames": frame_hub.live,
                    "env.get_depth_by_frame_id": frame_hub.depth,
                }
            )
        if motion is not None:
            self._concurrent.update(
                {
                    "env.get_motion_progress": motion.progress,
                    "env.get_last_tracking_trace": motion.last_tracking_trace,
                    "env.get_cached_state": motion.cached_state,
                }
            )
        if get_observation is not None:
            self._rpc["env.get_observation"] = get_observation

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
            started = monotonic()
            motion_id = motion.begin_motion()
            status = "failed"
            try:
                result = command(token=token, **kwargs)
                status = result["status"]
                progress = motion.progress()
                total_ms = (monotonic() - started) * 1000
                stream_ms = progress.get("stream_ms", 0)
                settle_ms = progress.get("settle_ms", 0)
                return {
                    **result,
                    "motion_id": motion_id,
                    "plateau": progress.get("plateau", False),
                    "timing_ms": {
                        "prepare": max(0, total_ms - stream_ms - settle_ms),
                        "stream": stream_ms,
                        "settle": settle_ms,
                        "total": total_ms,
                    },
                }
            finally:
                motion.end_motion(status)
                with self._command_lock:
                    self._active_token = None
                    if self._cancelled_token == token:
                        self._cancelled_token = None
                    motion.cancel_event.clear()

        return invoke

    def _dispatch_main_thread(
        self, method: str, args: tuple, kwargs: dict, *, session_id: str | None = None
    ) -> Any:
        # These handlers read published snapshots only. They never enter the SDK.
        if method in self._concurrent:
            return self._concurrent[method](*args, **kwargs)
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
            self._motion.publish_feedback(observation["state"])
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
        "--min-step-m", type=float, help="Minimum translation for this motion session."
    )
    parser.add_argument(
        "--max-rotation-deg",
        type=float,
        help="Maximum TCP rotation per command in degrees.",
    )
    parser.add_argument(
        "--station-config",
        type=Path,
        help="Serve station observations on the right arm endpoint.",
    )
    parser.add_argument(
        "--early-recheck",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start the Cartesian pose recheck early on stable near misses (default: enabled).",
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        help="Station YAML for table-frame TCP diagnostics only. Does not start cameras.",
    )
    parser.add_argument(
        "--adaptive-lift",
        action="store_true",
        help="Pace open-gripper upward move_delta tests in cleared space using TCP feedback.",
    )
    args = parser.parse_args(argv)
    tracking = None
    if args.adaptive_lift and not args.tracking_config:
        parser.error("--adaptive-lift requires --tracking-config")
    if args.tracking_config:
        if not args.enable_motion:
            parser.error("--tracking-config requires --enable-motion")
        import numpy as np

        from robots.arx5.observation import ArxConfig
        from robots.arx5.tracking import TrackingConfig

        calibration = ArxConfig.load(args.tracking_config)
        tracking = TrackingConfig(
            np.asarray(calibration.arms[args.arm].table_from_base),
            np.asarray(calibration.j6_to_tcp_m),
            args.adaptive_lift,
        )
    if args.station_config and args.arm != "right":
        parser.error("--station-config belongs on the right arm service")
    if args.enable_joint_home and not args.enable_motion:
        parser.error("--enable-joint-home requires --enable-motion")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    if args.enable_motion:
        from math import degrees, isfinite, radians

        from robots.arx5.motion import (
            DEFAULT_MAX_ROTATION_RAD,
            MAX_ROTATION_RAD,
            Arx5Motion,
            make_kinematics,
        )
        from robots.arx5.thresholds import BASELINE

        min_step = BASELINE.min_step_m if args.min_step_m is None else args.min_step_m
        if not isfinite(min_step) or min_step < 0:
            parser.error("--min-step-m must be finite and nonnegative")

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
    elif args.min_step_m is not None or args.max_rotation_deg is not None:
        parser.error("Motion bounds require --enable-motion")

    with ExitStack() as resources:
        if args.station_config:
            from robots.arx5.cameras import (
                CameraFrameHub,
                capture_observation,
                open_cameras,
            )
            from robots.arx5.env_client import Arx5EnvClient
            from robots.arx5.observation import ArxConfig

            station = ArxConfig.load(args.station_config)
            if station.camera_endpoint:
                parser.error(
                    "Run the independent camera server without --station-config on the arm"
                )
            cameras = resources.enter_context(open_cameras(station))
            left = resources.enter_context(
                closing(Arx5EnvClient("left", station.arms["left"]))
            )
        arm = resources.enter_context(
            open_arm(
                can_port=args.can_port, arm_type=args.arm_type, lock_dir=args.lock_dir
            )
        )
        motion = (
            Arx5Motion(
                arm,
                kinematics,
                early_recheck=args.early_recheck,
                tracking=tracking,
                min_step_m=min_step,
                max_rotation_rad=max_rotation,
            )
            if args.enable_motion
            else None
        )
        observation = None
        hub = None
        if args.station_config:

            def station_poses() -> dict:
                return {"left": left.observe(), "right": facade.observe()}

            if station.live_observation.enabled:
                hub = CameraFrameHub(cameras, station)
            observation = partial(capture_observation, cameras, station_poses)
        facade = Arx5StatusFacade(
            arm,
            args.arm,
            motion=motion,
            allow_joint_home=args.enable_joint_home,
            get_observation=observation,
            frame_hub=hub,
        )
        facade.serve(transport="http", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
