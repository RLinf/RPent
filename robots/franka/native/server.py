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

"""Local environment RPC server owning the native FR3 devices."""

import argparse
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from robots.franka.env_server import FrankaEnvFacade
from robots.franka.flash.common import vector
from robots.franka.native.backend import NativeBackend
from robots.franka.native.cartesian import joint_bounds
from robots.franka.native.tool_frames import pen_calibration
from robots.franka.runtime_config import load_mapping


def load_config(
    path: Path, pen_path: Path | None, board: float | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate hardware settings and resolve deployment and tool-calibration paths."""
    settings = load_mapping(path)
    for dotted in (
        "native.robot_urdf",
        "native.orbbec_sdk",
        "native.grasp_tcp_flange_xyz_m",
        "robot.ip",
        "robot.end_effector.connection",
        "cameras.devices.wrist_1.serial",
        "cameras.devices.wrist_1.type",
        "cameras.devices.third_person.serial",
        "workspace.ee_pose_limit_min",
        "workspace.ee_pose_limit_max",
    ):
        node = settings
        for key in dotted.split("."):
            if not isinstance(node, dict) or node.get(key) is None:
                raise ValueError(f"{path}: missing required setting {dotted}")
            node = node[key]
    config = dict(settings["native"])
    rotation = config.setdefault("femto_rotation_deg", 0)
    if type(rotation) is not int or rotation not in (0, 180):
        raise ValueError(
            f"native.femto_rotation_deg must be 0 or 180, got {rotation!r}"
        )
    for key in ("default_force_threshold", "default_torque_threshold"):
        if key in config:
            value = config[key]
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be positive and finite")
    config["robot_ip"] = settings["robot"]["ip"]
    config["gripper_port"] = settings["robot"]["end_effector"]["connection"]
    devices = settings["cameras"]["devices"]
    config["wrist_camera_serial"] = str(devices["wrist_1"]["serial"])
    config["camera_serial"] = str(devices["third_person"]["serial"])
    config["wrist_camera_type"] = devices["wrist_1"]["type"]
    if config["wrist_camera_type"] not in {"realsense", "xvisio_fisheye"}:
        raise ValueError("Native wrist camera must be realsense or xvisio_fisheye")
    paths = ["robot_urdf", "orbbec_sdk"]
    if "femto_bridge" in config:
        paths.append("femto_bridge")
    if config["wrist_camera_type"] == "xvisio_fisheye":
        paths.append("xvisio_bridge")
    for key in paths:
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"native.{key} must be a path")
        config[key] = (path.parent / Path(config[key]).expanduser()).resolve()
    config["grasp_tcp_flange_xyz_m"] = vector(config["grasp_tcp_flange_xyz_m"]).tolist()
    for key in ("global_depth_offset_base_m", "global_grasp_offset_base_m"):
        config[key] = vector(config.get(key, [0, 0, 0])).tolist()
    if "pen_offset_tcp_m" in config or "board_z_m" in config:
        raise ValueError(
            "Supply pen calibration and board height together through the CLI"
        )
    if (pen_path is None) != (board is None) or (
        board is not None and not math.isfinite(board)
    ):
        raise ValueError(
            "Pen mode requires a calibration file and a finite board height"
        )
    if pen_path is not None:
        config["pen_offset_tcp_m"] = pen_calibration(pen_path, config)
        config["board_z_m"] = board
    for key in ("gripper_speed_register", "gripper_force_register"):
        value = config.setdefault(key, 32)
        if type(value) is not int or not 0 <= value <= 255:
            raise ValueError(f"{key} must be an integer in [0, 255]")
    workspace = settings["workspace"]
    lower = vector(workspace["ee_pose_limit_min"], 6)
    upper = vector(workspace["ee_pose_limit_max"], 6)
    if (lower >= upper).any():
        raise ValueError("Workspace lower bounds must be below upper bounds")
    return config, workspace


class NativeFacade(FrankaEnvFacade):
    """Expose native devices through the Franka environment RPC contract."""

    def _dispatch_nosession(self, method, args, kwargs):
        # Motion owns the ordinary RPC write lock. These two calls only touch
        # the camera lock or the cancellation event and must remain independent.
        if method in {"env.abort_motion", "env.get_live_frames"}:
            return self._rpc[method](*args, **kwargs)
        return super()._dispatch_nosession(method, args, kwargs)

    def get_live_frames(self) -> dict[str, Any]:
        """Fetch live camera images independently of the motion lock."""
        return self._backend.cameras.live_frames()


def connect_devices(
    stack: ExitStack,
    config: dict[str, Any],
    bounds: Any,
    motion_log: Path | None,
    *,
    with_gripper: bool = True,
) -> tuple[Any, Any]:
    """Claim the selected devices and release them when the caller exits."""
    from robots.franka.native.drivers import ExistingRobotiq, NoRecoveryArm

    gripper = (
        ExistingRobotiq(config["gripper_port"], max_width=0.085)
        if with_gripper
        else None
    )
    arm = NoRecoveryArm(
        config["robot_ip"],
        execution_bounds=bounds,
        collision_settings={
            key: config[key]
            for key in ("default_force_threshold", "default_torque_threshold")
            if key in config
        },
        motion_log=motion_log,
    )
    for part in (gripper, arm):
        if part is None:
            continue
        part.connect()
        stack.callback(part.disconnect)
    return arm, gripper


def main() -> None:
    """Serve native FR3 devices over the environment RPC interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", required=True, type=Path)
    parser.add_argument("--franka-pen-calibration", type=Path)
    parser.add_argument("--franka-board-z-m", type=float)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument("--franka-record-femto", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with open_native(args) as facade:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )


@contextmanager
def open_native(args):
    """Own the cameras and arm for exactly one environment session."""
    config, workspace = load_config(
        args.robot_config.expanduser(),
        args.franka_pen_calibration,
        args.franka_board_z_m,
    )
    bounds = joint_bounds(config)
    from robots.franka.native.cameras import NativeCameras

    with ExitStack() as stack:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cameras = NativeCameras(
            config,
            stack,
            recording=args.output_dir / "demo_raw.mkv"
            if args.franka_record_femto
            else None,
        )
        arm, gripper = connect_devices(
            stack, config, bounds, args.output_dir / "native_motion.jsonl"
        )
        backend = NativeBackend(arm, gripper, cameras, config, workspace)
        facade = NativeFacade(backend)
        try:
            yield facade
        finally:
            backend.shutdown()


if __name__ == "__main__":
    main()
