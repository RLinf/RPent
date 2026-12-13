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

"""Operate a local native FR3 between tasks, without cameras or inference."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from robots.franka.flash.common import vector
from robots.franka.native.backend import NativeBackend
from robots.franka.native.cartesian import joint_bounds, require_stationary, run_native
from robots.franka.native.server import connect_devices, load_config


def read_home(path: Path, robot_ip: str, bounds: np.ndarray) -> np.ndarray:
    """Read a saved seven-joint pose, including legacy pose JSON files."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("joint_unit") != "rad":
        raise ValueError("Expected a joint pose in radians")
    if data.get("robot_ip", robot_ip) != robot_ip:
        raise ValueError("Home pose belongs to another controller")
    target = vector(data.get("q"), 7)
    if np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]):
        raise ValueError("Home pose exceeds URDF joint limits")
    return target


def operate(env: NativeBackend, action: str, path: Path) -> dict[str, Any]:
    """Run one operator command while holding the native device claims."""
    arm = env.arm
    api = arm._franky
    idle = api.RobotMode.Idle
    raw = arm._robot.state
    arm.check_motion_state(raw)
    require_stationary(raw, idle)
    if action == "status":
        return env.gripper.checked_status()
    if action in ("open", "close"):
        result = env.set_gripper(open=action == "open")
        status = result["gripper"]
        # An empty close reaches the mechanical endpoint without grasping an object.
        if status["gOBJ"] != 3 and not (action == "close" and status["gOBJ"] == 2):
            raise RuntimeError(f"Unexpected gripper feedback: {status}")
        return status

    def check(state):
        arm.check_motion_state(state)
        env.check_workspace(np.asarray(state.O_T_EE.matrix) @ env._transform(state))

    ip = env.config["robot_ip"]
    if action == "save-home":
        check(raw)
        pose = {"robot_ip": ip, "joint_unit": "rad", "q": vector(raw.q, 7).tolist()}
        with path.open("x") as stream:
            json.dump(pose, stream, indent=2)
        return {"saved": str(path), **pose}
    if action != "home":
        raise ValueError(f"Unknown command: {action}")
    target = read_home(path, ip, arm.execution_bounds)
    check(raw)
    print(f"Current joints (rad): {list(raw.q)}\nHome joints (rad): {target.tolist()}")
    if input("Check the entire path is clear. Type HOME to move: ").strip() != "HOME":
        raise SystemExit("Cancelled")
    motion = api.JointMotion(
        target, api.ReferenceType.Absolute, api.RelativeDynamicsFactor(0.1)
    )
    final = run_native(arm._robot, motion, check, idle)
    error = float(np.max(np.abs(vector(final.q, 7) - target)))
    if error > 0.01:
        raise RuntimeError(f"Home not reached: maximum joint error {error} rad")
    return {"q": list(final.q), "max_joint_error_rad": error}


def main() -> None:
    """Run one manual action on the robot host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["status", "open", "close", "save-home", "home"]
    )
    parser.add_argument(
        "--robot-config", type=Path, default=Path("~/franka-native.yaml")
    )
    parser.add_argument(
        "--home-file",
        type=Path,
        help="Default: <robot-config stem>.home.json beside the configuration",
    )
    args = parser.parse_args()
    path = args.robot_config.expanduser()
    home = (
        args.home_file.expanduser()
        if args.home_file
        else path.with_suffix(".home.json")
    )
    config, workspace = load_config(path, None, None)
    with ExitStack() as stack:
        arm, gripper = connect_devices(
            stack,
            config,
            joint_bounds(config),
            None,
            with_gripper=args.action in ("status", "open", "close"),
        )
        env = NativeBackend(arm, gripper, None, config, workspace)
        print(json.dumps(operate(env, args.action, home), indent=2))


if __name__ == "__main__":
    main()
