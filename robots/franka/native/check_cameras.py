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

"""Check native Franka views without opening the arm or gripper."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from rpent.utils.rpc import make_rpc_client


def check_frames(name: str, frames: dict) -> None:
    """Confirm both color views and aligned planner depth."""
    wrist = frames["main_images"]
    external = frames["extra_view_images"][0]
    if wrist.shape != (512, 512, 3) or external.shape != (512, 512, 3):
        raise RuntimeError(
            f"{name}: invalid RGB shapes {wrist.shape}, {external.shape}"
        )
    if name == "planner":
        depth = frames["extra_view_depths"][0]
        if depth.shape != external.shape[:2] or not np.any(
            np.isfinite(depth) & (depth > 0)
        ):
            raise RuntimeError("No valid aligned Femto depth")
    print(f"[OK] {name}: wrist {wrist.shape}, external {external.shape}")


def main() -> None:
    """Read both camera paths locally or through a running native service."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--robot-config", type=Path)
    source.add_argument("--env-endpoint")
    args = parser.parse_args()
    if args.env_endpoint:
        client = make_rpc_client(args.env_endpoint)
        check_frames("planner", client.call("env.get_observation", timeout_s=30))
        check_frames("observer", client.call("env.get_live_frames", timeout_s=10))
        return

    from robots.franka.native.cameras import NativeCameras
    from robots.franka.native.server import load_config

    config, _ = load_config(args.robot_config.expanduser(), None, None)
    with ExitStack() as stack:
        cameras = NativeCameras(config, stack)
        check_frames("planner", cameras.capture())
        check_frames("observer", cameras.live_frames())


if __name__ == "__main__":
    main()
