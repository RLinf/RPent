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

"""Preview or execute a configured joint home from an operator terminal."""

from __future__ import annotations

import argparse
import logging
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.observation import ARMS, ArxConfig
from rpent.utils.logging import get_logger

logger = get_logger("arx5.reset")


def main() -> None:
    """Preview all selected arms before opening any gripper or moving home."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = ArxConfig.load(args.config)
    sides = ("right", "left") if args.arm == "both" else (args.arm,)
    with ExitStack() as stack:
        clients = {
            side: stack.enter_context(closing(Arx5EnvClient(side, config.arms[side])))
            for side in sides
        }
        plans = {}
        starts = {}
        for side, client in clients.items():
            home = config.arms[side].home_joints_rad
            if home is None or not np.isfinite(home).all():
                raise ValueError(f"Configure a measured joint home for {side}")
            before = client.observe()
            if not before.get("joint_home_enabled") or not before["control"]["ready"]:
                raise RuntimeError(f"{side} joint home controller is not ready")
            params = {
                "home": home,
                "table_from_base": config.arms[side].table_from_base,
                "tool_offset": list(config.j6_to_tcp_m),
            }
            plans[side] = params
            starts[side] = before["state"]["joint_positions_rad"]
            preview = client.call(
                "preview_joint_home", token=before["control"]["token"], **params
            )
            logger.info("%s reset preview %s", side, preview)
        if not args.execute:
            return
        for side, client in clients.items():
            before = client.observe()
            if (
                np.max(
                    np.abs(
                        np.subtract(
                            before["state"]["joint_positions_rad"], starts[side]
                        )
                    )
                )
                > 0.01
            ):
                raise RuntimeError(f"{side} moved since its reset preview")
            opened = client.command("set_gripper", before, mode="open")
            if not opened["ok"]:
                raise RuntimeError(f"{side} could not open gripper: {opened['status']}")
            homed = client.command(
                "move_joint_home",
                client.observe(),
                expected_start=starts[side],
                **plans[side],
            )
            if not homed["ok"]:
                raise RuntimeError(
                    f"{side} joint home did not complete: {homed['status']}"
                )
            logger.info("%s reset complete", side)


if __name__ == "__main__":
    main()
