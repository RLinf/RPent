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

"""Preview or execute a joint or tabletop reset from an operator terminal."""

from __future__ import annotations

import argparse
import logging
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx5.env_client import Arx5EnvClient
from robots.arx5.motion import make_kinematics
from robots.arx5.observation import ARMS, ArxConfig, PoseError
from robots.arx5.thresholds import BASELINE
from rpent.utils.logging import get_logger

logger = get_logger("arx5.reset")


def _tabletop_home(
    before: dict, table_from_base: list[list[float]], pose: list[float]
) -> list[float]:
    """Solve a J6 home relative to this arm's base projected onto the table."""
    x, y, height, down_deg = pose
    if not np.isfinite(pose).all() or height <= 0 or not 0 <= down_deg <= 90:
        raise ValueError(
            "Expected finite offsets, positive height and 0–90° downward tilt"
        )

    table = np.asarray(table_from_base)
    up = table[2, :3]
    forward = np.array([1.0, 0.0, 0.0]) - up[0] * up
    length = np.linalg.norm(forward)
    if length < 1e-6:
        raise ValueError("Base X has no usable projection onto the table")
    forward /= length
    axes = np.column_stack((forward, np.cross(up, forward), up))
    xyz = axes @ [x, y, height - table[2, 3]]
    wrist = Rotation.from_matrix(axes) * Rotation.from_euler(
        "y", down_deg, degrees=True
    )

    model = make_kinematics(before["arm_type"])
    start = np.asarray(before["state"]["joint_positions_rad"])
    home, solved, _ = model.ik(
        np.r_[xyz, wrist.as_euler("xyz")], q_init=start, eps=0.0005
    )
    if not solved or not np.isfinite(home).all():
        raise ValueError(f"{before['arm']} cannot reach the requested tabletop pose")
    actual = model.fk_xyzrpy(home)
    error = Rotation.from_euler("xyz", actual[3:]) * wrist.inv()
    if not (
        np.linalg.norm(actual[:3] - xyz) <= 0.001 and error.magnitude() <= np.deg2rad(1)
    ):
        raise ValueError(f"{before['arm']} tabletop IK exceeds 1 mm or 1° error")
    return home.tolist()


def _recheck_home(
    client: Arx5EnvClient, before: dict, result: dict, plan: dict
) -> dict:
    """Recheck only this reset's known timeout, without replaying the move."""
    home = np.asarray(plan["home"])
    offset = np.asarray(plan["tool_offset"])
    goal = make_kinematics(before["arm_type"]).fk_xyzrpy(home)
    orientation = Rotation.from_euler("xyz", goal[3:])
    target = goal[:3] + orientation.apply(offset)

    def reached(state: dict) -> bool:
        # A nearby TCP alone does not establish the requested joint configuration.
        residual = np.abs(state["joint_positions_rad"] - home)
        return (
            np.max(residual) <= np.deg2rad(BASELINE.home_recheck_deg)
            and abs(state["gripper_position_rad"] - before["gripper_open_rad"])
            <= BASELINE.gripper_endpoint_rad
            and PoseError.measure(state, target, orientation, offset).within_tolerance
        )

    return client.recheck(
        result,
        pose_reached=reached,
        gripper_mode="open",
        opening_before=before["state"]["gripper_position_rad"],
        gripper_limits=(before["gripper_open_rad"], before["gripper_closed_rad"]),
    )


def main() -> None:
    """Preview all selected arms before opening any gripper or moving home."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument(
        "--tabletop",
        nargs=4,
        type=float,
        metavar=("FORWARD_M", "LATERAL_M", "J6_HEIGHT_M", "DOWN_DEG"),
        help="Override home_joints_rad with a table-relative J6 pose for each arm.",
    )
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
            arm = config.arms[side]
            before = client.observe()
            if not before.get("joint_home_enabled"):
                raise RuntimeError(f"{side} joint home is disabled on the arm service")
            if not (before.get("control") or {}).get("ready"):
                raise RuntimeError(
                    f"{side} controller is not ready; check its last command and fault status"
                )
            home = arm.home_joints_rad
            if args.tabletop is not None:
                home = _tabletop_home(before, arm.table_from_base, args.tabletop)
            if home is None or not np.isfinite(home).all():
                raise ValueError(f"Configure a measured joint home for {side}")
            params = {
                "home": home,
                "table_from_base": arm.table_from_base,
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
                > BASELINE.home_start_rad
            ):
                raise RuntimeError(f"{side} moved since its reset preview")
            opened = client.command("set_gripper", before, mode="open")
            if not opened["ok"]:
                raise RuntimeError(f"{side} could not open gripper: {opened['status']}")
            start = client.observe()
            homed = client.command(
                "move_joint_home",
                start,
                expected_start=starts[side],
                **plans[side],
            )
            if homed["status"] == "not_reached":
                homed = _recheck_home(client, start, homed, plans[side])
                if homed["ok"]:
                    logger.info(
                        "%s joint home timeout verified at rest within tolerance", side
                    )
            if not homed["ok"]:
                raise RuntimeError(
                    f"{side} joint home did not complete: {homed['status']}"
                )
            logger.info("%s reset complete", side)


if __name__ == "__main__":
    main()
