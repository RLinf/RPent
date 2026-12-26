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

"""Interactive R2 whole-body diagnostic, unlock, and manual control CLI.

Examples::

    # Inspect simulated R2 state offline without hardware
    python -m robots.r2.check_env --mock --no-move

    # Unlock a faulted R2 (drive power, clear faults, 21-axis enable) and inspect state
    python -m robots.r2.check_env --unlock --no-move

    # Run interactive whole-body diagnostic commands
    python -m robots.r2.check_env --commands "where; diag"
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from robots.r2.cli import _ensure_r2_ros2_runtime  # noqa: E402
from robots.r2.env_server import DummyR2Connection  # noqa: E402
from robots.r2.hardware.r2 import (  # noqa: E402
    R2_LEFT_ARM_LIMITS_HIGH,
    R2_LEFT_ARM_LIMITS_LOW,
    R2_LEFT_HOME_QPOS,
    R2_LEFT_READY_QPOS,
    R2_MODE_SERVOJ,
    R2_NECK_LIMITS_HIGH,
    R2_NECK_LIMITS_LOW,
    R2_RIGHT_ARM_LIMITS_HIGH,
    R2_RIGHT_ARM_LIMITS_LOW,
    R2_RIGHT_HOME_QPOS,
    R2_RIGHT_READY_QPOS,
    R2_WAIST_LIMITS_HIGH,
    R2_WAIST_LIMITS_LOW,
    R2Connection,
    compute_r2_arm_cartesian_step,
    compute_r2_arm_fk_and_jacobian,
    deferred_interrupts,
    unlock_r2_robot,
)

HELP = """
  === Arm 3D Cartesian Control (base_link frame, default 3 cm) ===
  l|r <up|down|fwd|back|left|right> [cm]    e.g. "r fwd 4", "r up 4", "l left 3"

  === Arm Raw Joint Step (default --step deg) ===
  left|right <1..7> [mult]                  step arm joint J1..J7

  === Gripper, Waist, and Head Control ===
  open / close                              open or close both grippers
  l|r <open|close>                          open or close left or right gripper
  waist <1..5|home> [mult]                  step waist joint 1..5 or return to zero
  head <left|right|up|down|home> [mult]     turn/pitch head or return to zero

  === Postures, Diagnostics & Recovery ===
  ready                                     move both arms to bent-elbow ready pose
  home                                      return arms, waist, and head to home pose
  where                                     print joints, FK/TCP xyz, grippers, waist, head
  diag                                      print controller health and fault diagnosis
  recover                                   clear faults, re-enable 21 axes, restore ServoJ
  help / quit
"""

_CARTESIAN_DIRS = {
    "fwd": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "down": np.array([0.0, 0.0, -1.0]),
}


def _print_where(conn: Any) -> None:
    st = conn.get_state()
    waist = np.asarray(st.waist_positions, dtype=np.float64).reshape(5)
    neck = np.asarray(st.neck_positions, dtype=np.float64).reshape(2)
    lq = np.asarray(st.left_joint_positions, dtype=np.float64).reshape(7)
    rq = np.asarray(st.right_joint_positions, dtype=np.float64).reshape(7)
    l_fk = compute_r2_arm_fk_and_jacobian("left", lq, q_waist=waist)[0]
    r_fk = compute_r2_arm_fk_and_jacobian("right", rq, q_waist=waist)[0]
    l_open = float(np.asarray(st.left_gripper_position).reshape(-1)[0])
    r_open = float(np.asarray(st.right_gripper_position).reshape(-1)[0])
    print(
        f"  left_arm  qpos : {np.round(lq, 3).tolist()}  grip_open={l_open:.3f}",
        flush=True,
    )
    print(
        f"  left_arm  FK   : {np.round(l_fk, 4).tolist()}  ctrl_tcp={np.round(st.left_tcp_pose[:3], 4).tolist()}",
        flush=True,
    )
    print(
        f"  right_arm qpos : {np.round(rq, 3).tolist()}  grip_open={r_open:.3f}",
        flush=True,
    )
    print(
        f"  right_arm FK   : {np.round(r_fk, 4).tolist()}  ctrl_tcp={np.round(st.right_tcp_pose[:3], 4).tolist()}",
        flush=True,
    )
    print(
        f"  waist          : {np.round(waist, 3).tolist()}  neck={np.round(neck, 3).tolist()}",
        flush=True,
    )


def _execute_command(conn: Any, raw_cmd: str, *, step_rad: float) -> bool:
    tokens = raw_cmd.strip().split()
    if not tokens:
        return True
    head = tokens[0].lower()
    if head in ("quit", "exit", "q"):
        return False
    if head in ("help", "?"):
        print(HELP, flush=True)
        return True
    if head == "where":
        _print_where(conn)
        return True
    if head == "diag":
        diag = conn.diagnose()
        print(f"  diag: {diag.to_dict()}", flush=True)
        return True
    if head == "recover":
        conn.clear_errors()
        print(f"  recovered: {conn.diagnose().to_dict()}", flush=True)
        return True
    if head in ("open", "close"):
        val = 1.0 if head == "open" else 0.0
        conn.move_body_smooth(duration=0.6, left_gripper=val, right_gripper=val)
        return True
    if head == "ready":
        conn.move_body_smooth(
            duration=2.5,
            left_arm=np.asarray(R2_LEFT_READY_QPOS, dtype=np.float64),
            right_arm=np.asarray(R2_RIGHT_READY_QPOS, dtype=np.float64),
        )
        return True
    if head == "home":
        conn.move_body_smooth(
            duration=2.5,
            left_arm=np.asarray(R2_LEFT_HOME_QPOS, dtype=np.float64),
            right_arm=np.asarray(R2_RIGHT_HOME_QPOS, dtype=np.float64),
            waist=np.zeros(5, dtype=np.float64),
            neck=np.zeros(2, dtype=np.float64),
        )
        return True
    if head in ("l", "r", "left", "right") and len(tokens) >= 2:
        side = "left" if head in ("l", "left") else "right"
        op = tokens[1].lower()
        st = conn.get_state()
        q = np.asarray(
            st.left_joint_positions if side == "left" else st.right_joint_positions,
            dtype=np.float64,
        ).reshape(7)
        low = R2_LEFT_ARM_LIMITS_LOW if side == "left" else R2_RIGHT_ARM_LIMITS_LOW
        high = R2_LEFT_ARM_LIMITS_HIGH if side == "left" else R2_RIGHT_ARM_LIMITS_HIGH
        if op in ("open", "close"):
            val = 1.0 if op == "open" else 0.0
            conn.move_body_smooth(duration=0.6, **{f"{side}_gripper": val})
            return True
        if op in _CARTESIAN_DIRS:
            cm = float(tokens[2]) if len(tokens) >= 3 else 3.0
            waist = np.asarray(st.waist_positions, dtype=np.float64).reshape(5)
            delta = _CARTESIAN_DIRS[op] * (cm / 100.0)
            q_next = compute_r2_arm_cartesian_step(side, q, delta, q_waist=waist)
            conn.move_body_smooth(duration=0.8, **{f"{side}_arm": q_next})
            return True
        if op.isdigit() and 1 <= int(op) <= 7:
            mult = float(tokens[2]) if len(tokens) >= 3 else 1.0
            q_next = q.copy()
            idx = int(op) - 1
            q_next[idx] = float(
                np.clip(q_next[idx] + mult * step_rad, low[idx], high[idx])
            )
            conn.move_body_smooth(duration=0.8, **{f"{side}_arm": q_next})
            return True
    if head == "waist" and len(tokens) >= 2:
        st = conn.get_state()
        w = np.asarray(st.waist_positions, dtype=np.float64).reshape(5)
        if tokens[1].lower() == "home":
            conn.move_body_smooth(duration=2.0, waist=np.zeros(5, dtype=np.float64))
            return True
        if tokens[1].isdigit() and 1 <= int(tokens[1]) <= 5:
            mult = float(tokens[2]) if len(tokens) >= 3 else 1.0
            idx = int(tokens[1]) - 1
            w[idx] = float(
                np.clip(
                    w[idx] + mult * step_rad,
                    R2_WAIST_LIMITS_LOW[idx],
                    R2_WAIST_LIMITS_HIGH[idx],
                )
            )
            conn.move_body_smooth(duration=1.2, waist=w)
            return True
    if head == "head" and len(tokens) >= 2:
        st = conn.get_state()
        nk = np.asarray(st.neck_positions, dtype=np.float64).reshape(2)
        op = tokens[1].lower()
        mult = float(tokens[2]) if len(tokens) >= 3 else 1.0
        if op == "home":
            nk = np.zeros(2, dtype=np.float64)
        elif op in ("left", "right"):
            sgn = 1.0 if op == "left" else -1.0
            nk[0] = float(
                np.clip(
                    nk[0] + sgn * mult * step_rad,
                    R2_NECK_LIMITS_LOW[0],
                    R2_NECK_LIMITS_HIGH[0],
                )
            )
        elif op in ("up", "down"):
            sgn = 1.0 if op == "up" else -1.0
            nk[1] = float(
                np.clip(
                    nk[1] + sgn * mult * step_rad,
                    R2_NECK_LIMITS_LOW[1],
                    R2_NECK_LIMITS_HIGH[1],
                )
            )
        conn.move_body_smooth(duration=0.8, neck=nk)
        return True
    print(f"  Unknown command {raw_cmd!r}; type 'help' for usage.", flush=True)
    return True


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``python -m robots.r2.check_env``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline against DummyR2Connection without physical R2 hardware.",
    )
    parser.add_argument(
        "--unlock",
        action="store_true",
        help="Before connecting, enable drive power, clear faults, and enable all 21 body axes.",
    )
    parser.add_argument(
        "--no-move",
        action="store_true",
        help="Connect, print diagnostics and measured posture, and exit without moving.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=5.0,
        help="Default angular step in degrees for interactive joint commands (default: 5.0).",
    )
    parser.add_argument(
        "--commands",
        default=None,
        help="Semicolon-separated commands to run non-interactively (e.g. 'where; diag').",
    )
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        default=True,
        help="Connect without opening RFrame camera topics (default: enabled).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the R2 diagnostic and interactive control utility."""
    if argv is None:
        _ensure_r2_ros2_runtime(
            sys.argv[1:], entry_script=str(Path(__file__).resolve())
        )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unlock and args.mock:
        parser.error(
            "--unlock requires physical R2 hardware and cannot combine with --mock."
        )

    if args.mock:
        conn: Any = DummyR2Connection()
    else:
        if args.unlock:
            if not unlock_r2_robot(target_mode=R2_MODE_SERVOJ):
                raise SystemExit(
                    "R2 remained faulted after --unlock; aborting connection."
                )
        conn = R2Connection(
            end_effector_type="gripper",
            enable_base=False,
            cameras=() if args.no_cameras else ("head", "wrist_left", "wrist_right"),
            controller_mode=R2_MODE_SERVOJ,
        )
        conn.connect()

    step_rad = float(np.deg2rad(args.step))
    try:
        print(f"R2 health: {conn.diagnose().to_dict()}", flush=True)
        _print_where(conn)
        if args.no_move and not args.commands:
            return
        if args.commands:
            for cmd in (c.strip() for c in args.commands.split(";") if c.strip()):
                if not _execute_command(conn, cmd, step_rad=step_rad):
                    break
            return
        print(HELP, flush=True)
        while True:
            try:
                line = input("r2> ")
            except EOFError:
                break
            if not _execute_command(conn, line, step_rad=step_rad):
                break
    finally:
        with deferred_interrupts():
            with contextlib.suppress(Exception):
                conn.hold()
            with contextlib.suppress(Exception):
                conn.disconnect()


if __name__ == "__main__":
    main()
