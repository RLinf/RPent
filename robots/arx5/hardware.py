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

"""Own an ARX5 connection and read the selected arm's feedback."""

from __future__ import annotations

import fcntl
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rlinf.robotics.parts.arms.arx5 import ARX5Arm


@contextmanager
def open_arm(*, can_port: str, arm_type: int, lock_dir: Path) -> Iterator[ARX5Arm]:
    """Claim one CAN interface before opening its SDK connection."""
    if can_port in {"", ".", ".."} or Path(can_port).name != can_port:
        raise ValueError(f"Expected a CAN interface name, got {can_port!r}")
    lock_path = lock_dir.expanduser() / f".rpent-arx5-{can_port}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"ARX5 interface {can_port!r} is already claimed"
            ) from exc

        from rlinf.robotics.parts.arms.arx5 import ARX5Arm

        arm = ARX5Arm(can_port=can_port, arm_type=arm_type)
        arm.connect()
        try:
            yield arm
        finally:
            arm.disconnect()


def read_state(arm: ARX5Arm) -> dict[str, Any]:
    """Read SDK-zero-frame TCP and joint telemetry with a server timestamp."""
    state = arm.get_state()
    return {
        "observed_at_s": monotonic(),
        "tcp_xyz_m": state.tcp_pose[:3].tolist(),
        "tcp_quaternion_xyzw": state.tcp_pose[3:].tolist(),
        "joint_positions_rad": state.arm_joint_position.tolist(),
        "joint_velocities_rad_s": state.arm_joint_velocity.tolist(),
        "gripper_position_rad": state.gripper_position,
    }
