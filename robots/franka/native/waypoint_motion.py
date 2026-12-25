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

"""Bind the waypoint controller to the existing arm session."""

from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace
from typing import Any

from robots.franka.native.backend import NativeBackend
from robots.franka.native.cartesian import joint_bounds
from robots.franka.native.drivers import NoRecoveryArm
from robots.franka.native.waypoint_trace import trace_motion


class _WaypointSDK:
    """Select commanded-state gap compensation only for the waypoint path."""

    def __init__(self, sdk: Any):
        self._sdk = sdk

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sdk, name)

    def CartesianWaypointMotion(self, *args: Any, **kwargs: Any) -> Any:
        return self._sdk.ContinuousCartesianWaypointMotion(*args, **kwargs)


@contextmanager
def native_session(
    owner: Any, request: dict[str, Any], feedback: dict[str, Any]
) -> Iterator[NativeBackend]:
    """Borrow the owner's session without opening a second FCI or gripper connection."""
    robot = owner._robot
    # RLinf defers opening until connect(). Only the owner connects/disconnects.
    arm = NoRecoveryArm(
        owner._robot_ip,
        execution_bounds=joint_bounds({"robot_urdf": StringIO(robot.model_urdf)}),
        # Explicitly raise libfranka's hardware collision-reflex thresholds
        # for this waypoint path.  These are hardware-side thresholds:
        # seven joint torques (Nm) and six Cartesian wrench components (N/Nm).
        collision_settings={
            "default_torque_threshold": 100.0,
            "default_force_threshold": 100.0,
        },
        motion_log=None,
    )
    arm._robot, arm._franky = robot, _WaypointSDK(owner._franky)
    # Commands on this rig are serialized and the 2F-85 driver waits for settlement.
    native = NativeBackend(
        arm=arm,
        gripper=SimpleNamespace(checked_status=lambda: feedback),
        cameras=None,
        config={"grasp_tcp_flange_xyz_m": request["grasp_tcp_flange_xyz_m"]},
        workspace=request.get("workspace", {}),
    )
    try:
        yield native
    finally:
        # Drop observer closures and the borrowed SDK handle even on a reflex.
        arm.observer_stop_requested = arm.cancel_requested = None
        arm._robot = None


def move_native_pose(native: NativeBackend, request: dict[str, Any]) -> dict[str, Any]:
    """Run the original controller with the default Franky session factor."""
    arm = native.arm
    robot = arm._robot
    # Franka's configured collision behavior remains the sole reflex path.
    arm.cancel_requested = None
    previous = robot.relative_dynamics_factor
    try:
        # Franky multiplies session and motion factors. Native FR3 starts at 1.0.
        robot.relative_dynamics_factor = 1.0
        with trace_motion(arm, request, native.gripper.checked_status()):
            return native.move_pose(request["position_xyz"], request["quaternion_xyzw"])
    finally:
        robot.relative_dynamics_factor = previous
