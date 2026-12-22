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

"""Client for operator-owned ARX arm services."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from robots.arx5.thresholds import BASELINE, contact_candidate
from rpent.tools.toolkit import current_tool_operation
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.rpc_client import RpcError

if TYPE_CHECKING:
    from collections.abc import Callable

    from robots.arx5.observation import Arm, ArmConfig


class Arx5EnvClient:
    """Read one arm and issue token-bound commands without automatic replay."""

    def __init__(self, side: Arm, config: ArmConfig):
        self.rpc = make_rpc_client(config.endpoint)
        self._side = side
        self._uncertain = False

    def observe(self) -> dict:
        """Read feedback and ensure the named endpoint belongs to this arm."""
        state = self.rpc.call("env.observe", timeout_s=4)
        if (
            state["schema"] != "rpent.arx5.status.v1"
            or state["arm"] != self._side
            or state["tcp_frame"] != f"{self._side}_sdk_zero"
        ):
            raise ValueError(f"Unexpected controller identity for {self._side}")
        return state

    def call(self, name: str, *, timeout_s: float = 8, **params):
        """Access operator-only RPC, such as a read-only joint home preview."""
        return self.rpc.call(f"env.{name}", kwargs=params, timeout_s=timeout_s)

    def command(self, name: str, before: dict, **params) -> dict:
        """Execute once, requesting a hold when the RPent operation is cancelled."""
        if self._uncertain:
            return {
                "status": "execution_unknown",
                "error": "Previous command outcome is unknown",
                "command_sent": None,
                "ok": False,
            }
        control = before.get("control")
        if not control or not control["ready"]:
            return {
                "status": "controller_not_ready",
                "command_sent": False,
                "ok": False,
            }
        token = control["token"]
        dispatch_lock = Lock()
        dispatched = False
        cancel_failed = False

        def stop():
            nonlocal cancel_failed
            with dispatch_lock:
                if dispatched:
                    try:
                        self.call("cancel", token=token, timeout_s=3)
                    except (OSError, RpcError):
                        cancel_failed = True

        operation = current_tool_operation()
        unregister = operation.on_cancel(stop) if operation is not None else None
        try:
            with dispatch_lock:
                if operation is not None and operation.cancel_event.is_set():
                    return {
                        "status": "operator_cancelled",
                        "command_sent": False,
                        "ok": False,
                    }
                dispatched = True
            result = self.call(
                name,
                token=token,
                timeout_s=95 if name == "move_joint_home" else 40,
                **params,
            )
        except KeyboardInterrupt:
            stop()
            self._uncertain = True
            raise
        except (OSError, RpcError) as exc:
            stop()
            result = {
                "status": "execution_unknown",
                "command_sent": None,
                "error": str(exc),
                "ok": False,
            }
        finally:
            with dispatch_lock:
                dispatched = False
            if unregister is not None:
                unregister()

        if cancel_failed or result["status"] in {
            "execution_unknown",
            "operator_stop_unconfirmed",
        }:
            self._uncertain = True
            return {**result, "ok": False, "status": "execution_unknown"}
        return result

    def recheck(
        self,
        result: dict,
        *,
        pose_reached: Callable[[dict], bool] | None,
        gripper_mode: str | None,
        opening_before: float,
        gripper_limits: tuple[float, float],
        samples: dict[str, dict] | None = None,
        stationary_partial: Callable[[dict], bool] | None = None,
    ) -> dict:
        """Confirm a known timeout using stationary, continuous hardware feedback."""
        feedback = result.get("feedback")
        if (
            result["status"] != "not_reached"
            or not feedback
            or result["command_sent"] is not True
        ):
            return result
        try:
            current = self.observe()
        except (OSError, RpcError):
            return result
        state = current["state"]
        if samples is not None:
            samples["before_ack"] = state
        if (
            current["control"] != result["control"]
            or state["observed_at_s"] <= feedback["observed_at_s"]
        ):
            return result

        open_rad, closed_rad = gripper_limits

        def settled_status(reading: dict) -> str | None:
            if (
                not np.max(np.abs(reading["joint_velocities_rad_s"]))
                <= BASELINE.stationary_rad_s
            ):
                return None
            if pose_reached is not None:
                return "completed_within_tolerance" if pose_reached(reading) else None
            opening = reading["gripper_position_rad"]
            if gripper_mode == "open":
                return (
                    "opened_after_stationary_recheck"
                    if abs(opening - open_rad) <= BASELINE.gripper_endpoint_rad
                    else None
                )
            if gripper_mode == "close":
                if abs(opening - closed_rad) <= BASELINE.gripper_endpoint_rad:
                    return "closed_grasp_unconfirmed"
                if contact_candidate(opening, opening_before, open_rad, closed_rad):
                    return "stationary_contact"
                return None
            return None

        opening = state["gripper_position_rad"]
        if (
            gripper_mode is not None
            and abs(opening - feedback["gripper_position_rad"]) > 0.15
        ):
            return result

        def can_pause(sample: dict) -> bool:
            return (
                stationary_partial is not None
                and np.max(np.abs(sample["joint_velocities_rad_s"]))
                <= BASELINE.stationary_rad_s
                and stationary_partial(sample)
            )

        status = settled_status(state)
        if status is None or (
            stationary_partial is not None and settled_status(feedback) != status
        ):
            if not (can_pause(feedback) and can_pause(state)):
                return result
            status = "stationary_partial"
        # Once the unlock RPC leaves, only a verified post-unlock read clears this latch.
        self._uncertain = True
        try:
            rearmed = self.call("acknowledge_unsettled")
            verified = self.observe()
        except (OSError, RpcError, ValueError) as exc:
            return {
                **result,
                "status": "execution_unknown",
                "ok": False,
                "error": str(exc),
            }
        settled = verified["state"]
        if samples is not None:
            samples["after_ack"] = settled
        if (
            verified["control"] != rearmed
            or not rearmed["ready"]
            or settled["observed_at_s"] <= state["observed_at_s"]
            or (
                gripper_mode is not None
                and abs(settled["gripper_position_rad"] - opening) > 0.15
            )
        ):
            return {**result, "status": "execution_unknown", "ok": False}
        if settled_status(settled) != status:
            if not (can_pause(feedback) and can_pause(state) and can_pause(settled)):
                return {**result, "status": "execution_unknown", "ok": False}
            status = "stationary_partial"
        self._uncertain = False
        return {
            **result,
            "ok": status != "stationary_partial",
            "status": status,
            "feedback": settled,
            "control": rearmed,
        }

    def close(self) -> None:
        """Release the client transport without shutting down the arm service."""
        self.rpc.close()
