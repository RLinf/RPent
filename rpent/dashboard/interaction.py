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

"""Shared types and the planner-facing Dashboard interaction port."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from rpent.tools.base import ToolResult

PlannerActivity = Literal["starting", "idle", "busy", "ended"]
DashboardMessageStatus = Literal[
    "pending",
    "sending",
    "sent",
    "withdrawn",
    "failed",
    "unsent",
]


@dataclass(slots=True)
class DashboardMessage:
    """One user message submitted through a Dashboard Session."""

    message_id: str
    text: str
    status: DashboardMessageStatus
    error: str | None = None
    source: str = "user"
    observation: ToolResult | None = None
    withdrawal_requested: bool = False
    withdrawable: bool = False
    operator_text: str | None = None
    manual_actions_through: int = 0

    def confirm_consumption(self) -> MessageConsumption | None:
        """Return the operator text the first time the driver confirms delivery."""
        if self.status not in {"sending", "failed", "unsent"}:
            return None
        self.status, self.error = "sent", None
        return MessageConsumption(
            self.operator_text if self.operator_text is not None else self.text
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-safe representation exposed to the frontend."""
        return {
            "message_id": self.message_id,
            "text": self.operator_text if self.operator_text is not None else self.text,
            "status": self.status,
            "error": self.error,
            **({"source": self.source} if self.source != "user" else {}),
            **({"withdrawal_requested": True} if self.withdrawal_requested else {}),
            **({"withdrawable": True} if self.withdrawable else {}),
        }


@dataclass(frozen=True, slots=True)
class MessageConsumption:
    """The original operator text for a confirmed delivery."""

    text: str


class PlannerSessionDriver(Protocol):
    """Backend operations used by the Dashboard planner control.

    The controller drains physical toolkit work before requesting an interrupt.
    Drivers own their SDK resources, event consumers, and cleanup.
    """

    async def submit(self, message: DashboardMessage) -> int:
        """Submit input and return the number of new completion events expected.

        Steering an active turn may return zero. With deferred acknowledgement,
        the driver reports when the message starts or is discarded through
        ``PlannerInteractionControl``; returning only confirms acceptance.
        A receipt after a lost response can confirm a new turn submitted from
        idle, or input steering an active turn. If the driver cannot establish
        which turn consumed the input or completed, it must end the session.
        """
        ...

    async def interrupt(self) -> int:
        """Interrupt execution and return completions to remove from the count.

        Count only work that will not report completion through the normal event
        path, such as discarded queued input. Do not count those events twice.
        """
        ...


class DashboardInteractionPort(Protocol):
    """Planner-facing access to one Dashboard interaction Session."""

    @property
    def planner_activity(self) -> PlannerActivity:
        """Return the current planner input activity."""
        ...

    @property
    def cancellation_requested(self) -> bool:
        """Whether pending control must cancel an in-flight observation."""
        ...

    @property
    def interaction_version(self) -> int:
        """Return the monotonic interaction-state version."""
        ...

    def wait_for_interaction_change(
        self,
        since: int,
        timeout: float | None = None,
    ) -> int:
        """Wait for an interaction change and return the latest version."""
        ...

    def claim_next_pending_message(self) -> DashboardMessage | None:
        """Claim the next pending message, if task replacement is not pending."""
        ...

    def mark_message_sent(self, message_id: str) -> DashboardMessage:
        """Commit one successfully submitted message."""
        ...

    def reconcile_consumed_message(
        self, message_id: str, *, turn_active: bool = True
    ) -> MessageConsumption | None:
        """Confirm input once. A receipt for retired work leaves the planner idle."""
        ...

    def mark_message_failed(
        self,
        message_id: str,
        error: str,
    ) -> DashboardMessage:
        """Record one failed message submission."""
        ...

    def mark_message_unsent(self, message_id: str) -> DashboardMessage:
        """Restore one queued submission that never started."""
        ...

    def configure_planner_control(
        self, *, refresh_manual_observations: bool, withdraw_queued: bool
    ) -> None:
        """Select the controls supported by the planner.

        A driver requesting fresh observations also requires a confirmed pause
        for manual actions and journals them before the operator continues.
        Withdrawal lets the driver cancel submitted input before consumption.
        """
        ...

    def claim_message_withdrawals(self) -> list[str]:
        """Claim SDK input withdrawal requests without interrupting the run."""
        ...

    def complete_message_withdrawal(self, message_id: str, *, withdrawn: bool) -> None:
        """Apply the backend receipt's withdrawal outcome."""
        ...

    def claim_interrupt_request(self) -> bool:
        """Claim a queued interrupt request."""
        ...

    def complete_interrupt(self, error: str | None = None) -> None:
        """Complete the claimed interrupt request."""
        ...

    def set_planner_activity(
        self,
        activity: PlannerActivity,
        *,
        accepting_input: bool | None = None,
    ) -> None:
        """Update planner activity and optionally input acceptance."""
        ...

    def seal_interaction(self) -> None:
        """End the interaction Session."""
        ...

    @property
    def task_replacement_requested(self) -> bool:
        """Whether this TaskRun must yield to a newer task command."""
        ...

    def complete_task_replacement(self, error: str | None = None) -> None:
        """Seal the old conversation after reaching a safe boundary."""
        ...


class DashboardInteractionError(RuntimeError):
    """Base class for invalid Dashboard interaction operations."""


class InteractionUnavailableError(DashboardInteractionError):
    """The Session is not currently accepting Dashboard input."""


class UnknownDashboardMessageError(DashboardInteractionError):
    """The requested message does not belong to this Session."""


class DashboardMessageConflictError(DashboardInteractionError):
    """A message can no longer make the requested state transition."""
