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

"""Backend-neutral control flow for queued planner interaction."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from rpent.dashboard.interaction import (
    DashboardInteractionPort,
    DashboardMessage,
    PlannerSessionDriver,
)
from rpent.planner.base import _wait_for_cleanup, cancel_and_wait


class PlannerInteractionControl:
    """Coordinate queued input, interrupts, and task replacement."""

    def __init__(
        self,
        *,
        interaction: DashboardInteractionPort,
        cancel_active_and_wait: Callable[[], None],
        resume_calls: Callable[[], None],
        emit_user: Callable[[str], None],
        emit_initial_user: Callable[[], None],
        defer_message_ack: bool = False,
        submit_while_busy: bool = False,
        queue_until_complete: bool = False,
        withdraw: Callable[[str], Awaitable[bool]] | None = None,
        refresh_manual_observations: bool = False,
    ) -> None:
        self._interaction = interaction
        self._cancel_active_and_wait = cancel_active_and_wait
        self._resume_calls = resume_calls
        self._emit_user = emit_user
        self._emit_initial_user = emit_initial_user
        self._defer_message_ack = defer_message_ack
        self._submit_while_busy = submit_while_busy
        self._queue_until_complete = queue_until_complete
        self._submission_paused = False
        self._withdraw = withdraw
        self._refresh_manual_observations = refresh_manual_observations
        self._queued_completions: dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._outstanding_completions = 0
        # Only failed idle submissions can prove a previously uncounted turn.
        self._unconfirmed_turns: set[str] = set()
        self._submitting_id: str | None = None
        self._interrupting = False

    async def start(self) -> None:
        """Open input after the initial backend submission succeeds."""
        if self._withdraw or self._refresh_manual_observations:
            self._interaction.configure_planner_control(
                refresh_manual_observations=self._refresh_manual_observations,
                withdraw_queued=self._withdraw is not None,
            )
        self._outstanding_completions = 1
        self._interaction.set_planner_activity(
            "busy",
            accepting_input=not self._interaction.task_replacement_requested,
        )
        self._emit_initial_user()

    async def run(self, driver: PlannerSessionDriver) -> None:
        """Forward queued input and commands until the interaction ends."""
        version = self._interaction.interaction_version
        while self._interaction.planner_activity != "ended":
            await self._process(driver)
            version = await asyncio.to_thread(
                self._interaction.wait_for_interaction_change,
                version,
            )

    def _retire_turns(self, count: int) -> None:
        if count > self._outstanding_completions and len(self._unconfirmed_turns) == 1:
            # The only possible producer already completed before its receipt.
            self._unconfirmed_turns.clear()
        self._outstanding_completions = max(0, self._outstanding_completions - count)

    async def complete(
        self, driver: PlannerSessionDriver, *, wait_for_interrupt: bool = False
    ) -> None:
        """Record one completed backend request and flush queued input."""
        if self._interrupting and not wait_for_interrupt:
            self._retire_turns(1)
            return
        async with self._lock:
            if self._interaction.planner_activity == "ended":
                return
            self._retire_turns(1)
            activity = (
                "busy"
                if self._outstanding_completions or self._submission_paused
                else "idle"
            )
            if self._interaction.planner_activity != activity:
                self._interaction.set_planner_activity(activity)
            await self._flush(driver)
            if not self._outstanding_completions and not self._submission_paused:
                continuation = getattr(self._interaction, "continue_exploration", None)
                if continuation is not None:
                    await asyncio.to_thread(continuation)
                    await self._flush(driver)

    def end(self) -> None:
        """Seal the interaction and preserve unfinished messages as unsent."""
        self._unconfirmed_turns.clear()
        self._interaction.seal_interaction()

    def message_started(self, message_id: str, text: str) -> None:
        """Acknowledge one deferred submission when execution starts."""
        self._queued_completions.pop(message_id, None)
        new_turn = message_id in self._unconfirmed_turns
        receipt = self._interaction.reconcile_consumed_message(
            message_id,
            turn_active=bool(
                self._outstanding_completions
                or self._submitting_id == message_id
                or new_turn
            ),
        )
        if receipt is not None:
            if new_turn:
                self._unconfirmed_turns.remove(message_id)
                if self._interaction.planner_activity != "ended":
                    self._outstanding_completions += 1
            self._emit_user(receipt.text)

    def message_discarded(self, message_id: str) -> None:
        """Restore one deferred submission that never started."""
        self._queued_completions.pop(message_id, None)
        if self._interaction.planner_activity != "ended":
            self._interaction.mark_message_unsent(message_id)

    async def cancel_active_toolkit(self) -> None:
        """Cancel and drain the active toolkit operation off the event loop."""
        await cancel_and_wait(self._cancel_active_and_wait)

    async def _interrupt_driver(self, driver: PlannerSessionDriver) -> int:
        # Completion callbacks must drain while _process owns the input lock.
        self._interrupting = True
        try:
            await self.cancel_active_toolkit()
            return await driver.interrupt()
        finally:
            self._interrupting = False

    async def _process(self, driver: PlannerSessionDriver) -> None:
        async with self._lock:
            if self._interaction.planner_activity == "ended":
                return
            if self._interaction.task_replacement_requested:
                try:
                    await self._interrupt_driver(driver)
                except Exception as exc:
                    self._interaction.complete_task_replacement(
                        error=f"planner interrupt failed: {_exception_text(exc)}"
                    )
                    raise
                else:
                    self._interaction.complete_task_replacement()
                return
            if self._interaction.claim_interrupt_request():
                try:
                    completed = await self._interrupt_driver(driver)
                    if self._interaction.planner_activity == "ended":
                        return
                    self._resume_calls()
                    self._retire_turns(completed)
                except Exception as exc:
                    if self._interaction.planner_activity == "ended":
                        return
                    if self._queue_until_complete:
                        self._submission_paused = True
                    self._interaction.complete_interrupt(error=_exception_text(exc))
                else:
                    self._submission_paused = False
                    self._interaction.set_planner_activity(
                        "busy" if self._outstanding_completions else "idle"
                    )
                    self._interaction.complete_interrupt()
                    await self._flush(driver)
                return
            if self._withdraw is not None:
                for message_id in self._interaction.claim_message_withdrawals():
                    withdrawn = await self._withdraw(message_id)
                    self._interaction.complete_message_withdrawal(
                        message_id, withdrawn=withdrawn
                    )
                    if self._interaction.planner_activity == "ended":
                        return
                    if withdrawn:
                        self._outstanding_completions = max(
                            0,
                            self._outstanding_completions
                            - self._queued_completions.pop(message_id, 0),
                        )
                        if (
                            not self._outstanding_completions
                            and not self._submission_paused
                        ):
                            self._interaction.set_planner_activity("idle")
            if self._interaction.planner_activity == "idle" or self._submit_while_busy:
                await self._flush(driver)

    async def _claim_message(self) -> DashboardMessage | None:
        if not self._refresh_manual_observations:
            return self._interaction.claim_next_pending_message()
        worker = asyncio.create_task(
            asyncio.to_thread(self._interaction.claim_next_pending_message)
        )
        try:
            while not worker.done():
                await asyncio.wait((worker,), timeout=0.05)
                if not worker.done() and self._interaction.cancellation_requested:
                    await self.cancel_active_toolkit()
                    break
            return await asyncio.shield(worker)
        finally:
            if not worker.done():
                try:
                    await self.cancel_active_toolkit()
                finally:
                    await _wait_for_cleanup(worker)

    async def _flush(self, driver: PlannerSessionDriver) -> None:
        if self._queue_until_complete and (
            self._outstanding_completions or self._submission_paused
        ):
            return
        message = await self._claim_message()
        while message is not None:
            if self._interaction.cancellation_requested:
                self.message_discarded(message.message_id)
                return
            if self._withdraw:
                self._queued_completions[message.message_id] = 0
            self._submitting_id = message.message_id
            submitted_from_idle = not self._outstanding_completions
            try:
                added_completions = await driver.submit(message)
            except Exception as exc:
                self._queued_completions.pop(message.message_id, None)
                if self._interaction.planner_activity == "ended":
                    return
                recorded = self._interaction.mark_message_failed(
                    message.message_id,
                    _exception_text(exc),
                )
                if submitted_from_idle:
                    if recorded.status == "sent":
                        # The driver confirmed consumption before submit raised.
                        self._outstanding_completions += 1
                    elif recorded.status in {"failed", "unsent"}:
                        self._unconfirmed_turns.add(message.message_id)
            else:
                if not self._defer_message_ack:
                    self.message_started(message.message_id, message.text)
                if message.message_id in self._queued_completions:
                    self._queued_completions[message.message_id] = added_completions
                if self._interaction.planner_activity == "ended":
                    return
                self._outstanding_completions += added_completions
                self._interaction.set_planner_activity(
                    "busy" if self._outstanding_completions else "idle"
                )
            finally:
                self._submitting_id = None
            if self._queue_until_complete and self._outstanding_completions:
                return
            message = await self._claim_message()


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
