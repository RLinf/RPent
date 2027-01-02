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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from rpent.dashboard.interaction import DashboardInteractionPort, PlannerSessionDriver
from rpent.planner.base import cancel_and_wait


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
        self._lock = asyncio.Lock()
        self._outstanding_completions = 0
        self._interrupting = False

    async def start(self) -> None:
        """Open input after the initial backend submission succeeds."""
        self._outstanding_completions = 1
        self._interaction.set_planner_activity(
            "busy",
            accepting_input=not self._interaction.task_replacement_requested,
        )
        self._emit_initial_user()

    async def run(self, driver: PlannerSessionDriver) -> None:
        """Forward queued input and commands until the interaction ends."""
        # An interrupt must not queue behind the tools it needs to cancel.
        loop = asyncio.get_running_loop()
        listener = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner-input")
        try:
            version = self._interaction.interaction_version
            while self._interaction.planner_activity != "ended":
                await self._process(driver)
                version = await loop.run_in_executor(
                    listener, self._interaction.wait_for_interaction_change, version
                )
        finally:
            # On cancellation the caller may still need the loop to seal input
            # and wake the listener.
            listener.shutdown(wait=False)

    async def complete(
        self, driver: PlannerSessionDriver, *, wait_for_interrupt: bool = False
    ) -> None:
        """Record one completed backend request and flush queued input."""
        if self._interrupting and not wait_for_interrupt:
            self._outstanding_completions = max(0, self._outstanding_completions - 1)
            return
        async with self._lock:
            if self._interaction.planner_activity == "ended":
                return
            self._outstanding_completions = max(0, self._outstanding_completions - 1)
            self._interaction.set_planner_activity(
                "busy"
                if self._outstanding_completions or self._submission_paused
                else "idle"
            )
            await self._flush(driver)
            if not self._outstanding_completions and not self._submission_paused:
                continuation = getattr(self._interaction, "continue_exploration", None)
                if continuation is not None:
                    await asyncio.to_thread(continuation)
                    await self._flush(driver)

    def end(self) -> None:
        """Seal the interaction and preserve unfinished messages as unsent."""
        self._interaction.seal_interaction()

    def message_started(self, message_id: str, text: str) -> None:
        """Acknowledge one deferred submission when execution starts."""
        self._interaction.mark_message_sent(message_id)
        self._emit_user(text)

    def message_discarded(self, message_id: str) -> None:
        """Restore one deferred submission that never started."""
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
                    self._outstanding_completions = max(
                        0, self._outstanding_completions - completed
                    )
                except Exception as exc:
                    if self._queue_until_complete:
                        self._submission_paused = True
                    self._interaction.complete_interrupt(error=_exception_text(exc))
                else:
                    self._submission_paused = False
                    self._interaction.complete_interrupt()
                    self._interaction.set_planner_activity(
                        "busy" if self._outstanding_completions else "idle"
                    )
                    await self._flush(driver)
                return
            if self._interaction.planner_activity == "idle" or self._submit_while_busy:
                await self._flush(driver)

    async def _flush(self, driver: PlannerSessionDriver) -> None:
        if self._queue_until_complete and (
            self._outstanding_completions or self._submission_paused
        ):
            return
        message = self._interaction.claim_next_pending_message()
        while message is not None and not self._interaction.task_replacement_requested:
            try:
                added_completions = await driver.submit(message)
            except Exception as exc:
                self._interaction.mark_message_failed(
                    message.message_id,
                    _exception_text(exc),
                )
            else:
                if not self._defer_message_ack:
                    self.message_started(message.message_id, message.text)
                self._outstanding_completions += added_completions
                self._interaction.set_planner_activity("busy")
                if self._queue_until_complete and added_completions:
                    return
            message = self._interaction.claim_next_pending_message()


def _exception_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
