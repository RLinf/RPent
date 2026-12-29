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

"""Child-task cancellation controller compatible with Python 3.10–3.12."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


class InternalCancelError(asyncio.CancelledError):
    """Raised when an internal Dashboard/TUI/watcher cancel stops the child task."""


class PlannerCancelController:
    """Run a planner coroutine in a private child task awaited under ``asyncio.shield``.

    Unlike ``asyncio.current_task().uncancel()`` (absent on Python 3.10), this
    controller isolates internal cancellations (Dashboard stop, TUI ``/quit``,
    input watcher EOF) to the child task while letting truly external
    cancellations of the caller task propagate cleanly after awaiting cleanup.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._internal_requested = False
        self._reason: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._child: asyncio.Task[object] | None = None

    @property
    def is_internally_cancelled(self) -> bool:
        """Whether an internal cancellation has been requested."""
        with self._lock:
            return self._internal_requested

    @property
    def cancel_reason(self) -> str | None:
        """Reason recorded by the first internal cancellation request."""
        with self._lock:
            return self._reason

    def active_child_task(
        self,
    ) -> tuple[asyncio.AbstractEventLoop | None, asyncio.Task[object] | None]:
        """Return a snapshot of the active ``(loop, child_task)``, if any."""
        with self._lock:
            return self._loop, self._child

    def cancel_internal(self, reason: str = "cancelled") -> None:
        """Cancel only the child planner task from any thread or coroutine."""
        with self._lock:
            if not self._internal_requested:
                self._internal_requested = True
                self._reason = reason
            loop = self._loop
            child = self._child
        if loop is not None and child is not None and not child.done():
            if not loop.is_closed():
                try:
                    current_loop = asyncio.get_running_loop()
                except RuntimeError:
                    current_loop = None
                if current_loop is loop:
                    child.cancel()
                else:
                    try:
                        loop.call_soon_threadsafe(child.cancel)
                    except RuntimeError:
                        pass

    async def run(self, coro: Awaitable[T]) -> T:
        """Execute ``coro`` inside a child task; distinguish internal vs external cancel.

        Returns the result of ``coro``. Raises :class:`InternalCancelError` when
        cancelled via :meth:`cancel_internal`, or re-raises
        :class:`asyncio.CancelledError` when cancelled externally after awaiting
        child cleanup.
        """
        loop = asyncio.get_running_loop()
        with self._lock:
            already_cancelled = self._internal_requested
        if already_cancelled:
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            raise InternalCancelError(self._reason or "cancelled")

        async def _target() -> T:
            return await coro

        child: asyncio.Task[T] = loop.create_task(_target())
        with self._lock:
            self._loop = loop
            self._child = child  # type: ignore[assignment]
            if self._internal_requested:
                child.cancel()

        try:
            return await asyncio.shield(child)
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            cancelling = getattr(caller, "cancelling", None)
            caller_externally_cancelled = callable(cancelling) and cancelling() > 0
            if (
                self.is_internally_cancelled
                and child.done()
                and child.cancelled()
                and not caller_externally_cancelled
            ):
                # Internal cancellation targeted only the child task.
                raise InternalCancelError(self._reason or "cancelled") from None
            # External cancellation hit the caller task: stop child and await cleanup.
            if not child.done():
                child.cancel()
                try:
                    await asyncio.shield(child)
                except asyncio.CancelledError:
                    pass
                except BaseException:
                    pass
            raise
        finally:
            with self._lock:
                if self._child is child:
                    self._child = None
                    self._loop = None
