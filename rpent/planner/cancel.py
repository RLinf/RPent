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
import contextlib
import threading
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


class InternalCancelError(Exception):
    """Raised when an internal Dashboard/TUI/watcher cancel stops the child task.

    Intentionally does *not* inherit from :class:`asyncio.CancelledError` so
    CPython 3.10 does not coerce it back into a plain ``CancelledError`` across
    ``await task`` or ``asyncio.run()`` boundaries.
    """


class PlannerCancelController:
    """Run a planner coroutine in a private child task isolated from caller cancel.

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
        self._child_cancel_sent = False

    @property
    def is_internally_cancelled(self) -> bool:
        """Whether an internal cancellation has been requested."""
        with self._lock:
            return self._internal_requested

    def active_child_task(
        self,
    ) -> tuple[asyncio.AbstractEventLoop | None, asyncio.Task[object] | None]:
        """Return a snapshot of the active ``(loop, child_task)``, if any."""
        with self._lock:
            return self._loop, self._child

    def _cancel_child_once(self, child: asyncio.Task[object]) -> None:
        with self._lock:
            if self._child is not child or self._child_cancel_sent:
                return
            self._child_cancel_sent = True
        if not child.done():
            child.cancel()

    def cancel_internal(self, reason: str = "cancelled") -> None:
        """Cancel only the child planner task from any thread or coroutine."""
        with self._lock:
            if not self._internal_requested:
                self._internal_requested = True
                self._reason = reason
            loop = self._loop
            child = self._child
            already_sent = self._child_cancel_sent
        if (
            loop is not None
            and child is not None
            and not already_sent
            and not child.done()
        ):
            if not loop.is_closed():
                try:
                    current_loop = asyncio.get_running_loop()
                except RuntimeError:
                    current_loop = None
                if current_loop is loop:
                    self._cancel_child_once(child)
                else:
                    try:
                        loop.call_soon_threadsafe(self._cancel_child_once, child)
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
            reason = self._reason or "cancelled"
        if already_cancelled:
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            raise InternalCancelError(reason)

        if asyncio.iscoroutine(coro):
            child: asyncio.Task[T] = loop.create_task(coro)
        else:

            async def _target() -> T:
                return await coro

            child = loop.create_task(_target())

        with self._lock:
            self._loop = loop
            self._child = child  # type: ignore[assignment]
            self._child_cancel_sent = False
            cancel_now = self._internal_requested
        if cancel_now:
            self._cancel_child_once(child)  # type: ignore[arg-type]

        try:
            await asyncio.wait({child})
        except asyncio.CancelledError:
            # Caller was externally cancelled. Stop child once (if not already
            # stopping) and drain cleanup through any repeated cancellations.
            self._cancel_child_once(child)  # type: ignore[arg-type]
            while not child.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(child)
            if not child.cancelled():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    child.exception()
            raise
        finally:
            with self._lock:
                if self._child is child:
                    self._child = None
                    self._loop = None
                    self._child_cancel_sent = False

        if child.cancelled():
            with self._lock:
                internal = self._internal_requested
                reason = self._reason or "cancelled"
            if internal:
                raise InternalCancelError(reason)
            raise asyncio.CancelledError
        return child.result()
