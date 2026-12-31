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
from collections.abc import Awaitable, Coroutine, Iterator
from typing import Any, TypeVar

from rpent.utils.logging import get_logger

logger = get_logger("planner.cancel")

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
        self._child: asyncio.Task[Any] | None = None
        self._child_cancel_sent = False
        self._defer_depth = 0

    @property
    def is_internally_cancelled(self) -> bool:
        """Whether an internal cancellation has been requested."""
        with self._lock:
            return self._internal_requested

    def active_child_task(
        self,
    ) -> tuple[asyncio.AbstractEventLoop | None, asyncio.Task[Any] | None]:
        """Return a snapshot of the active ``(loop, child_task)``, if any."""
        with self._lock:
            return self._loop, self._child

    def _cancel_child_once(
        self, child: asyncio.Task[Any], *, force: bool = False
    ) -> None:
        with self._lock:
            if self._child is not child or self._child_cancel_sent:
                return
            if not force and self._defer_depth > 0:
                return
            self._child_cancel_sent = True
        if not child.done():
            child.cancel()

    def _dispatch_cancel_child(
        self,
        loop: asyncio.AbstractEventLoop | None,
        child: asyncio.Task[Any] | None,
        already_sent: bool,
    ) -> None:
        """Cancel ``child`` on its owning loop (inline if current, else thread-safe)."""
        if (
            loop is None
            or child is None
            or already_sent
            or child.done()
            or loop.is_closed()
        ):
            return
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
                # Loop closed concurrently between is_closed() check and dispatch.
                pass

    @contextlib.contextmanager
    def defer_internal_cancel(self) -> Iterator[None]:
        """Defer cancelling the child task for internal requests within this scope.

        External cancellations of the caller task still cancel the child
        immediately. Nested calls are reference-counted; any internal cancel
        requested while deferred is flushed when the outermost scope exits.
        """
        with self._lock:
            self._defer_depth += 1
        try:
            yield
        finally:
            loop: asyncio.AbstractEventLoop | None = None
            child: asyncio.Task[Any] | None = None
            already_sent = True
            should_flush = False
            with self._lock:
                self._defer_depth -= 1
                if self._defer_depth == 0 and self._internal_requested:
                    should_flush = True
                    loop = self._loop
                    child = self._child
                    already_sent = self._child_cancel_sent
            if should_flush:
                self._dispatch_cancel_child(loop, child, already_sent)

    def cancel_internal(self, reason: str = "cancelled") -> None:
        """Cancel only the child planner task from any thread or coroutine."""
        with self._lock:
            if not self._internal_requested:
                self._internal_requested = True
                self._reason = reason
            loop = self._loop
            child = self._child
            already_sent = self._child_cancel_sent
            deferred = self._defer_depth > 0
        if not deferred:
            self._dispatch_cancel_child(loop, child, already_sent)

    async def run(self, coro: Awaitable[T]) -> T:
        """Run ``coro`` in a child task, separating internal vs external cancel.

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
            if isinstance(coro, Coroutine):
                coro.close()
            raise InternalCancelError(reason)

        if asyncio.iscoroutine(coro):
            child: asyncio.Task[T] = loop.create_task(coro)
        else:

            async def _target() -> T:
                return await coro

            child = loop.create_task(_target())

        with self._lock:
            self._loop = loop
            self._child = child
            self._child_cancel_sent = False
            cancel_now = self._internal_requested and self._defer_depth == 0
        if cancel_now:
            self._cancel_child_once(child)

        try:
            await asyncio.wait({child})
        except asyncio.CancelledError:
            # Caller was externally cancelled. Stop child once (if not already
            # stopping) and drain cleanup through any repeated cancellations.
            self._cancel_child_once(child, force=True)
            while not child.done():
                try:
                    await asyncio.shield(child)
                except asyncio.CancelledError:
                    continue
                except Exception as exc:
                    if not child.done():
                        logger.warning(
                            "Child task cleanup failed during external cancel: %s",
                            exc,
                        )
                    break
            if not child.cancelled():
                child_exc: BaseException | None = None
                with contextlib.suppress(
                    asyncio.CancelledError, asyncio.InvalidStateError
                ):
                    child_exc = child.exception()
                if child_exc is not None:
                    logger.warning(
                        "Child task cleanup failed during external cancel: %s",
                        child_exc,
                    )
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
