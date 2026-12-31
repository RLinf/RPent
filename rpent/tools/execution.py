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

"""Single-lock-per-group tool scheduler, budget accounting, and cancellation."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from rpent.utils.logging import get_logger

logger = get_logger("toolkit")

LockGroup = Literal["robot", "workspace"]
VALID_LOCK_GROUPS: frozenset[str] = frozenset({"robot", "workspace"})

__all__ = [
    "VALID_LOCK_GROUPS",
    "LockGroup",
    "ToolCancelled",
    "ToolLimitExceeded",
    "ToolScheduler",
    "current_tool_operation",
]


def _run_cancel_callback(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:
        logger.warning("Tool cancellation callback failed", exc_info=True)


def _normalize_lock_group(lock_group: LockGroup | None) -> LockGroup | None:
    if lock_group is None:
        return None
    if not isinstance(lock_group, str) or lock_group not in VALID_LOCK_GROUPS:
        raise ValueError(
            f"lock_group must be None or one of {sorted(VALID_LOCK_GROUPS)}, "
            f"got {lock_group!r}"
        )
    return lock_group  # type: ignore[return-value]


@dataclass(frozen=True)
class _CancelResult:
    calls: list[_ToolOperation]
    had_active: bool


@dataclass(eq=False)
class _ToolOperation:
    _condition: threading.Condition
    exclusive: bool = False
    lock_group: str | None = "robot"
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _cancel_callbacks: list[Callable[[], None]] = field(default_factory=list)
    done: bool = False

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a cancellation hook, invoking immediately if already cancelled."""
        with self._condition:
            already_cancelled = self.cancel_event.is_set()
            if not already_cancelled:
                self._cancel_callbacks.append(callback)
        if already_cancelled:
            _run_cancel_callback(callback)
            return lambda: None

        def unregister() -> None:
            with self._condition:
                try:
                    self._cancel_callbacks.remove(callback)
                except ValueError:
                    pass

        return unregister


_current_operation: ContextVar[_ToolOperation | None] = ContextVar(
    "_current_operation", default=None
)


def current_tool_operation() -> _ToolOperation | None:
    """Return the scheduler operation bound to the running tool handler, if any."""
    return _current_operation.get()


class ToolCancelled(Exception):
    """Raised when an environment reaches a safe cancellation boundary."""


class ToolLimitExceeded(Exception):
    """The task has exhausted its RPent tool-call budget."""


class ToolScheduler:
    """Coordinate shared/exclusive execution per ``lock_group``, budgets, and cancellation.

    Calls with ``lock_group=None`` run unlocked in parallel (while still obeying
    budget, pause, close, and cancellation tracking; ``exclusive=True`` is
    rejected with ``lock_group=None``). Calls sharing a non-empty ``lock_group``
    (such as ``"robot"`` or ``"workspace"``) follow writer-preferring RWLock
    admission with FIFO ordering among exclusive calls in that group.
    """

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.pending: list[_ToolOperation] = []
        self.active: set[_ToolOperation] = set()
        self.paused = False
        self.closed = False
        self.limit: int | None = None
        self.calls = 0

    def _can_admit(self, call: _ToolOperation) -> bool:
        group = call.lock_group
        if group is None:
            return True
        first_exclusive = next(
            (
                item
                for item in self.pending
                if item.lock_group == group and item.exclusive
            ),
            None,
        )
        if not call.exclusive:
            return first_exclusive is None and all(
                not item.exclusive for item in self.active if item.lock_group == group
            )
        return (
            not any(item.lock_group == group for item in self.active)
            and call is first_exclusive
        )

    def acquire(
        self,
        *,
        readonly: bool | None = None,
        exclusive: bool | None = None,
        lock_group: LockGroup | None = "robot",
        count_tool_call: bool = True,
    ) -> _ToolOperation:
        group = _normalize_lock_group(lock_group)
        if exclusive is None:
            if group is None:
                is_exclusive = False
            else:
                is_exclusive = True if readonly is None else not readonly
        else:
            is_exclusive = bool(exclusive)
        if is_exclusive and group is None:
            raise ValueError(
                "exclusive=True requires a non-None lock_group; "
                "use lock_group='robot' or another lock domain"
            )
        with self.condition:
            if self.closed:
                raise ToolCancelled("Toolkit is closed.")
            if self.paused:
                raise ToolCancelled("Tool calls are paused.")
            if count_tool_call and self.limit is not None and self.calls >= self.limit:
                raise ToolLimitExceeded("RPent tool-call budget exhausted.")
            call = _ToolOperation(
                exclusive=is_exclusive,
                lock_group=group,
                _condition=self.condition,
            )
            self.pending.append(call)
            in_pending = True
            in_active = False
            self.condition.notify_all()
            try:
                while True:
                    if call.cancel_event.is_set() or self.closed or self.paused:
                        raise ToolCancelled("tool operation interrupted")
                    if (
                        count_tool_call
                        and self.limit is not None
                        and self.calls >= self.limit
                    ):
                        raise ToolLimitExceeded("RPent tool-call budget exhausted.")
                    if self._can_admit(call):
                        self.pending.remove(call)
                        in_pending = False
                        self.active.add(call)
                        in_active = True
                        if count_tool_call:
                            self.calls += 1
                        return call
                    self.condition.wait()
            except BaseException:
                if in_pending:
                    self.pending.remove(call)
                if in_active:
                    self.active.discard(call)
                call.done = True
                self.condition.notify_all()
                raise

    def acquire_readonly_batch(
        self,
        count: int,
        *,
        lock_group: LockGroup | None = "robot",
    ) -> tuple[_ToolOperation | None, int]:
        """Atomically admit up to ``count`` read-only calls under one shared lease.

        Holding one shared operation prevents a batch from acquiring a second
        read-only lease while already holding one, which would self-deadlock
        under this writer-preferring scheduler if an exclusive call queues in
        between.
        """
        if type(count) is not int or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        if count == 0:
            return None, 0
        group = _normalize_lock_group(lock_group)
        with self.condition:
            if self.closed:
                raise ToolCancelled("Toolkit is closed.")
            if self.paused:
                raise ToolCancelled("Tool calls are paused.")
            if self.limit is not None and self.calls >= self.limit:
                return None, 0
            call = _ToolOperation(
                exclusive=False,
                lock_group=group,
                _condition=self.condition,
            )
            self.pending.append(call)
            in_pending = True
            in_active = False
            self.condition.notify_all()
            try:
                while True:
                    if call.cancel_event.is_set() or self.closed or self.paused:
                        raise ToolCancelled("tool operation interrupted")
                    if self.limit is not None and self.calls >= self.limit:
                        self.pending.remove(call)
                        in_pending = False
                        call.done = True
                        self.condition.notify_all()
                        return None, 0
                    if self._can_admit(call):
                        admitted = (
                            min(count, self.limit - self.calls)
                            if self.limit is not None
                            else count
                        )
                        self.pending.remove(call)
                        in_pending = False
                        self.active.add(call)
                        in_active = True
                        self.calls += admitted
                        return call, admitted
                    self.condition.wait()
            except BaseException:
                if in_pending:
                    self.pending.remove(call)
                if in_active:
                    self.active.discard(call)
                call.done = True
                self.condition.notify_all()
                raise

    def release(self, call: _ToolOperation) -> None:
        with self.condition:
            self.active.remove(call)
            call.done = True
            self.condition.notify_all()

    def cancel_guarded(
        self,
        *,
        close: bool = False,
        before_cancel_locked: Callable[[], bool] | None = None,
    ) -> _CancelResult:
        """Atomically guard, pause/close, signal cancellation, then invoke callbacks unlocked."""
        callbacks: list[Callable[[], None]] = []
        with self.condition:
            if before_cancel_locked is not None and not before_cancel_locked():
                return _CancelResult(calls=[], had_active=False)
            self.paused = True
            self.closed |= close
            had_active = bool(self.active)
            calls = [*self.pending, *self.active]
            for call in calls:
                call.cancel_event.set()
                callbacks.extend(call._cancel_callbacks)
                call._cancel_callbacks.clear()
            self.condition.notify_all()
        for callback in callbacks:
            _run_cancel_callback(callback)
        return _CancelResult(calls=calls, had_active=had_active)

    def cancel(self, *, close: bool = False) -> list[_ToolOperation]:
        return self.cancel_guarded(close=close).calls

    def wait(self, calls: list[_ToolOperation]) -> None:
        with self.condition:
            self.condition.wait_for(lambda: all(call.done for call in calls))

    def resume(self, *, before_resume_locked: Callable[[], None] | None = None) -> None:
        with self.condition:
            if self.active or self.pending:
                raise RuntimeError("Wait for tool cleanup before resuming.")
            if not self.closed:
                if before_resume_locked is not None:
                    before_resume_locked()
                self.paused = False
