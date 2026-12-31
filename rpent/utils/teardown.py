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

"""Minimal stack-scoped LIFO teardown collector and SIGTERM guard."""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import FrameType, TracebackType
from typing import Literal

__all__ = ["CleanupError", "GracefulTermination", "TeardownStack", "sigterm_guard"]


@dataclass(frozen=True)
class CleanupError:
    """Failure captured while draining one teardown callback."""

    name: str
    error: BaseException

    def __str__(self) -> str:
        return f"{self.name}: {self.error}"


class TeardownStack:
    """Single-threaded LIFO teardown collector for stack-scoped resources."""

    def __init__(
        self,
        name: str = "teardown",
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.name = name
        self._logger = logger
        self._entries: list[tuple[str, Callable[[], None]]] = []
        self._errors: list[CleanupError] = []
        self._closing = False
        self._closed = False

    @property
    def errors(self) -> tuple[CleanupError, ...]:
        """Return cleanup failures captured so far, in execution order."""
        return tuple(self._errors)

    def callback(self, name: str, fn: Callable[[], None]) -> None:
        """Register a zero-argument teardown callback to run in LIFO order."""
        if self._closed:
            raise RuntimeError(f"TeardownStack {self.name!r} is already closed")
        if not callable(fn):
            raise TypeError(f"Teardown callback {name!r} must be callable")
        self._entries.append((name, fn))

    def close(self) -> list[CleanupError]:
        """Drain registered callbacks in strict LIFO order, idempotently."""
        if self._closed or self._closing:
            return list(self._errors)
        self._closing = True
        first_base_exc: BaseException | None = None
        interrupt_count = 0
        try:
            while self._entries:
                entry_name, fn = self._entries.pop()
                try:
                    fn()
                except KeyboardInterrupt as exc:
                    interrupt_count += 1
                    if self._logger is not None:
                        self._logger.warning(
                            "%s teardown %s interrupted (%d)",
                            self.name,
                            entry_name,
                            interrupt_count,
                            exc_info=True,
                        )
                    if interrupt_count >= 2:
                        raise
                    if first_base_exc is None:
                        first_base_exc = exc
                except Exception as exc:
                    self._errors.append(CleanupError(entry_name, exc))
                    if self._logger is not None:
                        self._logger.warning(
                            "%s teardown %s failed",
                            self.name,
                            entry_name,
                            exc_info=True,
                        )
                except BaseException as exc:
                    if self._logger is not None:
                        self._logger.warning(
                            "%s teardown %s raised %s",
                            self.name,
                            entry_name,
                            type(exc).__name__,
                            exc_info=True,
                        )
                    if first_base_exc is None:
                        first_base_exc = exc
            self._closed = True
        finally:
            self._closing = False
        if first_base_exc is not None:
            raise first_base_exc
        return list(self._errors)

    def __enter__(self) -> TeardownStack:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        self.close()
        return False


class GracefulTermination(KeyboardInterrupt):
    """Signal-triggered graceful unwind sharing ``KeyboardInterrupt`` semantics."""

    def __init__(self, signum: int = signal.SIGTERM) -> None:
        self.signum = signum
        super().__init__(f"Received signal {signum}")


@contextmanager
def sigterm_guard() -> Iterator[list[int]]:
    """Convert SIGTERM to :class:`GracefulTermination` on the main thread."""
    received: list[int] = []
    install = threading.current_thread() is threading.main_thread()
    previous = None
    if install:

        def _handle(signum: int, frame: FrameType | None) -> None:
            del frame
            received.append(signum)
            raise GracefulTermination(signum)

        previous = signal.signal(signal.SIGTERM, _handle)
    try:
        yield received
    finally:
        if install:
            signal.signal(signal.SIGTERM, previous)
