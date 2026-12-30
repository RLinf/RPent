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

"""LIFO resource cleanup scopes and signal guard primitives (pure stdlib)."""

from __future__ import annotations

import contextlib
import logging
import signal
import threading
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

__all__ = ["CleanupError", "LifecycleScope", "sigterm_guard"]

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleanupError:
    """Record of a single cleanup callback failure."""

    name: str
    error: BaseException
    critical: bool = False

    def format(self) -> str:
        """Return a concise single-line summary of this cleanup failure."""
        return f"{self.name}: {type(self.error).__name__}: {self.error}"


@dataclass(frozen=True)
class _CleanupEntry:
    name: str
    callback: Callable[[], Any]
    critical: bool
    dedupe_key: Hashable | None


class LifecycleScope:
    """Thread-safe LIFO teardown scope with idempotent close and error capture."""

    def __init__(
        self,
        name: str = "scope",
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.name = name
        self._logger = logger if logger is not None else _logger
        self._cond = threading.Condition(threading.Lock())
        self._entries: list[_CleanupEntry] = []
        self._seen_keys: set[Hashable] = set()
        self._errors: list[CleanupError] = []
        self._closing = False
        self._closed = False
        self._closing_thread_id: int | None = None

    @property
    def closed(self) -> bool:
        """Return True once teardown has completed."""
        with self._cond:
            return self._closed

    @property
    def errors(self) -> tuple[CleanupError, ...]:
        """Return an immutable snapshot of errors recorded during teardown."""
        with self._cond:
            return tuple(self._errors)

    def register(
        self,
        name: str,
        callback: Callable[[], Any],
        *,
        critical: bool = False,
        dedupe_key: Hashable | None = None,
    ) -> None:
        """Register a zero-argument cleanup callback to run on close (LIFO)."""
        with self._cond:
            if self._closing or self._closed:
                raise RuntimeError(f"LifecycleScope {self.name!r} is closing or closed")
            if dedupe_key is not None:
                if dedupe_key in self._seen_keys:
                    return
                self._seen_keys.add(dedupe_key)
            self._entries.append(
                _CleanupEntry(
                    name=name,
                    callback=callback,
                    critical=critical,
                    dedupe_key=dedupe_key,
                )
            )

    def defer(
        self,
        obj: Any,
        *,
        method: str = "close",
        name: str | None = None,
        critical: bool = False,
    ) -> Any:
        """Register ``obj.<method>`` for cleanup and return ``obj``."""
        cb = getattr(obj, method)
        if not callable(cb):
            raise TypeError(f"{type(obj).__name__}.{method} is not callable")
        label = name or f"{type(obj).__name__}.{method}"
        self.register(label, cb, critical=critical, dedupe_key=(id(obj), method))
        return obj

    def transfer_to(self, target: LifecycleScope) -> int:
        """Move registered callbacks to ``target`` in FIFO order, returning count moved."""
        if target is self:
            return 0
        first, second = (self, target) if id(self) < id(target) else (target, self)
        with first._cond:
            with second._cond:
                if self._closing or self._closed:
                    raise RuntimeError(
                        f"LifecycleScope {self.name!r} is closing or closed"
                    )
                if target._closing or target._closed:
                    raise RuntimeError(
                        f"LifecycleScope {target.name!r} is closing or closed"
                    )
                moved = 0
                for entry in self._entries:
                    if entry.dedupe_key is not None:
                        if entry.dedupe_key in target._seen_keys:
                            continue
                        target._seen_keys.add(entry.dedupe_key)
                    target._entries.append(entry)
                    moved += 1
                self._entries.clear()
                self._seen_keys.clear()
                return moved

    @contextlib.contextmanager
    def initialization(self, name: str = "init") -> Iterator[LifecycleScope]:
        """Yield a staging scope; commit to ``self`` on success or roll back on error."""
        child = LifecycleScope(name=f"{self.name}.{name}", logger=self._logger)
        try:
            yield child
            child.transfer_to(self)
        except BaseException as exc:
            initial_interrupts = 1 if isinstance(exc, KeyboardInterrupt) else 0
            child._close_impl(
                suppress_base_exceptions=True,
                initial_interrupts=initial_interrupts,
            )
            raise

    def close(self) -> list[CleanupError]:
        """Run all registered callbacks in LIFO order and return recorded errors."""
        return self._close_impl(
            suppress_base_exceptions=False,
            initial_interrupts=0,
        )

    def _close_impl(
        self,
        *,
        suppress_base_exceptions: bool,
        initial_interrupts: int,
    ) -> list[CleanupError]:
        with self._cond:
            if self._closed:
                return list(self._errors)
            if self._closing:
                if self._closing_thread_id == threading.get_ident():
                    return list(self._errors)
                while not self._closed:
                    self._cond.wait()
                return list(self._errors)
            self._closing = True
            self._closing_thread_id = threading.get_ident()
            entries = list(reversed(self._entries))
            self._entries.clear()
            self._seen_keys.clear()

        errors: list[CleanupError] = []
        first_base_exc: BaseException | None = None
        interrupt_count = initial_interrupts
        try:
            for entry in entries:
                try:
                    entry.callback()
                except Exception as exc:
                    errors.append(
                        CleanupError(entry.name, exc, critical=entry.critical)
                    )
                    try:
                        self._logger.warning(
                            "LifecycleScope %r cleanup %r failed",
                            self.name,
                            entry.name,
                            exc_info=True,
                        )
                    except Exception:
                        pass
                except BaseException as exc:
                    errors.append(
                        CleanupError(entry.name, exc, critical=entry.critical)
                    )
                    if first_base_exc is None:
                        first_base_exc = exc
                    if isinstance(exc, KeyboardInterrupt):
                        interrupt_count += 1
                    try:
                        self._logger.warning(
                            "LifecycleScope %r cleanup %r interrupted",
                            self.name,
                            entry.name,
                            exc_info=True,
                        )
                    except Exception:
                        pass
                    if isinstance(exc, KeyboardInterrupt) and interrupt_count >= 2:
                        break
        finally:
            with self._cond:
                self._errors = list(errors)
                self._closing = False
                self._closed = True
                self._closing_thread_id = None
                self._cond.notify_all()

        if first_base_exc is not None and not suppress_base_exceptions:
            raise first_base_exc
        return list(errors)

    def __enter__(self) -> LifecycleScope:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> Literal[False]:
        initial_interrupts = (
            1
            if (exc_type is not None and issubclass(exc_type, KeyboardInterrupt))
            else 0
        )
        self._close_impl(
            suppress_base_exceptions=(exc_type is not None),
            initial_interrupts=initial_interrupts,
        )
        return False


@contextlib.contextmanager
def sigterm_guard(on_sigterm: Callable[[int], None]) -> Iterator[bool]:
    """Install a temporary SIGTERM handler on the main thread."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "SIGTERM"
    ):
        yield False
        return

    def _handler(signum: int, _frame: Any) -> None:
        on_sigterm(signum)

    previous = signal.signal(signal.SIGTERM, _handler)
    try:
        yield True
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
