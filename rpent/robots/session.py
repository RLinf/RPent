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

"""Session-scoped owner pairing a robot ``Toolkit`` with LIFO teardown."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING, Literal

from rpent.utils.logging import get_logger
from rpent.utils.teardown import CleanupError, TeardownStack, merge_interrupt

if TYPE_CHECKING:
    from rpent.tools.toolkit import Toolkit

__all__ = ["RobotSession"]

_DEFAULT_LOGGER = get_logger("teardown")


class RobotSession:
    """Own a robot session's ``Toolkit`` and LIFO teardown callbacks.

    Callbacks registered via :meth:`on_close` run in strict LIFO order after
    ``toolkit.stop_calls()`` (registered lazily on first :meth:`close` so active
    calls always stop before resource teardown runs).
    """

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        name: str = "robot_session",
        logger: logging.Logger | None = None,
    ) -> None:
        self.toolkit = toolkit
        self._logger: logging.Logger = _DEFAULT_LOGGER if logger is None else logger
        self._stack = TeardownStack(name, logger=self._logger)
        self._closing = False
        self._closed = False
        self._stop_registered = False

    @property
    def closed(self) -> bool:
        """Return whether every registered teardown callback has drained."""
        return self._closed

    @property
    def errors(self) -> tuple[CleanupError, ...]:
        """Return cleanup failures captured during :meth:`close`, in execution order."""
        return self._stack.errors

    def on_close(self, name: str, fn: Callable[[], None]) -> None:
        """Register a zero-argument teardown callback to run in LIFO order."""
        if self._closed or self._closing or self._stop_registered:
            raise RuntimeError(
                f"Cannot register teardown {name!r}: session is already closed or closing"
            )
        self._stack.callback(name, fn)

    def close(self) -> None:
        """Stop active toolkit calls and drain teardown callbacks in LIFO order.

        Idempotent once fully closed. Raises the first captured cleanup
        ``Exception`` after draining, attaching any remaining failures via
        ``add_note`` on Python 3.11+.
        """
        if self._closed or self._closing:
            return
        self._closing = True
        try:
            if not self._stop_registered:
                self._stack.callback("toolkit.stop_calls", self.toolkit.stop_calls)
                self._stop_registered = True
            self._stack.close()
        finally:
            self._closed = self._stack.closed
            self._closing = False
        if self._stack.errors:
            first = self._stack.errors[0].error
            if len(self._stack.errors) > 1 and sys.version_info >= (3, 11):
                remaining = "; ".join(str(err) for err in self._stack.errors[1:])
                first.add_note(f"Additional teardown errors: {remaining}")
            raise first

    def __enter__(self) -> RobotSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        del tb
        if exc_type is None:
            self.close()
            return False
        try:
            self.close()
        except Exception:
            # Already logged by TeardownStack.close(); keep body exception primary.
            return False
        except BaseException as close_exc:
            preferred = merge_interrupt(exc, close_exc)
            if preferred is exc:
                self._logger.warning(
                    "Suppressed %s during %s teardown because %s is already active",
                    type(close_exc).__name__,
                    self._stack.name,
                    type(exc).__name__,
                )
                return False
            assert preferred is not None
            raise preferred
        return False
