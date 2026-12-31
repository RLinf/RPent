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
from typing import TYPE_CHECKING, Any, Literal

from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.tools.toolkit import Toolkit

__all__ = ["RobotSession"]
_TEARDOWN_LOGGER = get_logger("teardown")


class RobotSession:
    """Own a robot ``Toolkit`` and run teardown callbacks LIFO after ``stop_calls``."""

    def __init__(
        self,
        toolkit: Toolkit,
        *,
        name: str = "robot_session",
        logger: logging.Logger | None = None,
    ) -> None:
        self.toolkit, self._name = toolkit, name
        self._logger = _TEARDOWN_LOGGER if logger is None else logger
        self._callbacks: list[tuple[str, Callable[[], None]]] = []
        self._errors: list[tuple[str, Exception]] = []
        self._closing = self._closed = self._stopped = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def errors(self) -> tuple[tuple[str, Exception], ...]:
        return tuple(self._errors)

    def on_close(self, name: str, fn: Callable[[], None]) -> None:
        if self._closed or self._closing or self._stopped:
            raise RuntimeError(
                f"Cannot register teardown {name!r}: session is already closed or closing"
            )
        self._callbacks.append((name, fn))

    def _run_step(self, step: str, fn: Callable[[], None]) -> BaseException | None:
        try:
            fn()
        except Exception as exc:
            self._logger.warning("%s teardown %s failed: %s", self._name, step, exc)
            self._errors.append((step, exc))
        except BaseException as exc:
            return exc
        return None

    def close(self) -> None:
        if self._closed or self._closing:
            return
        self._closing = True
        first_base_exc: BaseException | None = None
        try:
            if not self._stopped:
                self._stopped = True
                first_base_exc = self._run_step(
                    "toolkit.stop_calls", self.toolkit.stop_calls
                )
            while self._callbacks:
                exc = self._run_step(*self._callbacks.pop())
                if first_base_exc is None:
                    first_base_exc = exc
        finally:
            self._closing = False
            self._closed = not self._callbacks
        if first_base_exc is not None:
            raise first_base_exc
        if self._errors:
            first = self._errors[0][1]
            if len(self._errors) > 1 and sys.version_info >= (3, 11):
                rest = "; ".join(f"{n}: {e}" for n, e in self._errors[1:])
                first.add_note(f"Additional teardown errors: {rest}")
            raise first

    def __enter__(self) -> RobotSession:
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> Literal[False]:
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception:
                pass
        return False
