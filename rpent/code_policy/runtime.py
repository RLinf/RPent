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

"""One-shot in-process Python cell runner with typed outcomes and host tool dispatch."""

from __future__ import annotations

import contextvars
import json
import math
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from rpent.code_policy.executor import MAX_MEMO_BYTES as MAX_MEMO_BYTES
from rpent.code_policy.executor import MAX_SOURCE_BYTES as MAX_SOURCE_BYTES
from rpent.code_policy.executor import (
    CellOutput,
    _CellAborted,
    _CellCallLimit,
    _CellTerminated,
    build_execution_namespace,
    compile_cell,
    json_value,
    validate_memo,
)
from rpent.code_policy.executor import CellPolicyError as CellPolicyError
from rpent.code_policy.executor import CellResourceError as CellResourceError

CLOSE_WAIT_TIMEOUT_S = 5.0
_CLOSE_WAIT_TIMEOUT_S = CLOSE_WAIT_TIMEOUT_S

TERMINATE_CELL: Any = object()


class CellCallLimitError(RuntimeError):
    """Raised by dispatch when a Python cell exhausts its primitive call budget."""


class CancelReason(str, Enum):
    """Why a cell execution handle was cancelled."""

    EXTERNAL = "external"
    TIMEOUT = "timeout"


class CellOutcome(str, Enum):
    """Mutually exclusive terminal outcome of a single Python cell."""

    COMPLETED = "completed"
    TERMINATED = "terminated"
    EXCEPTION = "exception"
    CALL_LIMIT = "call_limit"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class CellException:
    """Structured exception metadata from a cell failure."""

    type: str
    message: str
    traceback: str = ""

    def to_dict(self) -> dict[str, str]:
        """Serialize to a JSON-friendly dictionary."""
        return {
            "type": self.type,
            "message": self.message,
            "traceback": self.traceback,
        }


@dataclass(frozen=True)
class CellResult:
    """Strongly-typed result produced by ``CellRunner.execute``."""

    cell_id: int
    outcome: CellOutcome
    stdout: str
    stderr: str
    elapsed_s: float
    source_file: str
    memo: dict[str, Any] | None = None
    memo_error: str | None = None
    exception: CellException | None = None

    @property
    def interrupted(self) -> bool:
        """Return whether the cell ended due to timeout or external cancellation."""
        return self.outcome in (CellOutcome.TIMED_OUT, CellOutcome.CANCELLED)

    @property
    def timed_out(self) -> bool:
        """Return whether the cell ended due to a cell timeout."""
        return self.outcome is CellOutcome.TIMED_OUT

    @property
    def terminated(self) -> bool:
        """Return whether the host terminated the cell after a terminal tool call."""
        return self.outcome is CellOutcome.TERMINATED

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary for planner and artifact logs."""
        payload: dict[str, Any] = {
            "outcome": self.outcome.value,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exception": self.exception.to_dict()
            if self.exception is not None
            else None,
            "memo": self.memo,
            "interrupted": self.interrupted,
            "timed_out": self.timed_out,
            "cell": self.cell_id,
            "source_file": self.source_file,
            "elapsed_s": self.elapsed_s,
        }
        if self.memo_error is not None:
            payload["memo_error"] = self.memo_error
        return payload


class CellCancelHandle:
    """Thread-safe cancellation handle for a single cell execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._cancelled = False
        self._reason: CancelReason | None = None
        self._message: str | None = None
        self._callbacks: list[Callable[[], None]] = []

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Register a callback invoked once upon cancellation (or immediately if cancelled)."""
        with self._lock:
            if not self._cancelled:
                self._callbacks.append(callback)
                return
        callback()

    def cancel(
        self,
        message: str = "Python execution cancelled",
        *,
        reason: CancelReason = CancelReason.EXTERNAL,
    ) -> bool:
        """Cancel the cell once, waking any bounded wait."""
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._reason = reason
            self._message = message
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            callback()
        return True

    def wait(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` seconds; return True if cancelled."""
        return self._event.wait(max(0.0, timeout_s))

    def status(self) -> tuple[bool, CancelReason | None, str | None]:
        """Atomically return ``(cancelled, reason, message)``."""
        with self._lock:
            return self._cancelled, self._reason, self._message

    @property
    def cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        with self._lock:
            return self._cancelled

    @property
    def reason(self) -> CancelReason | None:
        """Return the cancellation reason, if cancelled."""
        with self._lock:
            return self._reason

    @property
    def message(self) -> str | None:
        """Return the human-readable cancellation message, if cancelled."""
        with self._lock:
            return self._message

    @property
    def timed_out(self) -> bool:
        """Return whether cancellation was triggered by a cell timeout."""
        with self._lock:
            return self._reason is CancelReason.TIMEOUT


class CellRunner:
    """Run each Python cell in-process inside an AST-restricted, instrumented namespace."""

    def __init__(
        self,
        *,
        tools: list[str],
        dispatch: Callable[[str, dict[str, Any]], Any],
        workspace: Path,
        on_timeout: Callable[[CellCancelHandle], None] | None = None,
    ) -> None:
        self._tools = frozenset(tools)
        self._dispatch = dispatch
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._on_timeout = on_timeout
        self._cell = 0
        self._lock = threading.Lock()

    @property
    def cell(self) -> int:
        """Return the latest cell number used for source and diagnostic artifacts."""
        with self._lock:
            return self._cell

    def execute(
        self,
        code: str,
        *,
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        cancel_handle: CellCancelHandle | None = None,
    ) -> CellResult:
        """Execute a single AST-validated cell with bounded timeout and cancellation."""
        if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError("Python source must be a string no larger than 64 KiB")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")

        started = time.monotonic()
        with self._lock:
            self._cell += 1
            cell = self._cell
        filename = f"cell_{cell:06d}.py"
        (self._workspace / filename).write_text(code, encoding="utf-8")

        handle = cancel_handle if cancel_handle is not None else CellCancelHandle()
        cancelled, reason, cancel_msg = handle.status()
        if cancelled:
            timed_out = reason is CancelReason.TIMEOUT
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TIMED_OUT if timed_out else CellOutcome.CANCELLED,
                stdout="",
                stderr="",
                elapsed_s=time.monotonic() - started,
                source_file=filename,
                memo=None,
                exception=CellException(
                    type="TimeoutError" if timed_out else "InterruptedError",
                    message=cancel_msg or "Python execution cancelled",
                ),
            )

        output = CellOutput()
        cond = threading.Condition()
        finished = False

        cell_state: dict[str, Any] = {
            "terminated": False,
            "call_limit_hit": False,
            "exception": None,
            "memo": None,
            "memo_error": None,
        }

        def _invoke(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if handle.cancelled:
                raise _CellAborted()
            wire_args = json.loads(
                json.dumps(arguments, allow_nan=False, default=json_value)
            )
            try:
                raw = self._dispatch(name, wire_args)
            except CellCallLimitError as exc:
                raise _CellCallLimit(str(exc)) from None
            except Exception as exc:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from None
            if raw is TERMINATE_CELL:
                raise _CellTerminated()
            if handle.cancelled:
                raise _CellAborted()
            return json.loads(json.dumps(raw, default=str))

        def _run() -> None:
            nonlocal finished
            try:
                memo_in = deepcopy(dict(memo or {}))
                namespace = build_execution_namespace(
                    tools=self._tools,
                    invoke=_invoke,
                    memo=memo_in,
                    output=output,
                    is_cancelled=lambda: handle.cancelled,
                    wait_cancel=handle.wait,
                )
                try:
                    compiled = compile_cell(code, filename)
                    exec(compiled, namespace)
                except _CellTerminated:
                    cell_state["terminated"] = True
                except _CellAborted:
                    pass
                except _CellCallLimit as exc:
                    cell_state["call_limit_hit"] = True
                    cell_state["exception"] = CellException(
                        type="CellCallLimitError",
                        message=str(exc)[:8000],
                        traceback=traceback.format_exc(limit=12)[-16000:],
                    )
                except BaseException as exc:
                    cell_state["exception"] = CellException(
                        type=type(exc).__name__,
                        message=str(exc)[:8000],
                        traceback=traceback.format_exc(limit=12)[-16000:],
                    )

                if cell_state["exception"] is None and not handle.cancelled:
                    try:
                        cell_state["memo"] = validate_memo(namespace.get("memo"))
                    except (TypeError, ValueError) as exc:
                        if cell_state["terminated"] and not cancelled:
                            cell_state["memo_error"] = f"{type(exc).__name__}: {exc}"
                        else:
                            cell_state["exception"] = CellException(
                                type=type(exc).__name__,
                                message=str(exc)[:8000],
                                traceback="",
                            )
            finally:
                with cond:
                    finished = True
                    cond.notify_all()

        def _wake_on_cancel() -> None:
            with cond:
                cond.notify_all()

        handle.on_cancel(_wake_on_cancel)

        def _handle_timeout() -> None:
            with cond:
                if finished:
                    return
            if (
                handle.cancel(
                    f"Python cell exceeded {timeout_s:g} seconds",
                    reason=CancelReason.TIMEOUT,
                )
                and self._on_timeout is not None
            ):
                self._on_timeout(handle)

        timer = threading.Timer(timeout_s, _handle_timeout)
        timer.daemon = True
        ctx = contextvars.copy_context()
        worker = threading.Thread(target=ctx.run, args=(_run,), daemon=True)
        timer.start()
        worker.start()
        try:
            deadline = started + timeout_s + CLOSE_WAIT_TIMEOUT_S
            cancel_deadline: float | None = None
            with cond:
                while not finished:
                    if handle.cancelled and cancel_deadline is None:
                        cancel_deadline = time.monotonic() + CLOSE_WAIT_TIMEOUT_S
                    target = (
                        min(deadline, cancel_deadline)
                        if cancel_deadline is not None
                        else deadline
                    )
                    remaining = target - time.monotonic()
                    if remaining <= 0:
                        break
                    cond.wait(timeout=remaining)
            if not finished:
                handle.cancel(
                    f"Python cell exceeded {timeout_s:g} seconds",
                    reason=CancelReason.TIMEOUT,
                )
        finally:
            timer.cancel()
            timer.join(timeout=CLOSE_WAIT_TIMEOUT_S)

        elapsed_s = time.monotonic() - started
        stdout = output.getvalue()
        cancelled, reason, cancel_msg = handle.status()

        if cell_state["terminated"] and not cancelled:
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TERMINATED,
                stdout=stdout,
                stderr="",
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=cell_state["memo"],
                memo_error=cell_state["memo_error"],
                exception=None,
            )

        if cancelled:
            timed_out = reason is CancelReason.TIMEOUT
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TIMED_OUT if timed_out else CellOutcome.CANCELLED,
                stdout=stdout,
                stderr="",
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=None,
                exception=CellException(
                    type="TimeoutError" if timed_out else "InterruptedError",
                    message=cancel_msg or "Python execution cancelled",
                ),
            )

        cell_exc = cell_state["exception"]
        if cell_exc is not None:
            return CellResult(
                cell_id=cell,
                outcome=(
                    CellOutcome.CALL_LIMIT
                    if cell_state["call_limit_hit"]
                    else CellOutcome.EXCEPTION
                ),
                stdout=stdout,
                stderr="",
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=None,
                exception=cell_exc,
            )

        return CellResult(
            cell_id=cell,
            outcome=CellOutcome.COMPLETED,
            stdout=stdout,
            stderr="",
            elapsed_s=elapsed_s,
            source_file=filename,
            memo=cell_state["memo"],
            exception=None,
        )
