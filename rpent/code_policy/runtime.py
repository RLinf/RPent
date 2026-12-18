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

"""One-shot sandboxed Python cell runner backed by ``pydantic-monty``."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

MAX_SOURCE_BYTES = 64 * 1024
MAX_MEMO_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 24 * 1024
MAX_MEMORY_BYTES = 64 * 1024 * 1024
MAX_RECURSION_DEPTH = 200
MAX_SLEEP_S = 10.0
CLOSE_WAIT_TIMEOUT_S = 5.0
_CLOSE_WAIT_TIMEOUT_S = CLOSE_WAIT_TIMEOUT_S

TERMINATE_CELL: Any = object()

_PRELUDE_SOURCE = """
def _init_robo(names):
    class _Robo:
        pass
    r = _Robo()
    for n in names:
        def _make(tool_name):
            def _call(**kwargs):
                return __rpent_call(tool_name, kwargs)
            return _call
        setattr(r, n, _make(n))
    return r
robo = _init_robo(__rpent_tools)
"""

_MEMO_EXTRACT_SOURCE = """
import json as __rpent_json
if not isinstance(memo, dict):
    raise TypeError("memo must be a dict with string keys")
for __rpent_k in memo:
    if not isinstance(__rpent_k, str):
        raise TypeError("memo must be a dict with string keys")
__rpent_json.dumps(memo, allow_nan=False)
memo
"""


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


class CellOutput:
    """Thread-safe bounded text buffer for cell ``print`` output."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._parts: list[str] = []
        self._remaining = MAX_OUTPUT_BYTES
        self._truncated = False

    def write(self, text: str) -> int:
        encoded = text.encode("utf-8", errors="replace")
        with self._lock:
            if len(encoded) > self._remaining:
                self._truncated = True
            if self._remaining:
                self._parts.append(
                    encoded[: self._remaining].decode("utf-8", errors="ignore")
                )
                self._remaining -= min(self._remaining, len(encoded))
        return len(text)

    def getvalue(self) -> str:
        with self._lock:
            return "".join(self._parts) + (
                "\n[output truncated]" if self._truncated else ""
            )


def json_value(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-serializable primitives lazily."""
    if type(value).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    raise TypeError(f"Tool arguments cannot serialize {type(value).__name__}")


def validate_memo(value: Any) -> dict[str, Any]:
    """Validate and normalize a JSON-serializable memo dictionary."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise TypeError("memo must be a dict with string keys")
    try:
        encoded = json.dumps(value, allow_nan=False, default=json_value).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("memo exceeds maximum nesting depth") from exc
    if len(encoded) > MAX_MEMO_BYTES:
        raise ValueError(f"memo exceeds the {MAX_MEMO_BYTES} byte limit")
    return json.loads(encoded)


def _kill_pid(pid: int | None) -> None:
    if pid is not None:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


class CellCancelHandle:
    """Thread-safe cancellation handle bound to at most one Monty worker process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pid: int | None = None
        self._cancelled = False
        self._reason: CancelReason | None = None
        self._message: str | None = None

    def attach_pid(self, pid: int) -> None:
        """Bind a worker PID, killing it immediately if already cancelled."""
        with self._lock:
            self._pid = pid
            kill_now = self._cancelled
        if kill_now:
            _kill_pid(pid)

    def cancel(
        self,
        message: str = "Python execution cancelled",
        *,
        reason: CancelReason = CancelReason.EXTERNAL,
    ) -> bool:
        """Cancel the cell once, killing its Monty worker if attached."""
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._reason = reason
            self._message = message
            self._event.set()
            pid = self._pid
        _kill_pid(pid)
        return True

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
    """Run each Python cell in a fresh ``pydantic-monty`` sandboxed session."""

    def __init__(
        self,
        *,
        tools: list[str],
        dispatch: Callable[[str, dict[str, Any]], Any],
        workspace: Path,
        on_timeout: Callable[[CellCancelHandle], None] | None = None,
    ) -> None:
        self._tools = sorted(set(tools))
        self._tools_set = frozenset(self._tools)
        self._dispatch = dispatch
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._on_timeout = on_timeout
        self._cell = 0
        self._lock = threading.Lock()
        self._pool: Any = None

    @property
    def cell(self) -> int:
        """Return the latest cell number used for source and diagnostic artifacts."""
        with self._lock:
            return self._cell

    def _ensure_pool(self) -> Any:
        if sys.version_info < (3, 11):
            raise RuntimeError("--policy-mode code requires Python 3.11 or newer")
        import pydantic_monty as pm

        with self._lock:
            if self._pool is None:
                self._pool = pm.Monty(min_processes=1, max_processes=2)
                self._pool.__enter__()
            return self._pool

    def close(self) -> None:
        """Shut down the underlying ``pydantic-monty`` worker pool."""
        with self._lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.__exit__(None, None, None)

    def execute(
        self,
        code: str,
        *,
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        cancel_handle: CellCancelHandle | None = None,
    ) -> CellResult:
        """Execute a single cell in a fresh ``pydantic-monty`` session."""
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

        import pydantic_monty as pm

        pool = self._ensure_pool()
        output = CellOutput()
        done_lock = threading.Lock()
        finished = False

        def _handle_timeout() -> None:
            with done_lock:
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
        timer.start()

        terminated = False
        call_limit_hit = False
        cell_exc: CellException | None = None
        validated_memo: dict[str, Any] | None = None
        memo_error: str | None = None

        try:
            limits = pm.ResourceLimits(
                max_memory=MAX_MEMORY_BYTES,
                max_feed_duration_secs=timeout_s,
                max_recursion_depth=MAX_RECURSION_DEPTH,
                max_total_sleep_secs=min(timeout_s, MAX_SLEEP_S),
            )
            with pool.checkout(
                script_name=filename,
                limits=limits,
                type_check=False,
            ) as session:
                handle.attach_pid(session.worker_pid)
                session.feed_run(
                    _PRELUDE_SOURCE,
                    inputs={
                        "__rpent_tools": self._tools,
                        "memo": deepcopy(dict(memo or {})),
                    },
                    external_lookup={"__rpent_call": None},
                )
                prog = session.feed_start(
                    code,
                    external_lookup={"__rpent_call": None},
                    print_callback=lambda _stream, text: output.write(text),
                )
                while isinstance(prog, (pm.FunctionSnapshot, pm.NameLookupSnapshot)):
                    if isinstance(prog, pm.NameLookupSnapshot):
                        prog = prog.resume()
                        continue
                    if (
                        getattr(prog, "is_os_function", False)
                        or prog.function_name != "__rpent_call"
                    ):
                        if prog.function_name == "import":
                            mod_name = prog.args[0] if prog.args else "unknown"
                            prog = prog.resume(
                                {
                                    "exception": ModuleNotFoundError(
                                        f"No module named {mod_name!r}"
                                    )
                                }
                            )
                        else:
                            prog = prog.resume(
                                {
                                    "exception": PermissionError(
                                        f"{prog.function_name} is disabled in the sandbox"
                                    )
                                }
                            )
                        continue
                    tool_name = prog.args[0]
                    if (
                        not isinstance(tool_name, str)
                        or tool_name not in self._tools_set
                    ):
                        prog = prog.resume(
                            {
                                "exception": AttributeError(
                                    f"Unknown robot tool: {tool_name}"
                                )
                            }
                        )
                        continue
                    tool_kwargs = prog.args[1]
                    if handle.cancelled:
                        break
                    try:
                        wire_args = json.loads(
                            json.dumps(tool_kwargs, allow_nan=False, default=json_value)
                        )
                    except (TypeError, ValueError) as exc:
                        prog = prog.resume({"exception": exc})
                        continue
                    try:
                        raw = self._dispatch(tool_name, wire_args)
                    except CellCallLimitError as exc:
                        call_limit_hit = True
                        cell_exc = CellException(
                            type="CellCallLimitError",
                            message=str(exc)[:8000],
                            traceback="",
                        )
                        break
                    except Exception as exc:
                        prog = prog.resume(
                            {"exception": RuntimeError(f"{type(exc).__name__}: {exc}")}
                        )
                        continue
                    if raw is TERMINATE_CELL:
                        terminated = True
                        with contextlib.suppress(pm.MontyRuntimeError):
                            prog = prog.resume({"exception": SystemExit(0)})
                        break
                    if handle.cancelled:
                        break
                    wire_result = json.loads(json.dumps(raw, default=str))
                    prog = prog.resume({"return_value": wire_result})

                if (
                    cell_exc is None
                    and not call_limit_hit
                    and not handle.cancelled
                    and (terminated or isinstance(prog, pm.MontyComplete))
                ):
                    try:
                        raw_memo = session.feed_run(_MEMO_EXTRACT_SOURCE)
                        validated_memo = validate_memo(raw_memo)
                    except pm.MontyError as exc:
                        inner = exc.exception() if hasattr(exc, "exception") else exc
                        if terminated:
                            memo_error = f"{type(inner).__name__}: {inner}"
                        else:
                            cell_exc = CellException(
                                type=type(inner).__name__,
                                message=str(inner)[:8000],
                                traceback="",
                            )
                    except (TypeError, ValueError) as exc:
                        if terminated:
                            memo_error = f"{type(exc).__name__}: {exc}"
                        else:
                            cell_exc = CellException(
                                type=type(exc).__name__,
                                message=str(exc)[:8000],
                                traceback="",
                            )
        except (pm.MontySyntaxError, pm.MontyRuntimeError) as exc:
            inner = exc.exception() if hasattr(exc, "exception") else exc
            if isinstance(inner, TimeoutError):
                handle.cancel(
                    f"Python cell exceeded {timeout_s:g} seconds",
                    reason=CancelReason.TIMEOUT,
                )
            else:
                tb = exc.display("traceback") if hasattr(exc, "display") else str(exc)
                cell_exc = CellException(
                    type=type(inner).__name__,
                    message=str(inner)[:8000],
                    traceback=tb[-16000:],
                )
        except pm.MontyCrashedError as exc:
            if not handle.cancelled:
                cell_exc = CellException(
                    type="RuntimeError",
                    message=str(exc)[:8000],
                    traceback="",
                )
        except Exception as exc:
            if not handle.cancelled:
                cell_exc = CellException(
                    type=type(exc).__name__,
                    message=str(exc)[:8000],
                    traceback="",
                )
        finally:
            with done_lock:
                finished = True
            timer.cancel()
            timer.join(timeout=CLOSE_WAIT_TIMEOUT_S)

        elapsed_s = time.monotonic() - started
        stdout = output.getvalue()
        cancelled, reason, cancel_msg = handle.status()

        if terminated and not cancelled:
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TERMINATED,
                stdout=stdout,
                stderr="",
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=validated_memo,
                memo_error=memo_error,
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

        if cell_exc is not None:
            return CellResult(
                cell_id=cell,
                outcome=(
                    CellOutcome.CALL_LIMIT if call_limit_hit else CellOutcome.EXCEPTION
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
            memo=validated_memo,
            exception=None,
        )
