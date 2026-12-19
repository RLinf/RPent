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

TERMINATE_CELL: Any = object()

_PRELUDE_SOURCE = """
def _init_robo(names):
    import json as __rpent_json

    def _snapshot_memo(
        _isinstance=isinstance,
        _dict=dict,
        _str=str,
        _type=type,
        _type_error=TypeError,
        _json_dumps=__rpent_json.dumps,
        _memo_errors=(TypeError, ValueError, RecursionError, MemoryError),
    ):
        try:
            if not _isinstance(memo, _dict):
                raise _type_error("memo must be a dict with string keys")
            for __rpent_k in memo:
                if not _isinstance(__rpent_k, _str):
                    raise _type_error("memo must be a dict with string keys")
            return (True, _json_dumps(memo, allow_nan=False))
        except _memo_errors as __exc:
            return (False, f"{_type(__exc).__name__}: {__exc}")

    class _Robo:
        pass
    r = _Robo()
    for n in names:
        def _make(tool_name):
            def _call(**kwargs):
                return __rpent_call(tool_name, kwargs, _snapshot_memo())
            return _call
        setattr(r, n, _make(n))
    return r
robo = _init_robo(__rpent_tools)
"""

# Run json.dumps inside Monty because Monty stringifies functions and cyclic
# containers across the feed_run return boundary; host validate_memo() remains
# authoritative for dict shape, string keys, and byte limits without relying on
# builtins like isinstance/dict/str that user code may shadow.
_MEMO_EXTRACT_SOURCE = """
import json as __rpent_json
__rpent_json.dumps(memo, allow_nan=False)
memo
"""


class CellCallLimitError(RuntimeError):
    """Raised by dispatch when a Python cell exhausts its primitive call budget."""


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


class _BoundedOutput:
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


def validate_memo(value: Any) -> dict[str, Any]:
    """Validate and normalize a JSON-serializable memo dictionary."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise TypeError("memo must be a dict with string keys")
    try:
        encoded = json.dumps(value, allow_nan=False).encode("utf-8")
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
        self._pid: int | None = None
        self._cancelled = False
        self._timed_out = False
        self._message: str | None = None

    def attach_pid(self, pid: int | None) -> None:
        """Bind a worker PID, killing it immediately if already cancelled."""
        if pid is None:
            return
        with self._lock:
            self._pid = pid
            kill_now = self._cancelled
        if kill_now:
            _kill_pid(pid)

    def detach_pid(self) -> None:
        """Unbind the current worker PID after a session exits."""
        with self._lock:
            self._pid = None

    def cancel(
        self,
        message: str = "Python execution cancelled",
        *,
        timed_out: bool = False,
    ) -> bool:
        """Cancel the cell once, killing its Monty worker if attached."""
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._timed_out = timed_out
            self._message = message
            pid = self._pid
        _kill_pid(pid)
        return True

    def status(self) -> tuple[bool, bool, str | None]:
        """Atomically return ``(cancelled, timed_out, message)``."""
        with self._lock:
            return self._cancelled, self._timed_out, self._message

    @property
    def cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        with self._lock:
            return self._cancelled

    @property
    def message(self) -> str | None:
        """Return the human-readable cancellation message, if cancelled."""
        with self._lock:
            return self._message

    @property
    def timed_out(self) -> bool:
        """Return whether cancellation was triggered by a cell timeout."""
        with self._lock:
            return self._timed_out


@contextlib.contextmanager
def _cell_timer(
    timeout_s: float,
    handle: CellCancelHandle,
    on_timeout: Callable[[CellCancelHandle], None] | None,
):
    done_lock = threading.Lock()
    finished = False

    def _on_fire() -> None:
        with done_lock:
            if finished:
                return
            did_cancel = handle.cancel(
                f"Python cell exceeded {timeout_s:g} seconds",
                timed_out=True,
            )
        if did_cancel and on_timeout is not None:
            on_timeout(handle)

    timer = threading.Timer(timeout_s, _on_fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        with done_lock:
            finished = True
        timer.cancel()
        timer.join(timeout=CLOSE_WAIT_TIMEOUT_S)


def _parse_memo_snapshot(args: Any) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if len(args) < 3:
            return None, "memo snapshot unavailable"
        snapshot = args[2]
        if (
            not isinstance(snapshot, (tuple, list))
            or len(snapshot) != 2
            or not isinstance(snapshot[0], bool)
            or not isinstance(snapshot[1], str)
        ):
            return None, "memo snapshot unavailable"
        ok, payload = snapshot
        if not ok:
            return None, payload
        return validate_memo(json.loads(payload)), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _extract_memo(
    session: Any,
) -> tuple[dict[str, Any] | None, CellException | None]:
    import pydantic_monty as pm

    try:
        raw_memo = session.feed_run(_MEMO_EXTRACT_SOURCE)
        return validate_memo(raw_memo), None
    except (pm.MontyError, TypeError, ValueError) as exc:
        inner = exc.exception() if hasattr(exc, "exception") else exc
        return (
            None,
            CellException(
                type=type(inner).__name__,
                message=str(inner)[:8000],
            ),
        )


@dataclass(frozen=True)
class _DriveOutcome:
    """Outcome returned by ``CellRunner._drive_session``."""

    terminated: bool = False
    call_limit_hit: bool = False
    exception: CellException | None = None
    completed: bool = False
    memo: dict[str, Any] | None = None
    memo_error: str | None = None


def _build_result(
    *,
    cell_id: int,
    filename: str,
    started: float,
    stdout: str,
    stderr: str = "",
    handle: CellCancelHandle,
    terminated: bool = False,
    call_limit_hit: bool = False,
    cell_exc: CellException | None = None,
    memo: dict[str, Any] | None = None,
    memo_error: str | None = None,
) -> CellResult:
    elapsed_s = time.monotonic() - started
    cancelled, timed_out, cancel_msg = handle.status()
    if terminated and not cancelled:
        return CellResult(
            cell_id=cell_id,
            outcome=CellOutcome.TERMINATED,
            stdout=stdout,
            stderr=stderr,
            elapsed_s=elapsed_s,
            source_file=filename,
            memo=memo,
            memo_error=memo_error,
        )
    if cancelled:
        return CellResult(
            cell_id=cell_id,
            outcome=CellOutcome.TIMED_OUT if timed_out else CellOutcome.CANCELLED,
            stdout=stdout,
            stderr=stderr,
            elapsed_s=elapsed_s,
            source_file=filename,
            exception=CellException(
                type="TimeoutError" if timed_out else "InterruptedError",
                message=cancel_msg or "Python execution cancelled",
            ),
        )
    if cell_exc is not None:
        return CellResult(
            cell_id=cell_id,
            outcome=(
                CellOutcome.CALL_LIMIT if call_limit_hit else CellOutcome.EXCEPTION
            ),
            stdout=stdout,
            stderr=stderr,
            elapsed_s=elapsed_s,
            source_file=filename,
            exception=cell_exc,
        )
    return CellResult(
        cell_id=cell_id,
        outcome=CellOutcome.COMPLETED,
        stdout=stdout,
        stderr=stderr,
        elapsed_s=elapsed_s,
        source_file=filename,
        memo=memo,
    )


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

    @property
    def cell(self) -> int:
        """Return the latest cell number used for source and diagnostic artifacts."""
        with self._lock:
            return self._cell

    def _drive_session(
        self,
        session: Any,
        code: str,
        *,
        handle: CellCancelHandle,
        stdout: _BoundedOutput,
        stderr: _BoundedOutput,
    ) -> _DriveOutcome:
        import pydantic_monty as pm

        prog = session.feed_start(
            code,
            external_lookup={"__rpent_call": None},
            print_callback=lambda stream, text: (
                stderr if stream == "stderr" else stdout
            ).write(text),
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
                    err: BaseException = ModuleNotFoundError(
                        f"No module named {mod_name!r}"
                    )
                else:
                    err = PermissionError(
                        f"{prog.function_name} is disabled in the sandbox"
                    )
                prog = prog.resume({"exception": err})
                continue
            try:
                args = prog.args
                kwargs = prog.kwargs
            except (TypeError, ValueError, RecursionError) as exc:
                prog = prog.resume({"exception": exc})
                continue
            if (
                len(args) not in (2, 3)
                or kwargs
                or not isinstance(args[0], str)
                or not isinstance(args[1], dict)
            ):
                prog = prog.resume(
                    {
                        "exception": TypeError(
                            "__rpent_call expects (tool_name, arguments_dict[, memo_snapshot])"
                        )
                    }
                )
                continue
            tool_name = args[0]
            if tool_name not in self._tools_set:
                prog = prog.resume(
                    {"exception": AttributeError(f"Unknown robot tool: {tool_name}")}
                )
                continue
            if handle.cancelled:
                return _DriveOutcome()
            try:
                wire_args = json.loads(json.dumps(args[1], allow_nan=False))
            except (TypeError, ValueError) as exc:
                prog = prog.resume({"exception": exc})
                continue
            try:
                raw = self._dispatch(tool_name, wire_args)
            except CellCallLimitError as exc:
                return _DriveOutcome(
                    call_limit_hit=True,
                    exception=CellException(
                        type="CellCallLimitError",
                        message=str(exc)[:8000],
                    ),
                )
            except Exception as exc:
                prog = prog.resume(
                    {"exception": RuntimeError(f"{type(exc).__name__}: {exc}")}
                )
                continue
            if raw is TERMINATE_CELL:
                memo, memo_error = _parse_memo_snapshot(args)
                return _DriveOutcome(
                    terminated=True,
                    memo=memo,
                    memo_error=memo_error,
                )
            if handle.cancelled:
                return _DriveOutcome()
            wire_result = json.loads(json.dumps(raw, default=str))
            prog = prog.resume({"return_value": wire_result})
        return _DriveOutcome(completed=isinstance(prog, pm.MontyComplete))

    def execute(
        self,
        code: str,
        *,
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        cancel_handle: CellCancelHandle | None = None,
    ) -> CellResult:
        """Execute a single cell in a fresh ``pydantic-monty`` session."""
        if sys.version_info < (3, 11):
            raise RuntimeError("--policy-mode code requires Python 3.11 or newer")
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
        if handle.cancelled:
            return _build_result(
                cell_id=cell,
                filename=filename,
                started=started,
                stdout="",
                handle=handle,
            )

        import pydantic_monty as pm

        stdout_output = _BoundedOutput()
        stderr_output = _BoundedOutput()
        terminated = call_limit_hit = False
        cell_exc: CellException | None = None
        validated_memo: dict[str, Any] | None = None
        memo_error: str | None = None

        with _cell_timer(timeout_s, handle, self._on_timeout):
            try:
                limits = pm.ResourceLimits(
                    max_memory=MAX_MEMORY_BYTES,
                    # Host _cell_timer is the single wall-clock authority for CellOutcome.TIMED_OUT.
                    max_feed_duration_secs=timeout_s + 1.0,
                    max_recursion_depth=MAX_RECURSION_DEPTH,
                    max_total_sleep_secs=min(timeout_s, MAX_SLEEP_S),
                )
                with pm.Monty(min_processes=1, max_processes=1) as pool:
                    with pool.checkout(
                        script_name=filename, limits=limits, type_check=False
                    ) as session:
                        handle.attach_pid(session.worker_pid)
                        try:
                            session.feed_run(
                                _PRELUDE_SOURCE,
                                inputs={
                                    "__rpent_tools": self._tools,
                                    "memo": deepcopy(dict(memo or {})),
                                },
                                external_lookup={"__rpent_call": None},
                            )
                            outcome = self._drive_session(
                                session,
                                code,
                                handle=handle,
                                stdout=stdout_output,
                                stderr=stderr_output,
                            )
                            terminated = outcome.terminated
                            call_limit_hit = outcome.call_limit_hit
                            cell_exc = outcome.exception
                            if outcome.terminated and not handle.cancelled:
                                validated_memo = outcome.memo
                                memo_error = outcome.memo_error
                            elif (
                                outcome.completed
                                and outcome.exception is None
                                and not outcome.call_limit_hit
                                and not handle.cancelled
                            ):
                                # Terminated cells use the prelude snapshot; completed cells use _MEMO_EXTRACT_SOURCE.
                                validated_memo, cell_exc = _extract_memo(session)
                        finally:
                            handle.detach_pid()
            except (pm.MontySyntaxError, pm.MontyRuntimeError) as exc:
                inner = exc.exception() if hasattr(exc, "exception") else exc
                if isinstance(inner, TimeoutError) and handle.timed_out:
                    handle.cancel(
                        f"Python cell exceeded {timeout_s:g} seconds",
                        timed_out=True,
                    )
                else:
                    tb = (
                        exc.display("traceback")
                        if hasattr(exc, "display")
                        else str(exc)
                    )
                    cell_exc = CellException(
                        type=type(inner).__name__,
                        message=str(inner)[:8000],
                        traceback=tb[-16000:],
                    )
            except pm.MontyCrashedError as exc:
                if not handle.cancelled:
                    cell_exc = CellException(
                        type="RuntimeError", message=str(exc)[:8000]
                    )
            except Exception as exc:
                if not handle.cancelled:
                    cell_exc = CellException(
                        type=type(exc).__name__, message=str(exc)[:8000]
                    )

        return _build_result(
            cell_id=cell,
            filename=filename,
            started=started,
            stdout=stdout_output.getvalue(),
            stderr=stderr_output.getvalue(),
            handle=handle,
            terminated=terminated,
            call_limit_hit=call_limit_hit,
            cell_exc=cell_exc,
            memo=validated_memo,
            memo_error=memo_error,
        )
