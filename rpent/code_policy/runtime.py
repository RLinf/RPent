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
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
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


class _WorkerKillGuard:
    """Lexical guard preventing SIGKILL after session exit (PID-reuse safety)."""

    def __init__(self, pid: int | None) -> None:
        self._lock = threading.Lock()
        self._active = True
        self._pid = pid

    def kill(self) -> None:
        with self._lock:
            if self._active and self._pid is not None:
                with contextlib.suppress(OSError):
                    os.kill(self._pid, signal.SIGKILL)

    def detach(self) -> None:
        with self._lock:
            self._active = False


def _cancelled_exception() -> CellException:
    return CellException(type="InterruptedError", message="Python execution cancelled")


def _timeout_exception(timeout_s: float) -> CellException:
    return CellException(
        type="TimeoutError",
        message=f"Python cell exceeded {timeout_s:g} seconds",
    )


def _is_native_timeout(exc: Any) -> bool:
    inner = exc.exception() if hasattr(exc, "exception") else exc
    tb = exc.traceback() if hasattr(exc, "traceback") else None
    msg = str(inner)
    return (
        isinstance(inner, TimeoutError)
        and tb is not None
        and len(tb) == 0
        and (
            msg.startswith("feed time limit exceeded")
            or msg.startswith("turn time limit exceeded")
        )
    )


def _extract_memo(
    session: Any,
    *,
    cancelled: Callable[[], bool],
    deadline_exceeded: Callable[[], bool],
) -> tuple[dict[str, Any] | None, CellException | None]:
    import pydantic_monty as pm

    try:
        raw_memo = session.feed_run(_MEMO_EXTRACT_SOURCE)
        return validate_memo(raw_memo), None
    except (
        pm.MontyRuntimeError,
        pm.MontyConversionError,
        TypeError,
        ValueError,
    ) as exc:
        if cancelled() or deadline_exceeded() or _is_native_timeout(exc):
            raise
        inner = exc.exception() if hasattr(exc, "exception") else exc
        return (
            None,
            CellException(
                type=type(inner).__name__,
                message=str(inner)[:8000],
            ),
        )


@dataclass(frozen=True)
class _OutcomeState:
    """Single-layer terminal outcome produced by ``CellRunner._drive_session``."""

    outcome: CellOutcome
    memo: dict[str, Any] | None = None
    exception: CellException | None = None


def _cancelled_state() -> _OutcomeState:
    return _OutcomeState(
        outcome=CellOutcome.CANCELLED, exception=_cancelled_exception()
    )


def _timed_out_state(timeout_s: float) -> _OutcomeState:
    return _OutcomeState(
        outcome=CellOutcome.TIMED_OUT, exception=_timeout_exception(timeout_s)
    )


def _check_stop(
    cancelled: Callable[[], bool],
    deadline: float,
    timeout_s: float,
    deadline_exceeded: Callable[[], bool],
) -> _OutcomeState | None:
    if cancelled():
        return _cancelled_state()
    if deadline_exceeded() or time.monotonic() >= deadline:
        return _timed_out_state(timeout_s)
    return None


def _sleep_interruptible(
    seconds: float,
    *,
    deadline: float,
    timeout_s: float,
    cancelled: Callable[[], bool],
    deadline_exceeded: Callable[[], bool],
    stop_event: threading.Event,
    has_cancel_hook: bool,
) -> _OutcomeState | None:
    wake_at = time.monotonic() + seconds
    while True:
        stop = _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
        if stop is not None:
            return stop
        remaining = min(wake_at, deadline) - time.monotonic()
        if remaining <= 0:
            return _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
        stop_event.wait(remaining if has_cancel_hook else min(remaining, 0.05))


def _classify_runtime_exception(
    exc: Exception,
    *,
    cancelled: Callable[[], bool],
    deadline_exceeded: Callable[[], bool],
    timeout_s: float,
) -> _OutcomeState:
    import pydantic_monty as pm

    if cancelled():
        return _cancelled_state()
    if isinstance(exc, (pm.MontySyntaxError, pm.MontyRuntimeError)):
        if _is_native_timeout(exc) or deadline_exceeded():
            return _timed_out_state(timeout_s)
        inner = exc.exception() if hasattr(exc, "exception") else exc
        tb = exc.display("traceback") if hasattr(exc, "display") else str(exc)
        return _OutcomeState(
            outcome=CellOutcome.EXCEPTION,
            exception=CellException(
                type=type(inner).__name__,
                message=str(inner)[:8000],
                traceback=tb[-16000:],
            ),
        )
    if isinstance(exc, pm.MontyCrashedError):
        if getattr(exc, "timed_out", False) or deadline_exceeded():
            return _timed_out_state(timeout_s)
        return _OutcomeState(
            outcome=CellOutcome.EXCEPTION,
            exception=CellException(type="RuntimeError", message=str(exc)[:8000]),
        )
    if deadline_exceeded():
        return _timed_out_state(timeout_s)
    return _OutcomeState(
        outcome=CellOutcome.EXCEPTION,
        exception=CellException(type=type(exc).__name__, message=str(exc)[:8000]),
    )


def _make_result(
    *,
    cell_id: int,
    filename: str,
    started: float,
    state: _OutcomeState,
    stdout: str = "",
    stderr: str = "",
) -> CellResult:
    return CellResult(
        cell_id=cell_id,
        outcome=state.outcome,
        stdout=stdout,
        stderr=stderr,
        elapsed_s=time.monotonic() - started,
        source_file=filename,
        memo=state.memo,
        exception=state.exception,
    )


class CellRunner:
    """Run each Python cell in a fresh ``pydantic-monty`` sandboxed session."""

    def __init__(self, *, tools: list[str], workspace: Path) -> None:
        self._tools = sorted(set(tools))
        self._tools_set = frozenset(self._tools)
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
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
        dispatch: Callable[[str, dict[str, Any]], Any],
        deadline: float,
        deadline_exceeded: Callable[[], bool],
        max_calls: int,
        timeout_s: float,
        cancelled: Callable[[], bool],
        stop_event: threading.Event,
        has_cancel_hook: bool,
        stdout: _BoundedOutput,
        stderr: _BoundedOutput,
        calls_counter: list[int] | None = None,
        extract_memo: bool = True,
    ) -> _OutcomeState:
        import pydantic_monty as pm

        counter = calls_counter if calls_counter is not None else [0]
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
                and prog.function_name == "system.sleep"
            ):
                try:
                    secs = float(prog.args[0])
                except (IndexError, TypeError, ValueError, OverflowError) as exc:
                    prog = prog.resume({"exception": exc})
                    continue
                if not math.isfinite(secs) or secs < 0:
                    prog = prog.resume(
                        {"exception": ValueError("sleep length must be non-negative")}
                    )
                    continue
                stop = _sleep_interruptible(
                    secs,
                    deadline=deadline,
                    timeout_s=timeout_s,
                    cancelled=cancelled,
                    deadline_exceeded=deadline_exceeded,
                    stop_event=stop_event,
                    has_cancel_hook=has_cancel_hook,
                )
                if stop is not None:
                    return stop
                prog = prog.resume({"return_value": None})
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
                len(args) != 2
                or kwargs
                or not isinstance(args[0], str)
                or not isinstance(args[1], dict)
            ):
                prog = prog.resume(
                    {
                        "exception": TypeError(
                            "__rpent_call expects (tool_name, arguments_dict)"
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
            stop = _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
            if stop is not None:
                return stop
            if counter[0] >= max_calls:
                return _OutcomeState(
                    outcome=CellOutcome.CALL_LIMIT,
                    exception=CellException(
                        type="CellCallLimitError",
                        message="Primitive call budget exhausted for this cell",
                    ),
                )
            try:
                wire_args = json.loads(json.dumps(args[1], allow_nan=False))
            except (TypeError, ValueError, RecursionError) as exc:
                prog = prog.resume({"exception": exc})
                continue
            counter[0] += 1
            try:
                raw = dispatch(tool_name, wire_args)
            except CellCallLimitError as exc:
                return _OutcomeState(
                    outcome=CellOutcome.CALL_LIMIT,
                    exception=CellException(
                        type="CellCallLimitError",
                        message=str(exc)[:8000],
                    ),
                )
            except Exception as exc:
                stop = _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
                if stop is not None:
                    return stop
                prog = prog.resume(
                    {"exception": RuntimeError(f"{type(exc).__name__}: {exc}")}
                )
                continue
            if raw is TERMINATE_CELL:
                return _OutcomeState(outcome=CellOutcome.TERMINATED)
            stop = _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
            if stop is not None:
                return stop
            wire_result = json.loads(json.dumps(raw, default=str))
            prog = prog.resume({"return_value": wire_result})

        if not isinstance(prog, pm.MontyComplete):
            return _OutcomeState(
                outcome=CellOutcome.EXCEPTION,
                exception=CellException(
                    type="RuntimeError",
                    message=f"Unexpected sandbox state: {type(prog).__name__}",
                ),
            )
        stop = _check_stop(cancelled, deadline, timeout_s, deadline_exceeded)
        if stop is not None:
            return stop
        if not extract_memo:
            return _OutcomeState(outcome=CellOutcome.COMPLETED)
        validated_memo, memo_exc = _extract_memo(
            session,
            cancelled=cancelled,
            deadline_exceeded=deadline_exceeded,
        )
        if memo_exc is not None:
            return _OutcomeState(outcome=CellOutcome.EXCEPTION, exception=memo_exc)
        return _OutcomeState(outcome=CellOutcome.COMPLETED, memo=validated_memo)

    def execute(
        self,
        code: str,
        *,
        dispatch: Callable[[str, dict[str, Any]], Any],
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        max_calls: int,
        register_cancel: Callable[[Callable[[], None]], Callable[[], None]]
        | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> CellResult:
        """Execute a single cell in a fresh ``pydantic-monty`` session."""
        if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError("Python source must be a string no larger than 64 KiB")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("max_calls must be a positive int")

        started = time.monotonic()
        cancelled = is_cancelled if is_cancelled is not None else (lambda: False)
        if cancelled():
            return _make_result(
                cell_id=0, filename="", started=started, state=_cancelled_state()
            )
        return self._run_session(
            statements=(code,),
            source_text=lambda: code,
            write_source_before=True,
            dispatch=dispatch,
            memo=memo,
            timeout_s=timeout_s,
            max_calls=max_calls,
            started=started,
            deadline_exceeded=threading.Event(),
            stop_event=threading.Event(),
            cancel_requested=threading.Event(),
            is_cancelled=cancelled,
            register_cancel=register_cancel,
        )

    def start_stream(
        self,
        *,
        dispatch: Callable[[str, dict[str, Any]], Any],
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        max_calls: int,
    ) -> StreamingCell:
        """Start a lazy streaming cell that shares one ``pydantic-monty`` session."""
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("max_calls must be a positive int")
        return StreamingCell(
            self,
            dispatch=dispatch,
            memo=memo,
            timeout_s=timeout_s,
            max_calls=max_calls,
        )

    def _run_session(
        self,
        *,
        statements: Iterable[str],
        source_text: Callable[[], str],
        write_source_before: bool = False,
        dispatch: Callable[[str, dict[str, Any]], Any],
        memo: Mapping[str, Any] | None,
        timeout_s: float,
        max_calls: int,
        started: float,
        deadline_exceeded: threading.Event,
        stop_event: threading.Event,
        cancel_requested: threading.Event,
        is_cancelled: Callable[[], bool],
        register_cancel: Callable[[Callable[[], None]], Callable[[], None]]
        | None = None,
        on_guard: Callable[[_WorkerKillGuard | None], None] | None = None,
        on_wake: Callable[[], None] | None = None,
    ) -> CellResult:
        import pydantic_monty as pm

        with self._lock:
            self._cell += 1
            cell = self._cell
        filename = f"cell_{cell:06d}.py"
        if write_source_before:
            (self._workspace / filename).write_text(source_text(), encoding="utf-8")

        deadline = started + timeout_s
        stdout_output = _BoundedOutput()
        stderr_output = _BoundedOutput()
        state = _OutcomeState(outcome=CellOutcome.COMPLETED)
        calls_counter = [0]

        def _cancelled() -> bool:
            return is_cancelled() or cancel_requested.is_set()

        try:
            # * 8 headroom covers NameLookupSnapshot and bounded sleep suspensions
            # alongside max_calls so max_calls > 125 hits CALL_LIMIT first.
            limits = pm.ResourceLimits(
                max_memory=MAX_MEMORY_BYTES,
                max_feed_duration_secs=timeout_s,
                max_recursion_depth=MAX_RECURSION_DEPTH,
                max_total_sleep_secs=min(timeout_s, MAX_SLEEP_S),
                max_suspensions=max(1000, max_calls * 8),
            )
            with pm.Monty(min_processes=1, max_processes=1) as pool:
                with pool.checkout(
                    script_name=filename, limits=limits, type_check=False
                ) as session:
                    guard = _WorkerKillGuard(session.worker_pid)
                    if on_guard is not None:
                        on_guard(guard)

                    def _on_deadline() -> None:
                        deadline_exceeded.set()
                        stop_event.set()
                        guard.kill()
                        if on_wake is not None:
                            on_wake()

                    def _on_cancel() -> None:
                        cancel_requested.set()
                        stop_event.set()
                        guard.kill()
                        if on_wake is not None:
                            on_wake()

                    deadline_timer = threading.Timer(
                        max(0.0, deadline - time.monotonic()), _on_deadline
                    )
                    deadline_timer.daemon = True
                    unregister: Callable[[], None] | None = None
                    try:
                        if register_cancel is not None:
                            unregister = register_cancel(_on_cancel)
                        if _cancelled():
                            stop_event.set()
                            guard.kill()
                            state = _cancelled_state()
                        else:
                            deadline_timer.start()
                            session.feed_run(
                                _PRELUDE_SOURCE,
                                inputs={
                                    "__rpent_tools": self._tools,
                                    "memo": deepcopy(dict(memo or {})),
                                },
                                external_lookup={"__rpent_call": None},
                            )
                            for stmt in statements:
                                state = self._drive_session(
                                    session,
                                    stmt,
                                    dispatch=dispatch,
                                    deadline=deadline,
                                    deadline_exceeded=deadline_exceeded.is_set,
                                    max_calls=max_calls,
                                    timeout_s=timeout_s,
                                    cancelled=_cancelled,
                                    stop_event=stop_event,
                                    has_cancel_hook=(
                                        register_cancel is not None
                                        or on_guard is not None
                                    ),
                                    stdout=stdout_output,
                                    stderr=stderr_output,
                                    calls_counter=calls_counter,
                                    extract_memo=False,
                                )
                                if state.outcome is not CellOutcome.COMPLETED:
                                    break
                            if state.outcome is CellOutcome.COMPLETED:
                                stop = _check_stop(
                                    _cancelled,
                                    deadline,
                                    timeout_s,
                                    deadline_exceeded.is_set,
                                )
                                if stop is not None:
                                    state = stop
                                else:
                                    validated_memo, memo_exc = _extract_memo(
                                        session,
                                        cancelled=_cancelled,
                                        deadline_exceeded=deadline_exceeded.is_set,
                                    )
                                    state = (
                                        _OutcomeState(
                                            outcome=CellOutcome.EXCEPTION,
                                            exception=memo_exc,
                                        )
                                        if memo_exc is not None
                                        else _OutcomeState(
                                            outcome=CellOutcome.COMPLETED,
                                            memo=validated_memo,
                                        )
                                    )
                    finally:
                        deadline_timer.cancel()
                        try:
                            if unregister is not None:
                                unregister()
                        finally:
                            if on_guard is not None:
                                on_guard(None)
                            guard.detach()
        except Exception as exc:
            state = _classify_runtime_exception(
                exc,
                cancelled=_cancelled,
                deadline_exceeded=deadline_exceeded.is_set,
                timeout_s=timeout_s,
            )

        if not write_source_before:
            full_code = source_text()
            if full_code:
                (self._workspace / filename).write_text(full_code, encoding="utf-8")
        return _make_result(
            cell_id=cell,
            filename=filename,
            started=started,
            state=state,
            stdout=stdout_output.getvalue(),
            stderr=stderr_output.getvalue(),
        )


class StreamingCell:
    """Execute streamed statements sequentially inside one ``pydantic-monty`` session."""

    def __init__(
        self,
        runner: CellRunner,
        *,
        dispatch: Callable[[str, dict[str, Any]], Any],
        memo: Mapping[str, Any] | None,
        timeout_s: float,
        max_calls: int,
    ) -> None:
        self._runner = runner
        self._dispatch = dispatch
        self._memo_in = deepcopy(dict(memo or {}))
        self._timeout_s = float(timeout_s)
        self._max_calls = int(max_calls)
        self._condition = threading.Condition()
        self._queue: deque[str] = deque()
        self._eof = False
        self._aborted = False
        self._full_code = ""
        self._streamed_count = 0
        self._result: CellResult | None = None
        self._worker: threading.Thread | None = None
        self._guard: _WorkerKillGuard | None = None
        self._worker_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cancel_requested = threading.Event()
        self._deadline_exceeded = threading.Event()
        self._external_cancelled: Callable[[], bool] = lambda: False

    @property
    def started(self) -> bool:
        """Return whether at least one statement started execution."""
        with self._condition:
            return self._worker is not None

    @property
    def streamed_statements(self) -> int:
        """Return the number of statement batches pushed before ``finish``."""
        with self._condition:
            return self._streamed_count

    def push_statement(self, source: str) -> None:
        """Enqueue a complete Python statement batch to execute immediately."""
        if not source or not source.strip():
            return
        with self._condition:
            if self._eof or self._aborted:
                return
            self._streamed_count += 1
            self._queue.append(source)
            self._ensure_worker()
            self._condition.notify_all()

    def attach_cancel_hook(
        self,
        register_cancel: Callable[[Callable[[], None]], Callable[[], None]] | None,
        is_cancelled: Callable[[], bool] | None,
    ) -> Callable[[], None]:
        """Bind a tool-operation cancel callback while ``finish`` joins."""
        unreg = (
            register_cancel(self._kill_active) if register_cancel is not None else None
        )
        if is_cancelled is not None:
            if is_cancelled():
                self._kill_active()
            prev = self._external_cancelled
            self._external_cancelled = lambda: prev() or is_cancelled()
        return lambda: unreg() if unreg is not None else None

    def finish(
        self,
        full_code: str,
        *,
        trailing_statements: Sequence[str] = (),
    ) -> CellResult:
        """Flush trailing statements, join the worker, and return the cell result."""
        if (
            not isinstance(full_code, str)
            or len(full_code.encode("utf-8")) > MAX_SOURCE_BYTES
        ):
            self.abort()
            raise ValueError("Python source must be a string no larger than 64 KiB")
        with self._condition:
            for stmt in trailing_statements:
                if stmt and stmt.strip():
                    self._queue.append(stmt)
            self._eof = True
            self._full_code = full_code
            self._ensure_worker()
            worker = self._worker
            self._condition.notify_all()
        if worker is None:
            raise RuntimeError("StreamingCell worker failed to start")
        worker.join()
        if self._result is None:
            raise RuntimeError("StreamingCell exited without producing a result")
        return self._result

    def request_abort(self) -> None:
        """Signal cancellation to any queued or active statement without joining."""
        with self._condition:
            self._aborted = True
            self._eof = True
            self._queue.clear()
            self._condition.notify_all()
        self._kill_active()

    def join(self) -> None:
        """Wait for the streaming worker thread to exit, if it was started."""
        with self._condition:
            worker = self._worker
        if worker is not None:
            worker.join()

    def abort(self) -> None:
        """Cancel any queued or active statement and join the worker thread."""
        self.request_abort()
        self.join()

    # -- worker internals ---------------------------------------------------

    def _ensure_worker(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._run, name="monty-stream", daemon=True
            )
            self._worker.start()

    def _run(self) -> None:
        started = time.monotonic()
        try:
            self._run_inner(started)
        except Exception as exc:
            self._result = _make_result(
                cell_id=0,
                filename="",
                started=started,
                state=_OutcomeState(
                    outcome=CellOutcome.EXCEPTION,
                    exception=CellException(
                        type=type(exc).__name__,
                        message=str(exc),
                        traceback=traceback.format_exc(),
                    ),
                    memo=self._memo_in,
                ),
            )

    def _run_inner(self, started: float) -> None:
        first = self._next_statement()
        if first is None:
            if self._aborted or self._is_cancelled():
                self._result = _make_result(
                    cell_id=0, filename="", started=started, state=_cancelled_state()
                )
                return
            with self._runner._lock:
                self._runner._cell += 1
                cell = self._runner._cell
            filename = f"cell_{cell:06d}.py"
            (self._runner._workspace / filename).write_text(
                self._full_code, encoding="utf-8"
            )
            self._result = _make_result(
                cell_id=cell,
                filename=filename,
                started=started,
                state=_OutcomeState(outcome=CellOutcome.COMPLETED, memo=self._memo_in),
            )
            return

        if self._is_cancelled():
            self._result = _make_result(
                cell_id=0, filename="", started=started, state=_cancelled_state()
            )
            return

        def _iter_statements() -> Iterable[str]:
            current: str | None = first
            while current is not None:
                yield current
                current = self._next_statement()

        def _set_guard(guard: _WorkerKillGuard | None) -> None:
            with self._worker_lock:
                self._guard = guard

        self._result = self._runner._run_session(
            statements=_iter_statements(),
            source_text=lambda: self._full_code,
            dispatch=self._dispatch,
            memo=self._memo_in,
            timeout_s=self._timeout_s,
            max_calls=self._max_calls,
            started=started,
            deadline_exceeded=self._deadline_exceeded,
            stop_event=self._stop_event,
            cancel_requested=self._cancel_requested,
            is_cancelled=self._is_cancelled,
            on_guard=_set_guard,
            on_wake=self._notify_condition,
        )

    def _notify_condition(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def _next_statement(self) -> str | None:
        with self._condition:
            while (
                not self._queue
                and not self._eof
                and not self._aborted
                and not self._deadline_exceeded.is_set()
                and not self._is_cancelled()
            ):
                self._condition.wait()
            if (
                self._aborted
                or self._deadline_exceeded.is_set()
                or self._is_cancelled()
                or (not self._queue and self._eof)
            ):
                return None
            return self._queue.popleft()

    def _is_cancelled(self) -> bool:
        return self._external_cancelled() or self._cancel_requested.is_set()

    def _kill_active(self) -> None:
        self._cancel_requested.set()
        self._stop_event.set()
        with self._worker_lock:
            guard = self._guard
        if guard is not None:
            guard.kill()
        self._notify_condition()
