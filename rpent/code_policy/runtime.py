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

"""Persistent Python workers with bounded JSON messages and host tool dispatch."""

from __future__ import annotations

import contextlib
import enum
import inspect
import math
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rpent.code_policy.sandbox import worker_command
from rpent.code_policy.worker import encode_message, read_message
from rpent.utils.logging import get_logger

logger = get_logger("code_policy.runtime")

MAX_SOURCE_BYTES = 64 * 1024
MAX_STARTUP_DIAGNOSTIC_BYTES = 4096
_CLOSE_WAIT_TIMEOUT_S = 5.0


def _accepts_timeout_s(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (
            param.name == "timeout_s"
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        or param.kind is inspect.Parameter.VAR_KEYWORD
        for param in params
    )


class _State(enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    # Interrupted while a cell runs; becomes STOPPED once ``execute`` drains it.
    STOPPING = "stopping"
    # Interrupted and drained; ``resume`` starts a fresh namespace.
    STOPPED = "stopped"
    CLOSED = "closed"


class CodeSession:
    """Own a Python namespace in a separate, cancellable process.

    Dispatch runs synchronously in ``execute``'s caller. Every interruption kills
    Python and calls ``on_interrupt`` once outside the session lock; the callback
    may wait for host operations to drain. ``execute`` returns only after the
    in-flight dispatch finishes. Killing Python does not stop a physical robot.
    Dispatch returns None to end the cell and reap the worker after task finish.
    """

    def __init__(
        self,
        *,
        tools: list[str],
        dispatch: Callable[[str, dict[str, Any]], dict[str, Any] | None],
        workspace: Path,
        on_interrupt: Callable[..., Any] | None = None,
    ) -> None:
        self._tools = frozenset(tools)
        self._dispatch = dispatch
        self._workspace = Path(workspace).resolve()
        self._on_interrupt = on_interrupt
        self._condition = threading.Condition()
        self._state = _State.IDLE
        self._process: subprocess.Popen[bytes] | None = None
        self._interruption: str | None = None
        self._timed_out = False
        self._cell = 0
        self._namespace_epoch = 0
        self._namespace_vars: tuple[str, ...] = ()
        self._draining = False
        self._drain_thread: int | None = None
        self._drain_error: BaseException | None = None
        self._cancel_epoch = 0
        self._worker_unreaped = False

    @property
    def worker_unreaped(self) -> bool:
        """Return whether a bounded interrupt drain failed to complete in time."""
        with self._condition:
            return self._worker_unreaped

    @property
    def cell(self) -> int:
        """Return the current cell number used by source and result artifacts."""
        with self._condition:
            return self._cell

    @property
    def namespace_epoch(self) -> int:
        """Return the monotonic namespace epoch, incremented on worker restarts."""
        with self._condition:
            return self._namespace_epoch

    @property
    def namespace_vars(self) -> tuple[str, ...]:
        """Return sorted user-defined variable names in the active namespace."""
        with self._condition:
            return self._namespace_vars

    def _start(self, diagnostics_path: Path) -> tuple[subprocess.Popen[bytes], int]:
        # Called under the state lock so cancel cannot miss a newly started worker.
        scratch = self._workspace / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        command, environment = worker_command(scratch)
        with diagnostics_path.open("ab") as diagnostics:
            offset = diagnostics.tell()
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=diagnostics,
                cwd=scratch,
                env=environment,
            )
        self._process = process
        return process, offset

    def _interrupt(
        self,
        reason: str,
        *,
        timeout: bool = False,
        cell: int | None = None,
        raise_error: bool = False,
        drain_timeout_s: float | None = None,
    ) -> bool:
        deadline = (
            None if drain_timeout_s is None else time.monotonic() + drain_timeout_s
        )
        with self._condition:
            if timeout and (self._state is not _State.RUNNING or cell != self._cell):
                return True
            if self._state is not _State.RUNNING:
                if self._state is not _State.CLOSED and not timeout:
                    self._cancel_epoch += 1
            if self._state is _State.RUNNING:
                self._state = _State.STOPPING
                self._cancel_epoch += 1
            elif self._state is _State.IDLE:
                self._state = _State.STOPPED
                if self._process is not None:
                    self._namespace_epoch += 1
                    self._namespace_vars = ()
            else:
                if not timeout and self._drain_thread != threading.get_ident():
                    if self._draining and self._worker_unreaped:
                        return False
                    drained = self._condition.wait_for(
                        lambda: not self._draining, timeout=drain_timeout_s
                    )
                    if not drained:
                        self._worker_unreaped = True
                        return False
                    if raise_error and self._drain_error is not None:
                        raise self._drain_error
                    if self._worker_unreaped:
                        return False
                return True
            self._interruption = reason
            self._timed_out = timeout
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
            if self._on_interrupt is None:
                return True
            self._draining = True
            self._drain_thread = threading.get_ident()
            self._drain_error = None
            on_interrupt = self._on_interrupt

        drain_err: BaseException | None = None
        drain_ok = True
        accepts_timeout = drain_timeout_s is not None and _accepts_timeout_s(
            on_interrupt
        )
        try:
            if accepts_timeout:
                drain_result = on_interrupt(timeout_s=drain_timeout_s)
            else:
                drain_result = on_interrupt()
            if drain_result is False or (
                drain_result is None
                and not accepts_timeout
                and deadline is not None
                and time.monotonic() > deadline
            ):
                drain_ok = False
        except BaseException as exc:
            drain_err = exc
            if raise_error:
                raise
        finally:
            with self._condition:
                self._drain_error = drain_err
                self._draining = False
                self._drain_thread = None
                if not drain_ok:
                    self._worker_unreaped = True
                self._condition.notify_all()
        return drain_ok

    def _raise_if_interrupted(self) -> None:
        with self._condition:
            if self._state is not _State.RUNNING:
                raise RuntimeError(self._interruption)

    def execute(self, code: str, *, timeout_s: float) -> dict[str, Any]:
        """Execute a cell, retaining variables until cancellation or closure.

        Args:
            code: Python source, limited to 64 KiB of UTF-8.
            timeout_s: Positive wall-clock budget including host tool calls.

        Returns:
            Captured output, exception details and elapsed time.
        """
        if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError("Python source must be a string no larger than 64 KiB")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        started = time.monotonic()
        diagnostics_path = self._workspace / "worker.stderr.log"
        with self._condition:
            if self._state is not _State.IDLE:
                raise RuntimeError(
                    {
                        _State.CLOSED: "Code session is closed",
                        _State.STOPPED: "Code session was interrupted; resume it first",
                    }.get(self._state, "A Python cell is already running")
                )
            process = self._process
            startup_offset = None
            if process is None:
                process, startup_offset = self._start(diagnostics_path)
            epoch = self._namespace_epoch
            self._state = _State.RUNNING
            self._cell += 1
            cell = self._cell
        filename = f"cell_{cell:06d}.py"
        timer = threading.Timer(
            timeout_s,
            self._interrupt,
            args=(f"Python cell exceeded {timeout_s:g} seconds",),
            kwargs={
                "timeout": True,
                "cell": cell,
                "drain_timeout_s": _CLOSE_WAIT_TIMEOUT_S,
            },
        )
        timer.daemon = True
        timer.start()
        result: dict[str, Any] = {"stdout": "", "stderr": "", "exception": None}
        finished = False
        try:
            (self._workspace / filename).write_text(code, encoding="utf-8")
            assert process.stdin is not None and process.stdout is not None
            if startup_offset is not None:
                try:
                    ready = read_message(process.stdout)
                except EOFError as exc:
                    message = (
                        "Python worker sandbox failed to start. See worker.stderr.log."
                    )
                    with diagnostics_path.open("rb") as diagnostics:
                        diagnostics.seek(startup_offset)
                        detail = diagnostics.read(MAX_STARTUP_DIAGNOSTIC_BYTES)
                    if detail.strip():
                        message += (
                            "\n" + detail.decode("utf-8", errors="replace").strip()
                        )
                    raise RuntimeError(message) from exc
                if ready.get("kind") != "ready":
                    raise ValueError("Expected Python worker startup confirmation")
            process.stdin.write(
                encode_message(
                    {
                        "kind": "execute",
                        "code": code,
                        "filename": filename,
                        "tools": sorted(self._tools),
                    }
                )
            )
            process.stdin.flush()
            while True:
                message = read_message(process.stdout)
                self._raise_if_interrupted()
                if message.get("kind") == "result":
                    result.update(message["result"])
                    break
                if message.get("kind") != "call":
                    raise ValueError("Unexpected Python worker message")
                response = self._call(message)
                if response is None:
                    finished = True
                    result.update(stdout=message["stdout"], stderr=message["stderr"])
                    break
                process.stdin.write(response)
                process.stdin.flush()
        except Exception as exc:
            self._interrupt(
                "Python worker failed; namespace was discarded",
                drain_timeout_s=_CLOSE_WAIT_TIMEOUT_S,
            )
            result["exception"] = {
                "type": type(exc).__name__,
                "message": str(exc)[:8000],
                "traceback": "",
            }
        except BaseException:
            self._interrupt(
                "Python worker failed; namespace was discarded",
                drain_timeout_s=_CLOSE_WAIT_TIMEOUT_S,
            )
            raise
        finally:
            timer.cancel()
            timer.join(timeout=_CLOSE_WAIT_TIMEOUT_S)
            if timer.is_alive():
                with self._condition:
                    if self._state is _State.RUNNING and self._cell == cell:
                        self._state = _State.STOPPING
                        self._cancel_epoch += 1
                        self._interruption = (
                            "Python execution cancelled; namespace was discarded"
                        )
                        self._timed_out = True
                    self._worker_unreaped = True
                    self._condition.notify_all()
                with contextlib.suppress(OSError):
                    process.kill()
            if finished:
                with contextlib.suppress(OSError):
                    process.kill()
                if not self._reap(process, timeout_s=1.0):
                    with self._condition:
                        self._worker_unreaped = True
                    self._force_kill_process(process)
            with self._condition:
                interrupted = self._state in (_State.STOPPING, _State.CLOSED)
                interruption, timed_out = self._interruption, self._timed_out
                if not interrupted:
                    self._state = _State.IDLE
                    if finished:
                        self._namespace_epoch += 1
                        self._namespace_vars = ()
                        epoch = self._namespace_epoch
                    elif isinstance(result.get("namespace_vars"), list):
                        self._namespace_vars = tuple(
                            sorted(
                                str(n)
                                for n in result["namespace_vars"]
                                if isinstance(n, str)
                            )
                        )
                    self._condition.notify_all()
            if interrupted:
                interruption_msg = (
                    interruption
                    or "Python execution cancelled; namespace was discarded"
                )
                if timed_out or interruption_msg.startswith(
                    "Python execution cancelled"
                ):
                    result["exception"] = {
                        "type": "TimeoutError" if timed_out else "InterruptedError",
                        "message": interruption_msg,
                        "traceback": "",
                    }
                if not finished:
                    if not self._reap(process, timeout_s=1.0):
                        with self._condition:
                            self._worker_unreaped = True
                        self._force_kill_process(process)
                with self._condition:
                    if self._state is not _State.CLOSED:
                        self._state = _State.STOPPED
                    self._namespace_epoch += 1
                    self._namespace_vars = ()
                    epoch = self._namespace_epoch
                    self._condition.notify_all()
            with self._condition:
                current_vars = self._namespace_vars
            result.update(
                interrupted=interrupted,
                timed_out=interrupted and timed_out,
                namespace_reset=interrupted,
                namespace_epoch=epoch,
                namespace_vars=list(current_vars),
                cell=cell,
                source_file=filename,
                elapsed_s=time.monotonic() - started,
            )
        return result

    def _call(self, message: dict[str, Any]) -> bytes | None:
        name, arguments = message.get("name"), message.get("arguments")
        if name not in self._tools:
            raise ValueError(f"Unregistered Python tool: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Python tool arguments must be an object")
        try:
            result = self._dispatch(name, arguments)
            response = (
                encode_message({"kind": "return", "data": result}, default=str)
                if result is not None
                else None
            )
        except Exception as exc:
            response = encode_message(
                {"kind": "return", "error": f"{type(exc).__name__}: {exc}"}
            )
        self._raise_if_interrupted()
        return response

    def cancel(self, *, drain_timeout_s: float | None = None) -> bool:
        """Kill Python, invalidating the persistent namespace."""
        return self._interrupt(
            "Python execution cancelled; namespace was discarded",
            raise_error=True,
            drain_timeout_s=drain_timeout_s,
        )

    def _reap(
        self, process: subprocess.Popen[bytes], timeout_s: float | None = None
    ) -> bool:
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    # A killed worker may leave buffered stdin bytes unwritten.
                    pass
        with self._condition:
            if self._process is process:
                self._process = None
        return True

    def _force_kill_process(self, process: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            process.wait(timeout=1.0)
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        with self._condition:
            if self._process is process:
                self._process = None

    def resume(self, timeout_s: float | None = None) -> bool:
        """Start a fresh namespace after a drained interruption."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._condition:
            if self._state is _State.CLOSED and timeout_s is None:
                raise RuntimeError("Cannot resume a closed or active code session")
            if self._worker_unreaped:
                return False
            if timeout_s is not None:
                drained = self._condition.wait_for(
                    lambda: (
                        not self._draining
                        and self._state not in (_State.RUNNING, _State.STOPPING)
                    ),
                    timeout=timeout_s,
                )
                if not drained:
                    return False
                if self._state is _State.CLOSED:
                    return False
            if self._worker_unreaped:
                return False
            if self._draining or self._state in (
                _State.RUNNING,
                _State.STOPPING,
                _State.CLOSED,
            ):
                raise RuntimeError("Cannot resume a closed or active code session")
            if self._drain_error is not None:
                raise self._drain_error
            epoch = self._cancel_epoch
            process = self._process if self._state is _State.STOPPED else None
        if process is not None:
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            if not self._reap(process, timeout_s=remaining):
                return False
        with self._condition:
            if self._drain_error is not None:
                raise self._drain_error
            if (
                self._state is _State.CLOSED
                or self._draining
                or self._worker_unreaped
                or self._state in (_State.RUNNING, _State.STOPPING)
                or self._cancel_epoch != epoch
            ):
                return False
            if self._state is _State.STOPPED:
                self._state = _State.IDLE
                self._interruption = None
                self._timed_out = False
            return self._state is _State.IDLE

    def close(self, *, timeout_s: float = _CLOSE_WAIT_TIMEOUT_S) -> None:
        """Stop and reap the Python process; this session cannot be reused."""
        deadline = time.monotonic() + timeout_s
        try:
            self._interrupt(
                "Python execution cancelled; namespace was discarded",
                raise_error=True,
                drain_timeout_s=timeout_s,
            )
        finally:
            remaining = max(0.0, deadline - time.monotonic())
            with self._condition:
                drained = self._condition.wait_for(
                    lambda: (
                        not self._draining
                        and self._state not in (_State.RUNNING, _State.STOPPING)
                    ),
                    timeout=remaining,
                )
                self._state = _State.CLOSED
                self._cancel_epoch += 1
                self._namespace_vars = ()
                process = self._process
                unreaped = self._worker_unreaped
            if process is not None:
                reap_timeout = max(0.0, deadline - time.monotonic())
                if (
                    drained
                    and not unreaped
                    and self._reap(process, timeout_s=reap_timeout)
                ):
                    return
                logger.warning(
                    "CodeSession.close() timed out after %.1fs waiting for "
                    "active execution to drain; forcibly killing worker",
                    timeout_s,
                )
                self._force_kill_process(process)
