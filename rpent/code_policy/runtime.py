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

import enum
import math
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rpent.code_policy.sandbox import worker_command
from rpent.code_policy.worker import encode_message, read_message

MAX_SOURCE_BYTES = 64 * 1024
MAX_STARTUP_DIAGNOSTIC_BYTES = 4096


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
        on_interrupt: Callable[[], None] | None = None,
        data_tools: dict[str, list[str]] | None = None,
        data_prefix: str = "data_",
        finish_any_tool: bool = False,
    ) -> None:
        self._tools = frozenset(tools)
        self._data_tools = {
            str(key): list(params) for key, params in (data_tools or {}).items()
        }
        self._data_prefix = data_prefix
        self._data_tool_names = frozenset(
            f"{self._data_prefix}{name}" for name in self._data_tools
        )
        self._finish_any_tool = bool(finish_any_tool)
        self._dispatch = dispatch
        self._workspace = Path(workspace).resolve()
        self._on_interrupt = on_interrupt
        self._condition = threading.Condition()
        self._state = _State.IDLE
        self._process: subprocess.Popen[bytes] | None = None
        self._interruption: str | None = None
        self._timed_out = False
        self._observer_interrupted = False
        self._interrupt_callbacks_inflight = 0
        self._cell = 0
        self._namespace_epoch = 0

    @property
    def cell(self) -> int:
        """Return the current cell number used by source and result artifacts."""
        with self._condition:
            return self._cell

    @property
    def namespace_epoch(self) -> int:
        """Return how many times the worker namespace has been reset."""
        with self._condition:
            return self._namespace_epoch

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

    def _invoke_on_interrupt(self) -> None:
        try:
            assert self._on_interrupt is not None
            self._on_interrupt()
        finally:
            with self._condition:
                self._interrupt_callbacks_inflight -= 1
                self._condition.notify_all()

    def _interrupt(
        self, reason: str, *, timeout: bool = False, cell: int | None = None
    ) -> None:
        run_cb = False
        with self._condition:
            if timeout and (self._state is not _State.RUNNING or cell != self._cell):
                return
            if self._state is _State.RUNNING:
                self._state = _State.STOPPING
            elif self._state is _State.IDLE:
                self._state = _State.STOPPED
                if self._process is not None:
                    self._namespace_epoch += 1
            else:
                return
            self._interruption = reason
            self._timed_out = timeout
            self._observer_interrupted = False
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
            if self._on_interrupt is not None:
                self._interrupt_callbacks_inflight += 1
                run_cb = True
        if run_cb:
            self._invoke_on_interrupt()

    def interrupt_cell(self, reason: str, *, cell: int | None = None) -> bool:
        """Interrupt the running cell for observer-triggered replanning."""
        run_cb = False
        with self._condition:
            if self._state is not _State.RUNNING or (
                cell is not None and cell != self._cell
            ):
                return False
            self._state = _State.STOPPING
            self._interruption = reason
            self._timed_out = False
            self._observer_interrupted = True
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
            if self._on_interrupt is not None:
                self._interrupt_callbacks_inflight += 1
                run_cb = True
        if run_cb:
            self._invoke_on_interrupt()
        return True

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
            self._state = _State.RUNNING
            self._observer_interrupted = False
            self._cell += 1
            cell = self._cell
        filename = f"cell_{cell:06d}.py"
        timer = threading.Timer(
            timeout_s,
            self._interrupt,
            args=(f"Python cell exceeded {timeout_s:g} seconds",),
            kwargs={"timeout": True, "cell": cell},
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
            execute_payload: dict[str, Any] = {
                "kind": "execute",
                "code": code,
                "filename": filename,
                "tools": sorted(self._tools),
            }
            if self._data_tools:
                execute_payload["data_tools"] = self._data_tools
                execute_payload["data_prefix"] = self._data_prefix
            if self._finish_any_tool:
                execute_payload["finish_any_tool"] = True
            process.stdin.write(encode_message(execute_payload))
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
                    result.update(
                        stdout=message.get("stdout", ""),
                        stderr=message.get("stderr", ""),
                    )
                    break
                process.stdin.write(response)
                process.stdin.flush()
        except Exception as exc:
            self._interrupt("Python worker failed; namespace was discarded")
            result["exception"] = {
                "type": type(exc).__name__,
                "message": str(exc)[:8000],
                "traceback": "",
            }
        except BaseException:
            self._interrupt("Python worker failed; namespace was discarded")
            raise
        finally:
            timer.cancel()
            timer.join()
            if finished:
                process.kill()
                self._reap(process)
            with self._condition:
                interrupted = self._state is _State.STOPPING
                interruption, timed_out, observer_interrupted = (
                    self._interruption,
                    self._timed_out,
                    self._observer_interrupted,
                )
                if not interrupted:
                    self._state = _State.IDLE
                    self._condition.notify_all()
            if interrupted:
                if observer_interrupted:
                    result["exception"] = {
                        "type": "AsyncObserverInterrupt",
                        "message": interruption,
                        "traceback": "",
                    }
                elif timed_out or interruption.startswith("Python execution cancelled"):
                    result["exception"] = {
                        "type": "TimeoutError" if timed_out else "InterruptedError",
                        "message": interruption,
                        "traceback": "",
                    }
                if not finished:
                    self._reap(process)
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._interrupt_callbacks_inflight == 0
                    )
                    self._state = _State.STOPPED
                    self._namespace_epoch += 1
                    self._condition.notify_all()
            result.update(
                interrupted=interrupted,
                timed_out=interrupted and timed_out,
                observer_interrupted=interrupted and observer_interrupted,
                namespace_reset=interrupted,
                cell=cell,
                source_file=filename,
                elapsed_s=time.monotonic() - started,
            )
        return result

    def _call(self, message: dict[str, Any]) -> bytes | None:
        name, arguments = message.get("name"), message.get("arguments")
        if name not in self._tools and name not in self._data_tool_names:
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

    def cancel(self) -> None:
        """Kill Python, invalidating the persistent namespace."""
        self._interrupt("Python execution cancelled; namespace was discarded")

    def _reap(self, process: subprocess.Popen[bytes]) -> None:
        process.wait()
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

    def resume(self) -> None:
        """Start a fresh namespace after a drained interruption."""
        with self._condition:
            if self._state in (_State.RUNNING, _State.STOPPING, _State.CLOSED):
                raise RuntimeError("Cannot resume a closed or active code session")
            if self._state is _State.IDLE:
                return
            self._condition.wait_for(lambda: self._interrupt_callbacks_inflight == 0)
            process = self._process
        if process is not None:
            self._reap(process)
        with self._condition:
            if self._state is _State.STOPPED:
                self._state = _State.IDLE
                self._interruption = None
                self._timed_out = False
                self._observer_interrupted = False

    def close(self) -> None:
        """Stop and reap the Python process; this session cannot be reused."""
        self.cancel()
        with self._condition:
            self._condition.wait_for(
                lambda: (
                    self._state not in (_State.RUNNING, _State.STOPPING)
                    and self._interrupt_callbacks_inflight == 0
                )
            )
            self._state = _State.CLOSED
            process = self._process
        if process is not None:
            self._reap(process)
