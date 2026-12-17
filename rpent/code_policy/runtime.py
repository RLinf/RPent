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

"""One-shot Python cell runner with bounded JSON messages and host tool dispatch."""

from __future__ import annotations

import contextlib
import math
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rpent.code_policy.sandbox import worker_command
from rpent.code_policy.worker import encode_message, read_message

MAX_SOURCE_BYTES = 64 * 1024
MAX_STARTUP_DIAGNOSTIC_BYTES = 4096
_CLOSE_WAIT_TIMEOUT_S = 5.0


class CellCancelHandle:
    """Thread-safe cancellation handle bound to at most one worker process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._cancelled = False
        self._reason: str | None = None
        self._timed_out = False

    def attach(self, process: subprocess.Popen[bytes]) -> None:
        """Bind a worker process, killing it immediately if already cancelled."""
        with self._lock:
            self._process = process
            if self._cancelled and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()

    def cancel(
        self, reason: str = "Python execution cancelled", *, timed_out: bool = False
    ) -> bool:
        """Cancel the attached cell once, killing its worker process if running."""
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._reason = reason
            self._timed_out = timed_out
            proc = self._process
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        return True

    @property
    def cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        with self._lock:
            return self._cancelled

    @property
    def reason(self) -> str | None:
        """Return the cancellation reason, if cancelled."""
        with self._lock:
            return self._reason

    @property
    def timed_out(self) -> bool:
        """Return whether cancellation was triggered by a cell timeout."""
        with self._lock:
            return self._timed_out


class CellRunner:
    """Run each Python cell in a fresh, cancellable sandboxed worker process."""

    def __init__(
        self,
        *,
        tools: list[str],
        dispatch: Callable[[str, dict[str, Any]], dict[str, Any] | None],
        workspace: Path,
        on_timeout: Callable[[CellCancelHandle], None] | None = None,
    ) -> None:
        self._tools = frozenset(tools)
        self._dispatch = dispatch
        self._workspace = Path(workspace).resolve()
        self._on_timeout = on_timeout
        self._cell = 0
        self._lock = threading.Lock()
        self._prepared_command: tuple[list[str], dict[str, str]] | None = None

    @property
    def cell(self) -> int:
        """Return the latest cell number used for source and diagnostic artifacts."""
        with self._lock:
            return self._cell

    def _ensure_command(self) -> tuple[list[str], dict[str, str]]:
        with self._lock:
            if self._prepared_command is None:
                scratch = self._workspace / "scratch"
                scratch.mkdir(parents=True, exist_ok=True)
                self._prepared_command = worker_command(scratch)
            return self._prepared_command

    def _startup_error(
        self, diagnostics_path: Path, startup_offset: int
    ) -> RuntimeError:
        message = "Python worker sandbox failed to start. See worker.stderr.log."
        with diagnostics_path.open("rb") as diagnostics:
            diagnostics.seek(startup_offset)
            detail = diagnostics.read(MAX_STARTUP_DIAGNOSTIC_BYTES)
        if detail.strip():
            message += "\n" + detail.decode("utf-8", errors="replace").strip()
        return RuntimeError(message)

    def execute(
        self,
        code: str,
        *,
        memo: Mapping[str, Any] | None = None,
        timeout_s: float,
        cancel_handle: CellCancelHandle | None = None,
    ) -> dict[str, Any]:
        """Execute a single cell in a fresh sandboxed worker process."""
        if not isinstance(code, str) or len(code.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError("Python source must be a string no larger than 64 KiB")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")

        started = time.monotonic()
        with self._lock:
            self._cell += 1
            cell = self._cell
        filename = f"cell_{cell:06d}.py"
        handle = cancel_handle if cancel_handle is not None else CellCancelHandle()
        diagnostics_path = self._workspace / "worker.stderr.log"

        command, environment = self._ensure_command()
        with diagnostics_path.open("ab") as diagnostics:
            startup_offset = diagnostics.tell()
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=diagnostics,
                cwd=self._workspace / "scratch",
                env=environment,
            )
        handle.attach(process)

        def _handle_timeout() -> None:
            if (
                handle.cancel(
                    f"Python cell exceeded {timeout_s:g} seconds", timed_out=True
                )
                and self._on_timeout is not None
            ):
                self._on_timeout(handle)

        timer = threading.Timer(timeout_s, _handle_timeout)
        timer.daemon = True
        timer.start()

        result: dict[str, Any] = {"stdout": "", "stderr": "", "exception": None}
        finished = False
        try:
            (self._workspace / filename).write_text(code, encoding="utf-8")
            assert process.stdin is not None and process.stdout is not None
            received_any = False
            try:
                process.stdin.write(
                    encode_message(
                        {
                            "kind": "execute",
                            "code": code,
                            "filename": filename,
                            "tools": sorted(self._tools),
                            "memo": dict(memo or {}),
                        }
                    )
                )
                process.stdin.flush()
                while True:
                    message = read_message(process.stdout)
                    received_any = True
                    if handle.cancelled:
                        break
                    if message.get("kind") == "result":
                        result.update(message["result"])
                        break
                    if message.get("kind") != "call":
                        raise ValueError("Unexpected Python worker message")
                    response = self._call(message, handle)
                    if response is None:
                        finished = True
                        result.update(
                            stdout=message["stdout"], stderr=message["stderr"]
                        )
                        if "memo" in message:
                            result["memo"] = message["memo"]
                        break
                    process.stdin.write(response)
                    process.stdin.flush()
            except (BrokenPipeError, EOFError) as exc:
                if not handle.cancelled:
                    if not received_any:
                        raise self._startup_error(
                            diagnostics_path, startup_offset
                        ) from exc
                    raise
        except Exception as exc:
            handle.cancel("Python worker failed")
            result["exception"] = {
                "type": type(exc).__name__,
                "message": str(exc)[:8000],
                "traceback": "",
            }
        except BaseException:
            handle.cancel("Python worker failed")
            raise
        finally:
            timer.cancel()
            timer.join(timeout=_CLOSE_WAIT_TIMEOUT_S)
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                process.wait(timeout=2.0)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
            interrupted = handle.cancelled and not finished
            timed_out = interrupted and handle.timed_out
            if interrupted and (
                timed_out
                or (handle.reason or "").startswith("Python execution cancelled")
            ):
                result["exception"] = {
                    "type": "TimeoutError" if timed_out else "InterruptedError",
                    "message": handle.reason or "Python execution cancelled",
                    "traceback": "",
                }
            if interrupted or (result.get("exception") is not None and not finished):
                result["memo"] = None
            result.update(
                interrupted=interrupted,
                timed_out=timed_out,
                cell=cell,
                source_file=filename,
                elapsed_s=time.monotonic() - started,
            )
        return result

    def _call(self, message: dict[str, Any], handle: CellCancelHandle) -> bytes | None:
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
        if handle.cancelled:
            raise RuntimeError(handle.reason or "Python execution cancelled")
        return response
