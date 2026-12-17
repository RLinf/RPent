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

"""One-shot Python cell runner with typed outcomes and host tool dispatch."""

from __future__ import annotations

import contextlib
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from rpent.code_policy.sandbox import SandboxEnv, prepare_sandbox
from rpent.code_policy.worker import encode_message, read_message

MAX_SOURCE_BYTES = 64 * 1024
MAX_STARTUP_DIAGNOSTIC_BYTES = 4096
_CLOSE_WAIT_TIMEOUT_S = 5.0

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
    WORKER_ERROR = "worker_error"


@dataclass(frozen=True)
class CellException:
    """Structured exception metadata from a cell or worker failure."""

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
            "exception": self.exception.to_dict() if self.exception is not None else None,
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


def _clear_directory(path: Path) -> None:
    """Remove all entries inside ``path`` while keeping ``path`` itself intact."""
    if not path.exists():
        return
    for entry in path.iterdir():
        with contextlib.suppress(FileNotFoundError):
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink()
            else:
                shutil.rmtree(entry, ignore_errors=True)


class CellCancelHandle:
    """Thread-safe cancellation handle bound to at most one worker process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._cancelled = False
        self._reason: CancelReason | None = None
        self._message: str | None = None

    def attach(self, process: subprocess.Popen[bytes]) -> None:
        """Bind a worker process, killing it immediately if already cancelled."""
        with self._lock:
            self._process = process
            if self._cancelled and process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()

    def cancel(
        self,
        message: str = "Python execution cancelled",
        *,
        reason: CancelReason = CancelReason.EXTERNAL,
    ) -> bool:
        """Cancel the attached cell once, killing its worker process if running."""
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            self._reason = reason
            self._message = message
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
    """Run each Python cell in a fresh, cancellable sandboxed worker process."""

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
        self._on_timeout = on_timeout
        self._cell = 0
        self._lock = threading.Lock()
        self._sandbox_env: SandboxEnv | None = None

    @property
    def cell(self) -> int:
        """Return the latest cell number used for source and diagnostic artifacts."""
        with self._lock:
            return self._cell

    def _ensure_sandbox(self) -> SandboxEnv:
        with self._lock:
            if self._sandbox_env is None:
                self._sandbox_env = prepare_sandbox(self._workspace)
            return self._sandbox_env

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
    ) -> CellResult:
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

        sandbox_env = self._ensure_sandbox()
        sandbox_env.scratch.mkdir(parents=True, exist_ok=True)
        _clear_directory(sandbox_env.scratch)

        with diagnostics_path.open("ab") as diagnostics:
            startup_offset = diagnostics.tell()
            process = subprocess.Popen(
                list(sandbox_env.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=diagnostics,
                cwd=sandbox_env.scratch,
                env=dict(sandbox_env.env),
            )
        handle.attach(process)

        def _handle_timeout() -> None:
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

        raw_result: dict[str, Any] = {"stdout": "", "stderr": "", "exception": None}
        terminating = False
        terminated_ok = False
        call_limit_hit = False
        worker_exc: CellException | None = None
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
                    kind = message.get("kind")
                    if kind == "result":
                        raw_result.update(message["result"])
                        terminated_ok = terminating and bool(
                            raw_result.get("terminated")
                        )
                        break
                    if kind != "call":
                        raise ValueError("Unexpected Python worker message")
                    if terminating:
                        raise ValueError("Worker sent tool call after termination")
                    response, hit_limit = self._call(message, handle)
                    if hit_limit:
                        call_limit_hit = True
                    if response is TERMINATE_CELL:
                        terminating = True
                        process.stdin.write(encode_message({"kind": "terminate"}))
                    else:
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
            worker_exc = CellException(
                type=type(exc).__name__,
                message=str(exc)[:8000],
            )
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()
        except BaseException:
            if process.poll() is None:
                with contextlib.suppress(OSError):
                    process.kill()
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
            _clear_directory(sandbox_env.scratch)

        elapsed_s = time.monotonic() - started
        stdout = str(raw_result.get("stdout") or "")
        stderr = str(raw_result.get("stderr") or "")

        if terminated_ok and not handle.cancelled:
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TERMINATED,
                stdout=stdout,
                stderr=stderr,
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=raw_result.get("memo"),
                memo_error=raw_result.get("memo_error"),
                exception=None,
            )

        if handle.cancelled:
            timed_out = handle.timed_out
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.TIMED_OUT if timed_out else CellOutcome.CANCELLED,
                stdout=stdout,
                stderr=stderr,
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=None,
                exception=CellException(
                    type="TimeoutError" if timed_out else "InterruptedError",
                    message=handle.message or "Python execution cancelled",
                ),
            )

        if worker_exc is not None:
            return CellResult(
                cell_id=cell,
                outcome=CellOutcome.WORKER_ERROR,
                stdout=stdout,
                stderr=stderr,
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=None,
                exception=worker_exc,
            )

        raw_exc = raw_result.get("exception")
        if raw_exc is not None:
            if isinstance(raw_exc, Mapping):
                cell_exc = CellException(
                    type=str(raw_exc.get("type") or "Exception"),
                    message=str(raw_exc.get("message") or ""),
                    traceback=str(raw_exc.get("traceback") or ""),
                )
            else:
                cell_exc = CellException(type="Exception", message=str(raw_exc))
            return CellResult(
                cell_id=cell,
                outcome=(
                    CellOutcome.CALL_LIMIT if call_limit_hit else CellOutcome.EXCEPTION
                ),
                stdout=stdout,
                stderr=stderr,
                elapsed_s=elapsed_s,
                source_file=filename,
                memo=None,
                exception=cell_exc,
            )

        return CellResult(
            cell_id=cell,
            outcome=CellOutcome.COMPLETED,
            stdout=stdout,
            stderr=stderr,
            elapsed_s=elapsed_s,
            source_file=filename,
            memo=raw_result.get("memo"),
            exception=None,
        )

    def _call(
        self, message: dict[str, Any], handle: CellCancelHandle
    ) -> tuple[Any, bool]:
        name, arguments = message.get("name"), message.get("arguments")
        if name not in self._tools:
            raise ValueError(f"Unregistered Python tool: {name}")
        if not isinstance(arguments, dict):
            raise ValueError("Python tool arguments must be an object")
        hit_limit = False
        try:
            result = self._dispatch(name, arguments)
            if result is TERMINATE_CELL:
                response: Any = TERMINATE_CELL
            else:
                response = encode_message(
                    {"kind": "return", "data": result}, default=str
                )
        except CellCallLimitError as exc:
            hit_limit = True
            response = encode_message(
                {"kind": "return", "error": f"{type(exc).__name__}: {exc}"}
            )
        except Exception as exc:
            response = encode_message(
                {"kind": "return", "error": f"{type(exc).__name__}: {exc}"}
            )
        if handle.cancelled:
            raise RuntimeError(handle.message or "Python execution cancelled")
        return response, hit_limit
