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

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import pytest

from rpent.utils.daemon import ParentDeathWatcher, ProcessDaemon
from rpent.utils.rpc import wait_for_ready


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_s: float = 3.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


def _python_daemon(
    tmp_path: Path,
    script: str,
    *,
    name: str = "contract-daemon",
) -> tuple[ProcessDaemon, Path]:
    log_path = tmp_path / f"{name}.log"
    return (
        ProcessDaemon(
            name,
            [sys.executable, "-c", script],
            log_path=str(log_path),
            cwd=str(tmp_path),
        ),
        log_path,
    )


class UnavailableClient:
    def call(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ConnectionError("not ready")


def test_failed_spawn_closes_log(monkeypatch, tmp_path):
    logs = []

    def fail_spawn(*args, **kwargs):
        logs.append(kwargs["stdout"])
        raise OSError("cannot spawn")

    monkeypatch.setattr(subprocess, "Popen", fail_spawn)
    daemon, _ = _python_daemon(tmp_path, "pass")
    with pytest.raises(OSError, match="cannot spawn"):
        daemon.start()
    assert logs[0].closed
    assert daemon._log_f is None
    daemon.stop()


def test_interrupted_spawn_closes_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    logs: list[IO[str]] = []

    def interrupt_spawn(*args, **kwargs):
        logs.append(kwargs["stdout"])
        raise KeyboardInterrupt("ctrl-c during spawn")

    monkeypatch.setattr(subprocess, "Popen", interrupt_spawn)
    daemon, _ = _python_daemon(tmp_path, "pass")
    with pytest.raises(KeyboardInterrupt, match="ctrl-c during spawn"):
        daemon.start()
    assert logs[0].closed
    assert daemon._log_f is None
    daemon.stop()


def test_stop_tolerates_stdin_close_oserror_and_closes_log(tmp_path: Path) -> None:
    class _BrokenStdin:
        def close(self) -> None:
            raise OSError("broken pipe")

    class _ExitedProc:
        pid = 12345
        stdin = _BrokenStdin()

        def poll(self) -> int:
            return 0

    daemon, log_path = _python_daemon(tmp_path, "pass")
    log_f = open(log_path, "a")
    daemon._proc = _ExitedProc()  # type: ignore[assignment]
    daemon._log_f = log_f

    daemon.stop()

    assert log_f.closed
    assert daemon._log_f is None


def test_stop_bounds_wait_after_sigkill_and_closes_log(tmp_path: Path) -> None:
    wait_calls: list[float | None] = []
    killed = False

    class _UnkillableProc:
        pid = 54321
        stdin = None

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            nonlocal killed
            killed = True

        def wait(self, timeout: float | None = None) -> int:
            wait_calls.append(timeout)
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)

    daemon, log_path = _python_daemon(tmp_path, "pass")
    log_f = open(log_path, "a")
    daemon._proc = _UnkillableProc()  # type: ignore[assignment]
    daemon._log_f = log_f

    daemon.stop(timeout=0.2)

    assert killed is True
    assert wait_calls == [0.2, 5.0]
    assert log_f.closed
    assert daemon._log_f is None


def test_stop_keyboard_interrupt_in_wait_still_closes_stdin_and_log(
    tmp_path: Path,
) -> None:
    class _TrackingStdin:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    ki = KeyboardInterrupt("ctrl-c during wait")

    class _InterruptedProc:
        pid = 24680

        def __init__(self) -> None:
            self.stdin = _TrackingStdin()

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            raise ki

    daemon, log_path = _python_daemon(tmp_path, "pass")
    log_f = open(log_path, "a")
    proc = _InterruptedProc()
    daemon._proc = proc  # type: ignore[assignment]
    daemon._log_f = log_f

    with pytest.raises(KeyboardInterrupt) as exc_info:
        daemon.stop(timeout=1.0)

    assert exc_info.value is ki
    assert proc.stdin.closed is True
    assert log_f.closed is True
    assert daemon._log_f is None


def test_daemon_starts_logs_and_stops_idempotently(tmp_path: Path) -> None:
    daemon, log_path = _python_daemon(
        tmp_path,
        "import time; print('ready', flush=True); time.sleep(30)",
    )

    try:
        assert daemon.poll() is None
        daemon.start()
        _wait_until(lambda: log_path.exists() and "ready" in log_path.read_text())
        assert daemon.poll() is None
    finally:
        daemon.stop(timeout=1.0)

    assert daemon.poll() is not None
    assert log_path.read_text().strip() == "ready"
    daemon.stop(timeout=0.01)


def test_parent_watcher_uses_raw_fd_and_stops_without_fatal_thread() -> None:
    read_fd, write_fd = os.pipe()
    calls: list[bool] = []
    try:
        watcher = ParentDeathWatcher(lambda: calls.append(True), fd=read_fd)
        os.close(write_fd)
        _wait_until(lambda: calls == [True])
        watcher.close()
        assert not watcher._thread.is_alive()
    finally:
        for fd in (read_fd, write_fd):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.parametrize("eof", [False, True])
def test_watcher_subprocess_eof_and_cancellation_exit_cleanly(eof):
    script = """
import threading
from rpent.utils.daemon import watch_parent_death
done = threading.Event()
watcher = watch_parent_death(done.set)
print("ready", flush=True)
if EOF:
    assert done.wait(5)
watcher.close()
assert not watcher._thread.is_alive()
assert done.is_set() == EOF
""".replace("EOF", repr(eof))
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "ready"
        if eof:
            proc.stdin.close()
        assert proc.wait(timeout=10) == 0
        assert "Fatal Python error" not in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()


def test_daemon_parent_watch_exits_zero_on_stop(tmp_path):
    script = """
import threading
from rpent.utils.daemon import watch_parent_death
done = threading.Event()
watcher = watch_parent_death(done.set)
print("ready", flush=True)
try:
    done.wait()
finally:
    watcher.close()
"""
    daemon, log = _python_daemon(tmp_path, script)
    daemon.cmd.append("--parent-watch")
    daemon.start()
    try:
        _wait_until(lambda: "ready" in log.read_text())
    finally:
        daemon.stop(timeout=2)
    assert daemon.poll() == 0
    assert "Fatal Python error" not in log.read_text()


def test_wait_for_ready_fails_fast_when_daemon_exits(tmp_path: Path) -> None:
    daemon, _ = _python_daemon(
        tmp_path,
        "import sys; sys.exit(7)",
        name="crashing-daemon",
    )
    daemon.start()

    try:
        with pytest.raises(RuntimeError, match="exited with code 7"):
            wait_for_ready(
                UnavailableClient(),
                timeout_s=3.0,
                poll_interval_s=0.01,
                daemon=daemon,
            )
    finally:
        daemon.stop(timeout=1.0)


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX SIGTERM semantics")
def test_daemon_force_kills_after_terminate_timeout(tmp_path: Path) -> None:
    daemon, log_path = _python_daemon(
        tmp_path,
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ignoring-term', flush=True); "
        "time.sleep(30)",
        name="stubborn-daemon",
    )
    daemon.start()

    try:
        _wait_until(
            lambda: log_path.exists() and "ignoring-term" in log_path.read_text()
        )
        daemon.stop(timeout=0.05)
        _wait_until(lambda: daemon.poll() is not None)
    finally:
        daemon.stop(timeout=1.0)


def test_daemon_prepends_checkout_already_on_pythonpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "rlinf"
    checkout.mkdir()
    resolved = str(checkout.resolve())
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(checkout))
    # The checkout is already inherited on the path: it is prepended again
    # anyway — duplicate entries are harmless (Python ignores them).
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(("/other", resolved)))
    daemon = ProcessDaemon("env-probe", [sys.executable, "-c", "pass"])
    assert daemon.subprocess_env["PYTHONPATH"] == os.pathsep.join(
        (resolved, "/other", resolved)
    )


def test_daemon_sets_pythonpath_when_parent_has_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "rlinf"
    checkout.mkdir()
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(checkout))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    daemon = ProcessDaemon("env-probe", [sys.executable, "-c", "pass"])
    assert daemon.subprocess_env["PYTHONPATH"] == str(checkout.resolve())


def test_daemon_prepends_rlinf_checkout_to_pythonpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "rlinf"
    checkout.mkdir()
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(checkout))
    monkeypatch.setenv("PYTHONPATH", "/other")
    daemon = ProcessDaemon("env-probe", [sys.executable, "-c", "pass"])
    assert daemon.subprocess_env["PYTHONPATH"] == os.pathsep.join(
        (str(checkout.resolve()), "/other")
    )


def test_daemon_prepends_missing_checkout_harmlessly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing"
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(missing))
    monkeypatch.setenv("PYTHONPATH", "/other")
    daemon = ProcessDaemon("env-probe", [sys.executable, "-c", "pass"])
    # Python ignores non-existent PYTHONPATH entries, so the child then
    # imports the installed rlinf package; the path is prepended anyway.
    assert daemon.subprocess_env["PYTHONPATH"] == os.pathsep.join(
        (str(missing.resolve()), "/other")
    )


def test_spawned_daemon_inherits_rlinf_pythonpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "rlinf"
    checkout.mkdir()
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(checkout))
    log_path = tmp_path / "pythonpath-probe.log"
    daemon = ProcessDaemon(
        "pythonpath-probe",
        [
            sys.executable,
            "-c",
            "import os; print('PYTHONPATH=' + os.environ.get('PYTHONPATH', ''))",
        ],
        log_path=str(log_path),
        cwd=str(tmp_path),
    )
    daemon.start()

    def _printed() -> bool:
        return log_path.exists() and "PYTHONPATH=" in log_path.read_text()

    try:
        _wait_until(_printed)
    finally:
        daemon.stop(timeout=1.0)

    value = log_path.read_text().strip().partition("PYTHONPATH=")[2]
    assert value.split(os.pathsep)[0] == str(checkout.resolve())


def test_daemon_preserves_pythonpath_when_prepend_disabled(tmp_path, monkeypatch):
    checkout = tmp_path / "rlinf"
    pythonpath = os.pathsep.join((str(tmp_path / "evaluator"), str(checkout)))
    monkeypatch.setenv("RPENT_RLINF_ROOT", str(checkout))
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    daemon = ProcessDaemon("env-probe", [sys.executable, "-V"], prepend_rlinf=False)
    assert daemon.subprocess_env["PYTHONPATH"] == pythonpath


def test_daemon_context_manager_stops_on_exit(tmp_path: Path) -> None:
    daemon, log_path = _python_daemon(
        tmp_path,
        "import time; print('up', flush=True); time.sleep(30)",
    )
    with pytest.raises(RuntimeError, match="boom"):
        with daemon as entered:
            assert entered is daemon
            daemon.start()
            _wait_until(lambda: log_path.exists() and "up" in log_path.read_text())
            raise RuntimeError("boom")
    assert daemon.poll() is not None
    assert daemon._log_f is None
