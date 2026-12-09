# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Persistent Python worker process, sandbox isolation, and session lifecycle."""

from __future__ import annotations

import socket
import sys
import sysconfig
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.code_policy import runtime, sandbox
from rpent.code_policy.runtime import CodeSession

from .conftest import run_cell


def test_variables_survive_python_exceptions(policy):
    provider, robot = policy
    failed = run_cell(provider, "x = 41\nraise ValueError('retry')")
    assert failed["exception"]["type"] == "ValueError"
    assert not failed["namespace_reset"]
    silent = run_cell(provider, "x + 1")
    assert silent["exception"] is None
    assert silent["stdout"] == ""
    assert "value" not in silent
    assert run_cell(provider, "print(x + 1)")["stdout"] == "42\n"
    assert robot.cancel_count == 0


def test_worker_isolates_files_environment_and_network(policy, tmp_path, monkeypatch):
    provider, _ = policy
    marker = tmp_path / "host-only"
    marker.write_text("test", encoding="utf-8")
    marker.chmod(0o600)
    monkeypatch.setenv("RPENT_TEST_HOST_ONLY", "test")
    with socket.create_server(("127.0.0.1", 0)) as listener:
        result = run_cell(
            provider,
            "import os, socket\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "Path('cell-data').write_text('scratch')\n"
            "try:\n"
            f"    Path({str(marker)!r}).read_text()\n"
            "except OSError:\n"
            "    print('files isolated')\n"
            "try:\n"
            f"    Path({str(marker)!r}).chmod(0o644)\n"
            "except OSError:\n"
            "    print('host file permissions isolated')\n"
            "print('RPENT_TEST_HOST_ONLY' in os.environ)\n"
            "try:\n"
            f"    socket.create_connection({listener.getsockname()!r}, timeout=1).close()\n"
            "except OSError:\n"
            "    print('network isolated')\n"
            "try:\n"
            "    socket.socket(socket.AF_UNIX).close()\n"
            "except OSError:\n"
            "    print('unix sockets isolated')\n"
            "try:\n"
            "    child = os.fork()\n"
            "except OSError:\n"
            "    print('process creation blocked')\n"
            "else:\n"
            "    if child == 0:\n"
            "        os._exit(0)\n"
            "    os.waitpid(child, 0)\n"
            "try:\n"
            "    os.kill(os.getppid(), 0)\n"
            "except OSError:\n"
            "    print('host signals blocked')\n"
            "print(robo.move(distance=np.int64(2))['distance'])",
        )
    assert result["exception"] is None
    assert result["stdout"] == (
        "files isolated\nhost file permissions isolated\nFalse\n"
        "network isolated\nunix sockets isolated\n"
        "process creation blocked\nhost signals blocked\n2\n"
    )
    assert marker.stat().st_mode & 0o777 == 0o600
    assert (
        run_cell(provider, "print(Path('cell-data').read_text())")["stdout"]
        == "scratch\n"
    )


@pytest.mark.parametrize("code", ["while True: pass", "import os; os._exit(2)"])
def test_worker_failure_or_timeout_allows_a_fresh_cell(make_policy, code):
    provider, robot = make_policy(timeout_s=0.5)
    result = run_cell(provider, "x = 41\n" + code)
    assert result["interrupted"] and result["namespace_reset"]
    assert result["timed_out"] is code.startswith("while")
    assert robot.cancel_count == 1
    assert run_cell(provider, "print('x' in globals())")["stdout"] == "False\n"
    assert run_cell(provider, "print(6 * 7)")["stdout"] == "42\n"


@pytest.mark.parametrize("external", [False, True])
def test_cancellation_drains_robot_and_external_stop_requires_resume(
    make_policy, external
):
    provider, robot = make_policy(timeout_s=5 if external else 0.5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(run_cell, provider, "x = 41\nrobo.block()")
        stop = None
        try:
            assert robot.entered.wait(3)
            if external:
                stop = pool.submit(provider.cancel_active_and_wait)
            assert robot.stopping.wait(3)
            assert not running.done()
            if stop is not None:
                assert not stop.done()
        finally:
            robot.release.set()
        result = running.result(timeout=3)
        if stop is not None:
            stop.result(timeout=3)
    assert result["namespace_reset"]
    assert result["timed_out"] is not external
    if external:
        provider.cancel_active_and_wait()
        assert run_cell(provider, "42")["code"] == "tool_cancelled"
        provider.resume_calls()
    assert robot.cancel_count == 1
    assert run_cell(provider, "print('x' in globals())")["stdout"] == "False\n"
    if external:
        provider.cancel_active_and_wait()
        assert robot.cancel_count == 2


def test_timeout_discards_already_queued_cells(make_policy):
    provider, robot = make_policy(timeout_s=0.5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(run_cell, provider, "robo.block()")
        try:
            assert robot.entered.wait(3)
            waiting = pool.submit(run_cell, provider, "stale = True")
            with provider._scheduler.condition:
                assert provider._scheduler.condition.wait_for(
                    lambda: len(provider._scheduler.pending) == 1, timeout=3
                )
            assert robot.stopping.wait(3)
        finally:
            robot.release.set()
        assert running.result(timeout=3)["timed_out"]
        assert waiting.result(timeout=3)["code"] == "tool_cancelled"
    assert run_cell(provider, "print('stale' in globals())")["stdout"] == "False\n"


def test_worker_starts_with_symlinked_library_paths(tmp_path, monkeypatch):
    paths = {
        "stdlib": Path(sysconfig.get_path("stdlib")),
        "platstdlib": Path(
            sysconfig.get_path("platstdlib", vars={"platbase": sys.base_exec_prefix})
        ),
    }
    aliases = {}
    for name, root in paths.items():
        alias = tmp_path / name
        alias.symlink_to(root.parent, target_is_directory=True)
        aliases[name] = str(alias / root.name)
    monkeypatch.setattr(
        sandbox,
        "sysconfig",
        SimpleNamespace(
            get_path=lambda name, **kwargs: aliases[name],
            get_config_var=sysconfig.get_config_var,
        ),
    )
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    try:
        result = session.execute("print(42)", timeout_s=5)
    finally:
        session.close()

    assert result["exception"] is None
    assert result["stdout"] == "42\n"


def test_startup_failure_reports_current_worker_stderr(tmp_path, monkeypatch):
    log_path = tmp_path / "worker.stderr.log"
    log_path.write_text("Previous worker diagnostic\n", encoding="utf-8")
    monkeypatch.setattr(
        runtime,
        "worker_command",
        lambda scratch: (
            [sys.executable, "-c", "import sys; sys.exit('Current worker diagnostic')"],
            {},
        ),
    )
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    try:
        result = session.execute("print(42)", timeout_s=3)
    finally:
        session.close()

    message = result["exception"]["message"]
    assert "worker.stderr.log" in message
    assert "Current worker diagnostic" in message
    assert "Previous worker diagnostic" not in message
    assert result["namespace_reset"] is True


def test_cancel_at_cell_completion_keeps_session_stopped(tmp_path, monkeypatch):
    session = CodeSession(tools=[], dispatch=lambda *_: {}, workspace=tmp_path)
    reached = threading.Event()
    release = threading.Event()
    calls = 0

    def pause_at_elapsed_time():
        nonlocal calls
        calls += 1
        if calls == 2:
            reached.set()
            assert release.wait(3)
        return time.monotonic()

    monkeypatch.setattr(
        runtime, "time", SimpleNamespace(monotonic=pause_at_elapsed_time)
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(session.execute, "x = 41", timeout_s=5)
            try:
                assert reached.wait(3)
                session.cancel()
            finally:
                release.set()
            running.result(timeout=3)
        with pytest.raises(RuntimeError, match="resume it first"):
            session.execute("print(1)", timeout_s=3)
        session.resume()
        assert (
            session.execute("print('x' in globals())", timeout_s=3)["stdout"]
            == "False\n"
        )
    finally:
        session.close()


def test_code_session_concurrent_cancels_wait_and_propagate_drain_error(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    def on_interrupt() -> None:
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(3)
        raise RuntimeError("drain boom")

    session = CodeSession(
        tools=[], dispatch=lambda *_: {}, workspace=tmp_path, on_interrupt=on_interrupt
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            c1 = pool.submit(session.cancel)
            assert entered.wait(3)
            c2 = pool.submit(session.cancel)
            time.sleep(0.05)
            assert not c1.done()
            assert not c2.done()
            release.set()
            with pytest.raises(RuntimeError, match="drain boom"):
                c1.result(timeout=3)
            with pytest.raises(RuntimeError, match="drain boom"):
                c2.result(timeout=3)
        assert calls == 1
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="drain boom"):
            session.close()
        with pytest.raises(RuntimeError, match="closed"):
            session.execute("print(1)", timeout_s=3)
