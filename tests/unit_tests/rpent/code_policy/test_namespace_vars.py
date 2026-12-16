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

"""Unit tests for ``CodeSession.namespace_vars`` and ``CodePolicyTools.namespace_vars``."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

from rpent.code_policy import runtime as code_runtime
from rpent.code_policy.runtime import CodeSession
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


@pytest.fixture(autouse=True)
def _unsandboxed_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow real CodeSession worker subprocesses on macOS without Linux nono."""

    def _local_worker_command(scratch: Path) -> tuple[list[str], dict[str, str]]:
        env = dict(os.environ)
        env["TMPDIR"] = str(scratch)
        repo_root = Path(code_runtime.__file__).parents[2].resolve()
        env["PYTHONPATH"] = str(repo_root)
        launcher = (
            "import sys; "
            "from rpent.code_policy import worker; "
            "worker._restrict_worker = lambda pid: None; "
            "sys.argv = ['worker.py', sys.argv[1], sys.argv[2]]; "
            "worker.main()"
        )
        return [
            sys.executable,
            "-c",
            launcher,
            str(os.getpid()),
            str(repo_root),
        ], env

    monkeypatch.setattr(code_runtime, "worker_command", _local_worker_command)


def _make_session(tmp_path: Path, dispatch=None) -> CodeSession:
    if dispatch is None:
        dispatch = lambda name, args: {}  # noqa: E731
    return CodeSession(
        tools=["ping"],
        dispatch=dispatch,
        workspace=tmp_path,
    )


def test_fresh_session_has_empty_namespace_vars(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    try:
        assert session.namespace_vars == ()
    finally:
        session.close()


def test_namespace_vars_filters_private_and_reserved_names(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    try:
        result = session.execute(
            "x = 1\n_hidden = 2\ndef helper():\n    return x\n",
            timeout_s=5.0,
        )
        assert result["exception"] is None
        assert result["namespace_vars"] == ["helper", "x"]
        assert session.namespace_vars == ("helper", "x")
        for excluded in ("_hidden", "__name__", "__builtins__", "robo"):
            assert excluded not in session.namespace_vars
    finally:
        session.close()


def test_namespace_vars_persists_across_cells_and_tracks_deletions(
    tmp_path: Path,
) -> None:
    session = _make_session(tmp_path)
    try:
        session.execute("x = 1\ndef helper():\n    return x\n", timeout_s=5.0)
        assert session.namespace_vars == ("helper", "x")

        second = session.execute("y = x + 1", timeout_s=5.0)
        assert second["exception"] is None
        assert second["namespace_vars"] == ["helper", "x", "y"]
        assert session.namespace_vars == ("helper", "x", "y")

        third = session.execute("del helper", timeout_s=5.0)
        assert third["exception"] is None
        assert third["namespace_vars"] == ["x", "y"]
        assert session.namespace_vars == ("x", "y")
    finally:
        session.close()


def test_namespace_vars_includes_bindings_before_exception(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    try:
        result = session.execute("before_err = 42\n1 / 0\n", timeout_s=5.0)
        assert result["exception"] is not None
        assert result["exception"]["type"] == "ZeroDivisionError"
        assert result["namespace_vars"] == ["before_err"]
        assert session.namespace_vars == ("before_err",)
    finally:
        session.close()


def test_namespace_vars_resets_on_timeout_and_cancel_resume(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    try:
        session.execute("kept = 123", timeout_s=5.0)
        assert session.namespace_vars == ("kept",)
        epoch_before = session.namespace_epoch

        timed_out = session.execute(
            "import time\ntime.sleep(5)\n",
            timeout_s=0.1,
        )
        assert timed_out["timed_out"] is True
        assert timed_out["namespace_reset"] is True
        assert timed_out["namespace_vars"] == []
        assert session.namespace_epoch == epoch_before + 1
        assert session.namespace_vars == ()

        session.resume()
        assert session.namespace_vars == ()

        entered = threading.Event()
        release = threading.Event()

        def slow_dispatch(name: str, args: dict) -> dict:
            entered.set()
            release.wait(timeout=5.0)
            return {}

        cancellable = _make_session(tmp_path / "cancel", dispatch=slow_dispatch)
        try:
            cancellable.execute("a = 1", timeout_s=5.0)
            assert cancellable.namespace_vars == ("a",)
            epoch_cancellable = cancellable.namespace_epoch

            result_holder: dict = {}

            def run_cell() -> None:
                result_holder["res"] = cancellable.execute(
                    "b = 2\nrobo.ping()\n", timeout_s=5.0
                )

            worker_thread = threading.Thread(target=run_cell)
            worker_thread.start()
            assert entered.wait(timeout=5.0)

            cancellable.cancel()
            release.set()
            worker_thread.join(timeout=5.0)

            assert result_holder["res"]["interrupted"] is True
            assert result_holder["res"]["namespace_vars"] == []
            assert cancellable.namespace_epoch == epoch_cancellable + 1
            assert cancellable.namespace_vars == ()

            cancellable.resume()
            assert cancellable.namespace_vars == ()
            resumed = cancellable.execute("c = 3", timeout_s=5.0)
            assert resumed["namespace_vars"] == ["c"]
            assert cancellable.namespace_vars == ("c",)
        finally:
            release.set()
            cancellable.close()
    finally:
        session.close()


def test_code_policy_tools_surfaces_namespace_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)
    robot = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=EnvState(tmp_path / "state"),
        memory=None,
        action_model_available=False,
    )

    @tool(readonly=True)
    def ping() -> ToolResult:
        return ToolResult(data={"ok": True})

    robot.add_tool(ping)
    provider = CodePolicyTools(robot, output_dir=tmp_path)
    try:
        assert provider.namespace_vars == ()
        res = provider.execute_tool(
            "python",
            {"code": "alpha = 10\n_priv = 20\nbeta = alpha + 1\n"},
        )
        assert res.data["exception"] is None
        assert provider.namespace_vars == ("alpha", "beta")
    finally:
        provider.close()
    assert provider.namespace_vars == ()


def test_code_session_execute_increments_namespace_epoch_on_finish(
    tmp_path: Path,
) -> None:
    session = CodeSession(
        tools=["finish"],
        dispatch=lambda name, _args: None if name == "finish" else {},
        workspace=tmp_path,
    )
    try:
        assert session.namespace_epoch == 0
        res = session.execute("robo.finish()", timeout_s=5.0)
        assert res["interrupted"] is False
        assert res["namespace_epoch"] == 1
        assert session.namespace_epoch == 1
    finally:
        session.close()
