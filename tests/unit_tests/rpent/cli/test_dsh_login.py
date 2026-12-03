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

"""Device login output and subprocess ownership, without online authorization."""

import subprocess
import sys
import types
from importlib.metadata import PackageNotFoundError

import pytest

from rpent.cli import dsh_login
from rpent.planner import deepseek_config


def _runtime(tmp_path, monkeypatch, body):
    script = tmp_path / "fake_runtime.py"
    script.write_text(body)
    module = types.ModuleType("deepseek_harness_runtime")
    module.resolve_bundled_launch_args = lambda: (sys.executable, str(script))
    monkeypatch.setitem(sys.modules, "deepseek_harness_runtime", module)
    monkeypatch.setattr(
        deepseek_config, "version", lambda name: deepseek_config.SDK_VERSION
    )
    processes = []
    original_popen = subprocess.Popen

    def capture(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(dsh_login.subprocess, "Popen", capture)
    return processes


@pytest.mark.parametrize(
    "package", ["deepseek-harness-sdk", "deepseek-harness-runtime-bin"]
)
@pytest.mark.parametrize("missing", [False, True], ids=["wrong-version", "missing"])
def test_login_checks_both_distributions_before_starting(
    tmp_path, monkeypatch, package, missing
):
    _runtime(tmp_path, monkeypatch, "")
    home = tmp_path / "not-created"

    def installed(name):
        if name == package:
            if missing:
                raise PackageNotFoundError(name)
            return "0.2.0"
        return deepseek_config.SDK_VERSION

    def unexpected_launch(*args, **kwargs):
        pytest.fail(
            "login must reject the installed versions before launching any process"
        )

    monkeypatch.setattr(deepseek_config, "version", installed)
    monkeypatch.setattr(dsh_login.subprocess, "Popen", unexpected_launch)
    with pytest.raises(RuntimeError) as caught:
        dsh_login.login(home)
    message = str(caught.value)
    if missing:
        assert package in message and "infra-dsh" in message
    else:
        assert deepseek_config.SDK_VERSION in message and f"{package}==0.2.0" in message
    assert not home.exists()


def test_login_reports_device_code_and_reaps_authorized_runtime(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("DSH_TELEMETRY_DISABLED", "0")
    processes = _runtime(
        tmp_path,
        monkeypatch,
        "import os,sys,time\n"
        "assert os.environ['DSH_TELEMETRY_DISABLED'] == '1'\n"
        "print('private-provider-response', file=sys.stderr, flush=True)\n"
        'print(\'RPENT_DSH_LOGIN {"event":"device_code",'
        '"url":"https://auth.openai.com/codex/device",'
        '"code":"TEST-CODE"}\', file=sys.stderr, flush=True)\n'
        'print(\'RPENT_DSH_LOGIN {"event":"settled",'
        '"status":"authorized"}\', file=sys.stderr, flush=True)\n'
        "time.sleep(30)\n",
    )
    assert dsh_login.login(tmp_path / "home", timeout_s=5)
    output = capsys.readouterr()
    assert "https://auth.openai.com/codex/device" in output.out
    assert "TEST-CODE" in output.out
    assert "private-provider-response" not in output.out + output.err
    assert processes[0].poll() is not None
    assert (tmp_path / "home").stat().st_mode & 0o077 == 0


def test_login_timeout_reaps_waiting_runtime(tmp_path, monkeypatch):
    processes = _runtime(tmp_path, monkeypatch, "import time\ntime.sleep(30)\n")
    with pytest.raises(TimeoutError, match="timed out") as caught:
        dsh_login.login(tmp_path / "home", timeout_s=0.1)
    assert processes[0].poll() is not None
    assert str(caught.value).splitlines() == [
        f"DeepSeek Harness login timed out (exit status after cleanup: {processes[0].returncode})"
    ]


def test_timed_out_cli_keeps_bounded_stderr_through_cleanup(
    tmp_path, monkeypatch, capsys
):
    processes = _runtime(
        tmp_path,
        monkeypatch,
        "import signal, sys, time\n"
        "def on_stop(signum, frame):\n"
        "    print('cleanup access_token=PRIVATE_FIXTURE_TOKEN', file=sys.stderr, flush=True)\n"
        "    sys.exit(23)\n"
        "signal.signal(signal.SIGTERM, on_stop)\n"
        "for n in range(15): print('progress', n, file=sys.stderr)\n"
        "print('x' * 2000, file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["rpent-dsh-login", "--dsh-home", str(tmp_path / "home"), "--timeout-s", "2"],
    )
    with pytest.raises(SystemExit) as caught:
        dsh_login.main()
    assert caught.value.code == 1 and processes[0].returncode == 23
    out = capsys.readouterr()
    lines = out.err.splitlines()
    assert not out.out
    assert (
        lines[0] == "DeepSeek Harness login timed out (exit status after cleanup: 23)"
    )
    assert lines[-1] == "cleanup access_token=<redacted>"
    assert "progress 14" in lines and "progress 0" not in lines
    assert len(lines) <= 9 and max(map(len, lines[1:])) <= 500
    assert "PRIVATE_FIXTURE_TOKEN" not in out.err


def test_login_eof_is_not_success(tmp_path, monkeypatch):
    processes = _runtime(
        tmp_path,
        monkeypatch,
        "import sys\nprint('provider exited normally', file=sys.stderr)\n",
    )
    with pytest.raises(RuntimeError, match="before authorization") as caught:
        dsh_login.login(tmp_path / "home", timeout_s=5)
    assert "exit status: 0" in str(caught.value)
    assert "provider exited normally" in str(caught.value)
    assert processes[0].returncode == 0


def test_login_requires_explicit_home(monkeypatch):
    monkeypatch.delenv("DSH_HOME", raising=False)
    monkeypatch.setattr(sys, "argv", ["rpent-dsh-login"])
    with pytest.raises(SystemExit) as error:
        dsh_login.main()
    assert error.value.code == 2


def test_login_crash_preserves_bounded_redacted_diagnostics(tmp_path, monkeypatch):
    processes = _runtime(
        tmp_path,
        monkeypatch,
        "import sys\n"
        "for n in range(20): print(f'old diagnostic {n}', file=sys.stderr)\n"
        "print('native plugin failed access_token=PRIVATE_TOKEN', file=sys.stderr)\n"
        "print('Authorization: Bearer PRIVATE_BEARER+TAIL/END==', file=sys.stderr)\n"
        "sys.exit(7)\n",
    )
    with pytest.raises(RuntimeError) as caught:
        dsh_login.login(tmp_path / "home", timeout_s=5)
    error = str(caught.value)
    assert "exit status: 7" in error
    assert "native plugin failed" in error
    assert "<redacted>" in error
    assert "PRIVATE_TOKEN" not in error
    assert "PRIVATE_BEARER" not in error
    assert "+TAIL/END==" not in error
    assert "old diagnostic 0" not in error
    assert len(error.splitlines()) <= 9
    assert processes[0].returncode == 7


def test_missing_runtime_reports_its_component(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "deepseek_harness_runtime", None)
    monkeypatch.setattr(sys, "argv", ["rpent-dsh-login", "--dsh-home", str(tmp_path)])
    with pytest.raises(SystemExit) as caught:
        dsh_login.main()
    assert caught.value.code == 1
    error = capsys.readouterr().err
    assert "component 'infra-dsh' requires 'deepseek_harness_runtime'" in error
    assert "install" in error


def test_broken_runtime_preserves_its_import_error(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "deepseek_harness_runtime", raising=False)
    (tmp_path / "deepseek_harness_runtime.py").write_text(
        "import rpent_test_missing_transitive_module\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["rpent-dsh-login", "--dsh-home", str(tmp_path)])
    with pytest.raises(ModuleNotFoundError) as caught:
        dsh_login.main()
    assert caught.value.name == "rpent_test_missing_transitive_module"
