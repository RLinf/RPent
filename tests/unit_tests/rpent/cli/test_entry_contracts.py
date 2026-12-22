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

"""Unit tests for the unified ``rpent`` CLI dispatcher and ``rpent-cli`` launcher."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
import venv as stdlib_venv
from pathlib import Path

import pytest

from rpent.cli import checkout, entry

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_rpent_cli_module():
    path = REPO_ROOT / "cli" / "rpent_cli" / "__init__.py"
    spec = importlib.util.spec_from_file_location("rpent_cli_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_help_version_and_validation_errors(capsys) -> None:
    assert entry.main([]) == 0
    help_out = capsys.readouterr().out
    for cmd in (
        "install",
        "list",
        "check",
        "doctor",
        "run",
        "check-llm",
        "memory",
        "flywheel",
    ):
        assert cmd in help_out

    assert entry.main(["--help"]) == 0
    assert "usage: rpent" in capsys.readouterr().out

    assert entry.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("rpent ")

    assert entry.main(["unknown-cmd"]) == 2
    assert "unknown command 'unknown-cmd'" in capsys.readouterr().err

    assert entry.main(["--venv"]) == 2
    assert "--venv requires a directory argument" in capsys.readouterr().err

    assert entry.main(["--root"]) == 2
    assert "--root requires a directory argument" in capsys.readouterr().err

    assert entry.main(["--root", "/tmp/repo", "run", "--robot", "libero"]) == 2
    assert "--root applies only to install" in capsys.readouterr().err

    assert entry.main(["run", "--root", "/tmp/repo", "--robot", "libero"]) == 2
    assert "--root applies only to install" in capsys.readouterr().err

    assert entry.main(["--venv", "/tmp/a", "list"]) == 2
    assert "--venv is not supported by 'list'" in capsys.readouterr().err

    assert entry.main(["--venv", "/tmp/a", "check", "--all"]) == 2
    assert "--venv is not supported by 'check'" in capsys.readouterr().err

    assert entry.main(["--venv", "/tmp/a", "--venv", "/tmp/b", "doctor"]) == 2
    assert "--venv specified more than once" in capsys.readouterr().err

    assert entry.main(["--venv", "/tmp/a", "install", "--venv", "/tmp/b"]) == 2
    assert "--venv specified more than once" in capsys.readouterr().err

    assert entry.main(["--venv", "/tmp/a", "doctor", "--venv=/tmp/b"]) == 2
    assert "--venv specified more than once" in capsys.readouterr().err

    assert (
        entry.main(["--venv", "/tmp/a", "run", "--venv", "/tmp/b", "--robot", "libero"])
        == 2
    )
    assert "--venv specified more than once" in capsys.readouterr().err


def test_entry_dispatches_install_subcommands_in_process_and_via_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    fake_install = types.ModuleType("rpent.cli.install")
    fake_install.main = lambda argv=None: (seen.append(list(argv or [])), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.cli.install", fake_install)
    monkeypatch.setattr(entry, "_can_run_install_in_process", lambda: True)

    assert entry.main(["install", "--robot", "libero"], repo_root=tmp_path) == 0
    assert seen[-1] == ["--root", str(tmp_path), "install", "--robot", "libero"]

    assert (
        entry.main(["--venv", str(tmp_path / ".venv-a"), "doctor"], repo_root=tmp_path)
        == 0
    )
    assert seen[-1] == [
        "--root",
        str(tmp_path),
        "doctor",
        "--venv",
        str(tmp_path / ".venv-a"),
    ]

    # When packaging is absent (e.g. bare rpent-cli launcher), falls back to
    # rpent.install.bootstrap.run_install_command (pure Python, no bash wrapper).
    monkeypatch.setattr(entry, "_can_run_install_in_process", lambda: False)
    bootstrap_calls: list[tuple[list[str], Path | None]] = []
    fake_bootstrap = types.ModuleType("rpent.install.bootstrap")

    def fake_run_install(argv, *, checkout=None):
        bootstrap_calls.append((list(argv), checkout))
        return 0

    fake_bootstrap.run_install_command = fake_run_install  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.install.bootstrap", fake_bootstrap)

    assert entry.main(["list"], repo_root=tmp_path) == 0
    assert bootstrap_calls[-1] == (["--root", str(tmp_path), "list"], tmp_path)


@pytest.mark.parametrize(
    ("cli_args", "module_name", "expected_argv"),
    [
        (
            ["run", "--robot", "libero"],
            "rpent.cli.main",
            ["rpent", "--robot", "libero"],
        ),
        (["--robot", "libero"], "rpent.cli.main", ["rpent", "--robot", "libero"]),
        (
            ["check-llm", "--planner", "api"],
            "rpent.cli.check_llm",
            ["rpent check-llm", "--planner", "api"],
        ),
        (["memory", "validate"], "rpent.cli.memory", ["rpent memory", "validate"]),
        (["flywheel", "--help"], "rpent.cli.flywheel", ["rpent flywheel", "--help"]),
    ],
)
def test_entry_dispatches_runtime_subcommands_and_direct_flags(
    cli_args: list[str],
    module_name: str,
    expected_argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str]] = []
    fake_mod = types.ModuleType(module_name)
    fake_mod.main = lambda: (captured.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(
        entry.importlib,
        "import_module",
        lambda name: fake_mod if name == module_name else None,
    )

    assert entry.main(cli_args) == 0
    assert captured == [expected_argv]


def test_entry_reexecs_runtime_commands_in_explicit_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    missing = tmp_path / "no-such-venv"
    assert entry.main(["--venv", str(missing), "--robot", "libero"]) == 2
    assert "virtualenv not found" in capsys.readouterr().err

    venv = tmp_path / ".venv-libero"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text("#!/bin/sh\n", encoding="utf-8")

    calls: list[tuple[list[str], dict[str, str]]] = []

    class _ExecCalled(BaseException):
        pass

    def fake_execvpe(file, args, env):
        calls.append((list(args), dict(env)))
        raise _ExecCalled

    monkeypatch.setattr(checkout.os, "name", "posix")
    monkeypatch.setattr(checkout.os, "execvpe", fake_execvpe)
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)
    monkeypatch.setenv("RPENT_REPO_ROOT", str(tmp_path / "stale_root"))

    with pytest.raises(_ExecCalled):
        entry.main(
            ["run", "--venv", str(venv), "--robot", "libero"], repo_root=tmp_path
        )
    cmd = calls[-1][0]
    assert cmd[:2] == [str(py.resolve()), "-c"]
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in cmd[2]
    assert f"root = {str(tmp_path.resolve())!r}" in cmd[2]
    assert cmd[3:] == ["run", "--robot", "libero"]
    assert calls[-1][1]["VIRTUAL_ENV"] == str(venv.resolve())
    assert calls[-1][1][entry._REEXEC_ENV] == str(venv.resolve())
    assert calls[-1][1]["RPENT_REPO_ROOT"] == str(tmp_path.resolve())
    path_entries = calls[-1][1]["PATH"].split(os.pathsep)
    assert path_entries[0] == str(py.resolve().parent)

    # Without a known checkout root, re-exec still strips CWD from sys.path.
    monkeypatch.setattr(entry, "resolve_checkout", lambda **_kw: None)
    with pytest.raises(_ExecCalled):
        entry.main(["run", "--venv", str(venv), "--robot", "libero"])
    assert calls[-1][0][:2] == [str(py.resolve()), "-c"]
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in calls[-1][0][2]
    assert calls[-1][0][3:] == ["run", "--robot", "libero"]

    # Non-POSIX fallback waits through KeyboardInterrupt so child teardown completes.
    class _FakeProc:
        def __init__(self) -> None:
            self.calls = 0

        def wait(self) -> int:
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            return 130

    monkeypatch.setattr(checkout.os, "name", "nt")
    monkeypatch.setattr(checkout.subprocess, "Popen", lambda cmd, env=None: _FakeProc())
    assert checkout.exec_process(["python", "-V"]) == 130


def test_checkout_resolution_precedence_cwd_beats_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _make_checkout(path: Path) -> Path:
        (path / "rpent" / "cli").mkdir(parents=True)
        (path / "components").mkdir(parents=True)
        (path / "pyproject.toml").write_text(
            '[project]\nname = "rpent"\n', encoding="utf-8"
        )
        (path / "rpent" / "cli" / "entry.py").write_text("# stub\n", encoding="utf-8")
        (path / "rpent-install.sh").write_text(
            "#!/usr/bin/env bash\n", encoding="utf-8"
        )
        return path

    cwd_repo = _make_checkout(tmp_path / "cwd_repo")
    env_repo = _make_checkout(tmp_path / "env_repo")
    explicit_repo = _make_checkout(tmp_path / "explicit_repo")
    outside = tmp_path / "outside"
    outside.mkdir()

    monkeypatch.setenv("RPENT_REPO_ROOT", str(env_repo))
    assert checkout.resolve_checkout(cwd=cwd_repo) == cwd_repo.resolve()
    assert (
        checkout.resolve_checkout(explicit_repo, cwd=cwd_repo)
        == explicit_repo.resolve()
    )
    assert checkout.resolve_checkout(cwd=outside) == env_repo.resolve()

    rpent_cli = _load_rpent_cli_module()
    monkeypatch.chdir(cwd_repo)
    assert rpent_cli.CheckoutLauncher.find_checkout_root() == cwd_repo.resolve()
    assert (
        rpent_cli.CheckoutLauncher.find_checkout_root(start=explicit_repo)
        == explicit_repo.resolve()
    )
    monkeypatch.chdir(outside)
    assert rpent_cli.CheckoutLauncher.find_checkout_root() == env_repo.resolve()

    bad = tmp_path / "not_a_repo"
    bad.mkdir()
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(bad)
    monkeypatch.setenv("RPENT_REPO_ROOT", str(bad))
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(cwd=outside)


def test_reexec_cwd_shadow_package_isolation(tmp_path: Path) -> None:
    shadow_cwd = tmp_path / "shadow_cwd"
    shadow_pkg = shadow_cwd / "rpent"
    shadow_pkg.mkdir(parents=True)
    (shadow_pkg / "__init__.py").write_text(
        'raise RuntimeError("CWD shadow package was imported!")\n',
        encoding="utf-8",
    )
    target_site = tmp_path / "target_site"
    (target_site / "rpent" / "cli").mkdir(parents=True)
    (target_site / "rpent" / "__init__.py").write_text("", encoding="utf-8")
    (target_site / "rpent" / "cli" / "__init__.py").write_text("", encoding="utf-8")
    (target_site / "rpent" / "cli" / "entry.py").write_text(
        "def main(_argv=None):\n    import rpent\n    print(rpent.__file__)\n    return 0\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(target_site)
    bootstrap = (
        "import sys; "
        "sys.path[:1] == [''] and sys.path.pop(0); "
        "from rpent.cli.entry import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", bootstrap],
        cwd=shadow_cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert str(target_site / "rpent" / "__init__.py") in proc.stdout


def test_entry_reexec_into_bare_venv_outside_checkout_reports_friendly_error(
    tmp_path: Path,
) -> None:
    bare_venv = tmp_path / "bare-venv"
    stdlib_venv.create(bare_venv, with_pip=False, symlinks=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "RPENT_REPO_ROOT": str(REPO_ROOT),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(REPO_ROOT / 'cli')!r}); "
                "from rpent_cli import main; "
                "raise SystemExit(main(sys.argv[1:]))"
            ),
            "--venv",
            str(bare_venv),
            "run",
            "--robot",
            "libero",
        ],
        cwd=outside,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "No module named 'rpent'" not in proc.stderr
    assert "cannot run `rpent run` in virtualenv" in proc.stderr


def test_rpent_cli_launcher_checkout_discovery_and_zero_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    rpent_cli = _load_rpent_cli_module()

    # Outside any checkout: --version reports launcher, --help succeeds, subcommands exit 2,
    # and explicit --root <checkout> locates the checkout.
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)
    monkeypatch.delenv("RPENT_DEFAULT_ROOT", raising=False)
    assert rpent_cli.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("rpent-cli ")
    assert rpent_cli.main(["--help"]) == 0
    assert "RPent CLI launcher" in capsys.readouterr().out
    assert rpent_cli.main(["install"]) == 2
    assert "Could not locate an RPent repository checkout" in capsys.readouterr().err
    assert rpent_cli.main(["--root", str(REPO_ROOT), "--help"]) == 0
    assert "Environment commands:" in capsys.readouterr().out

    # Inside the real checkout via RPENT_REPO_ROOT: delegates to rpent.cli.entry.
    monkeypatch.setenv("RPENT_REPO_ROOT", str(REPO_ROOT))
    assert rpent_cli.CheckoutLauncher.find_checkout_root() == REPO_ROOT.resolve()
    assert rpent_cli.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("rpent ")
    assert rpent_cli.main(["--help"]) == 0
    assert "Environment commands:" in capsys.readouterr().out

    # Importing rpent.cli.entry and cli/rpent_cli requires only Python stdlib.
    code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(REPO_ROOT / 'cli')!r})",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            "import rpent_cli, rpent.cli.entry",
            "for mod in ('numpy', 'pydantic', 'pydantic_ai', 'yaml'):",
            "    assert mod not in sys.modules, f'unexpected eager import: {mod}'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_post_command_venv_and_root_and_passthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    venv = tmp_path / ".venv-rt"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    reexec_calls: list[tuple[Path, list[str]]] = []

    def fake_reexec(target: Path, args, *, repo_root=None):
        reexec_calls.append((target, list(args)))
        return 0

    monkeypatch.setattr(entry, "_reexec_in_venv", fake_reexec)
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)

    for cmd, extra in (
        ("run", ["--robot", "libero"]),
        ("check-llm", ["--planner", "api"]),
        ("memory", ["validate"]),
        ("flywheel", ["--help"]),
    ):
        assert entry.main([cmd, "--venv", str(venv), *extra]) == 0
        assert reexec_calls[-1] == (venv.resolve(), [cmd, *extra])

    # Direct --robot also supports post-command --venv.
    assert entry.main(["--robot", "libero", "--venv", str(venv)]) == 0
    assert reexec_calls[-1] == (venv.resolve(), ["--robot", "libero"])

    # Pre + post --venv conflicts are rejected.
    assert entry.main(["--venv", str(venv), "check-llm", "--venv", str(venv)]) == 2
    assert "--venv specified more than once" in capsys.readouterr().err

    # Passthrough `-- --venv foo` is NOT intercepted by entry.py.
    captured: list[list[str]] = []
    fake_main = types.ModuleType("rpent.cli.main")
    fake_main.main = lambda: (captured.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(entry.importlib, "import_module", lambda _n: fake_main)
    assert entry.main(["run", "--", "--venv", "foo"]) == 0
    assert captured[-1] == ["rpent", "--", "--venv", "foo"]

    # Post-command --root works for all install subcommands and rejects pre+post duplicates.
    seen_install: list[list[str]] = []
    fake_install = types.ModuleType("rpent.cli.install")
    fake_install.main = lambda argv=None: (seen_install.append(list(argv or [])), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.cli.install", fake_install)
    monkeypatch.setattr(entry, "_can_run_install_in_process", lambda: True)

    for cmd in ("install", "list", "check", "doctor"):
        assert entry.main([cmd, "--root", str(tmp_path)]) == 0
        assert seen_install[-1] == ["--root", str(tmp_path), cmd]
        assert entry.main(["--root", str(tmp_path), cmd, "--root", str(tmp_path)]) == 2
        assert "--root specified more than once" in capsys.readouterr().err


def test_nested_venv_reexec_switches_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv_a = tmp_path / "venv_a"
    venv_b = tmp_path / "venv_b"
    for v in (venv_a, venv_b):
        (v / "bin").mkdir(parents=True)
        (v / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv(entry._REEXEC_ENV, str(venv_a.resolve()))
    assert entry._target_runtime_venv(venv_a) is None
    assert entry._target_runtime_venv(venv_b) == venv_b.resolve()


def test_launcher_outside_checkout_runtime_only_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    rpent_cli = _load_rpent_cli_module()
    outside = tmp_path / "outside"
    outside.mkdir()
    venv = tmp_path / "env_with_rpent"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)
    monkeypatch.delenv("RPENT_DEFAULT_ROOT", raising=False)
    monkeypatch.delenv(rpent_cli._REEXEC_ENV, raising=False)

    exec_calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        rpent_cli.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0),
    )
    monkeypatch.setattr(
        rpent_cli.os,
        "execvpe",
        lambda _f, argv, env: exec_calls.append((list(argv), dict(env))),
    )
    monkeypatch.setattr(rpent_cli.os, "name", "posix")

    # Install/doctor NEVER exec into target --venv outside a checkout.
    assert rpent_cli.main(["install", "--venv", str(venv), "--force"]) == 2
    assert not exec_calls
    capsys.readouterr()
    assert rpent_cli.main(["doctor", "--venv", str(venv)]) == 2
    assert not exec_calls
    capsys.readouterr()

    # Runtime command DOES exec with VIRTUAL_ENV, PATH, and RPENT_CLI_REEXEC set.
    rpent_cli.main(["run", "--venv", str(venv), "--robot", "libero"])
    assert exec_calls
    argv, env = exec_calls[-1]
    assert argv[0] == str(py)
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in argv[2]
    assert env["VIRTUAL_ENV"] == str(venv.resolve())
    assert env[rpent_cli._REEXEC_ENV] == str(venv.resolve())
    assert env["PATH"].split(os.pathsep)[0] == str(py.parent)


def test_bootstrap_mirrors_validation_and_py39_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from rpent.install import bootstrap

    # Python 3.9 must never run rpent.cli.install in-process.
    monkeypatch.setattr(bootstrap.sys, "version_info", (3, 9, 6))
    assert bootstrap.can_run_in_process() is False

    # Invalid GITHUB_PREFIX fails BEFORE invoking uv.
    uv_calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(bootstrap, "_find_uv", lambda: "/fake/uv")
    monkeypatch.setattr(
        bootstrap,
        "exec_process",
        lambda cmd, *, env=None: (uv_calls.append((list(cmd), dict(env or {}))), 0)[1],
    )
    monkeypatch.setenv("GITHUB_PREFIX", "ftp://not-valid")
    rc = bootstrap.run_install_command(["list", "--use-mirror"], checkout=REPO_ROOT)
    assert rc == 1
    assert "GITHUB_PREFIX" in capsys.readouterr().err
    assert not uv_calls

    # Valid mirror + --index-url propagates env and --default-index to uv.
    monkeypatch.setenv("GITHUB_PREFIX", "https://mirror.example")
    monkeypatch.delenv("UV_PYTHON_INSTALL_MIRROR", raising=False)
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    rc = bootstrap.run_install_command(
        ["list", "--use-mirror", "--index-url", "https://pypi.example/simple"],
        checkout=REPO_ROOT,
    )
    assert rc == 0
    assert len(uv_calls) == 1
    cmd, env = uv_calls[0]
    assert "--default-index" in cmd
    assert "https://pypi.example/simple" in cmd
    assert env["GITHUB_PREFIX"] == "https://mirror.example/"
    assert env["UV_PYTHON_INSTALL_MIRROR"].startswith("https://mirror.example/")
    assert env["RPENT_INSTALL_BOOTSTRAP"] == "1"
    assert "RPENT_CALLER_VENV" in env
