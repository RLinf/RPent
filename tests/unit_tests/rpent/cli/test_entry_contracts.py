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

"""Contract tests for ``rpent.cli.checkout``, ``rpent.cli.entry``, and ``rpent-cli``."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rpent.cli import checkout, entry

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_launcher():
    launcher_path = REPO_ROOT / "cli" / "rpent_cli" / "__init__.py"
    spec = importlib.util.spec_from_file_location("rpent_cli_test_mod", launcher_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fake_checkout(path: Path) -> Path:
    (path / "rpent" / "cli").mkdir(parents=True, exist_ok=True)
    (path / "components").mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text(
        '[project]\nname = "rpent"\n', encoding="utf-8"
    )
    (path / "rpent" / "cli" / "entry.py").write_text("# stub\n", encoding="utf-8")
    return path


def _make_fake_venv(path: Path) -> Path:
    (path / "bin").mkdir(parents=True, exist_ok=True)
    (path / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py = path / "bin" / "python"
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    py.chmod(0o755)
    return path


def test_top_level_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert entry.main([]) == 0
    out = capsys.readouterr().out
    assert "usage: rpent <command> [options]" in out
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
        assert cmd in out

    assert entry.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("rpent ")


def test_direct_robot_flag_rejected_with_migration_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert entry.main(["--robot", "libero"]) == 2
    err = capsys.readouterr().err
    assert "rpent run --robot" in err

    assert entry.main(["unknown-cmd"]) == 2
    assert "unknown command 'unknown-cmd'" in capsys.readouterr().err


def test_checkout_resolution_precedence_cwd_beats_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F20 regression: cwd checkout takes precedence over RPENT_REPO_ROOT."""
    cwd_repo = _make_fake_checkout(tmp_path / "cwd_repo")
    env_repo = _make_fake_checkout(tmp_path / "env_repo")
    explicit_repo = _make_fake_checkout(tmp_path / "explicit_repo")

    monkeypatch.setenv("RPENT_REPO_ROOT", str(env_repo))
    assert checkout.resolve_checkout(cwd=cwd_repo) == cwd_repo.resolve()
    assert (
        checkout.resolve_checkout(explicit_repo, cwd=cwd_repo)
        == explicit_repo.resolve()
    )

    outside = tmp_path / "outside"
    outside.mkdir()
    assert checkout.resolve_checkout(cwd=outside) == env_repo.resolve()

    bad = tmp_path / "not_a_repo"
    bad.mkdir()
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(bad)
    monkeypatch.setenv("RPENT_REPO_ROOT", str(bad))
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(cwd=outside)


def test_extract_flag_value_respects_double_dash_and_errors() -> None:
    val, rest = checkout.extract_flag_value(
        ["--robot", "libero", "--venv", "/v"], "--venv"
    )
    assert val == "/v"
    assert rest == ["--robot", "libero"]

    val2, rest2 = checkout.extract_flag_value(
        ["--venv=/v", "--robot", "libero"], "--venv"
    )
    assert val2 == "/v"
    assert rest2 == ["--robot", "libero"]

    val3, rest3 = checkout.extract_flag_value(["--", "--venv", "/v"], "--venv")
    assert val3 is None
    assert rest3 == ["--", "--venv", "/v"]

    with pytest.raises(ValueError, match="more than once"):
        checkout.extract_flag_value(["--venv", "/a", "--venv=/b"], "--venv")

    with pytest.raises(ValueError, match="requires a directory"):
        checkout.extract_flag_value(["--venv"], "--venv")


def test_reexec_strips_cwd_and_syncs_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F19 & P2-2 regression: bootstrap strips CWD '' and unconditionally sets RPENT_REPO_ROOT."""
    repo = _make_fake_checkout(tmp_path / "repo")
    venv = _make_fake_venv(tmp_path / ".venv-target")
    captured: dict[str, object] = {}

    def fake_exec(cmd, *, env=None) -> int:
        captured["cmd"] = cmd
        captured["env"] = env
        return 0

    monkeypatch.setattr(entry, "exec_process", fake_exec)
    monkeypatch.setenv("RPENT_REPO_ROOT", str(tmp_path / "stale_root"))
    monkeypatch.delenv("_RPENT_REEXEC", raising=False)

    assert (
        entry.main(["run", "--venv", str(venv), "--robot", "libero"], repo_root=repo)
        == 0
    )
    cmd = captured["cmd"]
    env = captured["env"]
    assert isinstance(cmd, list) and isinstance(env, dict)
    assert cmd[0] == str(venv / "bin" / "python")
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in cmd[2]
    assert cmd[3:] == ["run", "--robot", "libero"]
    assert env["RPENT_REPO_ROOT"] == str(repo.resolve())
    assert env["RPENT_CLI_REEXEC"] == str(venv.resolve())


def test_reexec_behavioral_cwd_shadow_package_isolation(tmp_path: Path) -> None:
    """F19 behavioral test: decoy CWD rpent/ package cannot shadow target venv."""
    shadow_cwd = tmp_path / "shadow_cwd"
    shadow_pkg = shadow_cwd / "rpent"
    shadow_pkg.mkdir(parents=True)
    (shadow_pkg / "__init__.py").write_text(
        'raise RuntimeError("CWD shadow package was imported!")\n',
        encoding="utf-8",
    )
    venv_dir = tmp_path / "fake_venv"
    site_pkg = venv_dir / "rpent" / "cli"
    site_pkg.mkdir(parents=True)
    (venv_dir / "rpent" / "__init__.py").write_text("", encoding="utf-8")
    (site_pkg / "__init__.py").write_text("", encoding="utf-8")
    (site_pkg / "entry.py").write_text(
        "def main():\n    import rpent\n    print(rpent.__file__)\n    return 0\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(venv_dir)
    bootstrap = (
        "import sys; "
        "sys.path[:1] == [''] and sys.path.pop(0); "
        "from rpent.cli.entry import main; "
        "raise SystemExit(main())"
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
    assert str(venv_dir / "rpent" / "__init__.py") in proc.stdout


def test_runtime_missing_module_message_distinguishes_venv_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)

    def missing_import(_name: str):
        raise ModuleNotFoundError("No module named 'pydantic_ai'", name="pydantic_ai")

    monkeypatch.setattr(entry.importlib, "import_module", missing_import)

    monkeypatch.setattr(entry, "_is_in_venv", lambda: True)
    assert entry.main(["run", "--robot", "libero"]) == 1
    assert "current virtual environment" in capsys.readouterr().err

    monkeypatch.setattr(entry, "_is_in_venv", lambda: False)
    assert entry.main(["run", "--robot", "libero"]) == 1
    assert "outside an RPent virtual environment" in capsys.readouterr().err


def test_launcher_outside_checkout_help_version_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = _load_launcher()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    assert launcher.main(["--version"]) == 0
    assert "rpent-cli" in capsys.readouterr().out

    assert launcher.main(["--help"]) == 0
    assert "Run inside an RPent checkout" in capsys.readouterr().out

    assert launcher.main(["list"]) == 2
    assert "Could not locate an RPent repository checkout" in capsys.readouterr().err


def test_launcher_delegates_to_checkout_with_root_after_subcommand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _load_launcher()
    repo = _make_fake_checkout(tmp_path / "target_repo")
    (repo / "rpent" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "rpent" / "cli" / "__init__.py").write_text("", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)

    recorded: dict[str, object] = {}

    def fake_entry_main(argv, *, repo_root=None):
        recorded["argv"] = argv
        recorded["repo_root"] = repo_root
        return 0

    fake_pkg = types.ModuleType("rpent.cli.entry")
    fake_pkg.main = fake_entry_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rpent.cli.entry", fake_pkg)

    assert launcher.main(["list", "--root", str(repo)]) == 0
    assert recorded["argv"] == ["list", "--root", str(repo)]
    assert recorded["repo_root"] == repo.resolve()


def test_reexec_sets_virtual_env_path_and_scoped_reexec_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 1 & Bug 3 regression: re-exec propagates VIRTUAL_ENV, PATH, and venv-scoped sentinel."""
    venv_a = tmp_path / ".venv-a"
    venv_b = tmp_path / ".venv-b"
    for venv in (venv_a, venv_b):
        (venv / "bin").mkdir(parents=True)
        py = venv / "bin" / "python"
        py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        py.chmod(0o755)
        (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    # Bug 3: sentinel scoped to venv_a MUST still allow re-exec into venv_b.
    monkeypatch.setenv("RPENT_CLI_REEXEC", str(venv_a.resolve()))
    assert entry._target_runtime_venv(venv_b) == venv_b.resolve()
    assert entry._target_runtime_venv(venv_a) is None

    # Bug 1: _reexec_in_venv sets VIRTUAL_ENV, prepends <venv>/bin to PATH, and sets sentinel.
    captured: dict[str, object] = {}

    def fake_exec(cmd, *, env=None):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env or {})
        return 0

    monkeypatch.setattr(entry, "exec_process", fake_exec)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert entry._reexec_in_venv(venv_b, ["run", "--help"]) == 0
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["VIRTUAL_ENV"] == str(venv_b.resolve())
    assert env["RPENT_CLI_REEXEC"] == str(venv_b.resolve())
    assert env["PATH"].split(":")[0] == str((venv_b / "bin").resolve())


def test_launcher_outside_checkout_delegates_runtime_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 4 regression: outside a checkout, install/doctor NEVER exec into --venv."""
    rpent_cli = _load_launcher()

    outside = tmp_path / "outside"
    outside.mkdir()
    venv = tmp_path / ".venv-target"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    py.chmod(0o755)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    exec_calls: list[list[str]] = []
    monkeypatch.setattr(
        rpent_cli.os,
        "execvpe",
        lambda file, args, env: exec_calls.append(list(args)),
    )
    # Must NOT delegate install or doctor to --venv.
    assert (
        rpent_cli.main(["install", "--infra", "dev", "--venv", str(venv), "--force"])
        == 2
    )
    assert rpent_cli.main(["doctor", "--venv", str(venv)]) == 2
    assert exec_calls == []


def test_bootstrap_mirrors_validation_and_py39_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Pure-Python bootstrap rejects invalid GITHUB_PREFIX before uv and guards Python <3.10."""
    from rpent.install import bootstrap

    repo = _make_fake_checkout(tmp_path / "repo")
    monkeypatch.setattr(bootstrap, "can_run_in_process", lambda: False)
    monkeypatch.setattr(bootstrap, "_find_uv", lambda: "uv")
    monkeypatch.setenv("GITHUB_PREFIX", "not-a-url")

    called = False

    def fake_exec(cmd, *, env=None):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(bootstrap, "exec_process", fake_exec)
    rc = bootstrap.run_install_command(
        ["install", "--infra", "dev", "--use-mirror"], checkout=repo
    )
    assert rc == 1
    assert not called
    assert "GITHUB_PREFIX" in capsys.readouterr().err


def test_runtime_subcommands_dispatch_to_expected_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All four runtime subcommands route to their backing CLI module."""
    calls: list[tuple[str, list[str]]] = []
    expected_modules = {
        "run": "rpent.cli.main",
        "check-llm": "rpent.cli.check_llm",
        "memory": "rpent.cli.memory",
        "flywheel": "rpent.cli.flywheel",
    }

    def fake_import(name: str):
        class _Mod:
            @staticmethod
            def main() -> int:
                calls.append((name, list(sys.argv)))
                return 0

        return _Mod()

    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(entry.importlib, "import_module", fake_import)

    for cmd, mod_name in expected_modules.items():
        calls.clear()
        assert entry.main([cmd, "--flag", "value"]) == 0
        assert calls == [(mod_name, [f"rpent {cmd}", "--flag", "value"])]


def test_entry_and_launcher_import_without_third_party_deps() -> None:
    """Zero-dependency import check under ``python -I``."""
    repo_root = Path(__file__).resolve().parents[4]
    cli_root = repo_root / "cli"
    code = (
        f"import sys; sys.path[:0] = [{str(repo_root)!r}, {str(cli_root)!r}]; "
        "import rpent.cli.entry, rpent.cli.checkout, rpent_cli; "
        "print('ZERO_DEP_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ZERO_DEP_OK" in proc.stdout


def test_bare_venv_outside_checkout_and_direct_subcli_venv_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Outside a checkout, a bare venv reports a clear error; sub-CLIs reject direct --venv."""
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_REPO_ROOT", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(entry, "_is_in_venv", lambda: True)

    def raise_missing(_name: str):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(entry.importlib, "import_module", raise_missing)
    assert entry.main(["run", "--robot", "libero"]) == 1
    err = capsys.readouterr().err
    assert "current virtual environment" in err
    assert "rpent install --robot <name>" in err

    from rpent.cli import memory as memory_cli

    monkeypatch.setattr(sys, "argv", ["rpent memory", "--venv", str(tmp_path)])
    with pytest.raises(SystemExit) as exc_info:
        memory_cli.main()
    assert exc_info.value.code == 2
