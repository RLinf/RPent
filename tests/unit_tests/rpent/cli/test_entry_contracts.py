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
    help_text = capsys.readouterr().out
    assert "usage: rpent <command> [--venv DIR] [options]" in help_text
    assert "alias for" not in help_text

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

    assert (
        entry.main(
            ["--venv", "/tmp/a", "check-llm", "--venv", "/tmp/b", "--planner", "api"]
        )
        == 2
    )
    assert "--venv specified more than once" in capsys.readouterr().err

    assert entry.main(["check-llm", "--root", "/tmp/repo", "--planner", "api"]) == 2
    assert "--root applies only to install" in capsys.readouterr().err

    assert entry.main(["run", "--robot", "libero", "--root", "/tmp/repo"]) == 2
    assert "--root applies only to install" in capsys.readouterr().err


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
        entry.main(
            ["--venv", str(tmp_path / ".venv-a"), "install", "--", "robot-libero"],
            repo_root=tmp_path,
        )
        == 0
    )
    assert seen[-1] == [
        "--root",
        str(tmp_path),
        "install",
        "--venv",
        str(tmp_path / ".venv-a"),
        "--",
        "robot-libero",
    ]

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

    # When packaging is absent (e.g. bare rpent-cli launcher), falls back to rpent-install.sh.
    monkeypatch.setattr(entry, "_can_run_install_in_process", lambda: False)
    fake_checkout = tmp_path / "checkout"
    (fake_checkout / "components").mkdir(parents=True)
    (fake_checkout / "pyproject.toml").write_text(
        "[project]\nname='rpent'\n", encoding="utf-8"
    )
    (fake_checkout / "rpent-install.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    recorded_cmds: list[list[str]] = []

    def fake_exec(cmd, *, env=None):
        recorded_cmds.append(list(cmd))
        return 0

    monkeypatch.setattr(entry, "exec_process", fake_exec)
    assert entry.main(["list"], repo_root=fake_checkout) == 0
    assert recorded_cmds[-1] == [
        "bash",
        str(fake_checkout / "rpent-install.sh"),
        "--root",
        str(fake_checkout),
        "list",
    ]


@pytest.mark.parametrize(
    ("cli_args", "module_name", "expected_argv"),
    [
        (
            ["run", "--robot", "libero"],
            "rpent.cli.main",
            ["rpent run", "--robot", "libero"],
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
    reexec_env_inside: list[str | None] = []
    fake_mod = types.ModuleType(module_name)

    def fake_main() -> int:
        captured.append(list(sys.argv))
        reexec_env_inside.append(os.environ.get(entry._REEXEC_ENV))
        return 0

    fake_mod.main = fake_main  # type: ignore[attr-defined]
    monkeypatch.setenv(entry._REEXEC_ENV, "/tmp/prev-venv")
    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(
        entry.importlib,
        "import_module",
        lambda name: fake_mod if name == module_name else None,
    )

    assert entry.main(cli_args) == 0
    assert captured == [expected_argv]
    assert reexec_env_inside == [None]


def test_venv_own_rpent_ignores_other_active_virtual_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    other_venv = tmp_path / ".venv-other"
    (other_venv / "bin").mkdir(parents=True)
    (other_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(other_venv))
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)

    reexec_called = False

    def fail_reexec(*args, **kwargs):
        nonlocal reexec_called
        reexec_called = True
        return 99

    captured: list[list[str]] = []
    fake_mod = types.ModuleType("rpent.cli.main")
    fake_mod.main = lambda: (captured.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setattr(entry, "_reexec_in_venv", fail_reexec)
    monkeypatch.setattr(
        entry.importlib,
        "import_module",
        lambda name: fake_mod if name == "rpent.cli.main" else None,
    )

    # Without repo_root (i.e. invoked via `<venv-a>/bin/rpent`), VIRTUAL_ENV must not switch venvs.
    assert entry.main(["--robot", "libero"]) == 0
    assert not reexec_called
    assert captured == [["rpent", "--robot", "libero"]]

    # `--venv <active-venv> --version` prints version directly instead of passing --version to main.
    assert entry.main(["--venv", sys.prefix, "--version"]) == 0
    assert capsys.readouterr().out.startswith("rpent ")
    assert entry.main(["--root", str(tmp_path), "--version"]) == 2
    assert "--root applies only to install" in capsys.readouterr().err

    # With repo_root (global launcher), VIRTUAL_ENV triggers re-exec into the active venv.
    assert entry.main(["--robot", "libero"], repo_root=tmp_path) == 99
    assert reexec_called


def test_entry_reexecs_runtime_commands_in_explicit_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    missing = tmp_path / "no-such-venv"
    assert entry.main(["--venv", str(missing), "--robot", "libero"]) == 2
    assert "rpent run --venv <dir> --robot <name>" in capsys.readouterr().err

    assert entry.main(["run", "--venv", str(missing), "--robot", "libero"]) == 2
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
    user_repo_root = str(tmp_path / "user_repo_root")
    monkeypatch.setenv("RPENT_REPO_ROOT", user_repo_root)

    with pytest.raises(_ExecCalled):
        entry.main(
            ["run", "--venv", str(venv), "--robot", "libero"], repo_root=tmp_path
        )
    cmd = calls[-1][0]
    assert cmd[:2] == [str(py.resolve()), "-c"]
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in cmd[2]
    assert f"root = {str(tmp_path.resolve())!r}" in cmd[2]
    assert (
        "importlib.util.find_spec('rpent') is None and sys.path.append(root)" in cmd[2]
    )
    assert cmd[3:] == ["run", "--robot", "libero"]
    assert calls[-1][1]["VIRTUAL_ENV"] == str(venv.resolve())
    assert calls[-1][1][entry._REEXEC_ENV] == str(venv.resolve())
    # User-supplied RPENT_REPO_ROOT must not be overwritten by the launching checkout.
    assert calls[-1][1]["RPENT_REPO_ROOT"] == user_repo_root
    path_entries = calls[-1][1]["PATH"].split(os.pathsep)
    assert path_entries[0] == str(py.resolve().parent)

    # All runtime subcommands accept `--venv` immediately after the subcommand.
    for subcmd, extra in (
        ("check-llm", ["--planner", "api"]),
        ("memory", ["validate"]),
        ("flywheel", ["--help"]),
    ):
        with pytest.raises(_ExecCalled):
            entry.main([subcmd, "--venv", str(venv), *extra], repo_root=tmp_path)
        assert calls[-1][0][3:] == [subcmd, *extra]
        assert calls[-1][1]["VIRTUAL_ENV"] == str(venv.resolve())

    # Duplicate `--venv` or `--root` after any runtime subcommand fails fast.
    assert entry.main(["--venv", str(venv), "check-llm", "--venv", str(venv)]) == 2
    assert "--venv specified more than once" in capsys.readouterr().err
    assert entry.main(["check-llm", "--root", str(tmp_path)]) == 2
    assert "--root applies only to install" in capsys.readouterr().err

    # Without a known checkout root, re-exec still strips CWD from sys.path.
    monkeypatch.setattr(entry, "resolve_checkout", lambda **_kw: None)
    with pytest.raises(_ExecCalled):
        entry.main(["run", "--venv", str(venv), "--robot", "libero"])
    assert calls[-1][0][:2] == [str(py.resolve()), "-c"]
    assert "sys.path[:1] == [''] and sys.path.pop(0)" in calls[-1][0][2]
    assert calls[-1][0][3:] == ["run", "--robot", "libero"]

    # Trailing --venv works across every runtime subcommand, while flags after `--` pass through.
    for cli_args, expected_forwarded in [
        (
            ["run", "--robot", "libero", "--venv", str(venv)],
            ["run", "--robot", "libero"],
        ),
        (
            ["check-llm", "--planner", "api", "--venv", str(venv)],
            ["check-llm", "--planner", "api"],
        ),
        (
            ["memory", "--venv", str(venv), "--memory-dir", "/tmp/m", "validate"],
            ["memory", "--memory-dir", "/tmp/m", "validate"],
        ),
        (
            ["flywheel", "--venv", str(venv), "--help"],
            ["flywheel", "--help"],
        ),
        (
            ["--robot", "libero", "--venv", str(venv)],
            ["--robot", "libero"],
        ),
    ]:
        with pytest.raises(_ExecCalled):
            entry.main(cli_args)
        assert calls[-1][0][3:] == expected_forwarded

    # `--venv` after `--` is preserved verbatim rather than consumed by the dispatcher.
    captured_args: list[list[str]] = []
    fake_flywheel = types.ModuleType("rpent.cli.flywheel")
    fake_flywheel.main = lambda: (captured_args.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setattr(entry, "_target_runtime_venv", lambda _v: None)
    monkeypatch.setattr(
        entry.importlib,
        "import_module",
        lambda name: fake_flywheel if name == "rpent.cli.flywheel" else None,
    )
    assert entry.main(["flywheel", "--", "--venv", "/literal"]) == 0
    assert captured_args == [["rpent flywheel", "--", "--venv", "/literal"]]

    # `--` immediately after a flag is a missing value, not a value that swallows `--`.
    with pytest.raises(ValueError, match="--venv requires a directory argument"):
        checkout.extract_flag_value(["--venv", "--", "--venv", "/literal"], "--venv")
    assert entry.main(["run", "--venv", "--", "--venv", "/literal"]) == 2
    assert "--venv requires a directory argument" in capsys.readouterr().err

    # Runtime subcommands reject any `--root` before `--` with the scope error first.
    for bad_root_argv in (
        ["run", "--robot", "libero", "--root"],
        ["run", "--root="],
        ["run", "--root", "/a", "--root", "/b"],
    ):
        assert entry.main(bad_root_argv) == 2
        assert "--root applies only to install" in capsys.readouterr().err

    # Leading options reject empty values, `--` as value, and duplicate `--root`.
    assert entry.main(["--venv", "", "run", "--robot", "libero"]) == 2
    assert "--venv requires a directory argument" in capsys.readouterr().err
    assert entry.main(["--venv", "--", "run", "--robot", "libero"]) == 2
    assert "--venv requires a directory argument" in capsys.readouterr().err
    assert entry.main(["--root", "", "list"]) == 2
    assert "--root requires a directory argument" in capsys.readouterr().err
    assert entry.main(["--root", "/a", "--root", "/b", "list"]) == 2
    assert "--root specified more than once" in capsys.readouterr().err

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

    # Pre-PR checkout (without rpent/cli/entry.py) matches both resolvers and fails
    # cleanly instead of silently delegating to RPENT_REPO_ROOT.
    old_repo = tmp_path / "old_repo"
    (old_repo / "components").mkdir(parents=True)
    (old_repo / "pyproject.toml").write_text(
        '[project]\nname = "rpent"\n', encoding="utf-8"
    )
    monkeypatch.chdir(old_repo)
    assert checkout.resolve_checkout(cwd=old_repo) == old_repo.resolve()
    assert rpent_cli.CheckoutLauncher.find_checkout_root() == old_repo.resolve()
    assert rpent_cli.CheckoutLauncher.run(["list"]) == 2

    bad = tmp_path / "not_a_repo"
    bad.mkdir()
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(bad)
    monkeypatch.chdir(cwd_repo)
    with pytest.raises(FileNotFoundError, match="not an RPent repository checkout"):
        rpent_cli.CheckoutLauncher.find_checkout_root(start=bad)
    assert rpent_cli.CheckoutLauncher.run(["--root", str(bad), "--help"]) == 2
    monkeypatch.setenv("RPENT_REPO_ROOT", str(bad))
    monkeypatch.setenv("RPENT_DEFAULT_ROOT", str(env_repo))
    with pytest.raises(checkout.CheckoutNotFoundError):
        checkout.resolve_checkout(cwd=outside)
    monkeypatch.chdir(outside)
    with pytest.raises(FileNotFoundError, match="RPENT_REPO_ROOT"):
        rpent_cli.CheckoutLauncher.find_checkout_root()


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
    launching_checkout = tmp_path / "launching_checkout"
    (launching_checkout / "rpent" / "cli").mkdir(parents=True)
    (launching_checkout / "rpent" / "__init__.py").write_text("", encoding="utf-8")
    (launching_checkout / "rpent" / "cli" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    (launching_checkout / "rpent" / "cli" / "entry.py").write_text(
        'raise RuntimeError("launching checkout shadowed editable install!")\n',
        encoding="utf-8",
    )

    # Simulate a PEP 660 editable finder installed after PathFinder in sys.meta_path:
    # appending launching_checkout unconditionally would shadow it, while guarding on
    # find_spec('rpent') preserves target_site.
    bootstrap = (
        "import importlib.machinery, importlib.util, sys\n"
        f"target = {str(target_site)!r}\n"
        "class _EditableFinder:\n"
        "    @classmethod\n"
        "    def find_spec(cls, fullname, path=None, target_mod=None):\n"
        "        if fullname == 'rpent' or fullname.startswith('rpent.'):\n"
        "            return importlib.machinery.PathFinder.find_spec(fullname, [target])\n"
        "        return None\n"
        "sys.meta_path.append(_EditableFinder)\n"
        "sys.path[:1] == [''] and sys.path.pop(0)\n"
        f"root = {str(launching_checkout)!r}\n"
        "importlib.util.find_spec('rpent') is None and sys.path.append(root)\n"
        "from rpent.cli.entry import main\n"
        "raise SystemExit(main(sys.argv[1:]))\n"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, "-S", "-c", bootstrap],
        cwd=shadow_cwd,
        env=clean_env,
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
    assert "cannot run `rpent run` in this Python environment" in proc.stderr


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


def test_subcommand_help_uses_unified_rpent_prog_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rpent.cli import check_llm, memory
    from rpent.cli import main as main_cli

    with pytest.raises(SystemExit) as check_exit:
        check_llm._parser().parse_args(["--help"])
    assert check_exit.value.code == 0
    assert "usage: rpent check-llm" in capsys.readouterr().out

    with pytest.raises(SystemExit) as mem_exit:
        memory._parser().parse_args(["--help"])
    assert mem_exit.value.code == 0
    assert "usage: rpent memory" in capsys.readouterr().out

    epilog = main_cli._build_argparser().epilog or ""
    assert "rpent check-llm" in epilog
    assert "rpent-check-llm" not in epilog

    assert entry.main(["--help"]) == 0
    help_out = capsys.readouterr().out
    assert "usage: rpent <command> [--venv DIR] [options]" in help_out
    assert "rpent --robot <name> [options]  (deprecated;" in help_out
    assert "rpent [--venv DIR] --robot" not in help_out


def test_entry_auto_discovers_default_robot_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from rpent.install import installer

    default_venv = installer.default_venv(tmp_path, ["robot-metaworld"])
    (default_venv / "bin").mkdir(parents=True)
    (default_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    assert entry._default_robot_venv("metaworld", tmp_path) == default_venv

    reexecs: list[tuple[Path, list[str]]] = []

    def fake_reexec(venv: Path, args, *, repo_root=None) -> int:
        reexecs.append((venv, list(args)))
        return 0

    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)
    monkeypatch.setattr(entry, "_reexec_in_venv", fake_reexec)

    # Global launcher auto-discovers `.rpent/venvs/robot-<name>` for `run` and direct flags.
    assert (
        entry.main(
            ["run", "--robot", "metaworld", "--task", "reach-v3"],
            repo_root=tmp_path,
        )
        == 0
    )
    assert reexecs[-1] == (
        default_venv.resolve(),
        ["run", "--robot", "metaworld", "--task", "reach-v3"],
    )

    assert (
        entry.main(["--robot=metaworld", "--task", "reach-v3"], repo_root=tmp_path) == 0
    )
    assert reexecs[-1] == (
        default_venv.resolve(),
        ["--robot=metaworld", "--task", "reach-v3"],
    )

    assert entry.main(["run", "--env", "metaworld"], repo_root=tmp_path) == 0
    assert reexecs[-1] == (default_venv.resolve(), ["run", "--env", "metaworld"])

    # Active VIRTUAL_ENV takes precedence over the default robot venv.
    active_venv = tmp_path / ".venv-active"
    (active_venv / "bin").mkdir(parents=True)
    (active_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("VIRTUAL_ENV", str(active_venv))
    assert entry.main(["run", "--robot", "metaworld"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == active_venv.resolve()

    # Explicit --venv beats both VIRTUAL_ENV and the default robot venv.
    explicit_venv = tmp_path / ".venv-explicit"
    (explicit_venv / "bin").mkdir(parents=True)
    (explicit_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    assert (
        entry.main(
            ["run", "--venv", str(explicit_venv), "--robot", "metaworld"],
            repo_root=tmp_path,
        )
        == 0
    )
    assert reexecs[-1][0] == explicit_venv.resolve()

    # Without repo_root (invoked via a venv's own `rpent`), default venv auto-discovery does not switch venvs.
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    captured: list[list[str]] = []
    fake_mod = types.ModuleType("rpent.cli.main")
    fake_mod.main = lambda: (captured.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setattr(
        entry.importlib,
        "import_module",
        lambda name: fake_mod if name == "rpent.cli.main" else None,
    )
    before = len(reexecs)
    assert entry.main(["run", "--robot", "metaworld"]) == 0
    assert len(reexecs) == before
    assert captured == [["rpent run", "--robot", "metaworld"]]

    # Path traversal names and args after `--` are ignored; missing default env gives robot-specific hint.
    assert entry._extract_robot_name(["--robot", "../escape"]) is None
    assert entry._extract_robot_name(["--", "--robot", "metaworld"]) is None

    def missing_main(_name: str):
        raise ModuleNotFoundError("No module named 'pydantic_ai'", name="pydantic_ai")

    monkeypatch.setattr(entry.importlib, "import_module", missing_main)
    assert entry.main(["run", "--robot", "uninstalled"], repo_root=tmp_path) == 1
    assert "rpent install --robot uninstalled" in capsys.readouterr().err


def test_entry_auto_discovers_default_venvs_for_utility_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import json

    from rpent.install import installer

    # Model-only venv lacks pydantic_ai and must be skipped by `check-llm`.
    model_venv = installer.default_venv(tmp_path, ["model-openpi"])
    (model_venv / "bin").mkdir(parents=True)
    (model_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    # Robot venv installs planner deps (`pydantic_ai`) and an install fingerprint.
    robot_venv = installer.default_venv(tmp_path, ["robot-metaworld"])
    (robot_venv / "bin").mkdir(parents=True)
    (robot_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (robot_venv / "lib" / "python3.12" / "site-packages" / "pydantic_ai").mkdir(
        parents=True
    )
    (robot_venv / "rpent-install.json").write_text(
        json.dumps({"targets": ["robot-metaworld"]}), encoding="utf-8"
    )

    reexecs: list[tuple[Path, list[str]]] = []
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)
    monkeypatch.setattr(
        entry,
        "_reexec_in_venv",
        lambda venv, args, *, repo_root=None: (reexecs.append((venv, list(args))), 0)[
            1
        ],
    )

    assert (
        entry.main(
            ["check-llm", "--planner", "api", "--model", "anthropic:claude-opus-4-8"],
            repo_root=tmp_path,
        )
        == 0
    )
    assert reexecs[-1] == (
        robot_venv.resolve(),
        ["check-llm", "--planner", "api", "--model", "anthropic:claude-opus-4-8"],
    )

    assert (
        entry.main(
            ["memory", "--memory-dir", str(tmp_path), "validate"],
            repo_root=tmp_path,
        )
        == 0
    )
    assert reexecs[-1][0] == robot_venv.resolve()

    # Without a tool-flywheel venv, `flywheel --vlm` and `flywheel --help` fall back
    # to a core-installed default venv, while VLA mode reports `rpent install --tool flywheel`.
    assert (
        entry.main(
            [
                "flywheel",
                "--vlm",
                "--input-root",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out"),
            ],
            repo_root=tmp_path,
        )
        == 0
    )
    assert reexecs[-1][0] == robot_venv.resolve()

    assert entry.main(["flywheel", "--help"], repo_root=tmp_path) == 0
    assert reexecs[-1] == (robot_venv.resolve(), ["flywheel", "--help"])

    # `run --help` without `--robot` falls back to a core-installed default venv,
    # whereas `-- -h` after the option terminator does not trigger help fallback.
    assert entry.main(["run", "--help"], repo_root=tmp_path) == 0
    assert reexecs[-1] == (robot_venv.resolve(), ["run", "--help"])

    def missing_module(_name: str):
        raise ModuleNotFoundError("No module named 'packaging'", name="packaging")

    monkeypatch.setattr(entry.importlib, "import_module", missing_module)
    assert entry.main(["flywheel", "--vla"], repo_root=tmp_path) == 1
    assert "rpent install --tool flywheel" in capsys.readouterr().err

    assert entry.main(["run", "--", "-h"], repo_root=tmp_path) == 1
    assert "rpent install --robot <name>" in capsys.readouterr().err

    # When `tool-flywheel` is installed, it takes precedence for `flywheel`.
    flywheel_venv = installer.default_venv(tmp_path, ["tool-flywheel"])
    (flywheel_venv / "bin").mkdir(parents=True)
    (flywheel_venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")

    assert entry.main(["flywheel", "--help"], repo_root=tmp_path) == 0
    assert reexecs[-1] == (flywheel_venv.resolve(), ["flywheel", "--help"])

    assert entry.main(["flywheel", "--vlm"], repo_root=tmp_path) == 0
    assert reexecs[-1] == (flywheel_venv.resolve(), ["flywheel", "--vlm"])


def test_entry_discovers_composed_default_venvs_and_uses_planner_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import json

    from rpent.install import installer

    reexecs: list[tuple[Path, list[str]]] = []
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv(entry._REEXEC_ENV, raising=False)
    monkeypatch.setattr(
        entry,
        "_reexec_in_venv",
        lambda venv, args, *, repo_root=None: (reexecs.append((venv, list(args))), 0)[
            1
        ],
    )

    # Model-only venv with explicit uses_planner=False is skipped by check-llm even if
    # a stale pydantic_ai directory exists, whereas uses_planner=True is selected without
    # sniffing site-packages.
    non_planner = installer.default_venv(tmp_path, ["model-openpi"])
    (non_planner / "bin").mkdir(parents=True)
    (non_planner / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (non_planner / "lib" / "python3.12" / "site-packages" / "pydantic_ai").mkdir(
        parents=True
    )
    (non_planner / "rpent-install.json").write_text(
        json.dumps({"targets": ["model-openpi"], "uses_planner": False}),
        encoding="utf-8",
    )

    composed = installer.default_venv(tmp_path, ["infra-dev", "robot-metaworld"])
    (composed / "bin").mkdir(parents=True)
    (composed / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (composed / "rpent-install.json").write_text(
        json.dumps(
            {
                "targets": ["infra-dev", "robot-metaworld"],
                "uses_planner": True,
                "components": {"infra-dev": {}, "robot-metaworld": {}},
            }
        ),
        encoding="utf-8",
    )

    assert entry.main(["check-llm", "--planner", "api"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == composed.resolve()

    # A unique composed default venv containing robot-metaworld is discovered by `run`
    # and by legacy direct flags.
    assert entry.main(["run", "--robot", "metaworld"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == composed.resolve()
    assert entry.main(["--robot", "metaworld"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == composed.resolve()

    # A second composed default venv containing robot-metaworld makes selection ambiguous.
    composed_other = installer.default_venv(
        tmp_path, ["robot-metaworld", "tool-flywheel"]
    )
    (composed_other / "bin").mkdir(parents=True)
    (composed_other / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (composed_other / "rpent-install.json").write_text(
        json.dumps(
            {
                "targets": ["robot-metaworld", "tool-flywheel"],
                "uses_planner": True,
                "components": {"robot-metaworld": {}, "tool-flywheel": {}},
            }
        ),
        encoding="utf-8",
    )

    assert entry.main(["run", "--robot", "metaworld"], repo_root=tmp_path) == 2
    err = capsys.readouterr().err
    assert "multiple default environments contain 'robot-metaworld'" in err
    assert "--venv <dir>" in err

    assert entry.main(["--robot", "metaworld"], repo_root=tmp_path) == 2
    assert (
        "multiple default environments contain 'robot-metaworld'"
        in capsys.readouterr().err
    )

    # Installing the exact `robot-metaworld` default venv breaks the tie in its favor.
    exact = installer.default_venv(tmp_path, ["robot-metaworld"])
    (exact / "bin").mkdir(parents=True)
    (exact / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    assert entry.main(["run", "--robot", "metaworld"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == exact.resolve()

    # When multiple default venvs transitively include `tool-flywheel` (without a
    # standalone `.rpent/venvs/tool-flywheel`), `--vlm` and `--help` still resolve
    # cleanly, while VLA export keeps reporting ambiguity.
    libero_a = installer.default_venv(tmp_path, ["robot-libero"])
    (libero_a / "bin").mkdir(parents=True)
    (libero_a / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (libero_a / "rpent-install.json").write_text(
        json.dumps(
            {
                "targets": ["robot-libero"],
                "uses_planner": True,
                "components": {"robot-libero": {}, "tool-flywheel": {}},
            }
        ),
        encoding="utf-8",
    )
    assert entry.main(["flywheel", "--vlm"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == libero_a.resolve()
    assert entry.main(["flywheel", "--help"], repo_root=tmp_path) == 0
    assert reexecs[-1][0] == libero_a.resolve()
    assert entry.main(["flywheel", "--vla"], repo_root=tmp_path) == 2
    assert (
        "multiple default environments contain 'tool-flywheel'"
        in capsys.readouterr().err
    )
