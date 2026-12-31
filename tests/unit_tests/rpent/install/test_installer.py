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

"""Unit tests for installer lifecycle, destination guards, doctor, and CLI."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rpent.cli import install as install_cli
from rpent.install import installer
from rpent.install.errors import InstallError


def _write_repo(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "rpent"\ndependencies = ["numpy"]\n'
        '[project.optional-dependencies]\nplanner = ["httpx"]\n',
        encoding="utf-8",
    )
    (tmp_path / "components/infra/a").mkdir(parents=True)
    (tmp_path / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\ndependencies = []\n',
        encoding="utf-8",
    )
    (tmp_path / "components/infra/b").mkdir(parents=True)
    (tmp_path / "components/infra/b/component.toml").write_text(
        'schema = 2\nname = "infra-b"\nprobe = "json"\ndependencies = ["scipy"]\n',
        encoding="utf-8",
    )
    return tmp_path


def _fake_venv(path: Path) -> Path:
    (path / "bin").mkdir(parents=True, exist_ok=True)
    (path / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (path / "bin/python").write_text("#!/bin/sh\n", encoding="utf-8")
    return path


def _write_valid_fingerprint(
    repo: Path, venv: Path, target: str = "infra-a", **overrides
) -> dict:
    catalog = installer.discover(repo)
    resolution = installer.resolve_targets([target], catalog, root=repo)
    fp = {
        "targets": [target],
        "python": "3.11.9",
        "platform": installer.runtime_platform(),
        "components": {
            name: {"manifest_sha256": comp.manifest_sha256}
            for name, comp in resolution.components.items()
        },
        "requirements_sha256": installer.requirements_sha256(
            resolution,
            root=repo,
            core_dependencies=installer.read_core_dependencies(repo),
            planner_dependencies=installer.read_planner_dependencies(repo),
        ),
        "freeze_sha256": installer.freeze_sha256("numpy==1.26.4\n"),
        "installed_at": "2026-01-01T00:00:00Z",
    }
    fp.update(overrides)
    installer.write_fingerprint(venv, fp)
    return fp


def test_install_rejects_non_empty_non_venv_directory(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    target = tmp_path / "user-data"
    target.mkdir()
    important = target / "notes.txt"
    important.write_text("keep me", encoding="utf-8")

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    for force in (False, True):
        with pytest.raises(InstallError, match="not an empty directory or virtualenv"):
            installer.install(["infra-a"], root=repo, venv=target, force=force)
    assert important.read_text(encoding="utf-8") == "keep me"
    assert not (target / "pyvenv.cfg").exists()


def test_install_preserves_overlays_on_rerun_and_forwards_index_and_torch_backend(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = tmp_path / ".venv-a"
    commands: list[tuple[list[str], dict | None]] = []

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        commands.append((list(cmd), env))
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    fp = installer.install(
        ["infra-a"],
        root=repo,
        venv=venv,
        index_url="https://mirror.example/simple",
        torch_backend="cu126",
        verbose=False,
    )
    assert fp["targets"] == ["infra-a"]
    assert fp["uses_planner"] is False
    pip_cmds = [c for c in commands if c[0][:3] == ["uv", "pip", "install"]]
    assert len(pip_cmds) == 2
    for pip_cmd, pip_env in pip_cmds:
        assert (
            "--default-index" in pip_cmd and "https://mirror.example/simple" in pip_cmd
        )
        assert pip_env is not None and pip_env["UV_TORCH_BACKEND"] == "cu126"

    # Re-running the same closure updates in place without nuking overlaid files.
    overlay_marker = venv / "custom-overlay.txt"
    overlay_marker.write_text("kept", encoding="utf-8")
    installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert overlay_marker.read_text(encoding="utf-8") == "kept"

    # Different closure is rejected without --force.
    with pytest.raises(InstallError, match="different environment"):
        installer.install(["infra-b"], root=repo, venv=venv, verbose=False)


def test_doctor_warns_on_overlaid_packages_and_fails_on_unknown_python(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    fp = {
        "targets": ["infra-a"],
        "python": "3.11.9",
        "platform": installer.runtime_platform(),
        "components": {
            "infra-a": {
                "manifest_sha256": installer.discover(repo)
                .components["infra-a"]
                .manifest_sha256
            }
        },
        "requirements_sha256": installer.requirements_sha256(
            installer.resolve_targets(["infra-a"], installer.discover(repo), root=repo),
            root=repo,
            core_dependencies=("numpy",),
            planner_dependencies=("httpx",),
        ),
        "freeze_sha256": installer.freeze_sha256("numpy==1.26.4\n"),
        "installed_at": "2026-01-01T00:00:00Z",
    }
    installer.write_fingerprint(venv, fp)
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(
                cmd, 0, "numpy==1.26.4\nmodelscope==1.0\n", ""
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(installer, "_run_diag", fake_diag)
    checks = installer.check_installation(venv, root=repo)
    assert not any(c.status == installer.FAIL for c in checks)
    assert any(c.status == installer.WARN and "overlaid" in c.message for c in checks)

    # Unknown Python version fails closed.
    fp["python"] = "unknown"
    installer.write_fingerprint(venv, fp)
    checks = installer.check_installation(venv, root=repo)
    assert any(
        c.status == installer.FAIL and "Python version" in c.message for c in checks
    )


def test_current_venv_prefers_virtual_env_and_skips_bootstrap_cache(
    tmp_path, monkeypatch
):
    active = _fake_venv(tmp_path / "active")
    cache = _fake_venv(tmp_path / "uv-cache")
    monkeypatch.setenv("VIRTUAL_ENV", str(cache))
    monkeypatch.setenv("RPENT_INSTALL_BOOTSTRAP", "1")
    monkeypatch.setenv("RPENT_CALLER_VENV", str(active))
    assert installer.current_venv() == active

    monkeypatch.setenv("RPENT_CALLER_VENV", "")
    assert installer.current_venv() is None


def test_cli_list_and_check(tmp_path, capsys):
    repo = _write_repo(tmp_path / "repo")
    assert install_cli.main(["--root", str(repo), "list"]) == 0
    assert "infra-a" in capsys.readouterr().out
    assert install_cli.main(["--root", str(repo), "check", "--all"]) == 0
    assert "infra-a: ok" in capsys.readouterr().out


def test_install_force_restores_previous_venv_on_failure(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    marker = venv / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    _write_valid_fingerprint(repo, venv, "infra-a")

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
            return ""
        if "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        if cmd[:3] == ["uv", "pip", "install"]:
            raise InstallError("network down")
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    with pytest.raises(InstallError, match="network down"):
        installer.install(["infra-b"], root=repo, venv=venv, force=True, verbose=False)

    assert marker.read_text(encoding="utf-8") == "original"
    restored = installer.read_fingerprint(venv)
    assert restored is not None and restored["targets"] == ["infra-a"]
    assert not list(tmp_path.glob(".*.replaced-*"))


def test_install_force_replaces_venv_and_cleans_backup_on_success(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    old_marker = venv / "old.txt"
    old_marker.write_text("stale", encoding="utf-8")
    _write_valid_fingerprint(repo, venv, "infra-a")

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\nscipy==1.14.0\n"
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    fp = installer.install(["infra-b"], root=repo, venv=venv, force=True, verbose=False)
    assert fp["targets"] == ["infra-b"]
    assert not old_marker.exists()
    assert not list(tmp_path.glob(".*.replaced-*"))


def test_install_force_accepts_existing_empty_directory(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    empty = tmp_path / ".venv-empty"
    empty.mkdir()

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    fp = installer.install(
        ["infra-a"], root=repo, venv=empty, force=True, verbose=False
    )
    assert fp["targets"] == ["infra-a"]
    assert fp["uses_planner"] is False
    assert (empty / "pyvenv.cfg").is_file()
    assert not list(tmp_path.glob(".*.replaced-*"))

    failing = tmp_path / ".venv-empty-fail"
    failing.mkdir()

    def fail_pip(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
            return ""
        if "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        if cmd[:3] == ["uv", "pip", "install"]:
            raise InstallError("pip failed")
        return ""

    monkeypatch.setattr(installer, "run_command", fail_pip)
    with pytest.raises(InstallError, match="pip failed"):
        installer.install(
            ["infra-a"], root=repo, venv=failing, force=True, verbose=False
        )
    assert not failing.exists()


def test_install_force_rejects_stale_backup_directory(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    stale_backup = venv.with_name(f".{venv.name}.replaced-{os.getpid()}")
    stale_backup.mkdir()

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    with pytest.raises(InstallError, match="interrupted --force rebuild"):
        installer.install(["infra-a"], root=repo, venv=venv, force=True, verbose=False)
    assert venv.is_dir()


def test_install_removes_newly_created_venv_on_failure(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = tmp_path / ".venv-fresh"

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
            return ""
        if "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        if cmd[:3] == ["uv", "pip", "install"]:
            raise InstallError("timed out")
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    with pytest.raises(InstallError, match="timed out"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert not venv.exists()


def test_install_rejects_foreign_unrunnable_or_invalid_venv_and_accepts_base_only(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-foreign")
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    # Foreign packages (>5) are truncated and mention both external & interrupted venvs.
    monkeypatch.setattr(
        installer,
        "_installed_distributions",
        lambda _: [
            "pip",
            "setuptools",
            "wheel",
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "zeta",
        ],
    )
    with pytest.raises(InstallError) as exc_info:
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    message = str(exc_info.value)
    assert "alpha, beta, delta, epsilon, gamma, and 1 more" in message
    assert "outside `rpent install`" in message
    assert "interrupted" in message
    assert "--force" in message

    # Unrunnable Python interpreter fails cleanly.
    monkeypatch.setattr(installer, "_installed_distributions", lambda _: None)
    with pytest.raises(InstallError, match="cannot be run"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)

    # Corrupt/invalid fingerprint without a components dict requires --force.
    installer.write_fingerprint(venv, {"targets": ["infra-a"]})
    with pytest.raises(InstallError, match="invalid fingerprint"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)

    # A pre-created bare venv with only base distributions is accepted without --force.
    bare = _fake_venv(tmp_path / ".venv-bare")
    monkeypatch.setattr(
        installer, "_installed_distributions", lambda _: ["pip", "setuptools", "wheel"]
    )

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run)
    fp = installer.install(["infra-a"], root=repo, venv=bare, verbose=False)
    assert fp["targets"] == ["infra-a"]
    assert fp["uses_planner"] is False


def test_install_dry_run_and_default_venv_path(tmp_path, monkeypatch, capsys):
    repo = _write_repo(tmp_path / "repo")

    def fail_uv():
        pytest.fail("find_uv must not run during --dry-run")

    monkeypatch.setattr(installer, "find_uv", fail_uv)
    result = installer.install(["infra-b", "infra-a"], root=repo, dry_run=True)

    expected_venv = (repo / ".rpent" / "venvs" / "infra-a+infra-b").resolve()
    assert result["targets"] == ["infra-a", "infra-b"]
    assert Path(result["venv"]) == expected_venv
    assert not expected_venv.exists()
    assert "# Generated by rpent install for: infra-a infra-b" in result["requirements"]
    assert "# Rerun: rpent install --infra a --infra b" in result["requirements"]
    assert "scipy" in result["requirements"]
    assert capsys.readouterr().out == result["requirements"]


def test_probe_modules_and_command_cover_checkout_roles_and_external_modules(tmp_path):
    assert installer.probe_modules("json", "infra") == ("json",)
    assert installer.probe_command(Path("/py"), "json", "infra") == [
        "/py",
        "-I",
        "-c",
        "import json\n",
    ]

    robot_dir = tmp_path / "robots/alpha"
    robot_dir.mkdir(parents=True)
    (robot_dir / "robot_spec.py").write_text("", encoding="utf-8")
    assert installer.probe_modules("robots.alpha", "robot", source=robot_dir) == (
        "robots.alpha",
        "robots.alpha.robot_spec",
    )
    cmd = installer.probe_command(
        Path("/py"), "robots.alpha", "robot", source=robot_dir
    )
    assert cmd[:3] == ["/py", "-I", "-c"]
    assert "import robots.alpha" in cmd[3]
    assert 'importlib.import_module("robots.alpha.robot_spec")' in cmd[3]


def test_doctor_reports_missing_and_empty_fingerprints(tmp_path):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-empty")

    checks = installer.check_installation(venv, root=repo)
    assert len(checks) == 1
    assert checks[0].status == installer.FAIL
    assert installer.FINGERPRINT_NAME in checks[0].message
    assert f"rpent install --robot <name> --venv {venv.resolve()}" in checks[0].message
    assert installer.inspect_installation(venv) is None

    spaced_venv = _fake_venv(tmp_path / "my venv")
    spaced_checks = installer.check_installation(spaced_venv, root=repo)
    assert len(spaced_checks) == 1
    assert spaced_checks[0].status == installer.FAIL
    assert (
        f"rpent install --robot <name> --venv '{spaced_venv.resolve()}'"
        in spaced_checks[0].message
    )

    installer.write_fingerprint(venv, {"targets": []})
    checks = installer.check_installation(venv, root=repo)
    assert len(checks) == 1
    assert checks[0].status == installer.FAIL
    assert "no target components" in checks[0].message


def test_doctor_detects_stale_manifests_and_closure_drift(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(cmd, 0, "numpy==1.26.4\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(installer, "_run_diag", fake_diag)
    clean = installer.check_installation(venv, root=repo)
    assert not any(c.status in {installer.FAIL, installer.WARN} for c in clean)

    # Manifest dependency change triggers requirements_sha256 mismatch.
    manifest = repo / "components/infra/a/component.toml"
    manifest.write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\ndependencies = ["pyyaml"]\n',
        encoding="utf-8",
    )
    stale = installer.check_installation(venv, root=repo)
    assert any(
        c.status == installer.FAIL
        and "out of date" in c.message
        and f"rpent install --infra a --venv {venv.resolve()}" in c.message
        and "--force" not in c.message
        for c in stale
    )

    # Closure change triggers component-set drift with --force repair hint.
    manifest.write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\n'
        'requires = ["infra-b"]\ndependencies = []\n',
        encoding="utf-8",
    )
    drift = installer.check_installation(venv, root=repo)
    assert any(
        c.status == installer.FAIL
        and "different component set" in c.message
        and f"rpent install --infra a --venv {venv.resolve()} --force" in c.message
        for c in drift
    )


def test_doctor_detects_platform_mismatch_uv_and_probe_failures(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a", platform="other-arch")
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(cmd, 1, "", "freeze failed")
        if cmd[:3] == ["uv", "pip", "check"]:
            return subprocess.CompletedProcess(cmd, 1, "", "broken dep")
        return subprocess.CompletedProcess(
            cmd, 1, "", "Traceback\nModuleNotFoundError: No module named 'json'"
        )

    monkeypatch.setattr(installer, "_run_diag", fake_diag)
    checks = installer.check_installation(venv, root=repo)
    assert any(c.status == installer.FAIL and "other-arch" in c.message for c in checks)
    assert any(
        c.status == installer.FAIL and "uv pip freeze failed" in c.message
        for c in checks
    )
    assert any(
        c.status == installer.FAIL
        and "uv pip check failed" in c.message
        and "broken dep" in c.message
        for c in checks
    )
    assert any(
        c.status == installer.FAIL
        and "component 'infra-a' is not importable" in c.message
        and "ModuleNotFoundError" in c.message
        for c in checks
    )


def test_doctor_handles_missing_uv_and_missing_python(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")

    def missing_uv():
        raise InstallError("uv is required")

    monkeypatch.setattr(installer, "find_uv", missing_uv)
    monkeypatch.setattr(
        installer,
        "_run_diag",
        lambda cmd: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    checks = installer.check_installation(venv, root=repo)
    assert not any(c.status == installer.FAIL for c in checks)
    assert any(
        c.status == installer.WARN and "uv is required" in c.message for c in checks
    )
    assert any(
        c.status == installer.OK and "probe infra-a" in c.message for c in checks
    )

    (venv / "bin/python").unlink()
    missing_py = installer.check_installation(venv, root=repo)
    assert any(
        c.status == installer.FAIL and "no Python interpreter" in c.message
        for c in missing_py
    )


def test_cli_doctor_fingerprint_and_argument_errors(tmp_path, monkeypatch, capsys):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")

    assert (
        install_cli.main(
            ["--root", str(repo), "doctor", "--venv", str(venv), "--fingerprint"]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert f"venv: {venv.resolve()}" in out
    assert "sha256: " in out
    assert "targets: ['infra-a']" in out
    assert "components:" in out
    assert "  infra-a:" in out

    empty = _fake_venv(tmp_path / ".venv-empty")
    assert (
        install_cli.main(
            ["--root", str(repo), "doctor", "--venv", str(empty), "--fingerprint"]
        )
        == 1
    )
    assert "no installation fingerprint" in capsys.readouterr().err

    monkeypatch.setattr(install_cli, "current_venv", lambda: None)
    assert install_cli.main(["--root", str(repo), "doctor"]) == 2
    assert "no active virtualenv" in capsys.readouterr().err

    assert install_cli.main(["--root", str(repo), "check", "--all", "infra-a"]) == 2
    assert install_cli.main(["--root", str(repo), "check"]) == 2
    assert install_cli.main(["--root", str(repo), "check", "infra-missing"]) == 1


def test_install_rejects_broken_venv_without_python_and_preserves_directory(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    broken = tmp_path / ".venv-broken"
    broken.mkdir()
    (broken / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    marker = broken / "notes.txt"
    marker.write_text("keep", encoding="utf-8")

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    with pytest.raises(InstallError, match="pyvenv.cfg.*no Python interpreter"):
        installer.install(["infra-a"], root=repo, venv=broken, verbose=False)
    assert broken.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run)
    fp = installer.install(
        ["infra-a"], root=repo, venv=broken, force=True, verbose=False
    )
    assert fp["targets"] == ["infra-a"]
    assert fp["uses_planner"] is False
    assert not marker.exists()


def test_install_rechecks_patch_level_python_after_creating_venv(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    (repo / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "rpent"\npython = ">=3.11.4,<3.12"\n',
        encoding="utf-8",
    )
    venv = tmp_path / ".venv-patch"
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.2\n"
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run)
    with pytest.raises(InstallError, match="3.11.2"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert not venv.exists()


def test_install_python_flag_and_doctor_fingerprint_outside_checkout(
    tmp_path, monkeypatch, capsys
):
    repo = _write_repo(tmp_path / "repo")
    venv = tmp_path / ".venv-py311"
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    seen_venv_cmd: list[str] = []

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if cmd[:2] == ["uv", "venv"]:
            seen_venv_cmd.extend(cmd)
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run)
    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "install",
                "infra-a",
                "--python",
                "3.11",
                "--venv",
                str(venv),
            ]
        )
        == 0
    )
    assert "--python" in seen_venv_cmd
    assert seen_venv_cmd[seen_venv_cmd.index("--python") + 1] == "3.11"

    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_DEFAULT_ROOT", raising=False)
    assert install_cli.main(["doctor", "--venv", str(venv), "--fingerprint"]) == 0
    assert "python: 3.11.9" in capsys.readouterr().out


def test_doctor_fails_on_invalid_components_record(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-bad-fp")
    fp = _write_valid_fingerprint(repo, venv, "infra-a")
    fp["components"] = []
    installer.write_fingerprint(venv, fp)
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(
        installer,
        "_run_diag",
        lambda cmd: subprocess.CompletedProcess(
            cmd,
            0,
            "numpy==1.26.4\n" if cmd[:3] == ["uv", "pip", "freeze"] else "",
            "",
        ),
    )

    checks = installer.check_installation(venv, root=repo)
    assert any(
        c.status == installer.FAIL and "invalid components record" in c.message
        for c in checks
    )


def test_install_and_doctor_downgrade_pip_check_when_overrides_declared(
    tmp_path, monkeypatch, capsys
):
    repo = _write_repo(tmp_path / "repo")
    override_file = repo / "components/infra/a/override.txt"
    override_file.write_text("torch==2.7.0\n", encoding="utf-8")
    (repo / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\n'
        'overrides = ["override.txt"]\ndependencies = []\n',
        encoding="utf-8",
    )
    venv = tmp_path / ".venv-override"
    ran_hard_check = False

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        nonlocal ran_hard_check
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "check"]:
            ran_hard_check = True
            raise InstallError("uv pip check should not hard-fail with overrides")
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "check"]:
            return subprocess.CompletedProcess(
                cmd, 1, "", "pkg requires torch==2.7.1, but torch 2.7.0 is installed"
            )
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(cmd, 0, "numpy==1.26.4\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)
    monkeypatch.setattr(installer, "_run_diag", fake_diag)

    fp = installer.install(["infra-a"], root=repo, venv=venv, verbose=True)
    assert not ran_hard_check
    assert venv.is_dir()
    assert fp["targets"] == ["infra-a"]
    assert fp["uses_planner"] is False
    assert "override-induced mismatches" in capsys.readouterr().err

    checks = installer.check_installation(venv, root=repo)
    assert not any(c.status == installer.FAIL for c in checks)
    assert any(
        c.status == installer.WARN and "override-induced mismatches" in c.message
        for c in checks
    )


def test_install_rejects_broken_venv_with_same_closure_fingerprint_without_deleting(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-dangling")
    _write_valid_fingerprint(repo, venv, "infra-a")
    marker = venv / "keep.txt"
    marker.write_text("do-not-delete", encoding="utf-8")
    (venv / "bin/python").unlink()

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    with pytest.raises(InstallError, match="pyvenv.cfg.*no Python interpreter"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert venv.is_dir()
    assert marker.read_text(encoding="utf-8") == "do-not-delete"


def test_install_no_probe_skips_import_probes_but_writes_fingerprint(
    tmp_path, monkeypatch
):
    repo = _write_repo(tmp_path / "repo")
    venv = tmp_path / ".venv-no-probe"
    commands: list[list[str]] = []

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        commands.append(list(cmd))
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "install",
                "infra-a",
                "--venv",
                str(venv),
                "--no-probe",
            ]
        )
        == 0
    )
    probe_cmds = [c for c in commands if "-I" in c and "-c" in c]
    assert probe_cmds == []
    assert any(c[:3] == ["uv", "pip", "check"] for c in commands)
    fp = installer.read_fingerprint(venv)
    assert fp is not None and fp["targets"] == ["infra-a"]


def test_cli_orthogonal_flags_use_mirror_and_external_runtime_note(
    tmp_path, monkeypatch, capsys
):
    repo = _write_repo(tmp_path / "repo")
    (repo / "robots/demo").mkdir(parents=True)
    (repo / "robots/demo/component.toml").write_text(
        'schema = 2\nname = "robot-demo"\nprobe = "json"\ndependencies = []\n',
        encoding="utf-8",
    )
    (repo / "components/models/remote").mkdir(parents=True)
    (repo / "components/models/remote/component.toml").write_text(
        'schema = 2\nname = "model-remote"\nprobe = "json"\n'
        "external_runtime = true\ndependencies = []\n",
        encoding="utf-8",
    )

    assert install_cli.main(["--root", str(repo), "list"]) == 0
    listed = capsys.readouterr().out
    assert "model-remote" in listed and "[external runtime]" in listed
    assert "[external runtime] installs the RPent RPC adapter only" in listed

    # Empty install without positional or orthogonal selectors returns exit code 2.
    assert install_cli.main(["--root", str(repo), "install"]) == 2
    assert "name at least one component" in capsys.readouterr().err

    # Cross-kind prefixed IDs fail loudly instead of silently double-prefixing.
    assert (
        install_cli.main(["--root", str(repo), "install", "--robot", "sim-demo"]) == 1
    )
    assert "pass --sim demo instead" in capsys.readouterr().err

    # check --use-mirror requires --resolve instead of silently ignoring.
    assert (
        install_cli.main(
            ["--root", str(repo), "check", "--robot", "demo", "--use-mirror"]
        )
        == 2
    )
    assert "--use-mirror requires --resolve" in capsys.readouterr().err

    # Check supports orthogonal selectors, rejects --all combined with selectors,
    # and forwards mirror env when --resolve --use-mirror is passed.
    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "check",
                "--all",
                "--robot",
                "demo",
            ]
        )
        == 2
    )
    assert "--all checks every component" in capsys.readouterr().err

    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "check",
                "--env",
                "demo",
                "--robot",
                "robot-demo",
                "--model",
                "remote",
            ]
        )
        == 0
    )
    assert "robot-demo model-remote: ok" in capsys.readouterr().out

    resolve_envs: list[dict[str, str] | None] = []

    def fake_resolve_resolution(
        resolution,
        *,
        root,
        uv,
        python,
        core_dependencies=(),
        planner_dependencies=(),
        env=None,
    ):
        resolve_envs.append(env)
        return "numpy==1.26.4\n"

    monkeypatch.setattr(install_cli, "find_uv", lambda: "uv")
    monkeypatch.setattr(install_cli, "resolve_resolution", fake_resolve_resolution)
    monkeypatch.delenv("UV_DEFAULT_INDEX", raising=False)
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    monkeypatch.delenv("UV_PYTHON_INSTALL_MIRROR", raising=False)
    monkeypatch.delenv("GITHUB_PREFIX", raising=False)
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)

    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "check",
                "--robot",
                "demo",
                "--resolve",
                "--use-mirror",
            ]
        )
        == 0
    )
    assert (
        "robot-demo: ok, 1 component, uv resolved 1 packages" in capsys.readouterr().out
    )
    assert resolve_envs and resolve_envs[0] is not None
    assert (
        resolve_envs[0]["UV_DEFAULT_INDEX"] == "https://mirrors.aliyun.com/pypi/simple"
    )
    assert resolve_envs[0]["GIT_CONFIG_VALUE_0"] == "https://github.com/"

    venv = tmp_path / ".venv-mirror"
    seen_envs: list[dict[str, str]] = []

    def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        if env is not None and cmd[0] == "uv":
            seen_envs.append(dict(env))
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "run_command", fake_run)

    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "install",
                "--env",
                "demo",
                "--model",
                "remote",
                "--venv",
                str(venv),
                "--use-mirror",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "model-remote install(s) the RPent RPC adapter only" in out
    fp = installer.read_fingerprint(venv)
    assert fp is not None and fp["targets"] == ["model-remote", "robot-demo"]
    assert seen_envs and all(
        env.get("UV_DEFAULT_INDEX") == "https://mirrors.aliyun.com/pypi/simple"
        and env.get("GIT_CONFIG_VALUE_0") == "https://github.com/"
        for env in seen_envs
    )

    # A manifest-declared index-url emits --default-index and is not shadowed by
    # UV_DEFAULT_INDEX when --use-mirror is enabled.
    (repo / "components/infra/custom_idx").mkdir(parents=True)
    (repo / "components/infra/custom_idx/component.toml").write_text(
        'schema = 2\nname = "infra-custom_idx"\nprobe = "json"\n'
        'index-url = "https://manifest.example/simple"\ndependencies = []\n',
        encoding="utf-8",
    )
    seen_manifest_cmds: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run_manifest(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
        seen_manifest_cmds.append((list(cmd), dict(env) if env is not None else None))
        if cmd[:2] == ["uv", "venv"]:
            _fake_venv(Path(cmd[-1]))
        elif "platform.python_version()" in " ".join(cmd):
            return "3.11.9\n"
        elif cmd[:3] == ["uv", "pip", "freeze"]:
            return "numpy==1.26.4\n"
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run_manifest)
    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "install",
                "--infra",
                "custom_idx",
                "--venv",
                str(tmp_path / ".venv-custom-idx"),
                "--use-mirror",
            ]
        )
        == 0
    )
    manifest_pip = [
        (c, e) for c, e in seen_manifest_cmds if c[:3] == ["uv", "pip", "install"]
    ]
    assert manifest_pip and all(
        "--default-index" in c
        and "https://manifest.example/simple" in c
        and (e is None or "UV_DEFAULT_INDEX" not in e)
        for c, e in manifest_pip
    )


def test_requirements_install_sh_help_and_forwarding(tmp_path: Path) -> None:
    import json

    repo_root = Path(__file__).resolve().parents[4]
    script = repo_root / "requirements" / "install.sh"
    assert script.is_file()
    for candidate in (script, repo_root / "rpent-install.sh"):
        syntax = subprocess.run(
            ["bash", "-n", str(candidate)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, syntax.stderr

    # Stub uv so we exercise real requirements/install.sh -> rpent-install.sh
    # forwarding and bootstrap env handling offline.
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    capture_file = tmp_path / "capture.json"
    uv_stub = stub_bin / "uv"
    uv_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"out = {str(capture_file)!r}\n"
        "with open(out, 'w', encoding='utf-8') as f:\n"
        "    json.dump({'argv': sys.argv[1:], 'env': {\n"
        "        k: os.environ.get(k) for k in (\n"
        "            'GITHUB_PREFIX', 'UV_PYTHON_INSTALL_MIRROR', 'UV_DEFAULT_INDEX'\n"
        "        )\n"
        "    }}, f)\n",
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)

    def _run_install_sh(args: list[str], extra_env: dict[str, str] | None = None):
        env = {
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
            "HOME": os.environ.get("HOME", str(tmp_path)),
        }
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            ["bash", str(script), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(capture_file.read_text(encoding="utf-8"))

    # No args and --help delegate directly to rpent.cli.install --help (single source of truth).
    assert _run_install_sh([])["argv"][-1] == "--help"
    assert _run_install_sh(["--help"])["argv"][-1] == "--help"
    assert _run_install_sh(["embodied"])["argv"][-2:] == ["install", "--help"]

    # Default install + --use-mirror + whitespace GITHUB_PREFIX fallback + no -P flag.
    rec = _run_install_sh(
        ["--robot", "libero", "--use-mirror"],
        extra_env={"GITHUB_PREFIX": "   "},
    )
    argv = rec["argv"]
    assert "-P" not in argv
    assert argv[-4:] == ["install", "--robot", "libero", "--use-mirror"]
    assert rec["env"]["GITHUB_PREFIX"] == "https://gh-proxy.com/"
    assert rec["env"]["UV_DEFAULT_INDEX"] == "https://mirrors.aliyun.com/pypi/simple"
    assert rec["env"]["UV_PYTHON_INSTALL_MIRROR"].startswith("https://gh-proxy.com/")

    # Custom GITHUB_PREFIX strips multiple trailing slashes.
    rec_custom = _run_install_sh(
        ["embodied", "--env", "libero", "--use-mirror"],
        extra_env={"GITHUB_PREFIX": "https://mirror.example.org/gh///"},
    )
    assert rec_custom["argv"][-4:] == ["install", "--env", "libero", "--use-mirror"]
    assert rec_custom["env"]["GITHUB_PREFIX"] == "https://mirror.example.org/gh/"

    # Leading --root <dir> and --root=<dir> stay ahead of the subcommand.
    rec_root_install = _run_install_sh(["--root", "/tmp/repo", "--robot", "libero"])
    assert rec_root_install["argv"][-5:] == [
        "--root",
        "/tmp/repo",
        "install",
        "--robot",
        "libero",
    ]
    rec_root_list = _run_install_sh(["--root=/tmp/repo", "list"])
    assert rec_root_list["argv"][-2:] == ["--root=/tmp/repo", "list"]

    # Explicit --index-url under --use-mirror emits --default-index and skips UV_DEFAULT_INDEX.
    rec_custom_idx = _run_install_sh(
        [
            "--robot",
            "libero",
            "--use-mirror",
            "--index-url",
            "https://custom.example/simple",
        ]
    )
    assert "--default-index" in rec_custom_idx["argv"]
    assert (
        rec_custom_idx["argv"][rec_custom_idx["argv"].index("--default-index") + 1]
        == "https://custom.example/simple"
    )
    assert rec_custom_idx["env"]["UV_DEFAULT_INDEX"] is None


def test_force_install_invalid_mirror_env_preserves_existing_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.install.errors import InstallConfigError

    repo = _write_repo(tmp_path / "repo")
    venv = _fake_venv(tmp_path / ".venv-existing")
    sentinel = venv / "keep-me.txt"
    sentinel.write_text("original", encoding="utf-8")

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    monkeypatch.setenv("GITHUB_PREFIX", "gh-proxy.com")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    with pytest.raises(InstallConfigError, match="GITHUB_PREFIX"):
        installer.install(
            ["infra-a"],
            root=repo,
            venv=venv,
            force=True,
            use_mirror=True,
            verbose=False,
        )
    assert sentinel.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob(f".{venv.name}.replaced-*"))

    monkeypatch.delenv("GITHUB_PREFIX", raising=False)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "not-an-int")
    with pytest.raises(InstallConfigError, match="GIT_CONFIG_COUNT"):
        installer.install(
            ["infra-a"],
            root=repo,
            venv=venv,
            force=True,
            use_mirror=True,
            verbose=False,
        )
    assert sentinel.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob(f".{venv.name}.replaced-*"))


def test_install_cli_help_uses_unified_prog_and_hides_env_alias(capsys) -> None:
    from rpent.cli import install as install_cli

    with pytest.raises(SystemExit) as exit_info:
        install_cli.build_parser().parse_args(["install", "--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "usage: rpent install" in out
    assert "--robot NAME" in out
    assert "--env" not in out

    with pytest.raises(SystemExit) as doctor_exit:
        install_cli.build_parser().parse_args(["doctor", "--help"])
    assert doctor_exit.value.code == 0
    doctor_out = capsys.readouterr().out
    assert "usage: rpent doctor" in doctor_out
    assert "--robot NAME" in doctor_out
    assert "--env" not in doctor_out

    # Backward-compatible --env alias still parses into args.robots.
    parsed = install_cli.build_parser().parse_args(["install", "--env", "libero"])
    assert parsed.robots == ["libero"]


def test_cli_doctor_supports_default_robot_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from rpent.cli import install as install_cli

    repo = _write_repo(tmp_path / "repo")
    (repo / "robots/demo").mkdir(parents=True)
    (repo / "robots/demo/component.toml").write_text(
        'schema = 2\nname = "robot-demo"\nprobe = "json"\ndependencies = []\n',
        encoding="utf-8",
    )
    robot_venv = installer.default_venv(repo, ["robot-demo"])
    _fake_venv(robot_venv)
    installer.write_fingerprint(
        robot_venv,
        {"targets": ["robot-demo"], "python": "3.12.0"},
    )
    other_venv = _fake_venv(tmp_path / ".venv-other")
    monkeypatch.setenv("VIRTUAL_ENV", str(other_venv))

    seen_venvs: list[Path] = []
    monkeypatch.setattr(
        install_cli,
        "check_installation",
        lambda venv, *, root=None: (
            seen_venvs.append(Path(venv)),
            [installer.Check("ok", "targets: robot-demo")],
        )[1],
    )

    # `--robot` always targets the default robot venv even when VIRTUAL_ENV is active.
    assert install_cli.main(["--root", str(repo), "doctor", "--robot", "demo"]) == 0
    assert seen_venvs == [robot_venv]
    assert "ok   targets: robot-demo" in capsys.readouterr().out

    assert (
        install_cli.main(
            ["--root", str(repo), "doctor", "--robot", "demo", "--fingerprint"]
        )
        == 0
    )
    assert f"venv: {robot_venv.resolve()}" in capsys.readouterr().out

    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "doctor",
                "--venv",
                str(robot_venv),
                "--robot",
                "demo",
            ]
        )
        == 2
    )
    assert "--venv and --robot cannot be combined" in capsys.readouterr().err

    # Non-robot prefixes advise `--venv <dir>` rather than nonexistent flags.
    assert install_cli.main(["--root", str(repo), "doctor", "--robot", "sim-demo"]) == 1
    sim_err = capsys.readouterr().err
    assert "pass --venv <dir>" in sim_err
    assert "--sim" not in sim_err

    # Unknown names and path traversal fail fast with known robot components.
    for bad in ("unknown", "../escape", "robot-/../../../tmp"):
        assert install_cli.main(["--root", str(repo), "doctor", "--robot", bad]) == 1
        err = capsys.readouterr().err
        assert "unknown robot component" in err
        assert "robot-demo" in err


def test_cli_doctor_discovers_composed_default_robot_venv_and_reports_ambiguity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from rpent.cli import install as install_cli

    repo = _write_repo(tmp_path / "repo")
    (repo / "robots/demo").mkdir(parents=True)
    (repo / "robots/demo/component.toml").write_text(
        'schema = 2\nname = "robot-demo"\nprobe = "json"\nplanner = true\ndependencies = []\n',
        encoding="utf-8",
    )

    seen_venvs: list[Path] = []
    monkeypatch.setattr(
        install_cli,
        "check_installation",
        lambda venv, *, root=None: (
            seen_venvs.append(Path(venv)),
            [installer.Check("ok", "targets: infra-a, robot-demo")],
        )[1],
    )

    composed_a = installer.default_venv(repo, ["infra-a", "robot-demo"])
    _fake_venv(composed_a)
    installer.write_fingerprint(
        composed_a,
        {
            "targets": ["infra-a", "robot-demo"],
            "uses_planner": True,
            "python": "3.12.0",
        },
    )

    # Without an exact robot-demo venv, doctor finds the unique composed default venv.
    assert install_cli.main(["--root", str(repo), "doctor", "--robot", "demo"]) == 0
    assert seen_venvs[-1] == composed_a

    # A second composed default venv containing robot-demo triggers a clear ambiguity error.
    composed_b = installer.default_venv(repo, ["infra-b", "robot-demo"])
    _fake_venv(composed_b)
    installer.write_fingerprint(
        composed_b,
        {
            "targets": ["infra-b", "robot-demo"],
            "uses_planner": True,
            "python": "3.12.0",
        },
    )

    assert install_cli.main(["--root", str(repo), "doctor", "--robot", "demo"]) == 1
    err = capsys.readouterr().err
    assert "multiple default environments contain 'robot-demo'" in err
    assert "--venv <dir>" in err

    # Exact `.rpent/venvs/robot-demo` takes precedence over composed default venvs.
    exact = installer.default_venv(repo, ["robot-demo"])
    _fake_venv(exact)
    installer.write_fingerprint(
        exact,
        {"targets": ["robot-demo"], "uses_planner": True, "python": "3.12.0"},
    )
    assert install_cli.main(["--root", str(repo), "doctor", "--robot", "demo"]) == 0
    assert seen_venvs[-1] == exact
