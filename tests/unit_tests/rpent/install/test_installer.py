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

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rpent.cli import install as install_cli
from rpent.install import installer
from rpent.install.errors import InstallError

REPO_ROOT = Path(__file__).resolve().parents[4]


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


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a minimal temporary RPent checkout with two infra components."""
    return _write_repo(tmp_path / "repo")


@pytest.fixture
def mock_uv(monkeypatch: pytest.MonkeyPatch):
    """Patch ``find_uv`` and ``run_command`` with a configurable fake runner."""

    def _setup(
        *,
        python_version: str = "3.11.9",
        freeze_output: str = "numpy==1.26.4\n",
        fail_pip: str | None = None,
        fail_check: str | None = None,
    ) -> list[tuple[list[str], dict[str, str] | None]]:
        commands: list[tuple[list[str], dict[str, str] | None]] = []

        def fake_run(cmd, *, env=None, capture=False, cwd=None, timeout=3600.0):
            commands.append((list(cmd), dict(env) if env is not None else None))
            if cmd[:2] == ["uv", "venv"]:
                _fake_venv(Path(cmd[-1]))
                return ""
            if "platform.python_version()" in " ".join(cmd):
                return f"{python_version}\n"
            if cmd[:3] == ["uv", "pip", "install"] and fail_pip is not None:
                raise InstallError(fail_pip)
            if cmd[:3] == ["uv", "pip", "check"] and fail_check is not None:
                raise InstallError(fail_check)
            if cmd[:3] == ["uv", "pip", "freeze"]:
                return freeze_output
            return ""

        monkeypatch.setattr(installer, "find_uv", lambda: "uv")
        monkeypatch.setattr(installer, "run_command", fake_run)
        return commands

    return _setup


@pytest.mark.parametrize("force", [False, True])
def test_install_rejects_non_empty_non_venv_directory(
    tmp_path, repo, monkeypatch, force
):
    target = tmp_path / "user-data"
    target.mkdir()
    important = target / "notes.txt"
    important.write_text("keep me", encoding="utf-8")

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    with pytest.raises(InstallError, match="not an empty directory or virtualenv"):
        installer.install(["infra-a"], root=repo, venv=target, force=force)
    assert important.read_text(encoding="utf-8") == "keep me"
    assert not (target / "pyvenv.cfg").exists()


def test_install_preserves_overlays_on_rerun_and_forwards_index_and_torch_backend(
    tmp_path, repo, mock_uv
):
    venv = tmp_path / ".venv-a"
    commands = mock_uv()

    fp = installer.install(
        ["infra-a"],
        root=repo,
        venv=venv,
        index_url="https://mirror.example/simple",
        torch_backend="cu126",
        verbose=False,
    )
    assert fp["targets"] == ["infra-a"]
    pip_cmds = [c for c in commands if c[0][:3] == ["uv", "pip", "install"]]
    assert len(pip_cmds) == 2
    for pip_cmd, pip_env in pip_cmds:
        assert "--index-url" in pip_cmd and "https://mirror.example/simple" in pip_cmd
        assert pip_env is not None and pip_env["UV_TORCH_BACKEND"] == "cu126"

    # Re-running the same closure updates in place without nuking overlaid files.
    overlay_marker = venv / "custom-overlay.txt"
    overlay_marker.write_text("kept", encoding="utf-8")
    installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert overlay_marker.read_text(encoding="utf-8") == "kept"

    # Different closure is rejected without --force.
    with pytest.raises(InstallError, match="different environment"):
        installer.install(["infra-b"], root=repo, venv=venv, verbose=False)


@pytest.mark.parametrize(
    ("kwargs", "env_vars", "expected_prefix", "expected_count", "expected_idx"),
    [
        (
            {"github_mirror": "https://mirror.example/"},
            {},
            "https://mirror.example",
            "1",
            0,
        ),
        (
            {"use_mirror": True},
            {},
            installer.DEFAULT_GITHUB_MIRROR,
            "1",
            0,
        ),
        (
            {"use_mirror": True},
            {"RPENT_GITHUB_MIRROR": "https://env-mirror.example/"},
            "https://env-mirror.example",
            "1",
            0,
        ),
        (
            {},
            {
                "RPENT_GITHUB_MIRROR": "https://env-mirror.example",
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.sslVerify",
                "GIT_CONFIG_VALUE_0": "true",
            },
            "https://env-mirror.example",
            "2",
            1,
        ),
    ],
)
def test_install_injects_github_mirror_git_config(
    tmp_path,
    repo,
    mock_uv,
    monkeypatch,
    kwargs,
    env_vars,
    expected_prefix,
    expected_count,
    expected_idx,
):
    monkeypatch.delenv("RPENT_GITHUB_MIRROR", raising=False)
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    commands = mock_uv()
    venv = tmp_path / ".venv-mirror"

    installer.install(["infra-a"], root=repo, venv=venv, verbose=False, **kwargs)
    pip_cmds = [c for c in commands if c[0][:3] == ["uv", "pip", "install"]]
    assert pip_cmds
    pip_env = pip_cmds[0][1]
    assert pip_env is not None
    assert pip_env["GIT_CONFIG_COUNT"] == expected_count
    assert (
        pip_env[f"GIT_CONFIG_KEY_{expected_idx}"]
        == f"url.{expected_prefix}/https://github.com/.insteadOf"
    )
    assert pip_env[f"GIT_CONFIG_VALUE_{expected_idx}"] == "https://github.com/"
    if expected_idx == 1:
        assert pip_env["GIT_CONFIG_KEY_0"] == "http.sslVerify"
        assert pip_env["GIT_CONFIG_VALUE_0"] == "true"


def test_cli_install_forwards_mirror_flags(tmp_path, repo, mock_uv, monkeypatch):
    monkeypatch.delenv("RPENT_GITHUB_MIRROR", raising=False)
    commands = mock_uv()
    venv = tmp_path / ".venv-cli-mirror"
    assert (
        install_cli.main(
            [
                "--root",
                str(repo),
                "install",
                "infra-a",
                "--venv",
                str(venv),
                "--use-mirror",
            ]
        )
        == 0
    )
    pip_env = [c[1] for c in commands if c[0][:3] == ["uv", "pip", "install"]][0]
    assert pip_env is not None
    assert (
        pip_env["GIT_CONFIG_KEY_0"]
        == f"url.{installer.DEFAULT_GITHUB_MIRROR}/https://github.com/.insteadOf"
    )


def test_doctor_warns_on_overlaid_packages_and_fails_on_unknown_python(
    tmp_path, repo, monkeypatch
):
    venv = _fake_venv(tmp_path / ".venv-a")
    fp = _write_valid_fingerprint(repo, venv, "infra-a")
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


def test_cli_list_and_check(repo, capsys):
    assert install_cli.main(["--root", str(repo), "list"]) == 0
    assert "infra-a" in capsys.readouterr().out
    assert install_cli.main(["--root", str(repo), "check", "--all"]) == 0
    assert "infra-a: ok" in capsys.readouterr().out


def test_install_force_restores_previous_venv_on_failure(tmp_path, repo, mock_uv):
    venv = _fake_venv(tmp_path / ".venv-a")
    marker = venv / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    _write_valid_fingerprint(repo, venv, "infra-a")
    mock_uv(fail_pip="network down")

    with pytest.raises(InstallError, match="network down"):
        installer.install(["infra-b"], root=repo, venv=venv, force=True, verbose=False)

    assert marker.read_text(encoding="utf-8") == "original"
    restored = installer.read_fingerprint(venv)
    assert restored is not None and restored["targets"] == ["infra-a"]
    assert not list(tmp_path.glob(".*.replaced-*"))


def test_install_force_replaces_venv_and_cleans_backup_on_success(
    tmp_path, repo, mock_uv
):
    venv = _fake_venv(tmp_path / ".venv-a")
    old_marker = venv / "old.txt"
    old_marker.write_text("stale", encoding="utf-8")
    _write_valid_fingerprint(repo, venv, "infra-a")
    mock_uv(freeze_output="numpy==1.26.4\nscipy==1.14.0\n")

    fp = installer.install(["infra-b"], root=repo, venv=venv, force=True, verbose=False)
    assert fp["targets"] == ["infra-b"]
    assert not old_marker.exists()
    assert not list(tmp_path.glob(".*.replaced-*"))


def test_install_force_accepts_existing_empty_directory(tmp_path, repo, mock_uv):
    empty = tmp_path / ".venv-empty"
    empty.mkdir()
    mock_uv()

    fp = installer.install(
        ["infra-a"], root=repo, venv=empty, force=True, verbose=False
    )
    assert fp["targets"] == ["infra-a"]
    assert (empty / "pyvenv.cfg").is_file()
    assert not list(tmp_path.glob(".*.replaced-*"))

    failing = tmp_path / ".venv-empty-fail"
    failing.mkdir()
    mock_uv(fail_pip="pip failed")
    with pytest.raises(InstallError, match="pip failed"):
        installer.install(
            ["infra-a"], root=repo, venv=failing, force=True, verbose=False
        )
    assert not failing.exists()


def test_install_force_recovers_stale_replacing_backup_on_failure(
    tmp_path, repo, mock_uv
):
    venv = _fake_venv(tmp_path / ".venv-a")
    stale_backup = venv.with_name(f".{venv.name}.replacing")
    _fake_venv(stale_backup)
    (stale_backup / "sentinel.txt").write_text("original", encoding="utf-8")
    mock_uv(fail_pip="pip failed")

    with pytest.raises(InstallError, match="pip failed"):
        installer.install(["infra-a"], root=repo, venv=venv, force=True, verbose=False)
    assert (venv / "sentinel.txt").read_text(encoding="utf-8") == "original"
    assert not stale_backup.exists()


def test_install_removes_newly_created_venv_on_failure(tmp_path, repo, mock_uv):
    venv = tmp_path / ".venv-fresh"
    mock_uv(fail_pip="timed out")

    with pytest.raises(InstallError, match="timed out"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert not venv.exists()


def test_install_rejects_foreign_unrunnable_or_invalid_venv_and_accepts_base_only(
    tmp_path, repo, mock_uv, monkeypatch
):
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
    assert "outside rpent-install" in message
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
    mock_uv()
    fp = installer.install(["infra-a"], root=repo, venv=bare, verbose=False)
    assert fp["targets"] == ["infra-a"]


def test_install_dry_run_and_default_venv_path(repo, monkeypatch, capsys):
    def fail_uv():
        pytest.fail("find_uv must not run during --dry-run")

    monkeypatch.setattr(installer, "find_uv", fail_uv)
    result = installer.install(["infra-b", "infra-a"], root=repo, dry_run=True)

    expected_venv = (repo / ".rpent" / "venvs" / "infra-a+infra-b").resolve()
    assert result["targets"] == ["infra-a", "infra-b"]
    assert Path(result["venv"]) == expected_venv
    assert not expected_venv.exists()
    assert "# Generated by rpent-install for: infra-a infra-b" in result["requirements"]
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
    (robot_dir / "env_server.py").write_text("", encoding="utf-8")
    assert installer.probe_modules("robots.alpha", "robot", source=robot_dir) == (
        "robots.alpha",
        "robots.alpha.robot_spec",
        "robots.alpha.env_server",
    )
    cmd = installer.probe_command(
        Path("/py"), "robots.alpha", "robot", source=robot_dir
    )
    assert cmd[:3] == ["/py", "-I", "-c"]
    assert "import robots.alpha" in cmd[3]
    assert 'importlib.import_module("robots.alpha.robot_spec")' in cmd[3]
    assert 'importlib.import_module("robots.alpha.env_server")' in cmd[3]


def test_doctor_reports_missing_and_empty_fingerprints(tmp_path, repo):
    venv = _fake_venv(tmp_path / ".venv-empty")

    checks = installer.check_installation(venv, root=repo)
    assert len(checks) == 1
    assert checks[0].status == installer.FAIL
    assert installer.FINGERPRINT_NAME in checks[0].message
    assert installer.inspect_installation(venv) is None

    installer.write_fingerprint(venv, {"targets": []})
    checks = installer.check_installation(venv, root=repo)
    assert len(checks) == 1
    assert checks[0].status == installer.FAIL
    assert "no target components" in checks[0].message


def test_doctor_detects_stale_manifests_and_closure_drift(tmp_path, repo, monkeypatch):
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
    assert any(c.status == installer.FAIL and "out of date" in c.message for c in stale)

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
        and "--force" in c.message
        for c in drift
    )


def test_doctor_detects_platform_mismatch_uv_and_probe_failures(
    tmp_path, repo, monkeypatch
):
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


def test_doctor_handles_missing_uv_and_missing_python(tmp_path, repo, monkeypatch):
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


def test_cli_doctor_fingerprint_and_argument_errors(
    tmp_path, repo, monkeypatch, capsys
):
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
    tmp_path, repo, mock_uv, monkeypatch
):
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

    mock_uv()
    fp = installer.install(
        ["infra-a"], root=repo, venv=broken, force=True, verbose=False
    )
    assert fp["targets"] == ["infra-a"]
    assert not marker.exists()


def test_install_rechecks_patch_level_python_after_creating_venv(
    tmp_path, repo, mock_uv
):
    (repo / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "rpent"\npython = ">=3.11.4,<3.12"\n',
        encoding="utf-8",
    )
    venv = tmp_path / ".venv-patch"
    mock_uv(python_version="3.11.2")

    with pytest.raises(InstallError, match="3.11.2"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert not venv.exists()


def test_install_python_flag_and_doctor_fingerprint_outside_checkout(
    tmp_path, repo, mock_uv, monkeypatch, capsys
):
    venv = tmp_path / ".venv-py311"
    commands = mock_uv()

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
    venv_cmds = [c[0] for c in commands if c[0][:2] == ["uv", "venv"]]
    assert venv_cmds and "--python" in venv_cmds[0]
    assert venv_cmds[0][venv_cmds[0].index("--python") + 1] == "3.11"

    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    monkeypatch.delenv("RPENT_DEFAULT_ROOT", raising=False)
    assert install_cli.main(["doctor", "--venv", str(venv), "--fingerprint"]) == 0
    assert "python: 3.11.9" in capsys.readouterr().out


def test_doctor_fails_on_invalid_components_record(tmp_path, repo, monkeypatch):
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


def test_install_and_doctor_fine_grained_override_dep_check(
    tmp_path, repo, mock_uv, monkeypatch, capsys
):
    override_file = repo / "components/infra/a/override.txt"
    override_file.write_text("torch==2.7.0\n", encoding="utf-8")
    (repo / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\n'
        'overrides = ["override.txt"]\ndependencies = []\n',
        encoding="utf-8",
    )
    venv = tmp_path / ".venv-override"
    mock_uv(fail_check="uv pip check should not run when overrides are declared")

    dep_payload: dict[str, list[str]] = {
        "overridden": ["pkg requires torch==2.7.1, but torch 2.7.0 is installed"],
        "other": [],
    }

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(cmd, 0, "numpy==1.26.4\n", "")
        if "-c" in cmd and "importlib.metadata" in cmd[cmd.index("-c") + 1]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(dep_payload), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(installer, "_run_diag", fake_diag)

    # Overridden-only mismatch warns in install() and doctor (WARN), fails in --strict.
    fp = installer.install(["infra-a"], root=repo, venv=venv, verbose=True)
    assert venv.is_dir()
    assert fp["targets"] == ["infra-a"]
    assert "override-induced mismatches" in capsys.readouterr().err

    checks = installer.check_installation(venv, root=repo)
    assert not any(c.status == installer.FAIL for c in checks)
    assert any(
        c.status == installer.WARN and "override-induced mismatches" in c.message
        for c in checks
    )
    strict_checks = installer.check_installation(venv, root=repo, strict=True)
    assert any(
        c.status == installer.FAIL and "override-induced mismatches" in c.message
        for c in strict_checks
    )

    # Non-overridden mismatch fails both install() and doctor (even without --strict).
    dep_payload["other"] = ["foo requires bar>=2.0, which is not installed"]
    checks_fail = installer.check_installation(venv, root=repo, strict=False)
    assert any(
        c.status == installer.FAIL and "non-overridden packages" in c.message
        for c in checks_fail
    )
    with pytest.raises(InstallError, match="non-overridden packages"):
        installer.install(["infra-a"], root=repo, venv=venv, force=True, verbose=False)


def test_override_dep_check_script_classifies_real_dist_metadata(tmp_path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    for pkg, ver, reqs in [
        (
            "consumer",
            "1.0.0",
            [
                "torch==2.7.1",
                "missing-pkg>=1.0",
                "missing-overridden>=1.0",
                'optional-only>=1.0; extra == "dev"',
                'win-only>=1.0; sys_platform == "win32"',
            ],
        ),
        ("torch", "2.7.0", []),
    ]:
        dist_info = site_dir / f"{pkg}-{ver}.dist-info"
        dist_info.mkdir()
        lines = [
            "Metadata-Version: 2.1",
            f"Name: {pkg}",
            f"Version: {ver}",
            *(f"Requires-Dist: {r}" for r in reqs),
        ]
        (dist_info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Run the real script with sys.path pointing at our synthetic site-packages.
    wrapper = (
        f"import sys; sys.path = [{str(site_dir)!r}] + sys.path\n"
        + installer._OVERRIDE_DEP_CHECK_SCRIPT
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            wrapper,
            json.dumps(["torch", "missing-overridden"]),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout)
    assert any("torch" in issue for issue in data["overridden"])
    assert not any("torch" in issue for issue in data["other"])
    assert any("missing-pkg" in issue for issue in data["other"])
    assert any("missing-overridden" in issue for issue in data["other"])
    assert not any("missing-overridden" in issue for issue in data["overridden"])
    assert not any("optional-only" in issue for issue in data["other"])
    if sys.platform != "win32":
        assert not any("win-only" in issue for issue in data["other"])


@pytest.mark.parametrize(
    ("no_symlink", "external_symlink", "freeze_out", "driver_cuda", "expected_substr"),
    [
        (
            True,
            True,
            "numpy==1.26.4\n",
            None,
            "symlinked site-packages files",
        ),
        (
            True,
            False,
            "numpy==1.26.4\n",
            None,
            None,
        ),
        (
            False,
            False,
            "numpy==1.26.4\ntorch==2.6.0+cu128\n",
            None,
            "nvidia-smi is unavailable",
        ),
        (
            False,
            False,
            "numpy==1.26.4\ntorch==2.6.0+cu128\n",
            (12, 4),
            "requires CUDA 12.8",
        ),
        (
            False,
            False,
            "numpy==1.26.4\ntorch==2.6.0+cu128\n",
            (12, 8),
            None,
        ),
    ],
)
def test_doctor_proactive_hints(
    tmp_path,
    repo,
    monkeypatch,
    no_symlink,
    external_symlink,
    freeze_out,
    driver_cuda,
    expected_substr,
):
    if no_symlink:
        (repo / "components/infra/a/component.toml").write_text(
            'schema = 2\nname = "infra-a"\nprobe = "json"\n'
            "no_symlink = true\ndependencies = []\n",
            encoding="utf-8",
        )
    venv = _fake_venv(tmp_path / ".venv-hints")
    if external_symlink:
        cache_file = tmp_path / "uv-cache" / "METADATA"
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text("Name: demo\n", encoding="utf-8")
        dist_dir = venv / "lib/python3.12/site-packages/demo-1.0.dist-info"
        dist_dir.mkdir(parents=True)
        (dist_dir / "METADATA").symlink_to(cache_file)
    _write_valid_fingerprint(
        repo, venv, "infra-a", freeze_sha256=installer.freeze_sha256(freeze_out)
    )
    # Even when UV_LINK_MODE=symlink is in the shell, doctor only warns if
    # site-packages actually contains external symlinks.
    monkeypatch.setenv("UV_LINK_MODE", "symlink")
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    monkeypatch.setattr(installer, "_driver_cuda_version", lambda: driver_cuda)

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(cmd, 0, freeze_out, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(installer, "_run_diag", fake_diag)
    checks = installer.check_installation(venv, root=repo, strict=False)
    if expected_substr is None:
        assert not any(c.status in {installer.WARN, installer.FAIL} for c in checks)
    else:
        assert not any(c.status == installer.FAIL for c in checks)
        assert any(
            c.status == installer.WARN and expected_substr in c.message for c in checks
        )
        strict_checks = installer.check_installation(venv, root=repo, strict=True)
        assert any(
            c.status == installer.FAIL and expected_substr in c.message
            for c in strict_checks
        )


def test_install_overrides_uv_link_mode_for_no_symlink_components(
    tmp_path, repo, mock_uv, monkeypatch
):
    (repo / "components/infra/a/component.toml").write_text(
        'schema = 2\nname = "infra-a"\nprobe = "json"\n'
        "no_symlink = true\ndependencies = []\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("UV_LINK_MODE", "symlink")
    venv = tmp_path / ".venv-nosym"
    commands = mock_uv()

    installer.install(["infra-a"], root=repo, venv=venv, verbose=False)

    pip_envs = [env for cmd, env in commands if cmd[:3] == ["uv", "pip", "install"]]
    assert pip_envs
    assert all(env and env.get("UV_LINK_MODE") == "copy" for env in pip_envs)


def test_resolve_resolution_honors_rpent_github_mirror(repo, monkeypatch):
    from rpent.install.manifest import discover
    from rpent.install.resolve import resolve, resolve_resolution

    catalog = discover(repo)
    resolution = resolve(["infra-a"], catalog)
    captured: list[dict[str, str] | None] = []

    def fake_run(command, *, env=None, capture=False, cwd=None, timeout=0):
        captured.append(env)
        out_path = Path(command[command.index("--output-file") + 1])
        out_path.write_text("numpy==1.26.4\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(installer, "run_command", fake_run)
    monkeypatch.setenv("RPENT_GITHUB_MIRROR", "https://mirror.example.com/")
    resolve_resolution(resolution, root=repo, uv="uv", python="3.12")

    assert len(captured) == 1
    assert captured[0] is not None
    assert captured[0]["GIT_CONFIG_COUNT"] == "1"
    assert (
        captured[0]["GIT_CONFIG_KEY_0"]
        == "url.https://mirror.example.com/https://github.com/.insteadOf"
    )
    assert captured[0]["GIT_CONFIG_VALUE_0"] == "https://github.com/"


def test_rpent_install_sh_reuses_local_python_and_falls_back_to_uv(tmp_path):
    # 1. Local Python with packaging is reused directly without needing uv on PATH.
    local_bin = tmp_path / "local-bin"
    local_bin.mkdir()
    (local_bin / "python3").symlink_to(sys.executable)
    env_local = {
        "PATH": f"{local_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "rpent-install.sh"), "list"],
        env=env_local,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "infra-minimal" in proc.stdout

    # 2. Without any compatible local Python, falls back to uv run with >=3.10,<3.13.
    fallback_bin = tmp_path / "fallback-bin"
    fallback_bin.mkdir()
    uv_stub = fallback_bin / "uv"
    uv_stub.write_text('#!/bin/sh\nprintf "UV_CALLED:%s\\n" "$*"\n', encoding="utf-8")
    uv_stub.chmod(0o755)
    # Provide stub python3 that fails the packaging check so local probe rejects it.
    for name in ("python3", "python3.12", "python3.11", "python3.10"):
        stub = fallback_bin / name
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)
    env_fallback = {
        "PATH": f"{fallback_bin}:/usr/bin:/bin",
        "HOME": str(tmp_path),
    }
    proc_fb = subprocess.run(
        ["bash", str(REPO_ROOT / "rpent-install.sh"), "list"],
        env=env_fallback,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "UV_CALLED:run --no-project --python >=3.10,<3.13" in proc_fb.stdout
    assert "--with packaging" in proc_fb.stdout
    assert "python -m rpent.cli.install" in proc_fb.stdout
    assert "python -P" not in proc_fb.stdout


def test_install_rejects_broken_venv_with_same_closure_fingerprint_without_deleting(
    tmp_path, repo, monkeypatch
):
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


def test_find_uv_rejects_non_executable_override(tmp_path, monkeypatch):
    bad = tmp_path / "not-exec-uv"
    bad.write_text("#!/bin/sh\n", encoding="utf-8")
    bad.chmod(0o644)
    monkeypatch.setenv("RPENT_UV", str(bad))
    with pytest.raises(InstallError, match="is not an executable file"):
        installer.find_uv()


def test_install_auto_rebuilds_on_input_drift_and_recovers_replacing_without_force(
    tmp_path, repo, mock_uv
):
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")
    fp = installer.read_fingerprint(venv)
    assert fp is not None
    fp["requirements_sha256"] = "0" * 64
    installer.write_fingerprint(venv, fp)

    commands = mock_uv(freeze_output="pkg==1.0\n")
    new_fp = installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert new_fp["fingerprint_schema"] == installer.FINGERPRINT_SCHEMA
    assert any(cmd[:2] == ["uv", "venv"] for cmd, _ in commands)
    assert installer.freeze_path(venv).is_file()

    # Simulate an interrupted rebuild that left .replacing behind and retry without --force.
    stale_backup = venv.with_name(f".{venv.name}.replacing")
    venv.rename(stale_backup)
    (stale_backup / "sentinel.txt").write_text("saved", encoding="utf-8")

    mock_uv(fail_pip="network down")
    with pytest.raises(InstallError, match="network down"):
        installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    assert (venv / "sentinel.txt").read_text(encoding="utf-8") == "saved"
    assert not stale_backup.exists()


def test_install_passes_reinstall_after_interrupted_install(tmp_path, repo, mock_uv):
    venv = _fake_venv(tmp_path / ".venv-a")
    installer.requirements_file(venv).write_text(
        f"{installer.REQUIREMENTS_MARKER} infra-a\n", encoding="utf-8"
    )
    commands = mock_uv(freeze_output="pkg==1.0\n")
    installer.install(["infra-a"], root=repo, venv=venv, verbose=False)
    pip_cmds = [
        cmd
        for cmd, _ in commands
        if cmd[:3] == ["uv", "pip", "install"] and "-r" in cmd
    ]
    assert pip_cmds and "--reinstall" in pip_cmds[0]


def test_doctor_strict_promotes_freeze_drift_to_fail(tmp_path, repo, monkeypatch):
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")
    monkeypatch.setattr(installer, "find_uv", lambda: "uv")

    def fake_diag(cmd):
        if cmd[:3] == ["uv", "pip", "freeze"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="extra-pkg==2.0\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(installer, "_run_diag", fake_diag)
    default_checks = installer.check_installation(venv, root=repo, strict=False)
    assert not any(c.status == installer.FAIL for c in default_checks)
    assert any(c.status == installer.WARN for c in default_checks)

    strict_checks = installer.check_installation(venv, root=repo, strict=True)
    assert any(
        c.status == installer.FAIL and "differ from recorded freeze" in c.message
        for c in strict_checks
    )


def test_cli_check_all_empty_catalog_returns_1(tmp_path, capsys):
    repo_empty = tmp_path / "empty-repo"
    (repo_empty / "components").mkdir(parents=True)
    (repo_empty / "pyproject.toml").write_text(
        '[project]\nname = "rpent"\ndependencies = []\n', encoding="utf-8"
    )
    assert install_cli.main(["--root", str(repo_empty), "check", "--all"]) == 1
    assert "no components found" in capsys.readouterr().err


def test_install_replacing_backup_still_rejects_different_closure_without_force(
    tmp_path, repo, monkeypatch
):
    venv = _fake_venv(tmp_path / ".venv-a")
    _write_valid_fingerprint(repo, venv, "infra-a")
    stale_backup = venv.with_name(f".{venv.name}.replacing")
    venv.rename(stale_backup)

    monkeypatch.setattr(installer, "find_uv", lambda: "uv")
    with pytest.raises(InstallError, match="already holds a different environment"):
        installer.install(["infra-b"], root=repo, venv=venv, verbose=False)
    assert venv.is_dir()
    assert not stale_backup.exists()
