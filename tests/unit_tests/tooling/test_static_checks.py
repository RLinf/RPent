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

"""Unit tests for ``tests.tooling.ci_paths``, ``tests.tooling.static_checks``, and ``tests/tooling/run.sh``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.tooling import ci_paths, ci_targets, static_checks

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_ci_paths_is_shared_by_ci_targets() -> None:
    assert "tests/tooling/ci_paths.py" in ci_paths.RUNTIME_GLOBAL_FILES
    assert ci_targets._INSTALL_GLOBAL_PREFIXES is ci_paths.INSTALL_GLOBAL_PREFIXES
    assert ci_targets._INSTALL_GLOBAL_FILES is ci_paths.INSTALL_GLOBAL_FILES
    assert ci_targets._RUNTIME_GLOBAL_FILES is ci_paths.RUNTIME_GLOBAL_FILES
    assert ci_targets._is_component_install_file is ci_paths.is_component_install_file
    assert ci_paths.is_component_install_file("robots/libero/component.toml") is True
    assert (
        ci_paths.is_component_install_file("robots/libero/requirements/base.txt")
        is True
    )
    assert ci_paths.is_component_install_file("robots/libero/robot_spec.py") is False


def test_real_repo_passes_static_checks(capsys) -> None:
    assert static_checks.run_all(REPO_ROOT) == []
    assert static_checks.main(["--root", str(REPO_ROOT)]) == 0
    assert "static checks ok" in capsys.readouterr().out


def test_check_exports_and_lazy_imports(tmp_path: Path) -> None:
    manifest_only = tmp_path / "robots" / "variant"
    manifest_only.mkdir(parents=True)
    (manifest_only / "component.toml").write_text(
        'schema = 2\nname = "robot-variant"\n', encoding="utf-8"
    )
    assert static_checks.check_exports("robots/variant", tmp_path) == []

    broken = tmp_path / "robots" / "broken"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("def broken(:\n", encoding="utf-8")
    syntax_findings = static_checks.check_exports("robots/broken", tmp_path)
    assert len(syntax_findings) == 1
    assert syntax_findings[0].severity == "critical"
    assert syntax_findings[0].rule == "robots/exports"

    missing = tmp_path / "robots" / "missing"
    missing.mkdir(parents=True)
    (missing / "__init__.py").write_text(
        "def get_robot_spec(): ...\n", encoding="utf-8"
    )
    missing_findings = static_checks.check_exports("robots/missing", tmp_path)
    assert len(missing_findings) == 1
    assert missing_findings[0].severity == "major"
    assert "open_session" in missing_findings[0].message

    spec = tmp_path / "robots" / "demo" / "robot_spec.py"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "import mujoco\n",
        encoding="utf-8",
    )
    lazy = static_checks.check_lazy_imports("robots/demo/robot_spec.py", tmp_path)
    assert len(lazy) == 1
    assert lazy[0].line == 4
    assert lazy[0].rule == "robots/lazy-import"


def test_check_packaging_and_e2e_targets_skip_when_tomllib_missing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(static_checks, "tomllib", None)
    assert static_checks.check_packaging(tmp_path) == []
    out_pkg = capsys.readouterr().out
    assert "skipped: pyproject.toml check needs tomllib" in out_pkg

    assert static_checks.check_e2e_targets(tmp_path) == []
    out_e2e = capsys.readouterr().out
    assert "skipped: e2e suite check needs tomllib" in out_e2e


def test_shell_syntax_and_collection_and_cli_failure(tmp_path: Path, capsys) -> None:
    scripts_dir = tmp_path / "tests" / "tooling"
    scripts_dir.mkdir(parents=True)
    bad_sh = scripts_dir / "bad.sh"
    bad_sh.write_text("#!/usr/bin/env bash\nif [[ true; then\n", encoding="utf-8")
    (tmp_path / "rpent-install.sh").write_text(
        "#!/usr/bin/env bash\necho ok\n", encoding="utf-8"
    )

    collected = static_checks.collect_static_shell_scripts(tmp_path)
    assert "rpent-install.sh" in collected
    assert "tests/tooling/bad.sh" in collected

    assert static_checks.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "critical tests/tooling/bad.sh robots/e2e-syntax:" in out


def test_collect_static_shell_scripts_reads_root_ci_paths(tmp_path: Path) -> None:
    (tmp_path / "tests" / "tooling").mkdir(parents=True)
    (tmp_path / "tests" / "tooling" / "ci_paths.py").write_text(
        'INSTALL_GLOBAL_FILES = frozenset({"custom.sh"})\n',
        encoding="utf-8",
    )
    (tmp_path / "custom.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (tmp_path / "rpent-install.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "tooling" / "helper.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    assert static_checks.collect_static_shell_scripts(tmp_path) == [
        "custom.sh",
        "tests/tooling/helper.sh",
    ]


def test_run_sh_layout_static_and_skips_old_python() -> None:
    run_sh = REPO_ROOT / "tests" / "tooling" / "run.sh"

    res_layout = subprocess.run(
        [str(run_sh), "layout"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert res_layout.returncode == 0, res_layout.stderr
    assert "layout ok" in res_layout.stdout

    res_static = subprocess.run(
        [str(run_sh), "static"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert res_static.returncode == 0, res_static.stderr
    assert "static checks ok" in res_static.stdout

    missing_python = str(REPO_ROOT / "tests" / "tooling" / "missing-python")
    res_missing = subprocess.run(
        [str(run_sh), "layout"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHON": missing_python},
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode == 0, res_missing.stderr
    assert f"note: skipping PYTHON='{missing_python}' (not found)" in res_missing.stderr
    assert "layout ok" in res_missing.stdout

    sys_py = Path("/usr/bin/python3")
    if sys_py.is_file():
        ver = subprocess.run(
            [str(sys_py), "-c", "import sys; print(int(sys.version_info < (3, 10)))"],
            capture_output=True,
            text=True,
        )
        if ver.returncode == 0 and ver.stdout.strip() == "1":
            for extra_env in ({}, {"PYTHONOPTIMIZE": "1"}):
                env = {**os.environ, "PYTHON": str(sys_py), **extra_env}
                res_old = subprocess.run(
                    [str(run_sh), "layout"],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                assert res_old.returncode == 0, res_old.stderr
                assert "note: skipping PYTHON='/usr/bin/python3'" in res_old.stderr
                assert "layout ok" in res_old.stdout

    # Current interpreter is >=3.10 in unit test env; ensure run.sh exits 2 on bad command.
    assert sys.version_info >= (3, 10)
    res_usage = subprocess.run(
        [str(run_sh), "unknown"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert res_usage.returncode == 2
    assert "usage:" in res_usage.stderr
