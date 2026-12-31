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

import runpy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
robots_check = runpy.run_path(str(REPO_ROOT / ".agents/skills/robots/check.py"))
robots_driver = runpy.run_path(str(REPO_ROOT / ".agents/skills/robots/driver.py"))


def test_real_repo_passes_exports_lazy_imports_manifests_layout_packaging_and_e2e():
    for robot_dir in sorted((REPO_ROOT / "robots").iterdir()):
        if not robot_dir.is_dir() or robot_dir.name.startswith(("_", ".")):
            continue
        rel = f"robots/{robot_dir.name}"
        assert robots_check["check_exports"](rel, REPO_ROOT) == []
        for entry in (f"{rel}/__init__.py", f"{rel}/robot_spec.py"):
            if (REPO_ROOT / entry).is_file():
                assert robots_check["check_lazy_imports"](entry, REPO_ROOT) == []
    assert robots_check["check_manifests"](REPO_ROOT) == []
    assert robots_check["check_layout"](REPO_ROOT) == []
    assert robots_check["check_packaging"](REPO_ROOT) == []
    assert robots_check["check_e2e_targets"](REPO_ROOT) == []


def test_check_exports_handles_direct_and_lazy_getattr_and_flags_missing(tmp_path):
    direct = tmp_path / "robots" / "direct"
    direct.mkdir(parents=True)
    (direct / "__init__.py").write_text(
        "from robots.direct.spec import get_robot_spec, open_session\n",
        encoding="utf-8",
    )
    assert robots_check["check_exports"]("robots/direct", tmp_path) == []

    lazy = tmp_path / "robots" / "lazy"
    lazy.mkdir(parents=True)
    (lazy / "__init__.py").write_text(
        "__all__ = ['get_robot_spec', 'open_session']\ndef __getattr__(name): ...\n",
        encoding="utf-8",
    )
    assert robots_check["check_exports"]("robots/lazy", tmp_path) == []

    broken = tmp_path / "robots" / "broken"
    broken.mkdir(parents=True)
    (broken / "__init__.py").write_text("def get_robot_spec(): ...\n", encoding="utf-8")
    findings = robots_check["check_exports"]("robots/broken", tmp_path)
    assert len(findings) == 1
    assert "open_session" in findings[0].message


def test_check_lazy_imports_allows_function_and_type_checking_imports(tmp_path):
    mod = tmp_path / "robots" / "demo" / "robot_spec.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "def build():\n"
        "    import mujoco\n"
        "    return mujoco\n",
        encoding="utf-8",
    )
    assert (
        robots_check["check_lazy_imports"]("robots/demo/robot_spec.py", tmp_path) == []
    )

    mod.write_text("import torch\nfrom mujoco import MjModel\n", encoding="utf-8")
    findings = robots_check["check_lazy_imports"]("robots/demo/robot_spec.py", tmp_path)
    assert [f.line for f in findings] == [1, 2]
    assert all(f.rule == "robots/lazy-import" for f in findings)


def test_check_packaging_catches_unpinned_git_unknown_conflict_and_missing_include(
    tmp_path,
):
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
dependencies = ["corepkg @ git+https://github.com/example/corepkg.git"]

[project.optional-dependencies]
demo = ["pkg @ git+https://github.com/example/pkg.git"]

[tool.uv]
conflicts = [[{ extra = "demo" }, { extra = "ghost" }]]

[tool.setuptools.packages.find]
include = ["rpent*"]
""",
        encoding="utf-8",
    )
    findings = robots_check["check_packaging"](tmp_path)
    messages = [f.message for f in findings]
    assert any("[project].dependencies" in m for m in messages)
    assert any("unpinned git dependency" in m for m in messages)
    assert any("unknown extra 'ghost'" in m for m in messages)
    assert any("missing 'robots'" in m for m in messages)

    # Invalid TOML emits a critical finding instead of crashing.
    (tmp_path / "pyproject.toml").write_text("[project\nbroken =", encoding="utf-8")
    bad_toml = robots_check["check_packaging"](tmp_path)
    assert len(bad_toml) == 1
    assert bad_toml[0].severity == "critical"
    assert bad_toml[0].rule == "robots/packaging"


def test_check_e2e_targets_validates_declarative_suite_tomls(tmp_path):
    suites_dir = tmp_path / "tests" / "e2e_tests" / "suites"
    suites_dir.mkdir(parents=True)
    (suites_dir / "broken.toml").write_text('robot = "broken"\n', encoding="utf-8")
    findings = robots_check["check_e2e_targets"](tmp_path)
    assert len(findings) == 2
    assert all(f.rule == "robots/e2e-targets" for f in findings)

    # Unknown component/model, duplicate case name, {gpu1} with gpus=1, and /path/to.
    comp_dir = tmp_path / "robots" / "demo"
    comp_dir.mkdir(parents=True)
    (comp_dir / "component.toml").write_text(
        'schema = 2\nname = "robot-demo"\nprobe = "robots.demo"\n',
        encoding="utf-8",
    )
    (suites_dir / "broken.toml").write_text(
        'component = "robot-ghost"\n'
        "[[cases]]\n"
        'name = "dup"\n'
        'models = ["model-ghost"]\n'
        'args = ["--device", "{gpu1}", "--ckpt", "/path/to/ckpt"]\n'
        "[[cases]]\n"
        'name = "dup"\n',
        encoding="utf-8",
    )
    deep = robots_check["check_e2e_targets"](tmp_path)
    msgs = [f.message for f in deep]
    assert any("robot-ghost" in m for m in msgs)
    assert any("model-ghost" in m for m in msgs)
    assert any("duplicate case name" in m for m in msgs)
    assert any("{gpu1}" in m for m in msgs)
    assert any("/path/to/ckpt" in m for m in msgs)

    # Malformed cases/models/gpus must emit findings instead of crashing,
    # suite-level placeholders must report once, and setup/require_paths are scanned.
    (suites_dir / "broken.toml").write_text(
        'component = "robot-demo"\n'
        'base_args = ["--dir", "/path/to/shared"]\n'
        'require_paths = ["/path/to/asset"]\n'
        "[setup]\n"
        'post_install_cmd = ["tool", "/path/to/setup"]\n'
        "[[cases]]\n"
        'name = "c1"\n'
        'models = "model-not-a-list"\n'
        'gpus = "two"\n'
        "[[cases]]\n"
        'name = "c2"\n'
        "gpus = true\n",
        encoding="utf-8",
    )
    malformed = robots_check["check_e2e_targets"](tmp_path)
    m_msgs = [f.message for f in malformed]
    assert sum("/path/to/shared" in m for m in m_msgs) == 1
    assert any("/path/to/asset" in m for m in m_msgs)
    assert any("/path/to/setup" in m for m in m_msgs)
    assert any("'models' must be a list" in m for m in m_msgs)
    assert sum("'gpus' must be a positive integer" in m for m in m_msgs) == 2

    (suites_dir / "broken.toml").write_text(
        'component = "robot-demo"\ncases = 1\n', encoding="utf-8"
    )
    bad_cases = robots_check["check_e2e_targets"](tmp_path)
    assert any("non-empty list of [[cases]]" in f.message for f in bad_cases)


def test_check_manifests_catches_invalid_component_toml(tmp_path):
    comp = tmp_path / "robots" / "bad" / "component.toml"
    comp.parent.mkdir(parents=True)
    comp.write_text(
        'schema = 2\nname = "robot-bad"\nprobe = "robots.bad"\n'
        'dependencies = ["pkg @ git+https://github.com/example/pkg.git@main"]\n',
        encoding="utf-8",
    )
    findings = robots_check["check_manifests"](tmp_path)
    assert len(findings) == 1
    assert findings[0].rule == "robots/manifest"
    assert "generic branch" in findings[0].message

    # Malformed pyproject.toml inside resolve_targets emits a finding instead of crashing.
    (tmp_path / "robots" / "bad" / "component.toml").write_text(
        'schema = 2\nname = "robot-bad"\nprobe = "robots.bad"\n', encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text("[project\nbroken =", encoding="utf-8")
    cfg_findings = robots_check["check_manifests"](tmp_path)
    assert len(cfg_findings) == 1
    assert cfg_findings[0].rule == "robots/manifest"


def test_check_manifests_skips_when_packaging_missing_in_resolve_targets(
    tmp_path, monkeypatch, capsys
):
    comp = tmp_path / "robots" / "ok" / "component.toml"
    comp.parent.mkdir(parents=True)
    comp.write_text(
        'schema = 2\nname = "robot-ok"\nprobe = "robots.ok"\n', encoding="utf-8"
    )
    import rpent.install.installer as installer_mod

    def missing_pkg(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'packaging'", name="packaging")

    monkeypatch.setattr(installer_mod, "resolve_targets", missing_pkg)
    assert robots_check["check_manifests"](tmp_path) == []
    assert "skipped:" in capsys.readouterr().out


def test_robots_main_checks_exports_when_robot_init_is_deleted(tmp_path, monkeypatch):
    robot_dir = tmp_path / "robots" / "ghost"
    robot_dir.mkdir(parents=True)
    (robot_dir / "robot_spec.py").write_text("x = 1\n", encoding="utf-8")

    route_mod = robots_check["main"].__globals__["route"]
    sel = route_mod.Selection(
        "main", (route_mod.Change("D", "robots/ghost/__init__.py"),), False
    )
    monkeypatch.setattr(route_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(route_mod, "select", lambda area, args: sel)
    monkeypatch.setitem(robots_check["main"].__globals__, "check_manifests", lambda: [])
    monkeypatch.setitem(robots_check["main"].__globals__, "check_layout", lambda: [])
    monkeypatch.setitem(robots_check["main"].__globals__, "check_packaging", lambda: [])
    monkeypatch.setitem(
        robots_check["main"].__globals__, "check_e2e_targets", lambda: []
    )
    assert robots_check["main"]([]) == 1


def test_robots_driver_list_and_dry_run(capsys):
    assert robots_driver["main"](["list"]) == 0
    list_out = capsys.readouterr().out
    assert "libero" in list_out
    assert "metaworld" in list_out

    # Passing --case without --mode defaults to ci mode so the case filter is honored.
    assert robots_driver["main"](["dry-run", "libero", "--case", "pi05"]) == 0
    dry_ci = capsys.readouterr().out
    assert "run_gpu_suite.sh install robot-libero" in dry_ci
    assert "run_gpu_suite.sh eval libero pi05" in dry_ci

    # Explicit --mode legacy with --case fails fast instead of emitting full-suite run.
    try:
        robots_driver["main"](
            ["dry-run", "libero", "--case", "pi05", "--mode", "legacy"]
        )
    except SystemExit as exc:
        assert "does not support --case" in str(exc)
    else:
        raise AssertionError("expected SystemExit for --mode legacy with --case")

    # Pytest mode uses exact RPENT_E2E_CASE and resolves [setup] post_install_cmd via PATH.
    assert (
        robots_driver["main"](
            ["dry-run", "libero", "--case", "pi05", "--mode", "pytest"]
        )
        == 0
    )
    dry_pytest = capsys.readouterr().out
    assert "RPENT_E2E_SUITE=libero RPENT_E2E_CASE=pi05" in dry_pytest
    assert " -k " not in dry_pytest
    assert "reinstall_copy_pkg='rpent-libero'" in dry_pytest
    assert (
        'PATH=".venv-libero-dev/bin:$PATH" libero-download-assets --link ' in dry_pytest
    )
    assert "assets/libero-standard" in dry_pytest

    # External host commands like `uv` and `{python}` placeholders are resolved cleanly.
    assert (
        robots_driver["main"](
            ["dry-run", "robodojo", "--case", "vpp2", "--mode", "pytest"]
        )
        == 0
    )
    dry_robodojo = capsys.readouterr().out
    assert (
        'PATH=".venv-robodojo-dev/bin:$PATH" uv pip install --python .venv-robodojo-dev/bin/python'
        in dry_robodojo
    )
    assert ".venv-robodojo-dev/bin/uv" not in dry_robodojo
    assert "{python}" not in dry_robodojo


def test_check_packaging_and_main_cover_install_cli_and_bootstrap(
    tmp_path, monkeypatch
):
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'dependencies = ["pyyaml"]\n'
        "[tool.setuptools.packages.find]\n"
        'include = ["rpent*", "robots*", "components*"]\n',
        encoding="utf-8",
    )
    (tmp_path / "MANIFEST.in").write_text(
        "include rpent-install.sh\n"
        "recursive-include rpent *\n"
        "recursive-include robots *\n"
        "recursive-include components *\n",
        encoding="utf-8",
    )
    pkg_findings = robots_check["check_packaging"](tmp_path)
    msgs = [f.message for f in pkg_findings]
    assert any("requirements/install.sh" in m for m in msgs)
    assert any("recursive-include cli" in m for m in msgs)

    # Broken requirements/install.sh triggers robots/e2e-syntax and packaging/manifest checks.
    bad_sh = tmp_path / "requirements" / "install.sh"
    bad_sh.parent.mkdir(parents=True)
    bad_sh.write_text("#!/usr/bin/env bash\nif [[ true; then\n", encoding="utf-8")

    route_mod = robots_check["main"].__globals__["route"]
    called: list[str] = []
    sel = route_mod.Selection(
        "main",
        (
            route_mod.Change("M", "requirements/install.sh"),
            route_mod.Change("M", "cli/pyproject.toml"),
            route_mod.Change("M", "rpent/cli/checkout.py"),
        ),
        False,
    )
    monkeypatch.setattr(route_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(route_mod, "select", lambda area, args: sel)
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_manifests",
        lambda: called.append("manifests") or [],
    )
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_packaging",
        lambda: called.append("packaging") or [],
    )
    monkeypatch.setitem(robots_check["main"].__globals__, "check_layout", lambda: [])
    monkeypatch.setitem(
        robots_check["main"].__globals__, "check_e2e_targets", lambda: []
    )
    assert robots_check["main"]([]) == 1
    assert called == ["manifests", "packaging"]


def test_robots_check_ci_static_and_dynamic_ci_targets_sync(
    tmp_path, monkeypatch, capsys
):
    # Real repository passes --ci-static cleanly with zero findings.
    assert robots_check["main"](["--ci-static"]) == 0
    assert "robots: no findings" in capsys.readouterr().out

    # Synthetic repo verifies run_ci_static catches missing export, bad shell syntax
    # on a dynamically declared ci_paths install script, missing MANIFEST.in line,
    # and broken suite TOML — all without any git repo.
    (tmp_path / "tests" / "tooling").mkdir(parents=True)
    (tmp_path / "tests" / "tooling" / "ci_paths.py").write_text(
        'INSTALL_GLOBAL_PREFIXES = ("custom_pkg/",)\n'
        'INSTALL_GLOBAL_FILES = frozenset({"custom_install.sh"})\n'
        "RUNTIME_GLOBAL_FILES = frozenset()\n",
        encoding="utf-8",
    )
    (tmp_path / "custom_install.sh").write_text(
        "#!/usr/bin/env bash\nif [[ true; then\n", encoding="utf-8"
    )
    (tmp_path / "robots" / "broken").mkdir(parents=True)
    (tmp_path / "robots" / "broken" / "__init__.py").write_text(
        "def get_robot_spec(): ...\n", encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'dependencies = ["pyyaml"]\n'
        "[tool.setuptools.packages.find]\n"
        'include = ["rpent*", "robots", "robots.*"]\n',
        encoding="utf-8",
    )
    (tmp_path / "MANIFEST.in").write_text(
        "include rpent-install.sh\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "e2e_tests" / "suites").mkdir(parents=True)
    (tmp_path / "tests" / "e2e_tests" / "suites" / "bad.toml").write_text(
        'component = "robot-missing"\n', encoding="utf-8"
    )

    findings = robots_check["run_ci_static"](tmp_path)
    rules = {f.rule for f in findings}
    assert {
        "robots/exports",
        "robots/packaging",
        "robots/e2e-targets",
        "robots/e2e-syntax",
    } <= rules
    assert any(f.path == "custom_install.sh" for f in findings)

    # main() picks up custom_pkg/ from ci_paths.py for manifest & packaging triggers.
    route_mod = robots_check["main"].__globals__["route"]
    called: list[str] = []
    sel = route_mod.Selection(
        "main", (route_mod.Change("M", "custom_pkg/tool.py"),), False
    )
    monkeypatch.setattr(route_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(route_mod, "select", lambda area, args: sel)
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_manifests",
        lambda: called.append("manifests") or [],
    )
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_packaging",
        lambda: called.append("packaging") or [],
    )
    monkeypatch.setitem(robots_check["main"].__globals__, "check_layout", lambda: [])
    monkeypatch.setitem(
        robots_check["main"].__globals__, "check_e2e_targets", lambda: []
    )
    assert robots_check["main"]([]) == 0
    assert called == ["manifests", "packaging"]


def test_robots_driver_plan_includes_old_path_on_renames(monkeypatch, capsys):
    seen_changed: list[list[str]] = []
    robots_driver["_ensure_repo_on_path"](REPO_ROOT)
    import tests.tooling.ci_targets as ci_targets_mod

    def spy_plan_ci(changed, root):
        seen_changed.append(list(changed))
        return {"suites": [], "install_jobs": [], "eval_jobs": []}

    route_mod = robots_driver["cmd_plan"].__globals__["route"]
    monkeypatch.setattr(
        route_mod,
        "changes",
        lambda base: [
            route_mod.Change("R", "robots/new/foo.py", "robots/libero/foo.py")
        ],
    )
    monkeypatch.setattr(route_mod, "merge_base", lambda base: "abcdef123456")
    monkeypatch.setattr(ci_targets_mod, "plan_ci", spy_plan_ci)
    assert robots_driver["main"](["plan", "--base", "main"]) == 0
    assert seen_changed == [["robots/libero/foo.py", "robots/new/foo.py"]]


def test_robots_driver_check_resources_preserves_caller_gpus_and_rejects_unknown_case(
    monkeypatch, capsys
):
    seen_gpu_lists: list[list[str]] = []

    robots_driver["_ensure_repo_on_path"](REPO_ROOT)
    import tests.e2e_tests.suite as suite_mod

    orig_resolve = suite_mod.resolve_case

    def spy_resolve(suite, case, **kwargs):
        seen_gpu_lists.append(list(kwargs.get("gpus") or []))
        return orig_resolve(suite, case, **kwargs)

    monkeypatch.setattr(suite_mod, "resolve_case", spy_resolve)
    # 2-GPU robodojo case given only --gpus 2 must never probe unallocated GPUs 0 or 1.
    rc = robots_driver["main"](
        ["check-resources", "robodojo", "--case", "vpp2", "--gpus", "2"]
    )
    assert rc == 1
    assert seen_gpu_lists == [["2", "2"]]
    out = capsys.readouterr().out
    assert "needs 2 GPUs (only 1 provided)" in out

    try:
        robots_driver["main"](["check-resources", "libero", "--case", "does-not-exist"])
    except SystemExit as exc:
        assert "unknown case" in str(exc)
    else:
        raise AssertionError("expected SystemExit for unknown --case")


def test_robots_check_ci_runs_static_manifests_and_layout(monkeypatch, capsys):
    called: list[str] = []
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "run_ci_static",
        lambda: called.append("static") or [],
    )
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_manifests",
        lambda: called.append("manifests") or [],
    )
    monkeypatch.setitem(
        robots_check["main"].__globals__,
        "check_layout",
        lambda: called.append("layout") or [],
    )
    assert robots_check["main"](["--ci"]) == 0
    assert called == ["static", "manifests", "layout"]
    assert "robots: no findings" in capsys.readouterr().out


def test_robots_check_e2e_targets_prints_skipped_without_tomllib(
    tmp_path, monkeypatch, capsys
):
    static_mod = robots_check["_static_checks"]
    monkeypatch.setattr(static_mod, "tomllib", None)
    assert robots_check["check_e2e_targets"](tmp_path) == []
    assert "skipped:" in capsys.readouterr().out
