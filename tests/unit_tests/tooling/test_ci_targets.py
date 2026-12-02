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

"""Unit tests for fine-grained CI target selection and multi-GPU suite parsing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.e2e_tests.suite import (
    _print_install_meta,
    component_cache_hash,
    resolve_value,
)
from tests.e2e_tests.suite import (
    main as suite_main,
)
from tests.tooling.ci_targets import plan_ci

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_docs_only_skips_all_install_and_eval_jobs() -> None:
    plan = plan_ci(
        [
            "docs/source-en/rst_source/development/testing.rst",
            "README.md",
            "tests/unit_tests/rpent/install/test_installer.py",
        ],
        REPO_ROOT,
        environ={},
    )
    assert plan["install_jobs"] == []
    assert plan["eval_jobs"] == []
    assert plan["suites"] == []


def test_single_model_runtime_change_runs_only_matching_eval_case_cached() -> None:
    plan = plan_ci(
        ["components/models/awomo05/server.py"],
        REPO_ROOT,
        environ={},
    )
    assert plan["install_jobs"] == []
    assert [j["id"] for j in plan["eval_jobs"]] == ["robodojo:awomo05"]
    assert plan["eval_jobs"][0]["venv_mode"] == "cached"
    assert plan["eval_jobs"][0]["gpus"] == 2


def test_single_model_manifest_change_runs_component_and_robot_install_plus_eval() -> (
    None
):
    plan = plan_ci(
        ["components/models/rldx/component.toml"],
        REPO_ROOT,
        environ={},
    )
    installs = {j["component"]: j["kind"] for j in plan["install_jobs"]}
    assert installs == {"robot-robocasa": "robot", "model-rldx": "component"}
    assert [j["id"] for j in plan["eval_jobs"]] == ["robocasa:rldx"]
    assert plan["eval_jobs"][0]["venv_mode"] == "run"


def test_shared_perception_model_triggers_only_cases_using_it() -> None:
    plan = plan_ci(
        ["components/models/sam3/server.py"],
        REPO_ROOT,
        environ={},
    )
    assert plan["install_jobs"] == []
    eval_ids = {j["id"] for j in plan["eval_jobs"]}
    assert "libero:pi05" in eval_ids
    assert "libero-pro:pi05" in eval_ids
    assert "robodojo:awomo05" in eval_ids
    assert "robocasa:rldx" not in eval_ids
    assert "robolab:pi05" not in eval_ids
    assert "robotwin:lingbot" not in eval_ids


def test_core_runtime_change_skips_install_and_runs_all_cached_evals() -> None:
    plan = plan_ci(
        ["rpent/planner/api.py"],
        REPO_ROOT,
        environ={},
    )
    assert plan["install_jobs"] == []
    eval_ids = {j["id"] for j in plan["eval_jobs"]}
    assert {"libero:pi05", "robocasa:rldx", "robodojo:awomo05", "robotwin:lingbot"} <= (
        eval_ids
    )
    # Opt-in cosmos cases without endpoints are omitted.
    assert "libero:cosmos-policy" not in eval_ids
    assert all(j["venv_mode"] == "cached" for j in plan["eval_jobs"])


def test_global_install_change_runs_full_install_and_run_mode_evals() -> None:
    plan = plan_ci(
        ["rpent/install/installer.py"],
        REPO_ROOT,
        environ={},
    )
    install_comps = {j["component"] for j in plan["install_jobs"]}
    assert {
        "robot-libero",
        "robot-libero_plus",
        "robot-robocasa",
        "robot-robodojo",
        "robot-robolab",
        "robot-robotwin",
        "robot-franka",
        "infra-dev",
    } <= install_comps
    assert plan["eval_jobs"]
    assert all(j["venv_mode"] == "run" for j in plan["eval_jobs"])


def test_resolve_value_multi_gpu_placeholders_and_cache_hash() -> None:
    assert (
        resolve_value(
            "--env {gpu0} --vla {gpu1} --default {gpu}",
            shared="/shared",
            gpus=["2", "5"],
        )
        == "--env 2 --vla 5 --default 2"
    )
    with pytest.raises(ValueError, match="gpu1"):
        resolve_value("--vla {gpu1}", shared="/shared", gpus=["2"])

    h1 = component_cache_hash("robot-libero", REPO_ROOT)
    h2 = component_cache_hash("robot-libero", REPO_ROOT)
    assert len(h1) == 12
    assert h1 == h2


def test_openpi_manifest_change_installs_all_consuming_e2e_robots() -> None:
    plan = plan_ci(
        ["components/models/openpi/component.toml"],
        REPO_ROOT,
        environ={},
    )
    install_comps = {j["component"] for j in plan["install_jobs"]}
    assert {
        "model-openpi",
        "robot-libero",
        "robot-robodojo",
        "robot-robolab",
    } <= install_comps


def test_component_cache_hash_tracks_cli_install_runner_and_root_suites(
    tmp_path: Path,
) -> None:
    (tmp_path / "robots" / "demo").mkdir(parents=True)
    (tmp_path / "robots" / "demo" / "component.toml").write_text(
        'schema = 2\nname = "robot-demo"\n', encoding="utf-8"
    )
    (tmp_path / "rpent" / "cli").mkdir(parents=True)
    cli_install = tmp_path / "rpent" / "cli" / "install.py"
    cli_install.write_text("# v1\n", encoding="utf-8")
    (tmp_path / "tests" / "e2e_tests" / "suites").mkdir(parents=True)
    runner = tmp_path / "tests" / "e2e_tests" / "run_gpu_suite.sh"
    runner.write_text("#!/bin/bash\n# v1\n", encoding="utf-8")
    suite_toml = tmp_path / "tests" / "e2e_tests" / "suites" / "demo.toml"
    suite_toml.write_text(
        'component = "robot-demo"\n[setup]\nmaterialize_pkgs = ["pkg-a"]\n',
        encoding="utf-8",
    )

    h0 = component_cache_hash("robot-demo", tmp_path)
    cli_install.write_text("# v2\n", encoding="utf-8")
    h1 = component_cache_hash("robot-demo", tmp_path)
    assert h1 != h0

    runner.write_text("#!/bin/bash\n# v2\n", encoding="utf-8")
    h2 = component_cache_hash("robot-demo", tmp_path)
    assert h2 != h1

    suite_toml.write_text(
        'component = "robot-demo"\n[setup]\nmaterialize_pkgs = ["pkg-b"]\n',
        encoding="utf-8",
    )
    h3 = component_cache_hash("robot-demo", tmp_path)
    assert h3 != h2


def test_install_jobs_has_eval_flag() -> None:
    plan = plan_ci(
        ["rpent/install/installer.py"],
        REPO_ROOT,
        environ={},
    )
    by_comp = {j["component"]: j["has_eval"] for j in plan["install_jobs"]}
    for eval_comp in (
        "robot-libero",
        "robot-libero_plus",
        "robot-robocasa",
        "robot-robodojo",
        "robot-robolab",
        "robot-robotwin",
    ):
        assert by_comp[eval_comp] is True

    for standalone_comp in ("robot-franka", "infra-dev"):
        assert by_comp[standalone_comp] is False

    model_plan = plan_ci(
        ["components/models/rldx/component.toml"],
        REPO_ROOT,
        environ={},
    )
    model_by_comp = {j["component"]: j["has_eval"] for j in model_plan["install_jobs"]}
    assert model_by_comp == {"robot-robocasa": True, "model-rldx": False}


def test_install_meta_suite_filtering(capsys: pytest.CaptureFixture[str]) -> None:
    # Aggregated (default CI behavior): includes both libero and libero-pro.
    assert suite_main(["install-meta", "robot-libero", "/tmp/py"]) == 0
    agg_out = capsys.readouterr().out
    assert "rpent-libero" in agg_out
    assert "rpent-liberopro" in agg_out
    assert "libero-download-assets" in agg_out
    assert "liberopro-download-assets" in agg_out

    # Filtered to libero only: excludes libero-pro setup.
    assert (
        suite_main(["install-meta", "robot-libero", "/tmp/py", "--suite", "libero"])
        == 0
    )
    libero_out = capsys.readouterr().out
    assert "rpent-libero" in libero_out
    assert "libero-download-assets" in libero_out
    assert "rpent-liberopro" not in libero_out
    assert "liberopro-download-assets" not in libero_out

    # Filtered to libero-pro only: excludes standard libero setup.
    assert suite_main(["install-meta", "robot-libero", "--suite", "libero-pro"]) == 0
    pro_out = capsys.readouterr().out
    assert "rpent-liberopro" in pro_out
    assert "liberopro-download-assets" in pro_out
    assert "libero-download-assets" not in pro_out

    # Unknown suite raises FileNotFoundError; mismatched component raises ValueError.
    with pytest.raises(FileNotFoundError, match="Unknown E2E suite"):
        _print_install_meta("robot-libero", suite_filter="no-such-suite")
    with pytest.raises(ValueError, match="targets component"):
        _print_install_meta("robot-robocasa", suite_filter="libero")


def test_emit_junit_step_summary_distinguishes_passed_skipped_failed(
    tmp_path: Path,
) -> None:
    script = REPO_ROOT / "tests/e2e_tests/run_gpu_suite.sh"
    summary_file = tmp_path / "summary.md"

    passed_xml = tmp_path / "passed.xml"
    passed_xml.write_text(
        '<testsuite tests="2" skipped="0" failures="0" errors="0">'
        '<testcase name="a"/><testcase name="b"/></testsuite>',
        encoding="utf-8",
    )
    skipped_xml = tmp_path / "skipped.xml"
    skipped_xml.write_text(
        '<testsuite tests="1" skipped="1" failures="0" errors="0">'
        '<testcase name="a"><skipped message="missing resource /shared/ckpt"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    failed_xml = tmp_path / "failed.xml"
    failed_xml.write_text(
        '<testsuite tests="2" skipped="0" failures="1" errors="0">'
        '<testcase name="a"/><testcase name="b"><failure message="boom"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )

    # Extract emit_junit_step_summary function definition from run_gpu_suite.sh and run it.
    bash_cmd = (
        f'eval "$(sed -n "/^emit_junit_step_summary()/,/^}}/p" "{script}")"\n'
        f'GITHUB_STEP_SUMMARY="{summary_file}"\n'
        f'emit_junit_step_summary "libero-pi05" "{passed_xml}"\n'
        f'emit_junit_step_summary "libero-cosmos" "{skipped_xml}"\n'
        f'emit_junit_step_summary "robocasa-rldx" "{failed_xml}"\n'
    )
    subprocess.run(["bash", "-euo", "pipefail", "-c", bash_cmd], check=True)
    lines = summary_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert "**PASSED**" in lines[0] and "2/2 passed" in lines[0]
    assert "**SKIPPED**" in lines[1] and "missing resource /shared/ckpt" in lines[1]
    assert "**FAILED**" in lines[2] and "1 failed" in lines[2]


def test_changed_paths_skips_comment_only_python_edits_but_keeps_code_and_docstrings(
    tmp_path: Path,
) -> None:
    from tests.tooling.ci_targets import changed_paths_for_diff

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")

    comment_only = tmp_path / "comment_only.py"
    docstring_changed = tmp_path / "docstring_changed.py"
    code_changed = tmp_path / "code_changed.py"
    comment_only.write_text(
        "def f():\n    # old comment\n    return 1\n", encoding="utf-8"
    )
    docstring_changed.write_text(
        'def g():\n    """old"""\n    return 1\n', encoding="utf-8"
    )
    code_changed.write_text("def h():\n    return 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "init")
    base = git("rev-parse", "HEAD")

    comment_only.write_text(
        "def f():\n    # new comment\n\n    return 1\n", encoding="utf-8"
    )
    docstring_changed.write_text(
        'def g():\n    """new"""\n    return 1\n', encoding="utf-8"
    )
    code_changed.write_text("def h():\n    return 2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "edit")
    head = git("rev-parse", "HEAD")

    assert changed_paths_for_diff(base, head, cwd=tmp_path) == [
        "code_changed.py",
        "docstring_changed.py",
    ]


def test_workflow_dispatch_suite_options_match_declared_suites() -> None:
    import yaml

    from tests.e2e_tests.suite import discover_suites

    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/embodied-gpu-e2e.yml").read_text(
            encoding="utf-8"
        )
    )
    on_block = workflow.get("on") or workflow.get(True)
    options = on_block["workflow_dispatch"]["inputs"]["suite"]["options"]
    assert options == ["all", *sorted(discover_suites())]
