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

import json
import runpy
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
preflight = runpy.run_path(str(REPO_ROOT / ".agents/skills/review-pr/preflight.py"))
eval_review = runpy.run_path(str(REPO_ROOT / ".agents/skills/review-pr/eval_review.py"))


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)


def _commit_all(tmp_path: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", message], cwd=tmp_path, check=True, capture_output=True
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()


def test_preflight_detects_consumers_env_removals_and_design_signals(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "robots").mkdir(parents=True)
    (tmp_path / "rpent" / "cli").mkdir(parents=True)
    (tmp_path / "docs" / "source-en" / "rst_source" / "guides").mkdir(parents=True)

    (tmp_path / "rpent" / "robots" / "api.py").write_text(
        "import os\n"
        "def old_contract_fn():\n"
        "    return os.environ.get('RPENT_OLD_VAR')\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "cli" / "caller.py").write_text(
        "from rpent.robots.api import old_contract_fn\n"
        "OLD = 'RPENT_OLD_VAR'\n"
        "NEW = 'RPENT_NEW_ONLY_VAR'\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "robots" / "api.py").write_text(
        "import os\n"
        "CACHE_A = {}\n"
        "CACHE_B = []\n"
        "class Service:\n"
        "    def run(self, planner, robot):\n"
        "        _ = os.environ.get('RPENT_NEW_ONLY_VAR')\n"
        "        if robot == 'a':\n"
        "            return 1\n"
        "        elif robot == 'b':\n"
        "            return 2\n"
        "        elif planner == 'c':\n"
        "            return 3\n"
        "        elif planner == 'd':\n"
        "            return 4\n"
        "        return 0\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "source-en" / "rst_source" / "guides" / "demo.rst").write_text(
        "Demo\n====\n\nGuide update.\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "feat change")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert brief["blind_pass_required"] is True
    assert "shared_infra" in brief["partitions"]
    assert "docs" in brief["partitions"]

    # Untouched consumer catches removed symbol & removed env var, not newly added env var.
    tokens = {item["token"]: item for item in brief["untouched_consumers"]}
    assert "old_contract_fn" in tokens
    assert "rpent/cli/caller.py" in tokens["old_contract_fn"]["sample"]
    assert "RPENT_OLD_VAR" in tokens
    assert "RPENT_NEW_ONLY_VAR" not in tokens

    # AST design signals flagged mutable globals, if-elif-dispatch, feature-switch.
    signals = {s["path"]: set(s["flags"]) for s in brief["design_signals"]}
    assert {"mutable-globals", "if-elif-dispatch", "feature-switch"}.issubset(
        signals["rpent/robots/api.py"]
    )

    rendered = preflight["_render_text"](brief)
    assert "Untouched-consumer sweep" in rendered
    assert "Design structure signals" in rendered


def test_preflight_tracks_renamed_files_and_workflows_install_partition(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "robots").mkdir(parents=True)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "cli").mkdir(parents=True)
    (tmp_path / "requirements").mkdir(parents=True)
    (tmp_path / "rpent" / "robots" / "old_name.py").write_text(
        "def keep():\n    a = 1\n    b = 2\n    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(
        "name: CI\n", encoding="utf-8"
    )
    (tmp_path / "cli" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (tmp_path / "requirements" / "install.sh").write_text(
        "#!/bin/sh\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "rename-branch"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "mv", "rpent/robots/old_name.py", "rpent/robots/new_name.py"],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "rpent" / "robots" / "new_name.py").write_text(
        "def keep():\n    a = 1\n    b = 2\n    return a + b + 1\n",
        encoding="utf-8",
    )
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(
        "name: CI v2\n", encoding="utf-8"
    )
    (tmp_path / "cli" / "pyproject.toml").write_text(
        '[project]\nname = "rpent-cli"\n', encoding="utf-8"
    )
    (tmp_path / "requirements" / "install.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    first_sha = _commit_all(tmp_path, "rename and workflow edit")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    # Renamed file is counted once under new_name (not double-counted with old_name),
    # and cli/ + requirements/install.sh route to workflows_install.
    assert brief["partitions"]["shared_infra"] == ["rpent/robots/new_name.py"]
    wf = set(brief["partitions"]["workflows_install"])
    assert {
        ".github/workflows/ci.yml",
        "cli/pyproject.toml",
        "requirements/install.sh",
    } <= wf
    assert brief["total_files"] == 4
    assert brief["blind_pass_required"] is True
    assert all("=>" not in p for files in brief["partitions"].values() for p in files)

    # Round 2 --since delta still keeps renamed files aligned with pr_files.
    (tmp_path / "rpent" / "robots" / "new_name.py").write_text(
        "def keep():\n    return 3\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "round 2 tweak")
    delta = preflight["build_brief"](tmp_path, "main", "HEAD", since=first_sha)
    assert delta["partitions"]["shared_infra"] == ["rpent/robots/new_name.py"]


def test_preflight_default_base_and_local_worktree_uncommitted_changes(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "dashboard").mkdir(parents=True)
    (tmp_path / "rpent" / "dashboard" / "view.py").write_text(
        "x = 1\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "local-wip"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    # Uncommitted edit to tracked file + brand-new untracked file.
    (tmp_path / "rpent" / "dashboard" / "view.py").write_text(
        "x = 2\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "dashboard" / "untracked.py").write_text(
        "A = {}\nB = []\n", encoding="utf-8"
    )

    brief = preflight["build_brief"](tmp_path)
    assert brief["base"] == "main"
    assert brief["head"] == "WORKTREE"
    assert brief["partitions"]["feature_code"] == [
        "rpent/dashboard/untracked.py",
        "rpent/dashboard/view.py",
    ]
    flagged_paths = {s["path"] for s in brief["design_signals"]}
    assert "rpent/dashboard/untracked.py" in flagged_paths


def test_eval_review_validate_real_golden_bugs(tmp_path, capsys):
    assert eval_review["main"](["validate"]) == 0
    assert "golden cases" in capsys.readouterr().out

    golden_path = REPO_ROOT / ".agents/skills/review-pr/golden_bugs.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    for case in golden["cases"]:
        assert case["base_sha"] != case["buggy_sha"]
        assert case["buggy_sha"] != case["fix_sha"]
        has_history = all(
            subprocess.run(
                ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                cwd=REPO_ROOT,
                capture_output=True,
            ).returncode
            == 0
            for sha in (case["base_sha"], case["buggy_sha"])
        )
        if has_history:
            changed = set(
                subprocess.check_output(
                    [
                        "git",
                        "diff",
                        "--no-renames",
                        "--name-only",
                        f"{case['base_sha']}..{case['buggy_sha']}",
                    ],
                    cwd=REPO_ROOT,
                    text=True,
                ).splitlines()
            )
            assert any(p in changed for p in case["expected_paths"]), (
                f"case {case['id']} base..buggy diff does not touch {case['expected_paths']}"
            )

    # Validator rejects equal base_sha == buggy_sha.
    bad_golden = tmp_path / "bad_golden.json"
    bad_case = {**golden["cases"][0], "buggy_sha": golden["cases"][0]["base_sha"]}
    bad_golden.write_text(
        json.dumps({"schema_version": 1, "cases": [bad_case]}), encoding="utf-8"
    )
    assert eval_review["main"](["--golden", str(bad_golden), "validate"]) == 1
    assert "base_sha == buggy_sha" in capsys.readouterr().err


def test_preflight_blind_pass_product_line_threshold(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "dashboard").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "rpent" / "dashboard" / "feature.py").write_text(
        "x = 1\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "base")

    # Docs + tests (> 600 lines) must not trigger code blind pass.
    subprocess.run(
        ["git", "checkout", "-b", "docs-only"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "docs" / "big.rst").write_text("line\n" * 400, encoding="utf-8")
    (tmp_path / "tests" / "test_big.py").write_text("x = 1\n" * 250, encoding="utf-8")
    _commit_all(tmp_path, "large docs and tests")
    docs_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert docs_brief["product_changed_lines"] == 0
    assert docs_brief["blind_pass_required"] is False

    # Small edit in feature_code (non-shared_infra) does not trigger blind pass.
    subprocess.run(
        ["git", "checkout", "-b", "small-feature", "main"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "rpent" / "dashboard" / "feature.py").write_text(
        "x = 2\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "small feature change")
    small_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert small_brief["partitions"] == {"feature_code": ["rpent/dashboard/feature.py"]}
    assert small_brief["product_changed_lines"] < 500
    assert small_brief["blind_pass_required"] is False

    # > 500 product lines in feature_code triggers blind_pass_required=True.
    subprocess.run(
        ["git", "checkout", "-b", "big-feature", "main"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "rpent" / "dashboard" / "feature.py").write_text(
        "".join(f"v_{i} = {i}\n" for i in range(520)), encoding="utf-8"
    )
    _commit_all(tmp_path, "large feature change")
    feat_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert feat_brief["partitions"] == {"feature_code": ["rpent/dashboard/feature.py"]}
    assert feat_brief["product_changed_lines"] > 500
    assert feat_brief["blind_pass_required"] is True
    assert "blind_pass_required=True" in preflight["_render_text"](feat_brief)


def test_preflight_untouched_consumers_use_word_boundary(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "tools").mkdir(parents=True)
    (tmp_path / "rpent" / "cli").mkdir(parents=True)
    (tmp_path / "rpent" / "tools" / "api.py").write_text(
        "import os\ndef old_api():\n    return os.environ.get('RPENT_FOO')\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "cli" / "exact.py").write_text(
        "from rpent.tools.api import old_api\nVAL = 'RPENT_FOO'\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "cli" / "substring_only.py").write_text(
        "def old_api_v2():\n    return 'RPENT_FOO_BAR'\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "tools" / "api.py").write_text(
        "def new_api():\n    return 1\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "remove old_api and RPENT_FOO")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    tokens = {item["token"]: item for item in brief["untouched_consumers"]}
    assert tokens["old_api"]["sample"] == ["rpent/cli/exact.py"]
    assert tokens["RPENT_FOO"]["sample"] == ["rpent/cli/exact.py"]


def test_preflight_since_handles_merged_main_rebased_pr_and_test_token_starvation(
    tmp_path,
):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "planner").mkdir(parents=True)
    (tmp_path / "rpent" / "cli").mkdir(parents=True)
    (tmp_path / "tests" / "unit_tests").mkdir(parents=True)
    (tmp_path / "rpent" / "planner" / "a.py").write_text(
        "def real_removed_api():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "planner" / "upstream_only.py").write_text(
        "v = 1\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "planner" / "conflict.py").write_text(
        "c = 0\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "cli" / "use.py").write_text(
        "from rpent.planner.a import real_removed_api\n"
        "# ./rpent-install.sh install infra-dev\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "cli" / "doc_cmd.py").write_text(
        "# ./rpent-install.sh install infra-dev\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "cli" / "other.py").write_text(
        "# ./rpent-install.sh check --all\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "unit_tests" / "test_many.py").write_text(
        "".join(f"def test_case_{i:02d}():\n    pass\n" for i in range(15)),
        encoding="utf-8",
    )
    _commit_all(tmp_path, "base")

    # Round 1 on feat branch: remove 15 test_* defs + 1 real product def, edit script flags.
    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "planner" / "a.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "tests" / "unit_tests" / "test_many.py").write_text(
        "def test_remaining():\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "cli" / "doc_cmd.py").write_text(
        "# ./rpent-install.sh install infra-unit_cpu\n", encoding="utf-8"
    )
    round1_sha = _commit_all(tmp_path, "round 1")

    r1_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    r1_tokens = {item["token"]: item for item in r1_brief["untouched_consumers"]}
    assert "real_removed_api" in r1_tokens
    assert not any(t.startswith("test_case_") for t in r1_tokens)
    assert "rpent-install.sh" not in r1_tokens

    # Upstream main advances on upstream_only.py and conflict.py; feat edits conflict.py,
    # merges main (resolving the conflict), and adds round2.py.
    (tmp_path / "rpent" / "planner" / "conflict.py").write_text(
        "c = 1\n", encoding="utf-8"
    )
    round1_sha = _commit_all(tmp_path, "round 1 conflict prep")

    subprocess.run(
        ["git", "checkout", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "planner" / "upstream_only.py").write_text(
        "v = 2\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "planner" / "conflict.py").write_text(
        "c = 2\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "upstream main commit")

    subprocess.run(
        ["git", "checkout", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    merge_res = subprocess.run(
        ["git", "merge", "--no-edit", "main"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert merge_res.returncode != 0
    (tmp_path / "rpent" / "planner" / "conflict.py").write_text(
        "c = 3\n", encoding="utf-8"
    )
    subprocess.run(
        ["git", "add", "rpent/planner/conflict.py"], cwd=tmp_path, check=True
    )
    subprocess.run(
        ["git", "commit", "--no-edit"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "planner" / "round2.py").write_text(
        "y = 1\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "round 2 fix")

    merged_delta = preflight["build_brief"](tmp_path, "main", "HEAD", since=round1_sha)
    assert merged_delta["since_warning"] is None
    assert merged_delta["partitions"].get("shared_infra") == [
        "rpent/planner/conflict.py",
        "rpent/planner/round2.py",
    ]
    assert "rpent/planner/upstream_only.py" not in merged_delta["partitions"].get(
        "shared_infra", []
    )

    # Rebased branch: old round1_sha is no longer an ancestor -> warn and fall back to merge_base.
    subprocess.run(
        ["git", "checkout", "-b", "feat-rebased", "main"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "rpent" / "planner" / "rebased.py").write_text(
        "z = 1\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "rebased commit")
    rebased_brief = preflight["build_brief"](tmp_path, "main", "HEAD", since=round1_sha)
    assert rebased_brief["since_warning"] is not None
    assert "rebased PR" in rebased_brief["since_warning"]
    assert rebased_brief["partitions"].get("shared_infra") == [
        "rpent/planner/rebased.py"
    ]


def test_preflight_derives_workflow_install_paths_from_ci_paths(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "tests" / "tooling").mkdir(parents=True)
    (tmp_path / "tests" / "tooling" / "ci_paths.py").write_text(
        'INSTALL_GLOBAL_PREFIXES = ("custom_cli/",)\n'
        'INSTALL_GLOBAL_FILES = frozenset({"custom_bootstrap.sh"})\n'
        "RUNTIME_GLOBAL_FILES = frozenset()\n",
        encoding="utf-8",
    )
    (tmp_path / "custom_cli").mkdir()
    (tmp_path / "custom_cli" / "entry.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "custom_bootstrap.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "custom_cli" / "entry.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "custom_bootstrap.sh").write_text(
        "#!/usr/bin/env bash\necho ok\n", encoding="utf-8"
    )
    _commit_all(tmp_path, "edit custom installer")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert brief["partitions"]["workflows_install"] == [
        "custom_bootstrap.sh",
        "custom_cli/entry.py",
    ]
    assert brief["blind_pass_required"] is True


def test_preflight_classifies_ci_scripts_under_tests_as_workflows_install_and_flags_unconsumed_defs(
    tmp_path,
):
    _init_repo(tmp_path)
    (tmp_path / "tests" / "tooling").mkdir(parents=True)
    (tmp_path / "tests" / "e2e_tests").mkdir(parents=True)
    (tmp_path / "rpent" / "tools").mkdir(parents=True)
    (tmp_path / "tests" / "tooling" / "ci_paths.py").write_text(
        'INSTALL_GLOBAL_PREFIXES = ("rpent/install/",)\n'
        'INSTALL_GLOBAL_FILES = frozenset({"tests/e2e_tests/run_gpu_suite.sh"})\n'
        'RUNTIME_GLOBAL_FILES = frozenset({"tests/tooling/ci_targets.py"})\n',
        encoding="utf-8",
    )
    (tmp_path / "tests" / "e2e_tests" / "run_gpu_suite.sh").write_text(
        "#!/usr/bin/env bash\n", encoding="utf-8"
    )
    (tmp_path / "rpent" / "tools" / "demo.py").write_text("x = 1\n", encoding="utf-8")
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "tests" / "e2e_tests" / "run_gpu_suite.sh").write_text(
        "#!/usr/bin/env bash\necho run\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "tooling" / "ci_targets.py").write_text(
        '_INSTALL_GLOBAL_PREFIXES = ("rpent/install/",)\n'
        '_INSTALL_GLOBAL_FILES = frozenset({"tests/e2e_tests/run_gpu_suite.sh"})\n'
        '_RUNTIME_GLOBAL_FILES = frozenset({"tests/tooling/ci_targets.py"})\n'
        "# comment\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "tools" / "demo.py").write_text(
        "def used_helper():\n"
        "    return 1\n\n"
        "def caller_entry():\n"
        "    return used_helper()\n\n"
        "def _private_only():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "tools" / "consumer.py").write_text(
        "from rpent.tools.demo import caller_entry\nRESULT = caller_entry()\n",
        encoding="utf-8",
    )
    (tmp_path / "cli").mkdir()
    (tmp_path / "cli" / "entry.py").write_text(
        "from rpent.tools.orphan import cli_used_api\ncli_used_api()\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "tools" / "orphan.py").write_text(
        "def cli_used_api():\n    return 1\n\ndef dead_public_api():\n    return 42\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "edit ci scripts and add helpers")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert brief["partitions"]["workflows_install"] == [
        "tests/e2e_tests/run_gpu_suite.sh",
        "tests/tooling/ci_targets.py",
    ]
    assert "tests" not in brief["partitions"]
    assert brief["blind_pass_required"] is True
    assert brief["new_unconsumed_symbols"] == [
        {"symbol": "dead_public_api", "path": "rpent/tools/orphan.py"}
    ]
    rendered = preflight["_render_text"](brief)
    assert "dead_public_api" in rendered


def test_preflight_reports_untouched_robot_and_planner_siblings(tmp_path):
    _init_repo(tmp_path)
    for robot in ("alpha", "beta", "gamma"):
        rdir = tmp_path / "robots" / robot
        rdir.mkdir(parents=True)
        (rdir / "__init__.py").write_text("", encoding="utf-8")
        (rdir / "tools.py").write_text("x = 1\n", encoding="utf-8")
    # Manifest-only robot dir without __init__.py must not be listed as a Python robot.
    (tmp_path / "robots" / "manifest_only").mkdir(parents=True)
    (tmp_path / "robots" / "manifest_only" / "component.toml").write_text(
        'name = "robot-manifest-only"\n', encoding="utf-8"
    )
    pdir = tmp_path / "rpent" / "planner"
    (pdir / "stateless").mkdir(parents=True)
    (pdir / "rollout").mkdir(parents=True)
    (pdir / "utils").mkdir(parents=True)
    for rel in (
        "__init__.py",
        "base.py",
        "api_loop.py",
        "codex.py",
        "stateless/obs.py",
        "rollout/planner.py",
        "utils/mcp.py",
    ):
        (pdir / rel).write_text("x = 1\n", encoding="utf-8")
    _commit_all(tmp_path, "base")

    # Touching only 1 robot and 1 planner must NOT trigger untouched_siblings.
    subprocess.run(
        ["git", "checkout", "-b", "single"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "robots" / "alpha" / "tools.py").write_text("x = 2\n", encoding="utf-8")
    (pdir / "api_loop.py").write_text("x = 2\n", encoding="utf-8")
    _commit_all(tmp_path, "single peer edit")
    single_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert single_brief["untouched_siblings"] == {}

    # Touching >=2 robots and >=2 planners reports the remaining untouched siblings.
    (tmp_path / "robots" / "beta" / "tools.py").write_text("x = 2\n", encoding="utf-8")
    (pdir / "stateless" / "obs.py").write_text("x = 2\n", encoding="utf-8")
    _commit_all(tmp_path, "multi peer edit")
    multi_brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert multi_brief["untouched_siblings"] == {
        "robots": ["gamma"],
        "planners": ["codex", "rollout"],
    }
    rendered = preflight["_render_text"](multi_brief)
    assert "Parallel-path siblings untouched by this diff:" in rendered
    assert "robots: gamma" in rendered
    assert "planners: codex, rollout" in rendered


def test_preflight_local_worktree_catches_untracked_unconsumed_symbols_and_ignores_docstrings(
    tmp_path,
):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "tools").mkdir(parents=True)
    (tmp_path / "rpent" / "tools" / "base.py").write_text("x = 1\n", encoding="utf-8")
    _commit_all(tmp_path, "base")

    # Untracked new product file with a real orphan symbol and a docstring code example.
    (tmp_path / "rpent" / "tools" / "untracked_mod.py").write_text(
        '"""Usage:\n'
        "    def docstring_example_only():\n"
        "        pass\n"
        '"""\n\n'
        "def real_untracked_orphan():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    brief = preflight["build_brief"](tmp_path, "main", None)
    assert brief["new_unconsumed_symbols"] == [
        {"symbol": "real_untracked_orphan", "path": "rpent/tools/untracked_mod.py"}
    ]


def test_preflight_discovers_untouched_subclasses_of_modified_shared_base_classes(
    tmp_path,
):
    _init_repo(tmp_path)
    for rel_dir in (
        "rpent/tools",
        "rpent/code_policy",
        "robots/alpha",
        "robots/alpha_child",
        "robots/beta",
        "robots/external",
        "robots/local",
        "tests/unit_tests",
    ):
        (tmp_path / rel_dir).mkdir(parents=True)

    (tmp_path / "rpent" / "tools" / "toolkit.py").write_text(
        "class Toolkit:\n"
        "    def __init__(self, mode='all'):\n"
        "        self.mode = mode\n\n"
        "class UntouchedBase:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "code_policy" / "toolkit.py").write_text(
        "from rpent.tools.toolkit import Toolkit\n\n"
        "class CodePolicyTools(Toolkit):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "alpha" / "toolkit.py").write_text(
        "from rpent.tools import Toolkit, UntouchedBase\n\n"
        "class AlphaToolkit(Toolkit):\n"
        "    pass\n\n"
        "class AlphaHelper(UntouchedBase):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "alpha_child" / "toolkit.py").write_text(
        "from robots.alpha.toolkit import AlphaToolkit\n\n"
        "class DualAlphaToolkit(AlphaToolkit):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "beta" / "toolkit.py").write_text(
        "import rpent.tools.toolkit as tk\n\n"
        "class BetaToolkit(\n"
        "    tk.Toolkit,\n"
        "):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "external" / "unrelated.py").write_text(
        "from third_party_sdk import Toolkit\n\n"
        "class ExternalSub(Toolkit):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "local" / "shadow.py").write_text(
        "class Toolkit:\n    pass\n\nclass LocalShadowSub(Toolkit):\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "unit_tests" / "test_toolkit.py").write_text(
        "from rpent.tools.toolkit import Toolkit\n\n"
        "class FakeTestToolkit(Toolkit):\n"
        "    pass\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    # Modify only Toolkit (leaving UntouchedBase unchanged) and update AlphaToolkit only.
    (tmp_path / "rpent" / "tools" / "toolkit.py").write_text(
        "class Toolkit:\n"
        "    def __init__(self, mode='primary'):\n"
        "        self.mode = mode\n\n"
        "class UntouchedBase:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "alpha" / "toolkit.py").write_text(
        "from rpent.tools import Toolkit, UntouchedBase\n\n"
        "class AlphaToolkit(Toolkit):\n"
        "    updated = True\n\n"
        "class AlphaHelper(UntouchedBase):\n"
        "    pass\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "update Toolkit and AlphaToolkit")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert brief["untouched_subclasses"] == {
        "Toolkit": [
            "robots/alpha_child/toolkit.py:DualAlphaToolkit",
            "robots/beta/toolkit.py:BetaToolkit",
            "rpent/code_policy/toolkit.py:CodePolicyTools",
        ]
    }
    rendered = preflight["_render_text"](brief)
    assert "Untouched subclasses of modified base classes:" in rendered
    assert "robots/alpha_child/toolkit.py:DualAlphaToolkit" in rendered
    assert "rpent/code_policy/toolkit.py:CodePolicyTools" in rendered
    assert "robots/beta/toolkit.py:BetaToolkit" in rendered
    assert "robots/alpha/toolkit.py:AlphaToolkit" not in rendered
    assert "ExternalSub" not in rendered
    assert "LocalShadowSub" not in rendered
    assert "FakeTestToolkit" not in rendered


def test_preflight_removed_def_regex_keeps_methods_and_skips_nested_local_helpers():
    diff_text = (
        "diff --git a/components/tools/rgbd/agent.py b/components/tools/rgbd/agent.py\n"
        "@@ -1,8 +1,2 @@\n"
        "-def removed_top_fn():\n"
        "-    pass\n"
        "-class Agent:\n"
        "-    def removed_method(self):\n"
        "-        def respond(messages, info):\n"
        "-            return None\n"
    )
    tokens = {
        tok
        for kind, tok in preflight["_extract_contract_tokens"](diff_text)
        if kind == "removed_symbol"
    }
    assert {"removed_top_fn", "Agent", "removed_method"} <= tokens
    assert "respond" not in tokens
