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


def test_eval_review_validate_real_golden_bugs_and_score(tmp_path, capsys):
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

    review_json = tmp_path / "review.json"
    review_json.write_text(
        json.dumps(
            {
                "body": "Found Codex bug in rpent/robots/components/grounding_agent.py",
                "comments": [
                    {
                        "path": "rpent/robots/components/grounding_agent.py",
                        "body": "Drop unsupported view_image_tool Codex override.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "score",
                str(review_json),
                "--case",
                "pr470-unknown-codex-feature-override",
            ]
        )
        == 0
    )
    score_out = json.loads(capsys.readouterr().out)
    assert score_out["caught"] is True

    miss_json = tmp_path / "miss.json"
    miss_json.write_text(json.dumps({"body": "No findings.", "comments": []}))
    assert (
        eval_review["main"](
            ["score", str(miss_json), "--case", "pr470-unknown-codex-feature-override"]
        )
        == 1
    )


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


def test_eval_review_harvest_passes_validate_and_score_tight_matching(
    tmp_path, monkeypatch, capsys
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "rpent" / "planner").mkdir(parents=True)
    (repo / "rpent" / "planner" / "loop.py").write_text(
        "def step():\n    return 1\n", encoding="utf-8"
    )
    _commit_all(repo, "chore: init repo")
    (repo / "rpent" / "planner" / "loop.py").write_text(
        "def step(timeout):\n    return timeout\n", encoding="utf-8"
    )
    _commit_all(repo, "feat(planner): add timeout argument (#101)")
    (repo / "rpent" / "planner" / "loop.py").write_text(
        "def step(timeout):\n    if timeout <= 0:\n        raise ValueError('timeout')\n    return timeout\n",
        encoding="utf-8",
    )
    _commit_all(repo, "fix(planner): guard zero timeout payload (#102)")
    # Brand-new file fix commit has no prior introducing commit -> must be skipped.
    (repo / "rpent" / "planner" / "brand_new.py").write_text(
        "def helper():\n    return 1\n", encoding="utf-8"
    )
    _commit_all(repo, "fix(planner): add brand new helper (#103)")

    empty_golden = tmp_path / "empty_golden.json"
    empty_golden.write_text(
        json.dumps(
            {"schema_version": 1, "max_cases": 25, "max_per_class": 4, "cases": []}
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(repo)
    assert (
        eval_review["main"](
            [
                "--golden",
                str(empty_golden),
                "harvest",
                "--since",
                "10 years ago",
                "--ref",
                "HEAD",
            ]
        )
        == 0
    )
    harvested = json.loads(capsys.readouterr().out)["proposed_candidates"]
    assert len(harvested) == 1
    assert harvested[0]["pr"] == 102
    assert harvested[0]["base_sha"] != harvested[0]["buggy_sha"]
    assert harvested[0]["expected_keywords"]

    # Harvested candidate passes validate cleanly.
    valid_golden = tmp_path / "valid_golden.json"
    valid_golden.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "max_cases": 25,
                "max_per_class": 4,
                "cases": harvested,
            }
        ),
        encoding="utf-8",
    )
    assert eval_review["main"](["--golden", str(valid_golden), "validate"]) == 0
    capsys.readouterr()

    # Empty expected_keywords scores 0.0 recall and caught=False.
    empty_kw_golden = tmp_path / "empty_kw.json"
    empty_kw_case = {**harvested[0], "expected_keywords": []}
    empty_kw_golden.write_text(
        json.dumps({"schema_version": 1, "cases": [empty_kw_case]}), encoding="utf-8"
    )
    review_with_inline = tmp_path / "inline.json"
    review_with_inline.write_text(
        json.dumps(
            {
                "body": "### Findings\n",
                "comments": [
                    {
                        "path": "rpent/planner/loop.py",
                        "body": "Guard zero timeout payload.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "--golden",
                str(empty_kw_golden),
                "score",
                str(review_with_inline),
                "--case",
                harvested[0]["id"],
            ]
        )
        == 1
    )
    empty_kw_res = json.loads(capsys.readouterr().out)
    assert empty_kw_res["caught"] is False
    assert empty_kw_res["keyword_recall"] == 0.0

    # Mentioning path only in Reproduction prose must NOT count as path_hit.
    prose_only = tmp_path / "prose_only.json"
    prose_only.write_text(
        json.dumps(
            {
                "body": (
                    "### Reproduction\n\n"
                    "Checked rpent/planner/loop.py for timeout payload.\n\n"
                    "No findings.\n"
                ),
                "comments": [],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "--golden",
                str(valid_golden),
                "score",
                str(prose_only),
                "--case",
                harvested[0]["id"],
            ]
        )
        == 1
    )
    prose_res = json.loads(capsys.readouterr().out)
    assert prose_res["path_hit"] is False
    assert prose_res["caught"] is False

    # Explicit Findings table row counts as path_hit even for `here` findings.
    table_finding = tmp_path / "table_finding.json"
    table_finding.write_text(
        json.dumps(
            {
                "body": (
                    "### Findings\n\n"
                    "| ID | Severity | Category | Location | Summary | Status | Posted |\n"
                    "|---|---|---|---|---|---|---|\n"
                    "| F1 | major | correctness | `rpent/planner/loop.py:2` | Guard zero timeout payload | confirmed | here |\n"
                ),
                "comments": [],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "--golden",
                str(valid_golden),
                "score",
                str(table_finding),
                "--case",
                harvested[0]["id"],
            ]
        )
        == 0
    )
    table_res = json.loads(capsys.readouterr().out)
    assert table_res["path_hit"] is True
    assert table_res["caught"] is True

    # Keywords appearing only in Reproduction or an unrelated finding must NOT score.
    leaked_kw = tmp_path / "leaked_kw.json"
    leaked_kw.write_text(
        json.dumps(
            {
                "body": (
                    "### Reproduction\n\n"
                    "Tested zero timeout payload locally.\n\n"
                    "### Findings\n\n"
                    "| ID | Location | Severity | Summary |\n"
                    "|---|---|---|---|\n"
                    "| F1 | `rpent/planner/loop.py:2` | major | Minor naming nit |\n"
                ),
                "comments": [],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "--golden",
                str(valid_golden),
                "score",
                str(leaked_kw),
                "--case",
                harvested[0]["id"],
            ]
        )
        == 1
    )
    leaked_res = json.loads(capsys.readouterr().out)
    assert leaked_res["path_hit"] is True
    assert leaked_res["keyword_recall"] == 0.0
    assert leaked_res["caught"] is False


def test_eval_review_score_links_sections_root_files_and_blocks_pooling(
    tmp_path, capsys
):
    # 1. Table row containing "allocation" is not misclassified as a header,
    #    and #### F1 links back to the table's Location without dropping prose
    #    that mentions `config.toml`.
    linked_review = tmp_path / "linked.json"
    linked_review.write_text(
        json.dumps(
            {
                "body": (
                    "### Findings\n\n"
                    "| ID | Severity | Category | Location | Summary | Status | Posted |\n"
                    "|---|---|---|---|---|---|---|\n"
                    "| F1 | major | planner | `rpent/planner/check.py:42` | Fix buffer allocation check | confirmed | here |\n\n"
                    "#### F1 — Custom provider check\n\n"
                    "When `config.toml` sets a custom provider, the `codex` check still fails.\n"
                ),
                "comments": [],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "score",
                str(linked_review),
                "--case",
                "pr298-codex-check-config-toml-providers",
            ]
        )
        == 0
    )
    linked_res = json.loads(capsys.readouterr().out)
    assert linked_res["path_hit"] is True
    assert linked_res["keyword_recall"] == 1.0
    assert linked_res["caught"] is True

    # 2. Root-level file paths like pyproject.toml match in table Location.
    root_golden = tmp_path / "root_golden.json"
    root_golden.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "root-file-case",
                        "pr": 999,
                        "base_sha": "aaaa1111bbbb",
                        "buggy_sha": "cccc2222dddd",
                        "fix_sha": "eeee3333ffff",
                        "failure_class": "workflow-boundary",
                        "severity": "major",
                        "expected_paths": ["pyproject.toml"],
                        "expected_keywords": ["setuptools", "packages"],
                        "summary": "Root file packaging bug",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    root_review = tmp_path / "root_review.json"
    root_review.write_text(
        json.dumps(
            {
                "body": (
                    "| ID | Severity | Category | Location | Summary |\n"
                    "|---|---|---|---|---|\n"
                    "| F1 | major | packaging | `pyproject.toml:12` | Missing setuptools packages entry |\n"
                ),
                "comments": [],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "--golden",
                str(root_golden),
                "score",
                str(root_review),
                "--case",
                "root-file-case",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["caught"] is True

    # 3. Filename tokens in comment path must not leak into body, and unrelated
    #    findings across two expected paths must not pool keywords to pass.
    pooled_review = tmp_path / "pooled.json"
    pooled_review.write_text(
        json.dumps(
            {
                "body": "### Findings\n",
                "comments": [
                    {
                        "path": "rpent/utils/daemon.py",
                        "body": "Rename variable x for clarity.",
                    },
                    {
                        "path": "rpent/utils/daemon.py",
                        "body": "Log formatting nit for daemon startup.",
                    },
                    {
                        "path": "rpent/utils/rpc.py",
                        "body": "Docstring typo mentioning crash.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "score",
                str(pooled_review),
                "--case",
                "pr53-daemon-fail-fast-before-ready",
            ]
        )
        == 1
    )
    pooled_res = json.loads(capsys.readouterr().out)
    assert pooled_res["path_hit"] is True
    assert pooled_res["keyword_recall"] == 0.33
    assert pooled_res["caught"] is False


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


def test_preflight_derives_workflow_install_paths_from_ci_targets(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "tests" / "tooling").mkdir(parents=True)
    (tmp_path / "tests" / "tooling" / "ci_targets.py").write_text(
        '_INSTALL_GLOBAL_PREFIXES = ("custom_cli/",)\n'
        '_INSTALL_GLOBAL_FILES = frozenset({"custom_bootstrap.sh"})\n'
        "_RUNTIME_GLOBAL_FILES = frozenset()\n",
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
    (tmp_path / "tests" / "tooling" / "ci_targets.py").write_text(
        '_INSTALL_GLOBAL_PREFIXES = ("rpent/install/",)\n'
        '_INSTALL_GLOBAL_FILES = frozenset({"tests/e2e_tests/run_gpu_suite.sh"})\n'
        '_RUNTIME_GLOBAL_FILES = frozenset({"tests/tooling/ci_targets.py"})\n',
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
