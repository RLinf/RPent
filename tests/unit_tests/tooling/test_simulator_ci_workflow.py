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

"""Unit tests for Simulator CI workflow gating and approval invariants."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "embodied-gpu-e2e.yml"
REMOVED_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "clear-fork-run-ci.yml"


def _load_workflow() -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _find_step(
    steps: list[dict[str, Any]], *, name: str | None = None, step_id: str | None = None
) -> tuple[int, dict[str, Any]]:
    for idx, step in enumerate(steps):
        if name is not None and step.get("name") == name:
            return idx, step
        if step_id is not None and step.get("id") == step_id:
            return idx, step
    raise AssertionError(f"Step not found (name={name!r}, id={step_id!r})")


def _normalize_needs(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw]
    return list(raw or ())


def test_clear_fork_run_ci_workflow_removed() -> None:
    assert not REMOVED_WORKFLOW_PATH.exists()


def test_select_computes_targets_from_base_before_pr_gates() -> None:
    workflow = _load_workflow()
    select_job = workflow["jobs"]["select"]
    steps = select_job["steps"]

    assert select_job["runs-on"] == "ubuntu-latest"
    assert (
        select_job["outputs"]["needs_external_approval"]
        == "${{ steps.approval.outputs.needs_external_approval }}"
    )

    checkout_idx = next(
        idx
        for idx, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    checkout_with = steps[checkout_idx]["with"]
    assert checkout_with["fetch-depth"] == 0
    assert checkout_with["persist-credentials"] is False

    targets_idx, targets_step = _find_step(steps, step_id="targets")
    draft_idx, draft_step = _find_step(steps, name="Require non-draft pull request")
    label_idx, label_step = _find_step(
        steps, name="Require 'run-ci' label on pull requests"
    )
    approval_idx, _ = _find_step(steps, step_id="approval")

    assert checkout_idx < targets_idx < draft_idx < label_idx < approval_idx
    assert 'git show "$BASE:tests/tooling/ci_targets.py"' in targets_step["run"]
    assert "$RUNNER_TEMP/base_ci_targets.py" in targets_step["run"]
    assert 'rm -f "$RUNNER_TEMP/ci_paths.py"' in targets_step["run"]
    assert 'python3 -I "$script"' in targets_step["run"]
    assert "python3 -I -" in draft_step["run"]
    assert "python3 -I -" in label_step["run"]
    assert "steps.targets.outputs.has_install == 'true'" in draft_step["if"]
    assert "steps.targets.outputs.has_eval == 'true'" in draft_step["if"]
    assert "steps.targets.outputs.has_install == 'true'" in label_step["if"]
    assert "steps.targets.outputs.has_eval == 'true'" in label_step["if"]

    # Untrusted PR fields must be passed via env:, never interpolated directly in run:.
    for step in steps:
        run_script = step.get("run", "")
        assert "github.event.pull_request." not in run_script
        assert "github.event.label." not in run_script


def test_approve_external_and_downstream_job_gating() -> None:
    workflow = _load_workflow()
    jobs = workflow["jobs"]

    approve = jobs["approve-external"]
    assert approve["runs-on"] == "ubuntu-latest"
    assert approve["environment"] == "gpu-ci-approval"
    assert _normalize_needs(approve["needs"]) == ["select"]
    assert "needs.select.result == 'success'" in approve["if"]
    assert "needs.select.outputs.needs_external_approval == 'true'" in approve["if"]
    approve_step = approve["steps"][0]
    assert (
        approve_step["env"]["PR_HEAD_SHA"]
        == "${{ github.event.pull_request.head.sha }}"
    )
    assert "PR_HEAD_SHA" in approve_step["run"]
    assert "github.event.pull_request." not in approve_step["run"]

    approval_ok = (
        "(needs.approve-external.result == 'success' || "
        "needs.approve-external.result == 'skipped')"
    )

    install = jobs["install"]
    assert _normalize_needs(install["needs"]) == ["select", "approve-external"]
    assert "!cancelled()" in install["if"]
    assert "needs.select.result == 'success'" in install["if"]
    assert approval_ok in install["if"]
    assert "needs.select.outputs.has_install == 'true'" in install["if"]

    eval_job = jobs["eval"]
    assert _normalize_needs(eval_job["needs"]) == [
        "select",
        "approve-external",
        "install",
    ]
    assert "!cancelled()" in eval_job["if"]
    assert "needs.select.result == 'success'" in eval_job["if"]
    assert approval_ok in eval_job["if"]
    assert "needs.install.result != 'cancelled'" in eval_job["if"]
    assert "needs.select.outputs.has_eval == 'true'" in eval_job["if"]

    cleanup = jobs["cleanup"]
    assert _normalize_needs(cleanup["needs"]) == [
        "select",
        "approve-external",
        "install",
        "eval",
    ]
    assert "always()" in cleanup["if"]
    assert "needs.select.result == 'success'" in cleanup["if"]
    assert approval_ok in cleanup["if"]
    assert "needs.select.outputs.has_install == 'true'" in cleanup["if"]

    final = jobs["simulator-ci"]
    assert _normalize_needs(final["needs"]) == [
        "select",
        "approve-external",
        "install",
        "eval",
    ]
    final_run = final["steps"][0]["run"]
    assert "'approve-external:${{ needs.approve-external.result }}'" in final_run
    assert "'select:${{ needs.select.result }}'" in final_run
    assert "'install:${{ needs.install.result }}'" in final_run
    assert "'eval:${{ needs.eval.result }}'" in final_run


@pytest.mark.parametrize(
    ("env_overrides", "expected"),
    [
        # Push to main never requires external PR approval.
        (
            {
                "EVENT_NAME": "push",
                "EVENT_ACTION": "",
                "EVENT_LABEL": "",
                "HEAD_REPO": "",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "",
                "HAS_INSTALL": "true",
                "HAS_EVAL": "true",
            },
            "false",
        ),
        # No affected GPU targets skips approval even for external forks.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "synchronize",
                "EVENT_LABEL": "",
                "HEAD_REPO": "contrib/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "CONTRIBUTOR",
                "HAS_INSTALL": "false",
                "HAS_EVAL": "false",
            },
            "false",
        ),
        # Same-repository PR skips external approval.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "synchronize",
                "EVENT_LABEL": "",
                "HEAD_REPO": "RLinf/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "NONE",
                "HAS_INSTALL": "false",
                "HAS_EVAL": "true",
            },
            "false",
        ),
        # Trusted collaborator/member/owner fork PRs auto-rerun when pushed by that author.
        *(
            (
                {
                    "EVENT_NAME": "pull_request",
                    "EVENT_ACTION": "synchronize",
                    "EVENT_LABEL": "",
                    "HEAD_REPO": "trusted/RPent",
                    "BASE_REPO": "RLinf/RPent",
                    "AUTHOR_ASSOCIATION": role,
                    "PR_AUTHOR": "trusted-dev",
                    "TRIGGERING_ACTOR": "trusted-dev",
                    "HAS_INSTALL": "false",
                    "HAS_EVAL": "true",
                },
                "false",
            )
            for role in ("OWNER", "MEMBER", "COLLABORATOR")
        ),
        # Another actor pushing to a collaborator's fork PR still requires approval.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "synchronize",
                "EVENT_LABEL": "",
                "HEAD_REPO": "shared-fork/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "COLLABORATOR",
                "PR_AUTHOR": "trusted-dev",
                "TRIGGERING_ACTOR": "external-pusher",
                "HAS_INSTALL": "false",
                "HAS_EVAL": "true",
            },
            "true",
        ),
        # Maintainer freshly applying run-ci on an external fork runs immediately.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "labeled",
                "EVENT_LABEL": "run-ci",
                "HEAD_REPO": "contrib/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "CONTRIBUTOR",
                "HAS_INSTALL": "true",
                "HAS_EVAL": "true",
            },
            "false",
        ),
        # External contributor pushing new commits while run-ci is present pauses for approval.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "synchronize",
                "EVENT_LABEL": "",
                "HEAD_REPO": "contrib/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "CONTRIBUTOR",
                "HAS_INSTALL": "false",
                "HAS_EVAL": "true",
            },
            "true",
        ),
        # External fork adding an unrelated label while run-ci is present still requires approval.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "labeled",
                "EVENT_LABEL": "bug",
                "HEAD_REPO": "contrib/RPent",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "FIRST_TIME_CONTRIBUTOR",
                "HAS_INSTALL": "true",
                "HAS_EVAL": "false",
            },
            "true",
        ),
        # Deleted fork (empty head repo) fails closed and requires approval.
        (
            {
                "EVENT_NAME": "pull_request",
                "EVENT_ACTION": "reopened",
                "EVENT_LABEL": "",
                "HEAD_REPO": "",
                "BASE_REPO": "RLinf/RPent",
                "AUTHOR_ASSOCIATION": "NONE",
                "HAS_INSTALL": "false",
                "HAS_EVAL": "true",
            },
            "true",
        ),
    ],
)
def test_approval_step_script_decisions(
    tmp_path: Path, env_overrides: dict[str, str], expected: str
) -> None:
    workflow = _load_workflow()
    _, approval_step = _find_step(
        workflow["jobs"]["select"]["steps"], step_id="approval"
    )
    assert (
        approval_step["env"]["PR_AUTHOR"]
        == "${{ github.event.pull_request.user.login }}"
    )
    assert approval_step["env"]["TRIGGERING_ACTOR"] == "${{ github.actor }}"
    assert (
        approval_step["env"]["PR_HEAD_SHA"]
        == "${{ github.event.pull_request.head.sha }}"
    )

    gh_output = tmp_path / "github_output.txt"
    gh_summary = tmp_path / "github_summary.md"
    env = {
        **os.environ,
        "PR_AUTHOR": "contrib",
        "TRIGGERING_ACTOR": "contrib",
        **env_overrides,
        "GITHUB_OUTPUT": str(gh_output),
        "GITHUB_STEP_SUMMARY": str(gh_summary),
        "GITHUB_SHA": "deadbeef1234",
        "PR_HEAD_SHA": "cafebabe5678",
    }

    proc = subprocess.run(
        ["bash", "-c", approval_step["run"]],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert f"needs_external_approval={expected}" in gh_output.read_text(
        encoding="utf-8"
    )
    if expected == "true":
        summary = gh_summary.read_text(encoding="utf-8")
        assert "gpu-ci-approval" in summary
        assert "cafebabe5678" in summary
        assert "deadbeef1234" in summary
    else:
        assert not gh_summary.exists()
        assert f"External approval required: {expected}" in proc.stdout


@pytest.mark.parametrize(
    ("step_name", "expected_phrase"),
    [
        ("Require non-draft pull request", "draft pull request"),
        ("Require 'run-ci' label on pull requests", "missing `run-ci` label"),
    ],
)
def test_blocking_gate_steps_report_affected_targets_in_summary(
    tmp_path: Path, step_name: str, expected_phrase: str
) -> None:
    workflow = _load_workflow()
    _, step = _find_step(workflow["jobs"]["select"]["steps"], name=step_name)

    gh_summary = tmp_path / "github_summary.md"
    env = {
        **os.environ,
        "GITHUB_STEP_SUMMARY": str(gh_summary),
        "SUITES": json.dumps(["robocasa"]),
        "INSTALL_JOBS": json.dumps([{"component": "robot-robocasa"}]),
        "EVAL_JOBS": json.dumps([{"id": "robocasa:rldx"}]),
    }

    proc = subprocess.run(
        ["bash", "-c", step["run"]],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    summary = gh_summary.read_text(encoding="utf-8")
    assert expected_phrase in summary
    assert "robocasa" in summary
    assert "robot-robocasa" in summary
    assert "robocasa:rldx" in summary


def test_targets_step_fails_closed_when_base_selector_missing(tmp_path: Path) -> None:
    workflow = _load_workflow()
    _, targets_step = _find_step(workflow["jobs"]["select"]["steps"], step_id="targets")

    repo = tmp_path / "repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, env=git_env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env, check=True
    )
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    # PR adds a malicious ci_targets.py in its workspace; select must not execute it.
    marker = tmp_path / "pwned.txt"
    pr_selector = repo / "tests" / "tooling" / "ci_targets.py"
    pr_selector.parent.mkdir(parents=True)
    pr_selector.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "EVENT_NAME": "pull_request",
        "BASE": base_sha,
        "GITHUB_SHA": base_sha,
        "RUNNER_TEMP": str(tmp_path / "runner_temp"),
    }
    (tmp_path / "runner_temp").mkdir()
    proc = subprocess.run(
        ["bash", "-c", targets_step["run"]],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Could not load trusted base selector" in proc.stdout
    assert not marker.exists()


def test_targets_step_loads_trusted_base_ci_paths_under_isolated_python(
    tmp_path: Path,
) -> None:
    workflow = _load_workflow()
    _, targets_step = _find_step(workflow["jobs"]["select"]["steps"], step_id="targets")

    repo = tmp_path / "repo"
    (repo / "tests" / "tooling").mkdir(parents=True)
    for name in ("ci_targets.py", "ci_paths.py"):
        (repo / "tests" / "tooling" / name).write_text(
            (REPO_ROOT / "tests" / "tooling" / name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(
        ["git", "add", "tests/tooling/ci_targets.py", "tests/tooling/ci_paths.py"],
        cwd=repo,
        env=git_env,
        check=True,
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env, check=True
    )
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    # PR overwrites tests/tooling/ci_paths.py maliciously; isolated runner must ignore it.
    marker = tmp_path / "pwned_paths.txt"
    (repo / "tests" / "tooling" / "ci_paths.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "add", "tests/tooling/ci_paths.py"], cwd=repo, env=git_env, check=True
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "pr"], cwd=repo, env=git_env, check=True
    )
    head_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Use a wrapper script rather than a symlink so sys.executable preserves its
    # virtualenv pyvenv.cfg (needed for tomli on Python 3.10 under `python3 -I`).
    python3_wrapper = bin_dir / "python3"
    python3_wrapper.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    python3_wrapper.chmod(0o755)
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    gh_output = tmp_path / "gh_output.txt"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "EVENT_NAME": "pull_request",
        "BASE": base_sha,
        "GITHUB_SHA": head_sha,
        "GITHUB_OUTPUT": str(gh_output),
        "RUNNER_TEMP": str(runner_temp),
    }
    proc = subprocess.run(
        ["bash", "-c", targets_step["run"]],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not marker.exists()
    assert (runner_temp / "ci_paths.py").is_file()
    assert "has_install=" in gh_output.read_text(encoding="utf-8")


def test_targets_step_clears_stale_ci_paths_when_base_has_none(tmp_path: Path) -> None:
    workflow = _load_workflow()
    _, targets_step = _find_step(workflow["jobs"]["select"]["steps"], step_id="targets")

    repo = tmp_path / "repo"
    (repo / "tests" / "tooling").mkdir(parents=True)
    (repo / "tests" / "tooling" / "ci_targets.py").write_text(
        (REPO_ROOT / "tests" / "tooling" / "ci_targets.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    subprocess.run(
        ["git", "add", "tests/tooling/ci_targets.py"], cwd=repo, env=git_env, check=True
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env, check=True
    )
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()

    marker = tmp_path / "stale_imported.txt"
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    stale = runner_temp / "ci_paths.py"
    stale.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('stale')\n"
        "INSTALL_GLOBAL_FILES = frozenset()\n"
        "INSTALL_GLOBAL_PREFIXES = ()\n"
        "RUNTIME_GLOBAL_FILES = frozenset()\n"
        "def is_component_install_file(_path): return False\n",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "EVENT_NAME": "pull_request",
        "BASE": base_sha,
        "GITHUB_SHA": base_sha,
        "GITHUB_OUTPUT": str(tmp_path / "gh_output.txt"),
        "RUNNER_TEMP": str(runner_temp),
    }
    subprocess.run(
        ["bash", "-c", targets_step["run"]],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert not stale.exists()
    assert not marker.exists()
