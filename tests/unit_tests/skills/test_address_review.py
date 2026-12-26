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
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
fetch_feedback = runpy.run_path(
    str(REPO_ROOT / ".agents/skills/address-review/fetch_feedback.py")
)


def _sample_pr_node() -> dict[str, object]:
    return {
        "number": 540,
        "title": "feat(ci): add single-source checks",
        "state": "OPEN",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "url": "https://github.com/RLinf/RPent/pull/540",
        "baseRefName": "main",
        "headRefName": "feat/demo",
        "headRefOid": "abcdef1234567890",
        "reviews": {
            "nodes": [
                {
                    "databaseId": 10,
                    "author": {"login": "reviewer-a"},
                    "state": "COMMENTED",
                    "submittedAt": "2026-12-25T16:18:34Z",
                    "body": "### Findings\n| F1 | major | correctness | `rpent/x.py:1` | bug | confirmed | here |",
                },
                {
                    "databaseId": 11,
                    "author": {"login": "reviewer-b"},
                    "state": "COMMENTED",
                    "submittedAt": "2026-12-25T16:20:00Z",
                    "body": "",
                },
                {
                    "databaseId": 12,
                    "author": {"login": "maintainer"},
                    "state": "APPROVED",
                    "submittedAt": "2026-12-26T01:38:01Z",
                    "body": "",
                },
                {
                    "databaseId": 13,
                    "author": {"login": "reviewer-c"},
                    "state": "CHANGES_REQUESTED",
                    "submittedAt": "2026-12-26T01:40:00Z",
                    "body": "",
                },
            ]
        },
        "reviewThreads": {
            "nodes": [
                {
                    "id": "PRRT_open",
                    "isResolved": False,
                    "isOutdated": False,
                    "path": ".agents/skills/route.py",
                    "line": 360,
                    "originalLine": 360,
                    "comments": {
                        "nodes": [
                            {
                                "databaseId": 5001,
                                "author": {"login": "reviewer-a"},
                                "createdAt": "2026-12-25T16:18:34Z",
                                "body": "Handle empty frozenset() calls.",
                            },
                            {
                                "databaseId": 5002,
                                "author": {"login": "author-a"},
                                "createdAt": "2026-12-25T16:25:00Z",
                                "body": "Will fix.",
                            },
                        ]
                    },
                },
                {
                    "id": "PRRT_closed",
                    "isResolved": True,
                    "isOutdated": True,
                    "path": ".agents/skills/code/check.py",
                    "line": None,
                    "originalLine": 116,
                    "comments": {
                        "nodes": [
                            {
                                "databaseId": 5003,
                                "author": {"login": "reviewer-a"},
                                "createdAt": "2026-12-25T16:18:34Z",
                                "body": "Already fixed.",
                            }
                        ]
                    },
                },
            ]
        },
        "comments": {
            "nodes": [
                {
                    "databaseId": 9001,
                    "author": {"login": "read-the-docs-community"},
                    "createdAt": "2026-12-25T16:00:00Z",
                    "body": "RTD preview built",
                },
                {
                    "databaseId": 9002,
                    "author": {"login": "qurakchin"},
                    "createdAt": "2026-12-25T16:10:00Z",
                    "body": "These newly documented extension points have no production caller.",
                },
            ]
        },
    }


def test_parse_feedback_filters_resolved_threads_bot_comments_and_extracts_failed_ci():
    check_runs = [
        {
            "id": 101,
            "name": "Pre-commit",
            "status": "completed",
            "conclusion": "success",
        },
        {
            "id": 102,
            "name": "Simulator CI",
            "status": "completed",
            "conclusion": "skipped",
        },
        {"id": 103, "name": "Docs", "status": "in_progress", "conclusion": None},
        {
            "id": 104,
            "name": "Unit tests (3.11)",
            "status": "completed",
            "conclusion": "failure",
            "html_url": "https://github.com/RLinf/RPent/actions/runs/1/job/104",
        },
    ]
    annotations = {
        104: [
            {
                "path": "tests/unit_tests/skills/test_route.py",
                "start_line": 42,
                "annotation_level": "failure",
                "message": "AssertionError: missing CI target",
            }
        ]
    }
    job_steps = {104: ["Run unit tests with coverage"]}

    report = fetch_feedback["parse_feedback"](
        _sample_pr_node(),
        check_runs,
        annotations_by_id=annotations,
        job_steps_by_id=job_steps,
    )
    assert report["pr"]["head_sha"] == "abcdef123456"
    assert report["checks"]["passed_or_skipped"] == 2
    assert report["checks"]["passed"] == ["Pre-commit"]
    assert report["checks"]["skipped"] == ["Simulator CI"]
    assert report["checks"]["pending"] == ["Docs"]
    assert len(report["checks"]["failed"]) == 1
    assert report["checks"]["failed"][0]["failed_steps"] == [
        "Run unit tests with coverage"
    ]
    assert report["checks"]["failed"][0]["annotations"][0]["line"] == 42

    # Unresolved-only by default; bot comments dropped; human top-level comments kept.
    assert [t["thread_id"] for t in report["unresolved_threads"]] == ["PRRT_open"]
    assert report["unresolved_threads"][0]["reply_to_id"] == 5001
    assert [c["author"] for c in report["issue_comments"]] == ["qurakchin"]
    assert [r["author"] for r in report["reviews"]] == [
        "reviewer-a",
        "maintainer",
        "reviewer-c",
    ]

    rendered = fetch_feedback["render_text"](report)
    assert "CI: 1 passed, 1 skipped, 1 pending, 1 failed" in rendered
    assert "Pending: Docs" in rendered
    assert "Passed: Pre-commit" not in rendered
    assert "Unit tests (3.11)" in rendered
    assert "PRRT_open" in rendered
    assert "reply_to=5001" in rendered
    assert "@qurakchin" in rendered
    assert "@reviewer-c [CHANGES_REQUESTED]" in rendered
    assert "read-the-docs-community" not in rendered
    assert "PRRT_closed" not in rendered

    with_body = fetch_feedback["render_text"](report, include_body=True)
    assert "Passed: Pre-commit" in with_body
    assert "Skipped: Simulator CI" in with_body

    # include_resolved=True keeps resolved threads too.
    all_report = fetch_feedback["parse_feedback"](
        _sample_pr_node(), check_runs, include_resolved=True
    )
    assert [t["thread_id"] for t in all_report["unresolved_threads"]] == [
        "PRRT_open",
        "PRRT_closed",
    ]
    assert all_report["unresolved_threads"][1]["line"] == 116


def test_fetch_feedback_main_handles_invalid_repo_missing_gh_and_json_output(
    monkeypatch, capsys
):
    assert fetch_feedback["main"](["540", "--repo", "not-a-repo"]) == 1
    assert "OWNER/NAME" in capsys.readouterr().err

    def missing_gh(*args, **kwargs):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(fetch_feedback["subprocess"], "run", missing_gh)
    assert fetch_feedback["main"](["540"]) == 1
    assert "gh CLI not found" in capsys.readouterr().err

    sample = fetch_feedback["parse_feedback"](_sample_pr_node(), [])
    monkeypatch.setitem(
        fetch_feedback["main"].__globals__,
        "fetch_pr_feedback",
        lambda pr, repo, include_resolved: sample,
    )
    assert fetch_feedback["main"](["540", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["pr"]["number"] == 540
    assert parsed["unresolved_threads"][0]["thread_id"] == "PRRT_open"


def test_render_text_preserves_full_review_findings_and_handles_statuses_pagination_and_nulls(
    monkeypatch,
):
    lint_review = runpy.run_path(
        str(REPO_ROOT / ".agents/skills/review-pr/lint_review.py")
    )
    node = _sample_pr_node()
    node["reviews"]["nodes"].append(
        {
            "databaseId": 99,
            "author": {"login": "bot-reviewer"},
            "state": "COMMENTED",
            "submittedAt": "2026-12-26T05:00:00Z",
            "body": lint_review["TEMPLATE"],
        }
    )
    # Nullable GraphQL nodes lists may include None entries on partial errors.
    node["reviewThreads"]["nodes"].append(None)
    node["comments"]["nodes"].append(None)
    node["reviews"]["nodes"].append(None)
    node["comments"]["pageInfo"] = {"hasPreviousPage": True}

    commit_statuses = [
        {
            "id": 7001,
            "context": "docs/readthedocs.org:rpent",
            "state": "failure",
            "description": "Sphinx build failed",
            "target_url": "https://app.readthedocs.org/builds/1",
        },
        {
            "id": 7002,
            "context": "docs/readthedocs.org:rpent-cn",
            "state": "success",
            "description": "Passed",
        },
        {
            "id": 7003,
            "context": "external/pending",
            "state": "pending",
            "description": "Queued",
        },
    ]

    report = fetch_feedback["parse_feedback"](node, [], commit_statuses=commit_statuses)
    assert report["checks"]["passed_or_skipped"] == 1
    assert report["checks"]["pending"] == ["external/pending"]
    assert len(report["checks"]["failed"]) == 1
    assert report["checks"]["failed"][0]["name"] == "docs/readthedocs.org:rpent"
    assert any("comments truncated" in w for w in report["truncated"])

    # Default text mode must keep the full review body (### Findings and #### F2),
    # whereas compact=True truncates long reviews to a one-line preview.
    full_text = fetch_feedback["render_text"](report)
    assert "### Findings" in full_text
    assert "#### F2" in full_text
    assert "docs/readthedocs.org:rpent" in full_text
    assert "Warning (truncated):" in full_text

    compact_text = fetch_feedback["render_text"](report, compact=True)
    assert "#### F2" not in compact_text

    # Test reviewThreads cursor pagination and GraphQL error surfacing in fetch_pr_feedback.
    page1 = {
        "data": {
            "repository": {
                "pullRequest": {
                    **_sample_pr_node(),
                    "reviewThreads": {
                        "pageInfo": {"hasNextPage": True, "endCursor": "CUR_1"},
                        "nodes": [_sample_pr_node()["reviewThreads"]["nodes"][0]],
                    },
                }
            }
        }
    }
    page2 = {
        "data": {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [
                            {
                                "id": "PRRT_page2",
                                "isResolved": False,
                                "isOutdated": False,
                                "path": "rpent/y.py",
                                "line": 12,
                                "originalLine": 12,
                                "comments": {
                                    "pageInfo": {"hasNextPage": False},
                                    "nodes": [
                                        {
                                            "databaseId": 6001,
                                            "author": {"login": "reviewer-z"},
                                            "createdAt": "2026-12-26T06:00:00Z",
                                            "body": "Second page thread.",
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                }
            }
        }
    }
    responses = [
        page1,
        page2,
        {"total_count": 0, "check_runs": []},
        {"statuses": commit_statuses},
    ]
    monkeypatch.setitem(
        fetch_feedback["fetch_pr_feedback"].__globals__,
        "_gh_json",
        lambda *args: responses.pop(0),
    )
    paged = fetch_feedback["fetch_pr_feedback"](540)
    assert [t["thread_id"] for t in paged["unresolved_threads"]] == [
        "PRRT_open",
        "PRRT_page2",
    ]
    assert paged["checks"]["failed"][0]["name"] == "docs/readthedocs.org:rpent"

    # GraphQL errors with missing pullRequest must surface the GraphQL error message.
    monkeypatch.setitem(
        fetch_feedback["fetch_pr_feedback"].__globals__,
        "_gh_json",
        lambda *args: {
            "errors": [{"message": "API rate limit exceeded"}],
            "data": None,
        },
    )
    try:
        fetch_feedback["fetch_pr_feedback"](540)
        raise AssertionError("expected RuntimeError on GraphQL error")
    except RuntimeError as exc:
        assert "API rate limit exceeded" in str(exc)


def test_gh_json_retries_transient_errors_and_fails_fast_on_non_transient(monkeypatch):
    sleeps: list[float] = []
    calls: list[tuple[list[str], int | None]] = []

    def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(fetch_feedback["time"], "sleep", fake_sleep)

    # Transient timeout + EOF should retry with backoff and succeed on attempt 3.
    outcomes = [
        subprocess.TimeoutExpired(["gh", "api", "graphql"], 30),
        subprocess.CompletedProcess(
            ["gh", "api", "graphql"],
            1,
            stdout="",
            stderr='Post "https://api.github.com/graphql": EOF',
        ),
        subprocess.CompletedProcess(
            ["gh", "api", "graphql"], 0, stdout='{"ok": true}', stderr=""
        ),
    ]

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("timeout")))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(fetch_feedback["subprocess"], "run", fake_run)
    assert fetch_feedback["_gh_json"]("api", "graphql") == {"ok": True}
    assert len(calls) == 3
    assert all(timeout == 30 for _, timeout in calls)
    assert sleeps == [0.5, 1.0]

    # Non-transient 404 mentioning PR number "502" must NOT trigger retries.
    sleeps.clear()
    calls.clear()

    def fake_404(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("timeout")))
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="GraphQL: Could not resolve to a PullRequest with the number of 502",
        )

    monkeypatch.setattr(fetch_feedback["subprocess"], "run", fake_404)
    try:
        fetch_feedback["_gh_json"]("api", "graphql")
        raise AssertionError("expected RuntimeError on non-transient GraphQL error")
    except RuntimeError as exc:
        assert "number of 502" in str(exc)
    assert len(calls) == 1
    assert sleeps == []


def test_fetch_pr_feedback_runs_failed_diagnostics_concurrently_and_supports_with_body(
    monkeypatch, capsys
):
    node = {
        **_sample_pr_node(),
        "author": {"login": "pr-author"},
        "body": "## Description\n\nAdds parallel fetch.\n\n## Testing\n\nUnit tests.",
        "files": {
            "pageInfo": {"hasNextPage": False},
            "nodes": [
                {"path": "rpent/tools/toolkit.py"},
                {"path": "tests/unit_tests/test_toolkit.py"},
            ],
        },
    }
    gql_resp = {"data": {"repository": {"pullRequest": node}}}
    check_runs_resp = {
        "total_count": 2,
        "check_runs": [
            {
                "id": 201,
                "name": "Unit tests (3.11)",
                "status": "completed",
                "conclusion": "failure",
                "html_url": "https://example.invalid/201",
            },
            {
                "id": 202,
                "name": "Pre-commit",
                "status": "completed",
                "conclusion": "failure",
                "html_url": "https://example.invalid/202",
            },
        ],
    }

    barrier = threading.Barrier(2, timeout=5)
    barrier_reached = {"ok": False}

    def fake_gh(*args):
        if args[:2] == ("api", "graphql"):
            return gql_resp
        endpoint = args[1]
        if "/check-runs?per_page=" in endpoint:
            return check_runs_resp
        if endpoint.endswith("/check-runs/201/annotations"):
            barrier.wait()
            barrier_reached["ok"] = True
            return [
                {
                    "path": "rpent/tools/toolkit.py",
                    "start_line": 12,
                    "annotation_level": "failure",
                    "message": "boom",
                }
            ]
        if endpoint.endswith("/check-runs/202/annotations"):
            barrier.wait()
            barrier_reached["ok"] = True
            raise RuntimeError("transient annotation error")
        if endpoint.endswith("/actions/jobs/201"):
            return {"steps": [{"name": "Run pytest", "conclusion": "failure"}]}
        if endpoint.endswith("/actions/jobs/202"):
            return {"steps": [{"name": "Run ruff", "conclusion": "failure"}]}
        if endpoint.endswith("/status"):
            return {
                "statuses": [
                    {
                        "id": 301,
                        "context": "docs/readthedocs.org:rpent",
                        "state": "success",
                    }
                ]
            }
        raise AssertionError(f"unexpected gh call: {args}")

    monkeypatch.setitem(
        fetch_feedback["fetch_pr_feedback"].__globals__, "_gh_json", fake_gh
    )
    report = fetch_feedback["fetch_pr_feedback"](540)
    assert barrier_reached["ok"] is True
    assert report["pr"]["author"] == "pr-author"
    assert "Adds parallel fetch." in report["pr"]["body"]
    assert report["files"] == [
        "rpent/tools/toolkit.py",
        "tests/unit_tests/test_toolkit.py",
    ]
    failed_by_id = {c["id"]: c for c in report["checks"]["failed"]}
    assert failed_by_id[201]["failed_steps"] == ["Run pytest"]
    assert failed_by_id[201]["annotations"][0]["message"] == "boom"
    assert failed_by_id[202]["failed_steps"] == ["Run ruff"]
    assert failed_by_id[202]["annotations"] == []

    # Default text output omits PR description and changed files; --with-body includes both.
    default_text = fetch_feedback["render_text"](report)
    assert "by @pr-author" in default_text
    assert "PR description:" not in default_text
    assert "Changed files (2):" not in default_text

    with_body_text = fetch_feedback["render_text"](report, include_body=True)
    assert "PR description:" in with_body_text
    assert "Adds parallel fetch." in with_body_text
    assert "Changed files (2):" in with_body_text
    assert "rpent/tools/toolkit.py" in with_body_text

    monkeypatch.setitem(
        fetch_feedback["main"].__globals__,
        "fetch_pr_feedback",
        lambda pr, repo, include_resolved: report,
    )
    assert fetch_feedback["main"](["540", "--with-body"]) == 0
    cli_out = capsys.readouterr().out
    assert "PR description:" in cli_out
    assert "Changed files (2):" in cli_out
