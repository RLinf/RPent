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
    assert "Unit tests (3.11)" in rendered
    assert "PRRT_open" in rendered
    assert "reply_to=5001" in rendered
    assert "@qurakchin" in rendered
    assert "@reviewer-c [CHANGES_REQUESTED]" in rendered
    assert "read-the-docs-community" not in rendered
    assert "PRRT_closed" not in rendered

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
