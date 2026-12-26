#!/usr/bin/env python3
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

"""Fetch unresolved PR review threads, top-level comments, and failed CI diagnostics.

Read-only helper for the ``address-review`` skill. Never edits code, pushes,
posts comments, or resolves threads.

Usage::

    python3 .agents/skills/address-review/fetch_feedback.py 540
    python3 .agents/skills/address-review/fetch_feedback.py 540 --json
    python3 .agents/skills/address-review/fetch_feedback.py 540 --all-threads
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any

sys.dont_write_bytecode = True

DEFAULT_REPO = "RLinf/RPent"
IGNORED_COMMENT_AUTHORS = frozenset({"read-the-docs-community", "readthedocs"})
FAILED_CONCLUSIONS = frozenset(
    {"failure", "timed_out", "cancelled", "action_required", "startup_failure"}
)

_PR_FEEDBACK_QUERY = """\
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number
      title
      state
      isDraft
      mergeable
      url
      baseRefName
      headRefName
      headRefOid
      reviews(last: 30) {
        nodes {
          databaseId
          author { login }
          state
          submittedAt
          body
        }
      }
      reviewThreads(first: 100) {
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          originalLine
          comments(first: 20) {
            nodes {
              databaseId
              author { login }
              createdAt
              body
            }
          }
        }
      }
      comments(last: 50) {
        nodes {
          databaseId
          author { login }
          createdAt
          body
        }
      }
    }
  }
}
"""


def _gh_json(*args: str) -> Any:
    try:
        proc = subprocess.run(
            ["gh", *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "gh CLI not found on PATH; install GitHub CLI (https://cli.github.com)"
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {detail}")
    return json.loads(proc.stdout)


def _split_repo(repo: str) -> tuple[str, str]:
    parts = repo.strip().split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"expected --repo in OWNER/NAME form, got {repo!r}")
    return parts[0], parts[1]


def parse_feedback(
    pr_node: dict[str, Any],
    check_runs: list[dict[str, Any]],
    *,
    annotations_by_id: dict[int, list[dict[str, Any]]] | None = None,
    job_steps_by_id: dict[int, list[str]] | None = None,
    include_resolved: bool = False,
) -> dict[str, Any]:
    """Normalize raw GitHub GraphQL and Check Runs payloads into a compact triage brief."""
    annotations_map = annotations_by_id or {}
    steps_map = job_steps_by_id or {}

    threads: list[dict[str, Any]] = []
    for node in (pr_node.get("reviewThreads") or {}).get("nodes") or ():
        if not include_resolved and node.get("isResolved"):
            continue
        raw_comments = (node.get("comments") or {}).get("nodes") or ()
        if not raw_comments:
            continue
        comments = [
            {
                "id": c.get("databaseId"),
                "author": ((c.get("author") or {}).get("login") or "ghost"),
                "created_at": c.get("createdAt") or "",
                "body": (c.get("body") or "").strip(),
            }
            for c in raw_comments
        ]
        threads.append(
            {
                "thread_id": node.get("id") or "",
                "is_resolved": bool(node.get("isResolved")),
                "is_outdated": bool(node.get("isOutdated")),
                "path": node.get("path") or "",
                "line": node.get("line") or node.get("originalLine"),
                "reply_to_id": comments[0]["id"],
                "comments": comments,
            }
        )

    issue_comments: list[dict[str, Any]] = []
    for c in (pr_node.get("comments") or {}).get("nodes") or ():
        author = ((c.get("author") or {}).get("login") or "ghost").strip()
        if author in IGNORED_COMMENT_AUTHORS:
            continue
        body = (c.get("body") or "").strip()
        if not body:
            continue
        issue_comments.append(
            {
                "id": c.get("databaseId"),
                "author": author,
                "created_at": c.get("createdAt") or "",
                "body": body,
            }
        )

    reviews: list[dict[str, Any]] = []
    for rev in (pr_node.get("reviews") or {}).get("nodes") or ():
        body = (rev.get("body") or "").strip()
        state = rev.get("state") or ""
        if not body and state not in {"APPROVED", "CHANGES_REQUESTED"}:
            continue
        reviews.append(
            {
                "id": rev.get("databaseId"),
                "author": ((rev.get("author") or {}).get("login") or "ghost"),
                "state": state,
                "submitted_at": rev.get("submittedAt") or "",
                "body": body,
            }
        )

    failed_checks: list[dict[str, Any]] = []
    pending_checks: list[str] = []
    passed_count = 0
    for run in check_runs:
        name = str(run.get("name") or "")
        status = str(run.get("status") or "")
        conclusion = str(run.get("conclusion") or "")
        if status != "completed":
            pending_checks.append(name)
            continue
        if conclusion in FAILED_CONCLUSIONS:
            run_id = run.get("id")
            anns = [
                {
                    "path": a.get("path") or "",
                    "line": a.get("start_line"),
                    "level": a.get("annotation_level") or "",
                    "message": (a.get("message") or "").strip(),
                }
                for a in (
                    annotations_map.get(run_id, []) if isinstance(run_id, int) else []
                )[:10]
            ]
            failed_checks.append(
                {
                    "id": run_id,
                    "name": name,
                    "conclusion": conclusion,
                    "html_url": run.get("html_url") or "",
                    "failed_steps": steps_map.get(run_id, [])
                    if isinstance(run_id, int)
                    else [],
                    "annotations": anns,
                }
            )
        elif conclusion in {"success", "neutral", "skipped"}:
            passed_count += 1

    return {
        "pr": {
            "number": pr_node.get("number"),
            "title": pr_node.get("title") or "",
            "state": pr_node.get("state") or "",
            "is_draft": bool(pr_node.get("isDraft")),
            "mergeable": pr_node.get("mergeable") or "",
            "base": pr_node.get("baseRefName") or "",
            "head": pr_node.get("headRefName") or "",
            "head_sha": (pr_node.get("headRefOid") or "")[:12],
            "url": pr_node.get("url") or "",
        },
        "checks": {
            "passed_or_skipped": passed_count,
            "pending": pending_checks,
            "failed": failed_checks,
        },
        "unresolved_threads": threads,
        "issue_comments": issue_comments,
        "reviews": reviews,
    }


def _preview(text: str, limit: int = 240) -> str:
    clean = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def render_text(report: dict[str, Any]) -> str:
    """Format the normalized PR feedback brief for terminal / agent reading."""
    pr = report["pr"]
    checks = report["checks"]
    state_bits = [pr["state"]]
    if pr["is_draft"]:
        state_bits.append("draft")
    state_bits.append(f"mergeable={pr['mergeable']}")
    lines = [
        f"PR #{pr['number']} ({', '.join(state_bits)}): {pr['title']}",
        f"Branch: {pr['head']} -> {pr['base']} (head {pr['head_sha']}) · {pr['url']}",
        f"CI: {checks['passed_or_skipped']} passed/skipped, {len(checks['pending'])} pending, {len(checks['failed'])} failed",
    ]

    if checks["failed"]:
        lines.extend(["", f"Failed CI checks ({len(checks['failed'])}):"])
        for chk in checks["failed"]:
            steps = ", ".join(chk["failed_steps"]) or "see job log"
            lines.append(
                f"  - [{chk['conclusion']}] {chk['name']} (id={chk['id']}, failed steps: {steps})"
            )
            for ann in chk["annotations"][:5]:
                loc = f"{ann['path']}:{ann['line']} " if ann["path"] else ""
                lines.append(f"      * {loc}{_preview(ann['message'], 160)}")

    threads = report["unresolved_threads"]
    if threads:
        lines.extend(["", f"Review threads ({len(threads)}):"])
        for idx, t in enumerate(threads, 1):
            loc = f"{t['path']}:{t['line']}" if t["line"] else t["path"]
            flags = []
            if t["is_resolved"]:
                flags.append("resolved")
            if t["is_outdated"]:
                flags.append("outdated")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            first = t["comments"][0]
            lines.append(
                f"  {idx}. {loc}{flag_str} by @{first['author']} "
                f"(thread={t['thread_id']}, reply_to={t['reply_to_id']}):"
            )
            lines.append(f"     {_preview(first['body'])}")
            for follow in t["comments"][1:]:
                lines.append(
                    f"     -> @{follow['author']}: {_preview(follow['body'], 160)}"
                )
    else:
        lines.extend(["", "Review threads: none unresolved."])

    issue_comments = report["issue_comments"]
    if issue_comments:
        lines.extend(["", f"Top-level PR comments ({len(issue_comments)}):"])
        for c in issue_comments:
            lines.append(f"  - @{c['author']} (id={c['id']}): {_preview(c['body'])}")

    reviews = [
        r
        for r in report["reviews"]
        if r["body"] or r["state"] in {"APPROVED", "CHANGES_REQUESTED"}
    ]
    if reviews:
        lines.extend(["", f"Reviews ({len(reviews)}):"])
        for r in reviews:
            summary = _preview(r["body"], 180) if r["body"] else "(no body)"
            lines.append(
                f"  - @{r['author']} [{r['state']}] {r['submitted_at'][:16]}: {summary}"
            )

    return "\n".join(lines)


def fetch_pr_feedback(
    pr_number: int,
    *,
    repo: str = DEFAULT_REPO,
    include_resolved: bool = False,
) -> dict[str, Any]:
    """Fetch PR reviews, unresolved threads, top-level comments, and failed CI metadata."""
    owner, name = _split_repo(repo)
    gql = _gh_json(
        "api",
        "graphql",
        "-f",
        f"query={_PR_FEEDBACK_QUERY}",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-F",
        f"number={pr_number}",
    )
    pr_node = ((gql.get("data") or {}).get("repository") or {}).get("pullRequest")
    if not pr_node:
        raise RuntimeError(f"PR #{pr_number} not found in {repo}")

    head_sha = pr_node.get("headRefOid") or ""
    check_runs: list[dict[str, Any]] = []
    annotations_by_id: dict[int, list[dict[str, Any]]] = {}
    job_steps_by_id: dict[int, list[str]] = {}
    if head_sha:
        checks_resp = _gh_json(
            "api",
            f"repos/{owner}/{name}/commits/{head_sha}/check-runs?per_page=100",
        )
        check_runs = list(checks_resp.get("check_runs") or ())
        for run in check_runs:
            if (
                run.get("status") == "completed"
                and run.get("conclusion") in FAILED_CONCLUSIONS
                and isinstance(run.get("id"), int)
            ):
                run_id = int(run["id"])
                try:
                    anns = _gh_json(
                        "api", f"repos/{owner}/{name}/check-runs/{run_id}/annotations"
                    )
                    if isinstance(anns, list):
                        annotations_by_id[run_id] = anns
                except RuntimeError:
                    pass
                try:
                    job = _gh_json("api", f"repos/{owner}/{name}/actions/jobs/{run_id}")
                    failed_steps = [
                        str(s.get("name") or "")
                        for s in (job.get("steps") or ())
                        if s.get("conclusion") in FAILED_CONCLUSIONS
                    ]
                    if failed_steps:
                        job_steps_by_id[run_id] = failed_steps
                except RuntimeError:
                    pass

    return parse_feedback(
        pr_node,
        check_runs,
        annotations_by_id=annotations_by_id,
        job_steps_by_id=job_steps_by_id,
        include_resolved=include_resolved,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pr", type=int, help="Pull request number")
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository owner/name (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--all-threads",
        action="store_true",
        help="Include resolved review threads in addition to unresolved ones",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    try:
        report = fetch_pr_feedback(
            args.pr, repo=args.repo, include_resolved=args.all_threads
        )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
