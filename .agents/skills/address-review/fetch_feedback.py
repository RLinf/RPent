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
    python3 .agents/skills/address-review/fetch_feedback.py 540 --with-body
    python3 .agents/skills/address-review/fetch_feedback.py 540 --compact
    python3 .agents/skills/address-review/fetch_feedback.py 540 --json
    python3 .agents/skills/address-review/fetch_feedback.py 540 --all-threads
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

DEFAULT_REPO = "RLinf/RPent"
IGNORED_COMMENT_AUTHORS = frozenset({"read-the-docs-community", "readthedocs"})
FAILED_CONCLUSIONS = frozenset(
    {"failure", "timed_out", "cancelled", "action_required", "startup_failure"}
)
FAILED_STATUS_STATES = frozenset({"failure", "error"})
_MAX_THREAD_PAGES = 20
_MAX_CHECK_RUN_PAGES = 10
_GH_TIMEOUT_SECONDS = 30
_GH_MAX_ATTEMPTS = 3
_GH_RETRY_BASE_DELAY = 0.5
_MAX_DIAGNOSTIC_WORKERS = 4
_TRANSIENT_GH_RE = re.compile(
    r"\b(?:eof|timed out|i/o timeout|connection reset|tls handshake|"
    r"context deadline exceeded|bad gateway|service unavailable|"
    r"gateway timeout|temporary failure|http\s+50[234])\b",
    re.IGNORECASE,
)

_PR_FEEDBACK_QUERY = """\
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number
      title
      body
      author { login }
      state
      isDraft
      mergeable
      url
      baseRefName
      headRefName
      headRefOid
      files(first: 100) {
        pageInfo { hasNextPage }
        nodes {
          path
        }
      }
      reviews(last: 30) {
        pageInfo { hasPreviousPage }
        nodes {
          databaseId
          author { login }
          state
          submittedAt
          body
        }
      }
      reviewThreads(first: 100) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          originalLine
          comments(first: 50) {
            pageInfo { hasNextPage }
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
        pageInfo { hasPreviousPage }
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

_REVIEW_THREADS_PAGE_QUERY = """\
query($owner: String!, $name: String!, $number: Int!, $cursor: String!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          originalLine
          comments(first: 50) {
            pageInfo { hasNextPage }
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
  }
}
"""


def _gh_json(*args: str) -> Any:
    for attempt in range(1, _GH_MAX_ATTEMPTS + 1):
        try:
            proc = subprocess.run(
                ["gh", *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=_GH_TIMEOUT_SECONDS,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "gh CLI not found on PATH; install GitHub CLI (https://cli.github.com)"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            if attempt < _GH_MAX_ATTEMPTS:
                time.sleep(_GH_RETRY_BASE_DELAY * (2 ** (attempt - 1)))
                continue
            raise RuntimeError(
                f"gh {' '.join(args[:3])} timed out after {_GH_TIMEOUT_SECONDS}s"
            ) from exc
        if proc.returncode == 0:
            return json.loads(proc.stdout)
        detail = (proc.stderr or proc.stdout).strip()
        if attempt < _GH_MAX_ATTEMPTS and _TRANSIENT_GH_RE.search(detail):
            time.sleep(_GH_RETRY_BASE_DELAY * (2 ** (attempt - 1)))
            continue
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {detail}")
    raise RuntimeError(f"gh {' '.join(args[:3])} failed after retries")


def _split_repo(repo: str) -> tuple[str, str]:
    parts = repo.strip().split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"expected --repo in OWNER/NAME form, got {repo!r}")
    return parts[0], parts[1]


def _graphql_error_summary(gql: Any) -> str | None:
    if not isinstance(gql, dict):
        return None
    errors = gql.get("errors")
    if not isinstance(errors, list) or not errors:
        return None
    messages = [str(err.get("message") or err) for err in errors if err is not None]
    return "; ".join(messages) if messages else None


def parse_feedback(
    pr_node: dict[str, Any],
    check_runs: list[dict[str, Any]],
    *,
    commit_statuses: list[dict[str, Any]] | None = None,
    annotations_by_id: dict[int, list[dict[str, Any]]] | None = None,
    job_steps_by_id: dict[int, list[str]] | None = None,
    include_resolved: bool = False,
    truncation_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Normalize raw GitHub GraphQL, Check Runs, and Commit Status payloads into a triage brief."""
    annotations_map = annotations_by_id or {}
    steps_map = job_steps_by_id or {}
    truncated = list(truncation_warnings or ())

    threads_conn = pr_node.get("reviewThreads") or {}
    if (threads_conn.get("pageInfo") or {}).get("hasNextPage"):
        msg = "reviewThreads truncated after pagination limit"
        if msg not in truncated:
            truncated.append(msg)

    threads: list[dict[str, Any]] = []
    for node in threads_conn.get("nodes") or ():
        if not isinstance(node, dict):
            continue
        if not include_resolved and node.get("isResolved"):
            continue
        comments_conn = node.get("comments") or {}
        if (comments_conn.get("pageInfo") or {}).get("hasNextPage"):
            truncated.append(
                f"thread {node.get('id') or node.get('path') or '?'} has >50 comments"
            )
        raw_comments = [
            c for c in (comments_conn.get("nodes") or ()) if isinstance(c, dict)
        ]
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

    comments_conn = pr_node.get("comments") or {}
    if (comments_conn.get("pageInfo") or {}).get("hasPreviousPage"):
        truncated.append("top-level issue comments truncated to latest 50")

    issue_comments: list[dict[str, Any]] = []
    for c in comments_conn.get("nodes") or ():
        if not isinstance(c, dict):
            continue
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

    reviews_conn = pr_node.get("reviews") or {}
    if (reviews_conn.get("pageInfo") or {}).get("hasPreviousPage"):
        truncated.append("reviews truncated to latest 30")

    reviews: list[dict[str, Any]] = []
    for rev in reviews_conn.get("nodes") or ():
        if not isinstance(rev, dict):
            continue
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
    passed_checks: list[str] = []
    skipped_checks: list[str] = []
    for run in check_runs:
        if not isinstance(run, dict):
            continue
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
                if isinstance(a, dict)
            ]
            failed_checks.append(
                {
                    "kind": "check_run",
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
        elif conclusion in {"success", "neutral"}:
            passed_checks.append(name)
        elif conclusion == "skipped":
            skipped_checks.append(name)

    for st in commit_statuses or ():
        if not isinstance(st, dict):
            continue
        context = str(st.get("context") or "")
        state = str(st.get("state") or "").lower()
        if state == "pending":
            pending_checks.append(context)
        elif state in FAILED_STATUS_STATES:
            desc = (st.get("description") or "").strip()
            failed_checks.append(
                {
                    "kind": "status",
                    "id": st.get("id"),
                    "name": context,
                    "conclusion": state,
                    "html_url": st.get("target_url") or "",
                    "failed_steps": [desc] if desc else [],
                    "annotations": [],
                }
            )
        elif state == "success":
            passed_checks.append(context)

    files_conn = pr_node.get("files") or {}
    if (files_conn.get("pageInfo") or {}).get("hasNextPage"):
        truncated.append("changed files list truncated to first 100")
    changed_files = [
        str(f["path"])
        for f in (files_conn.get("nodes") or ())
        if isinstance(f, dict) and f.get("path")
    ]

    return {
        "pr": {
            "number": pr_node.get("number"),
            "title": pr_node.get("title") or "",
            "author": ((pr_node.get("author") or {}).get("login") or ""),
            "body": (pr_node.get("body") or "").strip(),
            "state": pr_node.get("state") or "",
            "is_draft": bool(pr_node.get("isDraft")),
            "mergeable": pr_node.get("mergeable") or "",
            "base": pr_node.get("baseRefName") or "",
            "head": pr_node.get("headRefName") or "",
            "head_sha": (pr_node.get("headRefOid") or "")[:12],
            "url": pr_node.get("url") or "",
        },
        "files": changed_files,
        "checks": {
            "passed_or_skipped": len(passed_checks) + len(skipped_checks),
            "passed": passed_checks,
            "skipped": skipped_checks,
            "pending": pending_checks,
            "failed": failed_checks,
        },
        "unresolved_threads": threads,
        "issue_comments": issue_comments,
        "reviews": reviews,
        "truncated": truncated,
    }


def _preview(text: str, limit: int = 240) -> str:
    clean = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _indent_body(text: str, prefix: str) -> list[str]:
    return [f"{prefix}{line}" if line.strip() else "" for line in text.splitlines()]


def render_text(
    report: dict[str, Any],
    *,
    compact: bool = False,
    include_body: bool = False,
) -> str:
    """Format the normalized PR feedback brief for terminal / agent reading.

    Prints full multi-line bodies by default so ``### Findings``, ``Posted = here``
    sections, and inline ``Suggested fix:`` / ``Evidence:`` blocks stay intact.
    Pass ``compact=True`` for single-line truncated previews, and
    ``include_body=True`` to also include the PR description and changed files.
    """
    pr = report["pr"]
    checks = report["checks"]
    state_bits = [pr["state"]]
    if pr["is_draft"]:
        state_bits.append("draft")
    state_bits.append(f"mergeable={pr['mergeable']}")
    author_bit = f" · by @{pr['author']}" if pr.get("author") else ""
    passed_names: list[str] = list(checks.get("passed") or ())
    skipped_names: list[str] = list(checks.get("skipped") or ())
    if "passed" in checks or "skipped" in checks:
        ci_summary = (
            f"CI: {len(passed_names)} passed, {len(skipped_names)} skipped, "
            f"{len(checks['pending'])} pending, {len(checks['failed'])} failed"
        )
    else:
        ci_summary = (
            f"CI: {checks['passed_or_skipped']} passed/skipped, "
            f"{len(checks['pending'])} pending, {len(checks['failed'])} failed"
        )
    lines = [
        f"PR #{pr['number']} ({', '.join(state_bits)}): {pr['title']}",
        f"Branch: {pr['head']} -> {pr['base']} (head {pr['head_sha']}){author_bit} · {pr['url']}",
        ci_summary,
    ]
    if include_body:
        if passed_names:
            lines.append(f"  Passed: {', '.join(passed_names)}")
        if skipped_names:
            lines.append(f"  Skipped: {', '.join(skipped_names)}")
    if checks["pending"]:
        lines.append(f"  Pending: {', '.join(checks['pending'])}")
    if report.get("truncated"):
        lines.append(f"Warning (truncated): {'; '.join(report['truncated'])}")

    if include_body:
        pr_body = pr.get("body") or ""
        if pr_body:
            lines.extend(["", "PR description:"])
            if compact:
                lines.append(f"  {_preview(pr_body, 300)}")
            else:
                lines.extend(_indent_body(pr_body, "  "))
        changed_files = report.get("files") or []
        if changed_files:
            lines.extend(["", f"Changed files ({len(changed_files)}):"])
            shown = changed_files[:40] if compact else changed_files
            for path in shown:
                lines.append(f"  - {path}")
            if len(changed_files) > len(shown):
                lines.append(f"  ... (+{len(changed_files) - len(shown)} more)")

    if checks["failed"]:
        lines.extend(["", f"Failed CI checks ({len(checks['failed'])}):"])
        for chk in checks["failed"]:
            steps = ", ".join(chk["failed_steps"]) or "see job log"
            if chk.get("kind") == "status":
                url = f", url={chk['html_url']}" if chk.get("html_url") else ""
                lines.append(
                    f"  - [{chk['conclusion']}] {chk['name']} (status: {steps}{url})"
                )
            else:
                lines.append(
                    f"  - [{chk['conclusion']}] {chk['name']} (id={chk['id']}, failed steps: {steps})"
                )
            for ann in chk["annotations"][:5]:
                loc = f"{ann['path']}:{ann['line']} " if ann["path"] else ""
                msg = _preview(ann["message"], 160) if compact else ann["message"]
                lines.append(f"      * {loc}{msg}")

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
            if compact:
                lines.append(f"     {_preview(first['body'])}")
                for follow in t["comments"][1:]:
                    lines.append(
                        f"     -> @{follow['author']}: {_preview(follow['body'], 160)}"
                    )
            else:
                lines.extend(_indent_body(first["body"], "     "))
                for follow in t["comments"][1:]:
                    lines.append(f"     -> @{follow['author']}:")
                    lines.extend(_indent_body(follow["body"], "        "))
    else:
        lines.extend(["", "Review threads: none unresolved."])

    issue_comments = report["issue_comments"]
    if issue_comments:
        lines.extend(["", f"Top-level PR comments ({len(issue_comments)}):"])
        for c in issue_comments:
            if compact:
                lines.append(
                    f"  - @{c['author']} (id={c['id']}): {_preview(c['body'])}"
                )
            else:
                lines.append(f"  - @{c['author']} (id={c['id']}):")
                lines.extend(_indent_body(c["body"], "      "))

    reviews = [
        r
        for r in report["reviews"]
        if r["body"] or r["state"] in {"APPROVED", "CHANGES_REQUESTED"}
    ]
    if reviews:
        lines.extend(["", f"Reviews ({len(reviews)}):"])
        for r in reviews:
            header = f"  - @{r['author']} [{r['state']}] {r['submitted_at'][:16]}:"
            if not r["body"]:
                lines.append(f"{header} (no body)")
            elif compact:
                lines.append(f"{header} {_preview(r['body'], 180)}")
            else:
                lines.append(header)
                lines.extend(_indent_body(r["body"], "      "))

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
    gql_errors = _graphql_error_summary(gql)
    pr_node = (
        ((gql.get("data") or {}).get("repository") or {}).get("pullRequest")
        if isinstance(gql, dict)
        else None
    )
    if not pr_node:
        if gql_errors:
            raise RuntimeError(
                f"GraphQL query failed for PR #{pr_number}: {gql_errors}"
            )
        raise RuntimeError(f"PR #{pr_number} not found in {repo}")

    truncation_warnings: list[str] = []
    if gql_errors:
        truncation_warnings.append(f"partial GraphQL errors: {gql_errors}")

    # Cursor-paginate reviewThreads so multi-round PRs with >100 total threads
    # never silently drop newer unresolved threads.
    threads_conn = pr_node.get("reviewThreads") or {}
    all_thread_nodes = list(threads_conn.get("nodes") or ())
    page_info = threads_conn.get("pageInfo") or {}
    pages_fetched = 1
    while (
        page_info.get("hasNextPage")
        and page_info.get("endCursor")
        and pages_fetched < _MAX_THREAD_PAGES
    ):
        page_gql = _gh_json(
            "api",
            "graphql",
            "-f",
            f"query={_REVIEW_THREADS_PAGE_QUERY}",
            "-f",
            f"owner={owner}",
            "-f",
            f"name={name}",
            "-F",
            f"number={pr_number}",
            "-f",
            f"cursor={page_info['endCursor']}",
        )
        page_err = _graphql_error_summary(page_gql)
        if page_err:
            truncation_warnings.append(f"reviewThreads pagination error: {page_err}")
        page_pr = (
            ((page_gql.get("data") or {}).get("repository") or {}).get("pullRequest")
            if isinstance(page_gql, dict)
            else None
        )
        if not isinstance(page_pr, dict):
            break
        next_conn = page_pr.get("reviewThreads") or {}
        all_thread_nodes.extend(next_conn.get("nodes") or ())
        page_info = next_conn.get("pageInfo") or {}
        pages_fetched += 1
    pr_node = {
        **pr_node,
        "reviewThreads": {
            "pageInfo": page_info,
            "nodes": all_thread_nodes,
        },
    }

    head_sha = pr_node.get("headRefOid") or ""
    check_runs: list[dict[str, Any]] = []
    commit_statuses: list[dict[str, Any]] = []
    annotations_by_id: dict[int, list[dict[str, Any]]] = {}
    job_steps_by_id: dict[int, list[str]] = {}
    if head_sha:
        total_count: int | None = None
        for page in range(1, _MAX_CHECK_RUN_PAGES + 1):
            checks_resp = _gh_json(
                "api",
                f"repos/{owner}/{name}/commits/{head_sha}/check-runs?per_page=100&page={page}",
            )
            batch = list(checks_resp.get("check_runs") or ())
            check_runs.extend(batch)
            if isinstance(checks_resp.get("total_count"), int):
                total_count = int(checks_resp["total_count"])
            if len(batch) < 100 or (
                total_count is not None and len(check_runs) >= total_count
            ):
                break
        if total_count is not None and len(check_runs) < total_count:
            truncation_warnings.append(
                f"check-runs truncated ({len(check_runs)}/{total_count})"
            )

        failed_run_ids: list[int] = []
        for run in check_runs:
            if (
                run.get("status") == "completed"
                and run.get("conclusion") in FAILED_CONCLUSIONS
                and isinstance(run.get("id"), int)
            ):
                run_id = int(run["id"])
                if run_id not in failed_run_ids:
                    failed_run_ids.append(run_id)

        def _fetch_annotations(run_id: int) -> list[dict[str, Any]] | None:
            try:
                anns = _gh_json(
                    "api", f"repos/{owner}/{name}/check-runs/{run_id}/annotations"
                )
                return anns if isinstance(anns, list) else None
            except RuntimeError:
                return None

        def _fetch_job_steps(run_id: int) -> list[str]:
            try:
                job = _gh_json("api", f"repos/{owner}/{name}/actions/jobs/{run_id}")
                if not isinstance(job, dict):
                    return []
                return [
                    str(s.get("name") or "")
                    for s in (job.get("steps") or ())
                    if isinstance(s, dict) and s.get("conclusion") in FAILED_CONCLUSIONS
                ]
            except RuntimeError:
                return []

        def _fetch_commit_status() -> list[dict[str, Any]]:
            try:
                status_resp = _gh_json(
                    "api", f"repos/{owner}/{name}/commits/{head_sha}/status"
                )
                if isinstance(status_resp, dict):
                    return list(status_resp.get("statuses") or ())
            except RuntimeError:
                pass
            return []

        if not failed_run_ids:
            commit_statuses = _fetch_commit_status()
        else:
            max_workers = min(_MAX_DIAGNOSTIC_WORKERS, 2 * len(failed_run_ids) + 1)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                status_future = executor.submit(_fetch_commit_status)
                ann_futures = {
                    run_id: executor.submit(_fetch_annotations, run_id)
                    for run_id in failed_run_ids
                }
                step_futures = {
                    run_id: executor.submit(_fetch_job_steps, run_id)
                    for run_id in failed_run_ids
                }
                commit_statuses = status_future.result()
                for run_id, fut in ann_futures.items():
                    anns = fut.result()
                    if anns is not None:
                        annotations_by_id[run_id] = anns
                for run_id, fut in step_futures.items():
                    failed_steps = fut.result()
                    if failed_steps:
                        job_steps_by_id[run_id] = failed_steps

    return parse_feedback(
        pr_node,
        check_runs,
        commit_statuses=commit_statuses,
        annotations_by_id=annotations_by_id,
        job_steps_by_id=job_steps_by_id,
        include_resolved=include_resolved,
        truncation_warnings=truncation_warnings,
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
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Truncate long comment and review bodies to single-line previews",
    )
    parser.add_argument(
        "--with-body",
        action="store_true",
        help="Include PR description and changed files list in text output",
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
        print(render_text(report, compact=args.compact, include_body=args.with_body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
