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

"""Validate, harvest, and score the RPent ``review-pr`` golden-bug benchmark.

Subcommands::

    validate                           check golden_bugs.json schema and caps
    harvest --since <ref> [--max N]    propose new candidates from recent fix commits
    score <review.json> --case <id>    score a review payload against a golden case
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

GOLDEN_FILE = Path(__file__).resolve().parent / "golden_bugs.json"
REQUIRED_FIELDS = (
    "id",
    "pr",
    "base_sha",
    "buggy_sha",
    "fix_sha",
    "failure_class",
    "severity",
    "expected_paths",
    "expected_keywords",
    "summary",
)
VALID_SEVERITIES = frozenset({"critical", "major", "minor"})
PR_NUM_RE = re.compile(r"\(#(\d+)\)\s*$")
CLASS_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "workflow-boundary",
        re.compile(r"\.github/workflows/|ci_targets|run_gpu_suite", re.IGNORECASE),
    ),
    (
        "untouched-consumer",
        re.compile(
            r"\.agents/skills/|override|flag|key|rename|config\.toml", re.IGNORECASE
        ),
    ),
    (
        "planner-parity",
        re.compile(r"planner|codex|claude|gemini|opencode|prompt", re.IGNORECASE),
    ),
    (
        "concurrency-rpc",
        re.compile(
            r"mcp|rpc|concurrent|serialize|lock|cancel|scheduler", re.IGNORECASE
        ),
    ),
    (
        "daemon-lifecycle",
        re.compile(
            r"daemon|spawn|wait_for_ready|teardown|close|cleanup|shutdown",
            re.IGNORECASE,
        ),
    ),
    (
        "hostile-env",
        re.compile(
            r"MUJOCO_GL|EGL|proxy|localhost|venv|install|component\.toml", re.IGNORECASE
        ),
    ),
    (
        "error-handling",
        re.compile(r"exception|control-flow|traceback|error|malformed", re.IGNORECASE),
    ),
)


def _load_golden(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def cmd_validate(path: Path) -> int:
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    max_cases = int(data.get("max_cases", 25))  # type: ignore[arg-type]
    max_per_class = int(data.get("max_per_class", 4))  # type: ignore[arg-type]

    errors: list[str] = []
    seen_ids: set[str] = set()
    by_class: collections.Counter[str] = collections.Counter()

    if len(cases) > max_cases:
        errors.append(f"total cases ({len(cases)}) exceeds max_cases ({max_cases})")

    for idx, case in enumerate(cases):
        for field in REQUIRED_FIELDS:
            if field not in case or case[field] in (None, "", []):
                errors.append(f"case[{idx}] missing required field '{field}'")
        cid = str(case.get("id", ""))
        if cid in seen_ids:
            errors.append(f"duplicate case id '{cid}'")
        seen_ids.add(cid)
        sev = str(case.get("severity", ""))
        if sev not in VALID_SEVERITIES:
            errors.append(f"case '{cid}' invalid severity '{sev}'")
        base_sha = str(case.get("base_sha", ""))
        buggy_sha = str(case.get("buggy_sha", ""))
        fix_sha = str(case.get("fix_sha", ""))
        if base_sha and buggy_sha and base_sha == buggy_sha:
            errors.append(
                f"case '{cid}' has base_sha == buggy_sha ({base_sha}); "
                "base_sha must precede buggy_sha so base_sha..buggy_sha is non-empty"
            )
        if buggy_sha and fix_sha and buggy_sha == fix_sha:
            errors.append(
                f"case '{cid}' has buggy_sha == fix_sha ({buggy_sha}); "
                "buggy_sha must point to the bug-introducing commit"
            )
        fclass = str(case.get("failure_class", ""))
        by_class[fclass] += 1

    for fclass, count in sorted(by_class.items()):
        if count > max_per_class:
            errors.append(
                f"failure_class '{fclass}' has {count} cases (cap {max_per_class}); "
                "replace an older case instead of bloating the benchmark"
            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"OK: {len(cases)}/{max_cases} golden cases across {len(by_class)} failure classes "
        f"(max per class {max(by_class.values(), default=0)}/{max_per_class})."
    )
    return 0


def _infer_class(subject: str, files: list[str]) -> str:
    joined = subject + "\n" + "\n".join(files)
    for cls_name, pattern in CLASS_HINTS:
        if pattern.search(joined):
            return cls_name
    return "logic-boundary"


_KEYWORD_STOPWORDS = frozenset(
    {
        "after",
        "allow",
        "also",
        "avoid",
        "before",
        "check",
        "class",
        "code",
        "commit",
        "default",
        "else",
        "error",
        "false",
        "file",
        "files",
        "fixed",
        "fixes",
        "from",
        "handle",
        "import",
        "into",
        "keep",
        "line",
        "lines",
        "make",
        "more",
        "none",
        "only",
        "pass",
        "path",
        "return",
        "revert",
        "rpent",
        "self",
        "test",
        "tests",
        "that",
        "this",
        "true",
        "when",
        "with",
    }
)
_BACKTICK_PATH_RE = re.compile(
    r"`([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.[A-Za-z0-9]+)(?::\d+(?:-\d+)?)?`"
)
_BACKTICK_LOCATION_RE = re.compile(
    r"`(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+(?::\d+(?:-\d+)?)?|"
    r"[A-Za-z0-9_.-]+\.[A-Za-z0-9]+:\d+(?:-\d+)?)`"
)
_STANDALONE_LOC_LINE_RE = re.compile(
    r"^\s*(?:\*{0,2}(?:location|file|path)\*{0,2}\s*:\s*)?"
    r"(?:`[^`]+`(?:\s*[,;]\s*)?)+\s*$",
    re.IGNORECASE,
)
_FINDING_TABLE_ROW_RE = re.compile(r"^\|\s*(F\d+)\s*\|")
_FINDING_HEADING_RE = re.compile(r"^####\s+(F\d+)\b")
_FINDING_BULLET_RE = re.compile(r"^\s*[-*]\s+\*\*(F\d+)\b")


def _extract_keywords(subject: str, diff_text: str) -> list[str]:
    """Extract up to 4 informative lowercase keywords from commit subject and diff."""
    cleaned_subject = re.sub(r"^[a-z]+(?:\([^)]+\))?:\s*", "", subject)
    cleaned_subject = PR_NUM_RE.sub("", cleaned_subject)
    seen: list[str] = []

    def collect(text: str) -> None:
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_-]{3,}", text):
            low = tok.lower().strip("_-")
            if len(low) < 4 or low in _KEYWORD_STOPWORDS or low in seen:
                continue
            seen.append(low)
            if len(seen) >= 4:
                return

    collect(cleaned_subject)
    if len(seen) < 4:
        changed_lines = "\n".join(
            line[1:]
            for line in diff_text.splitlines()
            if (line.startswith("+") or line.startswith("-"))
            and not line.startswith(("+++", "---"))
        )
        collect(changed_lines)
    return seen[:4]


def _file_priority(path: str) -> tuple[int, str]:
    """Order product source files ahead of workflows, tests, and docs."""
    if path.startswith(("rpent/", "robots/", "components/")):
        return (0, path)
    if path.startswith((".github/", ".agents/")) or path == "rpent-install.sh":
        return (1, path)
    if path.startswith(("tests/", "docs/")):
        return (3, path)
    return (2, path)


def _extract_finding_entries(
    body: str, comments: list[object]
) -> list[tuple[set[str], str]]:
    """Return ``(normalized_paths, finding_body_text)`` per individual finding."""
    entries: list[tuple[set[str], str]] = []
    for comment in comments:
        if isinstance(comment, dict):
            path = str(comment.get("path", "")).strip().lower()
            text = str(comment.get("body", "")).lower()
            if path:
                entries.append(({path}, text))

    lines = body.splitlines()
    loc_col = 3
    table_by_id: dict[str, tuple[set[str], str]] = {}
    linked_table_ids: set[str] = set()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        row_match = _FINDING_TABLE_ROW_RE.match(stripped)
        if row_match:
            fid = row_match.group(1).upper()
            cols = [c.strip() for c in stripped.strip("|").split("|")]
            if 0 <= loc_col < len(cols):
                row_paths = {
                    m.lower() for m in _BACKTICK_PATH_RE.findall(cols[loc_col])
                }
                # Exclude Location column so filenames alone never inflate keyword recall.
                row_text = " | ".join(
                    c for col_i, c in enumerate(cols) if col_i != loc_col
                ).lower()
                if row_paths:
                    table_by_id[fid] = (row_paths, row_text)
            idx += 1
            continue

        # Only treat non-finding rows whose exact column header is "location" as headers.
        if stripped.startswith("|"):
            cols = [c.strip().lower() for c in stripped.strip("|").split("|")]
            if "location" in cols:
                loc_col = cols.index("location")
                idx += 1
                continue

        heading_match = _FINDING_HEADING_RE.match(stripped)
        if heading_match:
            fid = heading_match.group(1).upper()
            sec_lines = [line]
            end = idx + 1
            while end < len(lines) and not lines[end].strip().startswith(
                ("## ", "### ", "#### ")
            ):
                sec_lines.append(lines[end])
                end += 1
            loc_lines = [stripped]
            citation_idx: int | None = None
            for offset, extra in enumerate(sec_lines[1:], start=1):
                if extra.strip():
                    if _STANDALONE_LOC_LINE_RE.match(extra):
                        loc_lines.append(extra.strip())
                        citation_idx = offset
                    break
            sec_paths: set[str] = set()
            for loc_line in loc_lines:
                sec_paths.update(m.lower() for m in _BACKTICK_PATH_RE.findall(loc_line))
            table_text = ""
            if fid in table_by_id:
                t_paths, table_text = table_by_id[fid]
                sec_paths |= t_paths
                linked_table_ids.add(fid)
            body_lines = [
                _BACKTICK_LOCATION_RE.sub("", ln) if offset == 0 else ln
                for offset, ln in enumerate(sec_lines)
                if offset != citation_idx
            ]
            sec_text = (table_text + "\n" + "\n".join(body_lines)).lower()
            if sec_paths:
                entries.append((sec_paths, sec_text))
            idx = end
            continue

        bullet_match = _FINDING_BULLET_RE.match(line)
        if bullet_match:
            bullet_lines = [line]
            end = idx + 1
            while end < len(lines):
                nxt = lines[end]
                if nxt.strip().startswith(("## ", "### ", "#### ")) or (
                    _FINDING_BULLET_RE.match(nxt)
                ):
                    break
                bullet_lines.append(nxt)
                end += 1
            bullet_paths = {m.lower() for m in _BACKTICK_PATH_RE.findall(line)}
            cleaned_lead = _BACKTICK_LOCATION_RE.sub(
                "", re.sub(r"\([^)]*`[^`]+`[^)]*\)", "", line)
            )
            bullet_text = "\n".join([cleaned_lead, *bullet_lines[1:]]).lower()
            if bullet_paths:
                entries.append((bullet_paths, bullet_text))
            idx = end
            continue

        idx += 1

    # Keep table rows that had no separate #### F<n> body section.
    for fid, (row_paths, row_text) in table_by_id.items():
        if fid not in linked_table_ids:
            entries.append((row_paths, row_text))

    return entries


def cmd_harvest(path: Path, since: str, ref: str, max_candidates: int) -> int:
    """Propose new stratified golden-bug candidates from recent fix/revert commits."""
    repo_root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    max_per_class = int(data.get("max_per_class", 4))  # type: ignore[arg-type]
    existing_prs = {int(c["pr"]) for c in cases if isinstance(c.get("pr"), int)}
    existing_fixes = {str(c.get("fix_sha", ""))[:12] for c in cases}
    by_class: collections.Counter[str] = collections.Counter(
        str(c.get("failure_class", "")) for c in cases
    )

    log_out = _git(
        "log",
        f"--since={since}",
        "--grep=^fix",
        "--grep=^Revert",
        "--format=%H\t%P\t%s",
        ref,
        cwd=repo_root,
    )
    candidates: list[dict[str, object]] = []
    for line in log_out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        sha, parents, subject = parts
        parent_sha = parents.split()[0] if parents.split() else ""
        if not parent_sha or sha[:12] in existing_fixes:
            continue
        m = PR_NUM_RE.search(subject)
        pr_num = int(m.group(1)) if m else 0
        if pr_num and pr_num in existing_prs:
            continue

        files = sorted(
            (
                f
                for f in _git(
                    "diff-tree",
                    "--no-commit-id",
                    "--name-only",
                    "-r",
                    sha,
                    cwd=repo_root,
                ).splitlines()
                if f
            ),
            key=_file_priority,
        )
        if not files:
            continue
        fclass = _infer_class(subject, files)
        if by_class[fclass] >= max_per_class:
            continue

        product_files = [f for f in files if not f.startswith(("tests/", "docs/"))]
        expected_paths = product_files or files

        # Trace the latest commit before fix_sha touching the highest-priority file
        # as a candidate bug-introducing commit so base_sha..buggy_sha is non-empty.
        buggy_sha = ""
        base_sha = ""
        for primary in expected_paths:
            prior = _git(
                "log",
                "-n",
                "1",
                "--follow",
                "--format=%H\t%P",
                parent_sha,
                "--",
                primary,
                cwd=repo_root,
            ).strip()
            if prior:
                p_parts = prior.split("\t", 1)
                intro_sha = p_parts[0]
                intro_parents = p_parts[1].split() if len(p_parts) > 1 else []
                if intro_parents and intro_sha[:12] != sha[:12]:
                    buggy_sha = intro_sha[:12]
                    base_sha = intro_parents[0][:12]
                    break
        if not base_sha or not buggy_sha or base_sha == buggy_sha:
            continue

        diff_text = _git("show", "--unified=0", "--format=", sha, cwd=repo_root)
        keywords = _extract_keywords(subject, diff_text)
        if not keywords:
            continue

        slug = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")[:36]
        candidates.append(
            {
                "id": f"pr{pr_num}-{slug}" if pr_num else f"fix-{sha[:8]}-{slug}",
                "pr": pr_num,
                "base_sha": base_sha,
                "buggy_sha": buggy_sha,
                "fix_sha": sha[:12],
                "failure_class": fclass,
                "severity": "major",
                "expected_paths": expected_paths,
                "expected_keywords": keywords,
                "summary": subject,
            }
        )
        by_class[fclass] += 1
        if len(candidates) >= max_candidates:
            break

    print(json.dumps({"proposed_candidates": candidates}, indent=2))
    return 0


def cmd_score(path: Path, review_json: Path, case_id: str) -> int:
    data = _load_golden(path)
    cases: list[dict[str, object]] = data.get("cases", [])  # type: ignore[assignment]
    case = next((c for c in cases if c.get("id") == case_id), None)
    if case is None:
        print(f"ERROR: case '{case_id}' not found in {path}", file=sys.stderr)
        return 2

    payload = json.loads(review_json.read_text(encoding="utf-8"))
    body = str(payload.get("body", ""))
    comments = payload.get("comments", [])
    if not isinstance(comments, list):
        comments = []

    expected_paths: list[str] = case["expected_paths"]  # type: ignore[assignment]
    expected_keywords: list[str] = case["expected_keywords"]  # type: ignore[assignment]
    expected_lower = {p.lower() for p in expected_paths}
    entries = _extract_finding_entries(body, comments)
    matched_texts = [text for paths, text in entries if paths & expected_lower]
    path_hit = bool(matched_texts)
    kw_hits: list[str] = []
    kw_ratio = 0.0
    if expected_keywords:
        for text in matched_texts:
            hits = [kw for kw in expected_keywords if kw.lower() in text]
            ratio = len(hits) / len(expected_keywords)
            if ratio > kw_ratio:
                kw_ratio = ratio
                kw_hits = hits
    caught = path_hit and kw_ratio >= 0.5

    result = {
        "case_id": case_id,
        "failure_class": case["failure_class"],
        "caught": caught,
        "path_hit": path_hit,
        "keyword_hits": kw_hits,
        "keyword_recall": round(kw_ratio, 2),
        "inline_comment_count": len(comments),
    }
    print(json.dumps(result, indent=2))
    return 0 if caught else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--golden",
        type=Path,
        default=GOLDEN_FILE,
        help="Path to golden_bugs.json.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="Validate golden_bugs.json schema and caps.")

    p_harvest = sub.add_parser(
        "harvest", help="Propose new candidates from recent merged fix/revert commits."
    )
    p_harvest.add_argument(
        "--since", default="30 days ago", help="git log --since range."
    )
    p_harvest.add_argument("--ref", default="origin/main", help="Branch/ref to scan.")
    p_harvest.add_argument(
        "--max", type=int, default=5, help="Max candidates to print."
    )

    p_score = sub.add_parser(
        "score", help="Score a review.json payload against a golden case."
    )
    p_score.add_argument("review_json", type=Path, help="Path to review payload JSON.")
    p_score.add_argument(
        "--case", required=True, help="Golden case ID to score against."
    )

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        return cmd_validate(args.golden)
    if args.cmd == "harvest":
        return cmd_harvest(args.golden, args.since, args.ref, args.max)
    if args.cmd == "score":
        return cmd_score(args.golden, args.review_json, args.case)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
