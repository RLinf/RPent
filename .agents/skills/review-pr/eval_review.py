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

"""Validate the RPent ``review-pr`` historical failure-class catalog.

Subcommands::

    validate    check golden_bugs.json schema, SHA sanity, and class caps
"""

from __future__ import annotations

import argparse
import collections
import json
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


def _load_golden(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_validate(path: Path) -> int:
    """Validate golden_bugs.json schema, SHA ordering invariants, and class caps."""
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
                "replace an older case instead of bloating the catalog"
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

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        return cmd_validate(args.golden)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
