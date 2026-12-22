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

"""Guard against reintroducing deleted legacy CLI command names."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

_SCAN_ROOTS = (
    "rpent",
    "robots",
    "components",
    "docs",
    "cli",
    ".agents",
    ".github",
)
_SCAN_ROOT_FILES = (
    "README.md",
    "README.zh-CN.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "CONTRIBUTING_zh.md",
    "pyproject.toml",
    "MANIFEST.in",
)
_EXCLUDED_SUFFIXES = (
    ".pyc",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".pdf",
)
_EXCLUDED_PATHS = {
    "docs/source-en/rst_source/resources/release_v0.1.rst",
    "docs/source-zh/rst_source/resources/release_v0.1.rst",
    "docs/_static/css/custom.css",
}
_LEGACY_PATTERN = re.compile(
    r"(?:"
    r"rpent-install(?=[ \n`:.)\"]|$)"
    r"|rpent-check-llm"
    r"|rpent-memory"
    r"|rpent-flywheel"
    r"|rpent-install\.sh"
    r"|rpent --robot"
    r"|rpent --venv"
    r"|rpent --root"
    r"|rpent --env"
    r")"
)


def _iter_active_files() -> list[Path]:
    files: list[Path] = []
    for root_name in _SCAN_ROOTS:
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() in _EXCLUDED_SUFFIXES:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in _EXCLUDED_PATHS:
                continue
            if "/__pycache__/" in f"/{rel}/":
                continue
            files.append(path)
    for rel in _SCAN_ROOT_FILES:
        path = REPO_ROOT / rel
        if path.is_file():
            files.append(path)
    return files


def test_no_legacy_cli_references_in_active_files():
    hits: list[str] = []
    for path in _iter_active_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            # Preserve the on-disk fingerprint filename rpent-install.json.
            cleaned = line.replace("rpent-install.json", "")
            match = _LEGACY_PATTERN.search(cleaned)
            if match:
                hits.append(f"{rel}:{lineno}: {match.group(0)!r} in {line.strip()}")
    assert not hits, "Found deleted legacy CLI references:\n" + "\n".join(hits)
