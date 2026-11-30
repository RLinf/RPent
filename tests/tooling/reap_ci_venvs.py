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

"""Safe, bounded-parallel reaper for shared CI virtualenv directories.

Manages per-run virtualenvs under ``RPENT_CI_VENVS_ROOT`` (defaulting to
``$RPENT_SHARED_ROOT/ci-venvs`` or ``/mnt/public/rpent_shared/ci-venvs``)
without ever touching ``cached/``, ``.trash/``, ``.locks/``, hidden entries,
or symlinks.

Workflow integration:
- Set repository variable ``RPENT_CI_VENVS_ROOT`` to point ``ci-venvs`` at a
  fast local/NVMe mount when available (defaults to
  ``/mnt/public/rpent_shared/ci-venvs``).
- Set repository variable ``RPENT_CI_ASYNC_CLEANUP=true`` (or pre-create
  ``$RPENT_CI_VENVS_ROOT/.trash``) to make the CI ``cleanup`` job atomically
  ``enqueue`` the run directory in <1s and let a host cron/systemd timer reap
  it asynchronously.

Example host cron (every 15 minutes)::

    */15 * * * * python3 /path/to/RPent/tests/tooling/reap_ci_venvs.py \\
      reap --root /mnt/public/rpent_shared/ci-venvs --max-age-hours 12 --workers 8

Example systemd timer/service::

    [Service]
    Type=oneshot
    ExecStart=/usr/bin/python3 /path/to/RPent/tests/tooling/reap_ci_venvs.py \\
      reap --root /mnt/public/rpent_shared/ci-venvs --max-age-hours 12 --workers 8
"""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_SHARED_ROOT = "/mnt/public/rpent_shared"
PROTECTED_NAMES = frozenset({"cached", ".trash", ".locks"})
TRASH_DIR_NAME = ".trash"
LOCK_FILE_NAME = ".reap.lock"


def default_venvs_root() -> Path:
    explicit = os.environ.get("RPENT_CI_VENVS_ROOT", "").strip()
    if explicit:
        return Path(explicit)
    shared = os.environ.get("RPENT_SHARED_ROOT", DEFAULT_SHARED_ROOT).strip()
    if not shared:
        shared = DEFAULT_SHARED_ROOT
    return Path(shared.rstrip("/")) / "ci-venvs"


def validate_child_name(name: str) -> str:
    """Validate that ``name`` is a safe direct child run directory name."""
    if not name or name in {".", ".."}:
        raise ValueError(f"Invalid run directory name: {name!r}")
    if "/" in name or "\\" in name or "\0" in name:
        raise ValueError(f"Path traversal or separator is not allowed: {name!r}")
    if name.startswith("."):
        raise ValueError(f"Hidden directory name is not allowed: {name!r}")
    if name in PROTECTED_NAMES:
        raise ValueError(f"Protected directory name is not allowed: {name!r}")
    return name


def _ensure_safe_direct_child(root: Path, name: str) -> Path:
    validate_child_name(name)
    root_resolved = root.resolve()
    candidate = root / name
    if candidate.is_symlink():
        raise ValueError(f"Refusing to operate on symlink: {candidate}")
    if candidate.exists():
        if not candidate.is_dir():
            raise ValueError(f"Refusing to operate on non-directory: {candidate}")
        if candidate.resolve().parent != root_resolved:
            raise ValueError(f"Path escapes root directory: {candidate}")
    return candidate


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=False)


def _parallel_remove_tree(target: Path, workers: int) -> None:
    """Remove ``target`` using a bounded worker pool across its direct children."""
    if target.is_symlink() or target.is_file():
        target.unlink(missing_ok=True)
        return
    if not target.is_dir():
        return

    children = list(target.iterdir())
    if children and workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(children))) as pool:
            futures = [pool.submit(_remove_path, child) for child in children]
            for fut in futures:
                fut.result()
    else:
        for child in children:
            _remove_path(child)

    shutil.rmtree(target, ignore_errors=False)


def enqueue_run(root: Path, run_id: str, *, now: float | None = None) -> Path | None:
    """Atomically move ``<root>/<run_id>`` into ``<root>/.trash/<run_id>.<ts>``.

    Returns the destination path in ``.trash/``, or ``None`` if the run
    directory does not exist.
    """
    src = _ensure_safe_direct_child(root, run_id)
    if not src.exists():
        return None

    trash_dir = root / TRASH_DIR_NAME
    if trash_dir.is_symlink():
        raise ValueError(f"Refusing to use symlinked trash directory: {trash_dir}")
    trash_dir.mkdir(parents=True, exist_ok=True)

    ts = int(time.time() if now is None else now)
    dst = trash_dir / f"{run_id}.{ts}"
    counter = 0
    while dst.exists() or dst.is_symlink():
        counter += 1
        dst = trash_dir / f"{run_id}.{ts}.{os.getpid()}.{counter}"

    os.rename(src, dst)
    return dst


def reap_venvs(
    root: Path,
    *,
    max_age_hours: float = 12.0,
    workers: int = 8,
    now: float | None = None,
) -> dict[str, list[str]]:
    """Remove everything in ``<root>/.trash/`` and stale run directories."""
    if max_age_hours < 0:
        raise ValueError(f"max_age_hours must be >= 0, got {max_age_hours}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    result: dict[str, list[str]] = {
        "trash_removed": [],
        "stale_removed": [],
        "skipped": [],
    }
    if not root.is_dir() or root.is_symlink():
        return result

    lock_path = root / LOCK_FILE_NAME
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return result

        current_time = time.time() if now is None else now
        cutoff = current_time - (max_age_hours * 3600.0)

        # 1. Drain everything inside <root>/.trash/
        trash_dir = root / TRASH_DIR_NAME
        if trash_dir.is_dir() and not trash_dir.is_symlink():
            for entry in sorted(trash_dir.iterdir(), key=lambda p: p.name):
                _parallel_remove_tree(entry, workers)
                result["trash_removed"].append(entry.name)

        # 2. Reap stale direct child run directories older than max_age_hours
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            name = entry.name
            try:
                candidate = _ensure_safe_direct_child(root, name)
            except ValueError:
                result["skipped"].append(name)
                continue
            try:
                mtime = candidate.stat().st_mtime
            except FileNotFoundError:
                continue
            if mtime <= cutoff:
                _parallel_remove_tree(candidate, workers)
                result["stale_removed"].append(name)
            else:
                result["skipped"].append(name)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely enqueue or reap shared CI virtualenv run directories."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    enqueue_parser = subparsers.add_parser(
        "enqueue",
        help="Atomically move <root>/<run-id> into <root>/.trash/<run-id>.<ts>.",
    )
    enqueue_parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="CI venvs root directory (defaults to RPENT_CI_VENVS_ROOT or $RPENT_SHARED_ROOT/ci-venvs).",
    )
    enqueue_parser.add_argument(
        "--run-id",
        required=True,
        help="Direct child run directory name to move into .trash/.",
    )

    reap_parser = subparsers.add_parser(
        "reap",
        help="Remove entries in .trash/ and stale run directories older than --max-age-hours.",
    )
    reap_parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="CI venvs root directory (defaults to RPENT_CI_VENVS_ROOT or $RPENT_SHARED_ROOT/ci-venvs).",
    )
    reap_parser.add_argument(
        "--max-age-hours",
        type=float,
        default=12.0,
        help="Minimum age in hours before a direct child run directory is reaped (default: 12).",
    )
    reap_parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Maximum worker threads for parallel directory deletion (default: 8).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root if args.root is not None else default_venvs_root()

    if args.command == "enqueue":
        try:
            dst = enqueue_run(root, args.run_id)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if dst is not None:
            print(dst)
        return 0

    if args.command == "reap":
        try:
            summary = reap_venvs(
                root,
                max_age_hours=args.max_age_hours,
                workers=args.workers,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(
            f"reaped trash={len(summary['trash_removed'])} "
            f"stale={len(summary['stale_removed'])} "
            f"skipped={len(summary['skipped'])}"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
