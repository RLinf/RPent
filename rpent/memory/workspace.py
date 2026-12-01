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

"""Select and record the corpus an exploration run can update."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

from rpent.evaluation import write_json_atomic
from rpent.memory.manager import MemoryManager
from rpent.memory.source import VerifiedMemorySource
from rpent.utils.logging import get_logger

logger = get_logger("memory")


def resolve_memory_workspace(
    mode: str, *, explore: bool, requires_copy: bool = False
) -> str:
    """Resolve the CLI choice and the planner's exploration requirement."""
    if mode not in ("auto", "copy", "in-place"):
        raise ValueError(f"Unknown memory workspace: {mode!r}")
    if not explore and mode != "auto":
        raise ValueError("--memory-workspace requires --explore")
    if explore and requires_copy:
        if mode == "in-place":
            raise ValueError(
                "This planner requires --memory-workspace copy for exploration"
            )
        return "copy"
    return "in-place" if mode == "auto" else mode


def _files(root: Path, *, copy_to: Path | None = None) -> dict[str, str]:
    """Fingerprint corpus files, optionally copying them to writable directories."""
    if not root.exists():
        return {}
    if not root.is_dir():
        raise ValueError(f"Expected a memory directory: {root}")

    def raise_error(error: OSError):
        raise error

    ignored = {".git", ".versions", ".sources", ".hub"}
    files = {}
    for current, dirs, names in os.walk(root, onerror=raise_error):
        directory = Path(current)
        relative = directory.relative_to(root)
        dirs[:] = [name for name in dirs if name not in ignored]
        if any((directory / name).is_symlink() for name in dirs):
            raise ValueError(
                f"Exploration memory contains a symbolic link in {directory}"
            )
        if copy_to is not None:
            (copy_to / relative).mkdir(exist_ok=True)
        for name in sorted(set(names) - ignored):
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular memory file: {path}")
            entry = relative / name
            if copy_to is not None:
                path = Path(shutil.copyfile(path, copy_to / entry))
            files[entry.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def copy_destination(source: Path, run: Path) -> Path:
    """Return the new working directory, rejecting overlaps and existing copies."""
    source = source.expanduser().resolve()
    active = run.expanduser().resolve() / "memory"
    if active.is_relative_to(source) or source.is_relative_to(active):
        raise ValueError("Exploration output must be outside the source memory corpus")
    if active.exists() or active.is_symlink():
        raise FileExistsError(f"Memory workspace already exists: {active}")
    return active


def prepare_workspace(
    source: Path, run: Path, *, copy: bool, verified: VerifiedMemorySource | None
) -> Path:
    """Record the source and return the directory to use throughout this run."""
    source = source.expanduser().resolve()
    run = run.expanduser().resolve()
    active = copy_destination(source, run) if copy else source
    if verified is not None and verified.root.expanduser().resolve() != source:
        raise ValueError("Verified memory source differs from the selected corpus")
    run.mkdir(parents=True, exist_ok=True)
    manifest = {} if verified is None else verified.files
    if copy:
        # Each task owns one directory. Refuse a second writer, including on retry.
        active.mkdir()
        try:
            copied = _files(source, copy_to=active)
            if copied != _files(source) or (
                verified is not None and copied != manifest
            ):
                raise ValueError("Memory contents changed during workspace preparation")
            manifest = copied
            _record(source, active, run, manifest, verified)
        except BaseException:
            shutil.rmtree(active)
            raise
    else:
        _record(source, active, run, manifest, verified)
    return active


def _record(
    source: Path,
    active: Path,
    run: Path,
    manifest: dict[str, str],
    verified: VerifiedMemorySource | None,
) -> None:
    origin = (
        None
        if verified is None
        else {
            "repo": verified.repo,
            "commit": verified.commit,
            "version": verified.version,
        }
    )
    write_json_atomic(
        run / "memory-source.json",
        {
            "source_root": str(source),
            "source_kind": "published" if verified else "local",
            "source_receipt": origin,
            "source_files_sha256": manifest,
            "workspace": "in-place" if active == source else "copy",
            "memory_root": str(active),
        },
    )


def merge_run_memory(
    memory: MemoryManager, *, cell_tag: str, run_state_dir: Path, solved: bool
) -> dict[str, Any]:
    """Keep conflict counts and partial failures with their exploration run."""
    summary = run_state_dir / "memory-merge.json"
    record = {"cell": cell_tag, "solved": solved, "status": "started"}
    write_json_atomic(summary, record)
    try:
        result = memory.merge_memory(
            cell_tag=cell_tag, run_state_dir=run_state_dir, solved=solved
        )
    except Exception as exc:
        record.update(
            status="failed",
            partial_changes_possible=True,
            error=f"{type(exc).__name__}: {exc}",
        )
        try:
            write_json_atomic(summary, record)
        except OSError:
            logger.exception("Failed to record memory merge failure in %s", summary)
        raise
    write_json_atomic(summary, {**record, "status": "completed", "result": result})
    return result
