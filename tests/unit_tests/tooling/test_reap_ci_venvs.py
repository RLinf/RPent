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

"""Unit tests for tests/tooling/reap_ci_venvs.py."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

import pytest

from tests.tooling.reap_ci_venvs import (
    LOCK_FILE_NAME,
    enqueue_run,
    main,
    reap_venvs,
    validate_child_name,
)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        ".",
        "..",
        "cached",
        ".trash",
        ".locks",
        ".hidden",
        ".reap.lock",
        "../escape",
        "a/b",
        "a\\b",
    ],
)
def test_whitelist_rejects_protected_hidden_and_traversal_names(
    tmp_path: Path, bad_name: str
) -> None:
    with pytest.raises(ValueError):
        validate_child_name(bad_name)
    with pytest.raises(ValueError):
        enqueue_run(tmp_path, bad_name)
    assert main(["enqueue", "--root", str(tmp_path), "--run-id", bad_name]) == 2


def test_enqueue_rejects_symlink_and_non_directory(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    root = tmp_path / "ci-venvs"
    root.mkdir()

    link_dir = root / "run-link"
    link_dir.symlink_to(external)
    with pytest.raises(ValueError, match="symlink"):
        enqueue_run(root, "run-link")
    assert external.is_dir()

    plain_file = root / "run-file"
    plain_file.write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError, match="non-directory"):
        enqueue_run(root, "run-file")


def test_enqueue_atomically_moves_run_dir_into_trash(tmp_path: Path) -> None:
    root = tmp_path / "ci-venvs"
    run_dir = root / "123456" / "robot-libero"
    run_dir.mkdir(parents=True)
    marker = run_dir / ".rpent-ci-ready"
    marker.write_text("ready\n", encoding="utf-8")

    dst = enqueue_run(root, "123456", now=1_700_000_000)
    assert dst == root / ".trash" / "123456.1700000000"
    assert not (root / "123456").exists()
    assert (dst / "robot-libero" / ".rpent-ci-ready").is_file()

    # Missing run_id is a clean no-op.
    assert enqueue_run(root, "999999") is None


def test_reap_removes_trash_and_stale_runs_but_preserves_protected_and_fresh(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ci-venvs"
    root.mkdir()

    # Protected directories and symlink that must never be touched.
    cached = root / "cached" / "robot-libero-abc123"
    cached.mkdir(parents=True)
    (cached / "keep.txt").write_text("keep", encoding="utf-8")

    locks = root / ".locks"
    locks.mkdir()
    (locks / "x.lock").write_text("", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "important.txt").write_text("stay", encoding="utf-8")
    symlink_run = root / "symlink-run"
    symlink_run.symlink_to(outside)

    # Enqueued run in .trash/
    trashed_src = root / "run-trashed" / "comp-a"
    trashed_src.mkdir(parents=True)
    (trashed_src / "file.txt").write_text("trash", encoding="utf-8")
    enqueue_run(root, "run-trashed", now=1_700_000_000)

    # Stale run directory (24h old)
    stale_run = root / "run-stale"
    (stale_run / "comp-a").mkdir(parents=True)
    (stale_run / "comp-b").mkdir(parents=True)
    now = 1_700_100_000.0
    stale_mtime = now - 24 * 3600
    os.utime(stale_run, (stale_mtime, stale_mtime))

    # Fresh run directory (1h old)
    fresh_run = root / "run-fresh"
    (fresh_run / "comp-a").mkdir(parents=True)
    fresh_mtime = now - 1 * 3600
    os.utime(fresh_run, (fresh_mtime, fresh_mtime))

    summary = reap_venvs(root, max_age_hours=12.0, workers=4, now=now)

    assert summary["trash_removed"] == ["run-trashed.1700000000"]
    assert summary["stale_removed"] == ["run-stale"]
    assert not stale_run.exists()
    assert not list((root / ".trash").iterdir())
    assert fresh_run.is_dir()
    assert cached.is_dir() and (cached / "keep.txt").is_file()
    assert locks.is_dir() and (locks / "x.lock").is_file()
    assert symlink_run.is_symlink()
    assert (outside / "important.txt").is_file()


def test_reap_respects_flock_single_instance(tmp_path: Path) -> None:
    root = tmp_path / "ci-venvs"
    stale_run = root / "run-old"
    stale_run.mkdir(parents=True)
    now = 1_700_100_000.0
    os.utime(stale_run, (now - 48 * 3600, now - 48 * 3600))

    lock_path = root / LOCK_FILE_NAME
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = reap_venvs(root, max_age_hours=12.0, workers=2, now=now)
        assert summary == {"trash_removed": [], "stale_removed": [], "skipped": []}
        assert stale_run.is_dir()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_cli_enqueue_and_reap_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "ci-venvs"
    (root / "777" / "robot-robocasa").mkdir(parents=True)

    assert main(["enqueue", "--root", str(root), "--run-id", "777"]) == 0
    enqueued_path = Path(capsys.readouterr().out.strip())
    assert enqueued_path.is_dir()
    assert enqueued_path.parent == root / ".trash"

    assert (
        main(["reap", "--root", str(root), "--max-age-hours", "12", "--workers", "2"])
        == 0
    )
    out = capsys.readouterr().out.strip()
    assert "trash=1" in out
    assert not enqueued_path.exists()
