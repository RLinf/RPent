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

"""Exploration copies keep their own files, source and merge outcomes."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from rpent.memory import MemoryManager
from rpent.memory.source import VerifiedMemorySource
from rpent.memory.workspace import (
    merge_run_memory,
    prepare_workspace,
    resolve_memory_workspace,
)


def test_planner_can_require_a_copy():
    assert resolve_memory_workspace("auto", explore=True, requires_copy=True) == "copy"
    assert (
        resolve_memory_workspace("auto", explore=False, requires_copy=True)
        == "in-place"
    )
    with pytest.raises(ValueError, match="requires"):
        resolve_memory_workspace("in-place", explore=True, requires_copy=True)


@pytest.mark.parametrize("use_symlink", [False, True])
def test_relative_source_rejects_nested_copy(tmp_path, monkeypatch, use_symlink):
    monkeypatch.chdir(tmp_path)
    source = Path("corpus")
    source.mkdir()
    if use_symlink:
        Path("alias").symlink_to(source, target_is_directory=True)
        source = Path("alias")
    monkeypatch.setattr(
        "rpent.memory.workspace._files",
        lambda *a, **kw: pytest.fail("started copying into the source"),
    )
    with pytest.raises(ValueError, match="outside the source"):
        prepare_workspace(source, source / "run", copy=True, verified=None)
    assert not (source / "run").exists()


def test_receipt_root_and_source_can_name_the_same_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "corpus"
    source.mkdir()
    Path("alias").symlink_to(source, target_is_directory=True)
    (source / "MEMORY.md").write_text("seed")
    verified = VerifiedMemorySource(
        Path("alias"),
        "owner/repo",
        "a" * 40,
        "version",
        {"MEMORY.md": hashlib.sha256(b"seed").hexdigest()},
    )
    run = tmp_path / "run"
    prepare_workspace(Path("corpus"), run, copy=True, verified=verified)
    record = json.loads((run / "memory-source.json").read_text())
    assert record["source_root"] == str(source)
    assert record["source_kind"] == "published"


def test_copy_is_writable_and_never_replaces_an_existing_run(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "MEMORY.md").write_text("seed")
    (source / ".versions").mkdir()
    (source / ".versions" / "cached").write_text("ignore")
    (source / "global").mkdir()
    (source / "global").chmod(0o555)
    run = tmp_path / "run"
    try:
        active = prepare_workspace(source, run, copy=True, verified=None)
        assert (active / "global").stat().st_mode & 0o200
        assert not (active / ".versions").exists()
        assert json.loads((run / "memory-source.json").read_text())[
            "source_files_sha256"
        ] == {"MEMORY.md": hashlib.sha256(b"seed").hexdigest()}
        (active / "MEMORY.md").write_text("edited")
        with pytest.raises(FileExistsError):
            prepare_workspace(source, run, copy=True, verified=None)
        assert (active / "MEMORY.md").read_text() == "edited"
        assert (source / "MEMORY.md").read_text() == "seed"
    finally:
        (source / "global").chmod(0o755)


@pytest.mark.parametrize("problem", ["changed", "receipt", "link", "nested"])
def test_copy_failure_does_not_publish_partial_workspace(
    tmp_path, monkeypatch, problem
):
    source = tmp_path / "source"
    source.mkdir()
    page = source / "MEMORY.md"
    page.write_text("seed")
    run = source / "nested" if problem == "nested" else tmp_path / "run"
    verified = None
    if problem == "link":
        (source / "linked").symlink_to(page)
    if problem == "changed":
        copyfile = shutil.copyfile

        def copy_then_edit(src, dst):
            result = copyfile(src, dst)
            page.write_text("changed")
            return result

        monkeypatch.setattr(shutil, "copyfile", copy_then_edit)
    if problem == "receipt":
        verified = VerifiedMemorySource(source, "owner/repo", "a" * 40, "version", {})
    with pytest.raises(ValueError):
        prepare_workspace(source, run, copy=True, verified=verified)
    assert not (run / "memory").exists()
    assert not (run / "memory-source.json").exists()


def test_merge_failure_records_partial_changes_and_original_exception(
    tmp_path, monkeypatch
):
    root = tmp_path / "memory"
    root.mkdir()
    memory = MemoryManager(root)
    error = OSError("write failed")

    def partial(**kwargs):
        assert (
            json.loads((tmp_path / "memory-merge.json").read_text())["status"]
            == "started"
        )
        (root / "modified").touch()
        raise error

    monkeypatch.setattr(memory, "merge_memory", partial)
    with pytest.raises(OSError) as raised:
        merge_run_memory(memory, cell_tag="task", run_state_dir=tmp_path, solved=False)
    assert raised.value is error
    receipt = json.loads((tmp_path / "memory-merge.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["partial_changes_possible"] is True
    assert (root / "modified").exists()
