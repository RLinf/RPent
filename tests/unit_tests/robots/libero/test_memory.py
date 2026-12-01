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

"""LIBERO memory corpus sync, manifest verification, and Flash replay assets."""

import hashlib
import json
import shutil
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import huggingface_hub
import pytest

from robots.libero import memory as memory_cli
from robots.libero.memory import (
    ASTRA,
    GPT5,
    replay_directory,
    sync_version,
)
from robots.libero.robot_spec import get_robot_spec
from rpent.memory import loading


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.delenv("RPENT_MEMORY_HF_REPO", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    snapshot = tmp_path / "hub"
    files = {}
    for version in (GPT5, ASTRA):
        root = snapshot / "libero" / version
        root.mkdir(parents=True)
        contents = {
            "MEMORY.md": version,
            "global/note.md": f"{version} global",
            "task-family/task-family_object_task_t0.md": f"{version} family",
            "task-specific/object_task_t0_s0.json": "{}",
            "task-specific/object_task_t0_s0_recipe.jsonl": "{}\n",
        }
        if version == GPT5:
            contents["task_card/object_task_t0_plan.json"] = "{}"
            contents["task_card/object_task_t0_anchors.json"] = "{}"
        for name, content in contents.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        files[version] = {
            "files": {
                name: hashlib.sha256(content.encode()).hexdigest()
                for name, content in contents.items()
            },
            "source_files": {"old/original.md": "0" * 64},
        }
    manifest = snapshot / "libero/manifest.json"
    manifest.write_text(json.dumps({"versions": files}))
    state = SimpleNamespace(
        sha="a" * 40,
        calls=[],
        info_calls=[],
        fail=False,
        download_fail=False,
        snapshot=snapshot,
    )

    def info(*args, **kwargs):
        state.info_calls.append({"repo_id": args[0], **kwargs})
        if state.fail:
            raise ConnectionError("offline")
        return SimpleNamespace(
            sha=state.sha,
            siblings=[
                SimpleNamespace(rfilename=str(p.relative_to(snapshot)))
                for p in snapshot.rglob("*")
                if p.is_file()
            ],
        )

    def download(*args, **kwargs):
        state.calls.append(kwargs)
        if state.download_fail:
            raise ConnectionError("interrupted transfer")
        return str(snapshot)

    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: SimpleNamespace(repo_info=info)
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda *a, **k: str(manifest)
    )
    return state


def test_only_selected_subtree_and_complete_offline_cache(hub, tmp_path):
    cache = tmp_path / "cache"
    root = sync_version(version=ASTRA, cache_dir=cache)
    assert (root / "MEMORY.md").read_text() == ASTRA
    downloaded = hub.calls[0]["allow_patterns"]
    assert all(name.startswith(f"libero/{ASTRA}/") for name in downloaded)
    assert len(downloaded) == 5
    assert not (root / "task_card").exists()
    hub.fail = True
    assert sync_version(version=ASTRA, cache_dir=cache) == root
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=GPT5, cache_dir=cache)
    (root / "MEMORY.md").write_text("partial")
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=ASTRA, cache_dir=cache)


def test_pinned_revisions_and_repositories_never_share_fallback(hub, tmp_path):
    cache = tmp_path / "cache"
    first = sync_version(version=ASTRA, revision="a" * 40, cache_dir=cache)
    hub.sha = "b" * 40
    second = sync_version(version=ASTRA, revision=hub.sha, cache_dir=cache)
    assert first != second
    hub.fail = True
    with pytest.raises(RuntimeError):
        sync_version(version=ASTRA, revision="c" * 40, cache_dir=cache)
    with pytest.raises(RuntimeError):
        sync_version(
            version=ASTRA, revision=hub.sha, repo_id="other/repo", cache_dir=cache
        )


def test_pinned_cache_extra_file_is_rejected_offline_and_rebuilt_online(
    hub, tmp_path, monkeypatch
):
    options = {"version": ASTRA, "revision": hub.sha, "cache_dir": tmp_path / "cache"}
    root = sync_version(**options)
    extra = root / "global" / "unlisted.md"
    extra.write_text("unlisted")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(**options)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert sync_version(**options) == root
    assert not extra.exists()
    assert len(hub.calls) == 2


def test_download_failure_and_checksum_mismatch_reject_partial_cache(hub, tmp_path):
    hub.download_fail = True
    with pytest.raises(ConnectionError):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")
    hub.fail = True
    with pytest.raises(RuntimeError):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")

    hub.fail = False
    hub.download_fail = False
    (hub.snapshot / "libero" / ASTRA / "MEMORY.md").write_text("wrong")
    with pytest.raises(ValueError, match="checksum"):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")


def test_unlisted_file_and_unversioned_layout_are_rejected(hub, tmp_path):
    extra = hub.snapshot / "libero" / ASTRA / "global" / "unlisted.md"
    extra.write_text("not in manifest")
    with pytest.raises(ValueError, match="selected file list"):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")
    assert not hub.calls

    shutil.rmtree(hub.snapshot / "libero")
    root = hub.snapshot / "libero"
    root.mkdir()
    (root / "MEMORY.md").write_text("legacy")
    with pytest.raises(ValueError, match="historical client"):
        sync_version(version=GPT5, cache_dir=tmp_path / "cache")
    assert not hub.calls


def test_concurrent_versions_and_output_export_are_isolated(hub, tmp_path):
    with ThreadPoolExecutor() as executor:
        roots = list(
            executor.map(
                lambda v: sync_version(version=v, cache_dir=tmp_path / "cache"),
                [GPT5, ASTRA],
            )
        )
    assert [(p / "MEMORY.md").read_text() for p in roots] == [GPT5, ASTRA]
    out = tmp_path / "export"
    assert (
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache", output_dir=out) == out
    )
    assert (out / "MEMORY.md").read_text() == ASTRA
    with pytest.raises(ValueError, match="already exists"):
        sync_version(version=GPT5, cache_dir=tmp_path / "cache", output_dir=out)


def test_replay_directory_and_flash_asset_preparation(hub, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no Flash"):
        replay_directory(tmp_path)

    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    spec = get_robot_spec()
    args = Namespace(
        planner="flash", model="gpt-6-astra", memory_version="auto", memory_repo=None
    )
    config = SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
    loading.prepare_run_memory(args, spec, config)
    root = config.prompt_vars["memory_dir"]
    assert root.name == GPT5
    assert replay_directory(root) == root / "task_card"
    assert (root / "task_card/object_task_t0_anchors.json").is_file()

    args.memory_version = ASTRA
    with pytest.raises(ValueError, match="has no Flash/Task Card replay assets"):
        loading.prepare_run_memory(args, spec, config)
    assert len(hub.calls) == 1


def test_corrupt_pin_pointer_cannot_redirect_an_explicit_commit(
    hub, tmp_path, monkeypatch
):
    cache = tmp_path / "cache"
    first = sync_version(version=ASTRA, revision=hub.sha, cache_dir=cache)
    hub.sha = "b" * 40
    second = sync_version(version=ASTRA, revision=hub.sha, cache_dir=cache)
    key = hashlib.sha256(f"{'a' * 40}:{ASTRA}".encode()).hexdigest()
    (first.parents[2] / f"{key}.json").write_text(
        json.dumps(
            {"commit": hub.sha, "version": ASTRA, "repo": memory_cli.DEFAULT_REPO}
        )
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert sync_version(version=ASTRA, revision="a" * 40, cache_dir=cache) == first
    assert first != second


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("repo", "other/repo"),
        ("version", GPT5),
        ("commit", "../outside"),
        ("commit", None),
    ],
)
def test_invalid_branch_pointer_is_rejected_offline(
    hub, tmp_path, monkeypatch, field, value
):
    cache = tmp_path / "cache"
    root = sync_version(version=ASTRA, cache_dir=cache)
    key = hashlib.sha256(f"main:{ASTRA}".encode()).hexdigest()
    pointer = root.parents[2] / f"{key}.json"
    data = json.loads(pointer.read_text())
    data[field] = value
    pointer.write_text(json.dumps(data))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=ASTRA, cache_dir=cache)


def test_hub_must_resolve_the_requested_immutable_commit(hub, tmp_path):
    with pytest.raises(ValueError, match="requested memory commit"):
        sync_version(version=ASTRA, revision="b" * 40, cache_dir=tmp_path / "cache")
    assert not hub.calls


def test_full_commit_is_normalized_for_hub(hub, tmp_path):
    sync_version(
        version=ASTRA,
        revision=hub.sha.upper(),
        cache_dir=tmp_path / "cache",
    )
    assert hub.info_calls[-1]["revision"] == hub.sha


def test_changed_export_is_not_published(hub, tmp_path, monkeypatch):
    from pathlib import Path

    copytree = memory_cli.shutil.copytree

    def changed_copy(source, destination, *args, **kwargs):
        result = copytree(source, destination, *args, **kwargs)
        index = Path(destination) / "MEMORY.md"
        if index.exists():
            index.write_text("modified during copy")
        return result

    monkeypatch.setattr(memory_cli.shutil, "copytree", changed_copy)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="changed during export"):
        sync_version(
            version=ASTRA,
            cache_dir=tmp_path / "cache",
            output_dir=output,
        )
    assert not output.exists()
