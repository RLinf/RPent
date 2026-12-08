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

"""Version selection, download boundaries and cache failure behavior."""

import hashlib
import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

from robots.libero import memory as memory_cli
from robots.libero.memory import (
    ASTRA,
    GPT5,
    replay_directory,
    select_version,
    sync_version,
)
from robots.libero.robot_spec import get_robot_spec
from rpent.memory import loading


@pytest.mark.parametrize(
    ("model", "planner", "version", "expected"),
    [
        ("gpt-5.5", "codex", "auto", GPT5),
        ("gpt-6-astra", "codex", "auto", ASTRA),
        ("openai:gpt-6-astra", "api", "auto", ASTRA),
        ("openai-chat:gpt-5.5", "api", "auto", GPT5),
        ("gpt-6-astra", "codex", GPT5, GPT5),
        ("opus", "claude_code", "auto", GPT5),
        (None, "api", "auto", GPT5),
        ("gpt-6-astra", "flash", "auto", GPT5),
    ],
)
def test_selection(model, planner, version, expected, monkeypatch):
    monkeypatch.delenv("CODEX_MODEL", raising=False)
    assert select_version(version, model=model, planner=planner) == expected


def test_codex_environment_precedence(monkeypatch):
    monkeypatch.setenv("CODEX_MODEL", "gpt-6-astra")
    assert select_version(planner="codex") == ASTRA
    assert select_version(planner="codex", model="gpt-5.5") == GPT5
    assert select_version(planner="api") == GPT5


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
    assert f"libero/{ASTRA}/task-specific/object_task_t0_s0.json" in downloaded
    assert f"libero/{ASTRA}/task-family/task-family_object_task_t0.md" in downloaded
    assert len(downloaded) == 5
    assert not (root / "task_card").exists()
    hub.fail = True
    assert sync_version(version=ASTRA, cache_dir=cache) == root
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=GPT5, cache_dir=cache)
    (root / "MEMORY.md").write_text("partial")
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=ASTRA, cache_dir=cache)


def test_receipt_write_failure_keeps_previous_offline_ref(hub, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    previous = sync_version(version=ASTRA, cache_dir=cache)
    hub.sha = "b" * 40
    write_json = memory_cli._write_json

    def fail_new_receipt(path, value):
        if path.name.endswith(".receipt.json"):
            raise OSError("receipt write failed")
        write_json(path, value)

    monkeypatch.setattr(memory_cli, "_write_json", fail_new_receipt)
    with pytest.raises(OSError, match="receipt write failed"):
        sync_version(version=ASTRA, cache_dir=cache)
    hub.fail = True
    assert sync_version(version=ASTRA, cache_dir=cache) == previous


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


def test_pinned_cache_extra_global_is_rejected_offline_and_rebuilt_online(
    hub, tmp_path, monkeypatch
):
    options = {"version": ASTRA, "revision": hub.sha, "cache_dir": tmp_path / "cache"}
    root = sync_version(**options)
    extra = root / "global" / "unlisted.md"
    extra.write_text("This is not part of the requested revision.")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(**options)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert sync_version(**options) == root
    assert not extra.exists()
    assert len(hub.calls) == 2
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert sync_version(**options) == root


@pytest.mark.parametrize("dashboard", [False, True])
@pytest.mark.parametrize("mode", ["local", "explore"])
@pytest.mark.parametrize(
    ("option", "value"),
    [("--memory-version", ASTRA), ("--memory-repo", "RLinf/RPent-memory@" + "a" * 40)],
)
def test_local_version_conflict_fails_before_services(
    dashboard, mode, option, value, monkeypatch, capsys
):
    from rpent.cli import dashboard as dashboard_cli
    from rpent.cli import main as run_cli

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid memory options must not start services")

    monkeypatch.setattr(dashboard_cli, "run_dashboard_session", unexpected)
    monkeypatch.setattr(run_cli, "build_planner", unexpected)
    options = (
        ["--dashboard"] if dashboard else ["--suite", "libero_object", "--task", "0"]
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            *(["--memory-profile", "local"] if mode == "local" else ["--explore"]),
            option,
            value,
            *options,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_cli.main()
    assert exc.value.code == 2
    expected = (
        "--memory-repo requires HF evaluation"
        if option == "--memory-repo"
        else "--memory-version requires --memory-profile hf"
    )
    assert expected in capsys.readouterr().err


def test_download_failure_cannot_leave_a_complete_cache(hub, tmp_path):
    hub.download_fail = True
    with pytest.raises(ConnectionError):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")
    hub.fail = True
    with pytest.raises(RuntimeError):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")


def test_manifest_hashes_prevent_partial_or_wrong_corpus(hub, tmp_path):
    (hub.snapshot / "libero" / ASTRA / "MEMORY.md").write_text("wrong")
    with pytest.raises(ValueError, match="checksum"):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")


@pytest.mark.parametrize("version", [GPT5, ASTRA])
def test_unversioned_layout_requires_its_historical_client(hub, tmp_path, version):
    import shutil

    shutil.rmtree(hub.snapshot / "libero")
    root = hub.snapshot / "libero"
    root.mkdir()
    (root / "MEMORY.md").write_text("legacy")
    with pytest.raises(ValueError, match="historical client"):
        sync_version(version=version, cache_dir=tmp_path / "cache")
    assert not hub.calls


def test_output_copy_and_versions_do_not_overwrite_each_other(hub, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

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


def test_local_explore_conflicts_and_replay(tmp_path, monkeypatch):
    for profile, explore in [("local", False), ("local", True), ("hf", True)]:
        with pytest.raises(ValueError, match="requires"):
            memory_cli.validate_options(
                Namespace(memory_version=ASTRA, memory_profile=profile, explore=explore)
            )
    with pytest.raises(ValueError, match="no Flash"):
        replay_directory(tmp_path)
    task_card = tmp_path / "task_card"
    task_card.mkdir()
    (task_card / "object_task_t0_plan.json").write_text("{}")
    assert replay_directory(tmp_path) == task_card


def test_task_model_changes_resolve_root_again_without_changing_effort(
    hub, tmp_path, monkeypatch
):
    from robots.libero import robot_spec, toolkit
    from rpent.cli import main as run_cli
    from rpent.dashboard.events import NullDashboardEventSink

    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    monkeypatch.setattr(toolkit, "LiberoToolkit", lambda **kw: SimpleNamespace(**kw))
    spec = robot_spec.get_robot_spec()
    parser = run_cli._build_argparser()
    spec.add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        [
            "--robot",
            "libero",
            "--suite",
            "libero_object_task",
            "--task",
            "0",
            "--planner",
            "codex",
            "--reasoning-effort",
            "low",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    for model, version in [("gpt-5.5", GPT5), ("gpt-6-astra", ASTRA)]:
        args.model = model
        config = spec.parse_config(args)
        loading.prepare_run_memory(args, spec, config)
        root = config.prompt_vars["memory_dir"]
        assert root.name == version
        assert args.reasoning_effort == "low"
        prompt = spec.prompts.render(
            "system", variables={**config.prompt_vars, "output_dir": config.output_dir}
        )
        assert str(root / "MEMORY.md") in prompt
        assert "MULTI-ATTEMPT EXPLORE MODE" not in prompt
        bound = robot_spec.get_toolkit(
            runtime_kwargs={},
            dashboard_events=NullDashboardEventSink(),
            config=config,
        )
        assert bound.memory.root == root.resolve()
        assert (bound.memory.root / "MEMORY.md").read_text() == version

    downloaded = len(hub.calls)
    args.memory_profile = "local"
    args.memory_dir = str(root)
    for explore in (False, True):
        args.explore = explore
        config = spec.parse_config(args)
        loading.prepare_run_memory(args, spec, config)
        assert config.prompt_vars["memory_dir"] == str(root)
        prompt = spec.prompts.render(
            "system", variables={**config.prompt_vars, "output_dir": config.output_dir}
        )
        assert str(root / "MEMORY.md") in prompt
        assert "|Δxy| <= 0.30 m" in prompt
        assert ("wip/notes.md" in prompt) is explore
        assert (f"{config.output_dir}/{config.recipe_tag}.json" in prompt) is explore
        assert ('"libero_terminated": true' in prompt) is explore
        assert ('"task_language"' in prompt) is explore
    assert len(hub.calls) == downloaded


@pytest.mark.parametrize("revision", [None, "a" * 40])
def test_cli_selects_root_before_planner_or_services(
    hub, tmp_path, monkeypatch, revision
):
    from rpent.cli import main as run_cli

    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_object_task",
            "--task",
            "0",
            "--planner",
            "codex",
            "--model",
            "gpt-6-astra",
            "--output-dir",
            str(tmp_path / "run"),
            *(["--memory-repo", f"RLinf/RPent-memory@{revision}"] if revision else []),
        ],
    )

    def build_planner(*args, **kwargs):
        root = kwargs["memory_dir"]
        assert root.name == ASTRA
        assert (root / "MEMORY.md").read_text() == ASTRA
        raise RuntimeError("selected corpus reached planner before services")

    monkeypatch.setattr(run_cli, "build_planner", build_planner)
    with pytest.raises(RuntimeError, match="selected corpus reached planner"):
        run_cli.main()
    assert len(hub.calls) == 1
    assert hub.info_calls[-1]["revision"] == (revision or "main")


@pytest.mark.parametrize("revision", [None, "a" * 40])
def test_dashboard_selects_claimed_model_before_task_runtime(
    hub, tmp_path, monkeypatch, revision
):
    from rpent.cli import dashboard
    from rpent.cli import main as run_cli
    from rpent.dashboard.state import ClaimedTask

    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    spec = get_robot_spec()
    parser = run_cli._build_argparser()
    spec.add_cli_args(parser, use_dashboard=True)
    args = parser.parse_args(
        [
            "--robot",
            "libero",
            "--dashboard",
            "--planner",
            "codex",
            "--model",
            "gpt-5.5",
            *(["--memory-repo", f"RLinf/RPent-memory@{revision}"] if revision else []),
        ]
    )
    configs = []

    def parse_config(task_args):
        config = spec.parse_config(task_args)
        configs.append(config)
        return config

    def init_runtime(task_args, *unused):
        root = configs[-1].prompt_vars["memory_dir"]
        assert task_args.model == "gpt-6-astra"
        assert root.name == ASTRA
        assert (root / "MEMORY.md").read_text() == ASTRA
        raise RuntimeError("stop after verifying selected root before task startup")

    state = SimpleNamespace(
        task_replacement_requested=False,
        task_finalization_cancelled=False,
        session_state="task_starting",
        operator_verdict=None,
    )
    error = dashboard._run_dashboard_task(
        args=args,
        robot_spec=replace(spec, parse_config=parse_config, init_runtime=init_runtime),
        state=state,
        claimed=ClaimedTask(
            number=1,
            request={
                "model": "gpt-6-astra",
                "suite": "libero_object_task",
                "task": 0,
            },
            output_dir=tmp_path / "run",
        ),
        shared_runtime_kwargs={},
        unique_components=set(),
        session_root=tmp_path,
    )
    assert "stop after verifying selected root" in error
    assert args.model == "gpt-5.5"
    assert len(hub.calls) == 1
    assert hub.info_calls[-1]["revision"] == (revision or "main")


def test_flash_prepares_the_version_with_published_replay_assets(
    hub, tmp_path, monkeypatch
):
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


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], GPT5),
        (["--planner", "codex"], ASTRA),
        (["--planner", "codex", "--model", "gpt-5.5"], GPT5),
        (["--planner", "codex", "--memory-version", GPT5], GPT5),
        (["--planner", "api", "--model", "openai:gpt-6-astra"], ASTRA),
    ],
)
@pytest.mark.parametrize("revision", [None, "a" * 40])
def test_sync_and_run_use_same_model_selection(
    options, expected, revision, monkeypatch, tmp_path
):
    from rpent.cli import main as run_cli

    monkeypatch.setenv("CODEX_MODEL", "gpt-6-astra")
    selected = []

    def sync(**kwargs):
        selected.append((kwargs["version"], kwargs.get("revision", "main")))
        return tmp_path / kwargs["version"]

    monkeypatch.setattr(memory_cli, "sync_version", sync)
    sync_options = ["--revision", revision] if revision is not None else []
    run_options = (
        ["--memory-repo", f"RLinf/RPent-memory@{revision}"]
        if revision is not None
        else []
    )
    assert memory_cli.main(["sync", *options, *sync_options]) == 0

    parser = run_cli._build_argparser()
    get_robot_spec().add_cli_args(parser, use_dashboard=True)
    args = parser.parse_args(["--robot", "libero", *options, *run_options])
    config = SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
    spec = get_robot_spec()
    loading.prepare_run_memory(args, spec, config)
    assert selected == [(expected, revision or "main")] * 2
    assert config.prompt_vars["memory_dir"] == tmp_path / expected
    if args.planner == "codex":
        assert args.model == ("gpt-5.5" if "--model" in options else "gpt-6-astra")


def test_manifest_published_file_set_is_required(hub, tmp_path):
    extra = hub.snapshot / "libero" / ASTRA / "global" / "unlisted.md"
    extra.write_text("not in the published manifest")
    with pytest.raises(ValueError, match="selected file list"):
        sync_version(version=ASTRA, cache_dir=tmp_path / "cache")
    assert not hub.calls


def test_legacy_cache_cannot_bypass_versioned_source_requirement(hub, tmp_path):
    cache = tmp_path / "cache"
    root = sync_version(version=GPT5, cache_dir=cache)
    receipt = root.parent / f"{GPT5}.receipt.json"
    files = json.loads(receipt.read_text())["files"]
    # Pre-version receipts do not identify a validated versioned Hub subtree.
    receipt.write_text(json.dumps(files))
    hub.fail = True
    with pytest.raises(RuntimeError, match="no complete cache"):
        sync_version(version=GPT5, cache_dir=cache)
    hub.fail = False
    assert sync_version(version=GPT5, cache_dir=cache) == root
    assert len(hub.calls) == 2


def test_run_revision_uses_its_own_verified_cache_offline(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    args = Namespace(
        planner="api",
        model="openai:gpt-6-astra",
        memory_version=ASTRA,
        memory_repo=f"RLinf/RPent-memory@{hub.sha}",
    )
    spec = get_robot_spec()
    first = SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
    loading.prepare_run_memory(args, spec, first)
    first_revision = hub.sha

    hub.sha = "b" * 40
    args.memory_repo = f"RLinf/RPent-memory@{hub.sha}"
    second = SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
    loading.prepare_run_memory(args, spec, second)
    assert first.prompt_vars["memory_dir"] != second.prompt_vars["memory_dir"]

    hub.fail = True
    args.memory_repo = f"RLinf/RPent-memory@{first_revision}"
    replay = SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
    loading.prepare_run_memory(args, spec, replay)
    assert replay.prompt_vars["memory_dir"] == first.prompt_vars["memory_dir"]

    args.memory_repo = "RLinf/RPent-memory@" + "c" * 40
    with pytest.raises(RuntimeError, match="no complete cache"):
        loading.prepare_run_memory(
            args, spec, SimpleNamespace(prompt_vars={}, output_dir=tmp_path / "run")
        )


def test_moving_branch_uses_last_verified_snapshot_offline(hub, tmp_path, monkeypatch):
    options = {"version": ASTRA, "cache_dir": tmp_path / "cache"}
    first = sync_version(**options)
    receipt = json.loads((first.parent / f"{ASTRA}.receipt.json").read_text())
    for name, digest in receipt["files"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    hub.sha = "b" * 40
    second = sync_version(**options)
    assert second != first
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert sync_version(**options) == second


def test_explicit_commit_can_reuse_branch_download_offline_without_a_pin_pointer(
    hub, tmp_path, monkeypatch
):
    root = sync_version(version=ASTRA, cache_dir=tmp_path / "cache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for revision in (hub.sha, hub.sha.upper()):
        assert (
            sync_version(version=ASTRA, revision=revision, cache_dir=tmp_path / "cache")
            == root
        )
    assert len(hub.info_calls) == 1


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
    "field,value",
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


@pytest.mark.parametrize(
    "target", ["receipt", "receipt-link", "receipt-dangling", "output-dangling"]
)
def test_existing_export_targets_are_preserved_before_copy(
    hub, tmp_path, monkeypatch, target
):
    cache = tmp_path / "cache"
    sync_version(version=ASTRA, cache_dir=cache)
    output = tmp_path / "export"
    receipt = tmp_path / "export.receipt.json"
    existing = output if target == "output-dangling" else receipt
    if target == "receipt":
        existing.write_text("original")
    else:
        linked = tmp_path / "linked"
        if target == "receipt-link":
            linked.write_text("original")
        existing.symlink_to(linked)
    monkeypatch.setattr(
        memory_cli.shutil,
        "copytree",
        lambda *a, **kw: pytest.fail("copied before checking targets"),
    )
    with pytest.raises(ValueError, match="already exists"):
        sync_version(version=ASTRA, cache_dir=cache, output_dir=output)
    if target == "receipt":
        assert existing.read_text() == "original"
    else:
        assert existing.readlink() == linked
        if target == "receipt-link":
            assert linked.read_text() == "original"


def test_failed_export_receipt_write_keeps_existing_files(hub, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    sync_version(version=ASTRA, cache_dir=cache)
    parent = tmp_path / "export-directory"
    parent.mkdir()
    sentinel = parent / "export.receipt.tmp"
    sentinel.write_text("original")
    write = Path.write_text

    def fail_receipt(path, text, *args, **kwargs):
        if parent not in path.parents:
            return write(path, text, *args, **kwargs)
        write(path, "partial", *args, **kwargs)
        raise OSError("receipt write failed")

    monkeypatch.setattr(Path, "write_text", fail_receipt)
    with pytest.raises(OSError, match="receipt write failed"):
        sync_version(
            version=ASTRA,
            revision=hub.sha,
            cache_dir=cache,
            output_dir=parent / "export",
        )
    assert list(parent.iterdir()) == [sentinel]
    assert sentinel.read_text() == "original"


def test_changed_export_is_not_published(hub, tmp_path, monkeypatch):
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


def test_pinned_url_and_version_keep_corpus_across_model_changes(
    hub, tmp_path, monkeypatch
):
    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    args = Namespace(
        planner="api",
        model="openai:gpt-6-astra",
        memory_version=ASTRA,
        memory_repo=f"https://huggingface.co/datasets/custom/memory@{hub.sha}",
    )
    first = SimpleNamespace(prompt_vars={})
    memory_cli.prepare_memory(args, first)
    monkeypatch.setenv("RPENT_MEMORY_HF_REPO", "other/memory")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    args.model = "openai:gpt-5.5"
    second = SimpleNamespace(prompt_vars={})
    memory_cli.prepare_memory(args, second)
    assert second.prompt_vars["memory_dir"] == first.prompt_vars["memory_dir"]
    assert second.prompt_vars["memory_version"] == ASTRA
    assert (second.prompt_vars["memory_dir"] / "MEMORY.md").read_text() == ASTRA


def test_repo_url_revision_flows_into_libero_verifier(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(memory_cli, "get_memory_dir", lambda _: tmp_path / "cache")
    args = Namespace(
        planner="api",
        model="openai:gpt-6-astra",
        memory_repo=f"https://huggingface.co/datasets/custom/memory@{hub.sha}",
    )
    config = SimpleNamespace(output_dir=tmp_path / "run", prompt_vars={})
    memory_cli.prepare_memory(args, config)
    assert config.prompt_vars["memory_dir"].parent.name == hub.sha
    assert hub.info_calls[-1]["repo_id"] == "custom/memory"
    assert hub.info_calls[-1]["revision"] == hub.sha


def test_exported_corpus_retains_verified_origin_for_exploration(hub, tmp_path):
    from rpent.robots.robot_spec import RunConfig

    source = sync_version(
        version=ASTRA,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "named-export",
    )
    args = Namespace(
        planner="api",
        model="gpt",
        memory_profile="local",
        memory_workspace="copy",
        memory_dir=str(source),
        explore=True,
    )

    def prepare(tag):
        config = RunConfig(
            recipe_tag=tag, output_dir=tmp_path / tag, prompt_vars={}, task_desc={}
        )
        loading.prepare_run_memory(args, get_robot_spec(), config)
        return json.loads((config.output_dir / "memory-source.json").read_text())

    record = prepare("first")
    assert record["source_receipt"] == {
        "repo": memory_cli.DEFAULT_REPO,
        "commit": hub.sha,
        "version": ASTRA,
    }
    assert record["source_kind"] == "published"
    assert record["memory_root"] == str(tmp_path / "first" / "memory")
    (source / "MEMORY.md").write_text("local edit")
    edited = prepare("second")
    assert edited["source_kind"] == "local"
    assert edited["source_receipt"] is None
