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

"""Unit tests for shared model-based memory selection and run preparation."""

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rpent.memory import loading
from rpent.memory.model import select_model_version, validate_options

DEFAULT_VERSION = "GPT_5_5_high"
ASTRA_VERSION = "GPT_6_astra_high"
MODEL_VERSIONS = {
    "gpt-5.5": DEFAULT_VERSION,
    "gpt-6-astra": ASTRA_VERSION,
}


@pytest.mark.parametrize(
    ("model", "planner", "version", "expected"),
    [
        ("gpt-5.5", "codex", "auto", DEFAULT_VERSION),
        ("gpt-6-astra", "codex", "auto", ASTRA_VERSION),
        ("openai:gpt-6-astra", "api", "auto", ASTRA_VERSION),
        ("openai-chat:gpt-5.5", "api", "auto", DEFAULT_VERSION),
        ("gpt-6-astra", "codex", DEFAULT_VERSION, DEFAULT_VERSION),
        ("unknown", "api", "auto", DEFAULT_VERSION),
        (None, "api", "auto", DEFAULT_VERSION),
    ],
)
def test_select_model_version(monkeypatch, model, planner, version, expected):
    monkeypatch.delenv("CODEX_MODEL", raising=False)
    assert (
        select_model_version(
            version,
            model=model,
            planner=planner,
            model_versions=MODEL_VERSIONS,
            default_version=DEFAULT_VERSION,
        )
        == expected
    )


def test_select_model_version_respects_codex_env_and_rejects_unknown(monkeypatch):
    monkeypatch.setenv("CODEX_MODEL", "gpt-6-astra")
    assert (
        select_model_version(
            planner="codex",
            model_versions=MODEL_VERSIONS,
            default_version=DEFAULT_VERSION,
        )
        == ASTRA_VERSION
    )
    assert (
        select_model_version(
            planner="codex",
            model="gpt-5.5",
            model_versions=MODEL_VERSIONS,
            default_version=DEFAULT_VERSION,
        )
        == DEFAULT_VERSION
    )
    with pytest.raises(ValueError, match="Unknown memory version"):
        select_model_version(
            "nonexistent",
            model_versions=MODEL_VERSIONS,
            default_version=DEFAULT_VERSION,
        )


@pytest.mark.parametrize(
    ("profile", "explore"),
    [("local", False), ("local", True), ("hf", True), (None, True)],
)
def test_validate_options_rejects_memory_version_in_local_or_explore_modes(
    profile, explore
):
    args = Namespace(
        memory_version=ASTRA_VERSION,
        memory_profile=profile,
        explore=explore,
    )
    with pytest.raises(ValueError, match="requires --memory-profile hf"):
        validate_options(args)


def test_validate_options_allows_auto_and_hf_evaluation():
    validate_options(
        Namespace(memory_version="auto", memory_profile="local", explore=True)
    )
    validate_options(
        Namespace(memory_version=ASTRA_VERSION, memory_profile="hf", explore=False)
    )


def test_prepare_run_memory_delegates_to_robot_hook_and_resolves_codex_model(
    monkeypatch,
):
    monkeypatch.setenv("CODEX_MODEL", "gpt-6-astra")
    called = []
    spec = SimpleNamespace(
        name="demo",
        memory_repo_id="org/repo",
        prepare_memory=lambda a, c: called.append((a.model, c.prompt_vars)),
    )
    args = Namespace(planner="codex", model=None)
    config = SimpleNamespace(prompt_vars={})
    loading.prepare_run_memory(args, spec, config)
    assert args.model == "gpt-6-astra"
    assert called == [("gpt-6-astra", {})]


def test_prepare_run_memory_handles_local_explicit_repo_and_default_sync(
    tmp_path, monkeypatch
):
    sync = Mock()
    monkeypatch.setattr(loading.MemoryManager, "sync", sync)
    explicit_root = tmp_path / "explicit"
    prepare_explicit = Mock(return_value=explicit_root)
    monkeypatch.setattr(loading, "prepare_explicit_source", prepare_explicit)
    monkeypatch.setattr(loading, "get_memory_dir", lambda name: tmp_path / name)

    spec = SimpleNamespace(
        name="demo",
        memory_repo_id="org/default-repo",
        prepare_memory=None,
    )

    # Local profile skips remote sync.
    local_args = Namespace(
        planner="api",
        model="gpt-5.5",
        memory_profile="local",
        memory_repo=None,
        memory_dir=None,
        explore=False,
    )
    local_cfg = SimpleNamespace(prompt_vars={})
    loading.prepare_run_memory(local_args, spec, local_cfg)
    sync.assert_not_called()
    prepare_explicit.assert_not_called()

    # Explicit --memory-repo binds root into args and prompt_vars.
    repo_args = Namespace(
        planner="api",
        model="gpt-5.5",
        memory_profile="hf",
        memory_repo="owner/custom@v2",
        memory_dir=None,
        explore=False,
    )
    repo_cfg = SimpleNamespace(prompt_vars={})
    loading.prepare_run_memory(repo_args, spec, repo_cfg)
    prepare_explicit.assert_called_once_with("owner/custom@v2", "demo")
    assert Path(repo_args.memory_dir) == explicit_root
    assert Path(repo_cfg.prompt_vars["memory_dir"]) == explicit_root

    # Default HF evaluation syncs spec.memory_repo_id.
    default_args = Namespace(
        planner="api",
        model="gpt-5.5",
        memory_profile="hf",
        memory_repo=None,
        memory_dir=None,
        explore=False,
    )
    default_cfg = SimpleNamespace(prompt_vars={})
    loading.prepare_run_memory(default_args, spec, default_cfg)
    sync.assert_called_once_with(remote_repo="org/default-repo")
