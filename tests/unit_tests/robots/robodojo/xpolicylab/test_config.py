# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab CLI parsing and deployment configuration."""

from __future__ import annotations

import json

import pytest

from robots.robodojo.xpolicylab import config
from robots.robodojo.xpolicylab.__main__ import build_parser
from robots.robodojo.xpolicylab.config import deployment_config


def test_evaluation_profile_resolves_pinned_and_local_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_MODEL", "ambient-model")
    args = build_parser().parse_args(
        ["--task", "stack_blocks", "--runtime-root", ".", "--output-dir", "out"]
    )
    calls = []

    def prepare(source, robot):
        calls.append(source)
        path = tmp_path / source.split("@")[1] / robot
        path.mkdir(parents=True)
        return path

    monkeypatch.setattr(config, "prepare_explicit_source", prepare)
    profile = config.evaluation_profile(args)
    assert (profile["planner"], profile["model"], profile["reasoning_effort"]) == (
        "codex",
        "gpt-6.2-astra",
        "high",
    )
    assert (profile["max_turns"], profile["timeout"]) == (10000, 4800)
    record = config.memory_input(profile)
    assert calls == ["RLinf/RPent-memory@da70381c8b105a191d353acf9f5fcb095f89b5c8"]
    assert record["source"] == record["expected_source"]
    args.memory_dir = tmp_path
    args.planner, args.model = "api", "test-model"
    local = config.evaluation_profile(args)
    assert local["model"] == "test-model"
    assert config.memory_input(local)["source"] is None
    (tmp_path / ".rpent-source.json").write_text(json.dumps(record["source"]))
    assert config.memory_input(local)["source"] == record["source"]
    with pytest.raises(ValueError, match="expected"):
        config.memory_input({**local, "memory_revision": "wrong-revision"})
    assert len(calls) == 1


def test_deployment_config_validates_planner_reasoning_model_and_revision():
    with pytest.raises(ValueError, match="Unsupported planner"):
        deployment_config({"planner": "flash"})
    with pytest.raises(ValueError, match="Unsupported planner"):
        deployment_config({"planner": "unknown"})
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        deployment_config({"reasoning_effort": "extreme"})
    with pytest.raises(ValueError, match="--model is required"):
        deployment_config({"planner": "api"})
    with pytest.raises(ValueError, match="40-character lowercase hex"):
        deployment_config({"memory_revision": "main"})

    switched = deployment_config({"planner": "opencode"})
    assert switched["model"] is None
    assert switched["reasoning_effort"] == "none"

    api_cfg = deployment_config({"planner": "api", "model": "openai:gpt-5.4"})
    assert api_cfg["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--memory-dir", ""),
        ("--memory-dir", "   "),
        ("--runtime-root", ""),
        ("--output-dir", ""),
    ],
)
def test_build_parser_rejects_empty_path_arguments(tmp_path, flag, value):
    argv = {
        "--runtime-root": str(tmp_path),
        "--output-dir": str(tmp_path / "out"),
    }
    argv[flag] = value
    args_list = ["--task", "stack_bowls"]
    for key, val in argv.items():
        args_list.extend([key, val])
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(args_list)
    assert exc_info.value.code == 2
