# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Skim thresholds and opt-in Codex configuration."""

from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import replace

import pytest

from robots.libero.robot_spec import get_robot_spec
from rpent.cli.policy import configure_policy, resolve_policy_options
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner._codex_shared import build_codex_config
from rpent.planner.base import build_planner
from rpent.planner.context.skim.config import SkimConfig
from rpent.robots.robot_spec import RunConfig


def _planner(tmp_path, **options):
    return build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="test",
        robot_name="libero",
        dashboard_events=NullDashboardEventSink(),
        **options,
    )


@pytest.mark.parametrize("missing", ["rho_image", "rho_text", "rho_action"])
@pytest.mark.parametrize("explicit", [True, False])
def test_active_skim_requires_each_threshold(tmp_path, missing, explicit):
    settings = {"rho_image": 0.2, "rho_text": 0.3, "rho_action": 0.4}
    if explicit:
        settings["enabled"] = True
    del settings[missing]
    path = tmp_path / "skim.json"
    path.write_text(json.dumps(settings))
    args = Namespace(planner="codex", policy_mode="tools", skim_config=path)
    with pytest.raises(ValueError, match=missing):
        resolve_policy_options(args, get_robot_spec())


@pytest.mark.parametrize("planner_name", ["codex", "api"])
@pytest.mark.parametrize(
    "settings", [{"enabled": False}, {"rho_image": 1, "rho_text": 1, "rho_action": 1}]
)
def test_disabled_config_preserves_native_policy_and_memory(
    tmp_path, planner_name, settings
):
    path = tmp_path / "off.json"
    path.write_text(json.dumps(settings))
    spec = replace(get_robot_spec(), skim_adapter=None)
    args = Namespace(planner=planner_name, policy_mode="tools", memory_profile="local")
    native = resolve_policy_options(args, spec)
    args.skim_config = path
    disabled = resolve_policy_options(args, spec)
    assert disabled == native
    assert "skim" not in disabled.snapshot_overrides()
    config = RunConfig("test", tmp_path, {"memory_dir": "existing"}, {})
    assert configure_policy(config, args, policy=disabled) is config


@pytest.mark.parametrize(
    "config", [SkimConfig(0.1, 0.1, 0.1, enabled=False), SkimConfig(1, 1, 1)]
)
def test_disabled_planner_preserves_native_codex_provider_and_prompt(
    tmp_path, monkeypatch, config
):
    monkeypatch.setenv("CODEX_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CODEX_API_KEY", "dummy")
    native = _planner(tmp_path)
    disabled = _planner(tmp_path, skim=config)
    url = "http://127.0.0.1:1234/mcp/"
    assert (
        disabled._build_config(url).config_overrides
        == native._build_config(url).config_overrides
    )
    assert disabled.effective_system_prompt("original") == "original"


def test_cli_policy_factory_and_account_config(tmp_path, monkeypatch):
    for key in ("CODEX_API_KEY", "CODEX_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "skim.json"
    path.write_text(
        '{"rho_image":0.2,"rho_text":0.3,"rho_action":0.4,"encoder":"./encoder"}'
    )
    args = Namespace(planner="codex", policy_mode="tools", skim_config=str(path))
    policy = resolve_policy_options(args, get_robot_spec())
    assert policy.skim.encoder == str(tmp_path / "encoder")
    assert policy.snapshot_overrides()["skim"]["rho_image"] == 0.2
    planner = _planner(tmp_path, skim=policy.skim)
    native = planner._build_config("http://127.0.0.1:1234/mcp/")
    proxied = planner._build_config(
        "http://127.0.0.1:1234/mcp/", account_proxy_url="http://127.0.0.1:1235"
    )
    assert set(native.config_overrides) <= set(proxied.config_overrides)
    values = dict(item.split("=", 1) for item in proxied.config_overrides)
    assert values["model_provider"] == '"rpent_skim"'
    assert values["model_providers.rpent_skim.base_url"] == '"http://127.0.0.1:1235"'
    assert values["model_providers.rpent_skim.supports_websockets"] == "true"
    assert values["model_providers.rpent_skim.requires_openai_auth"] == "true"
    assert values["model_providers.rpent_skim.wire_api"] == '"responses"'
    assert planner.effective_system_prompt("instructions") == "instructions"
    assert not any("openai_base_url" in item for item in native.config_overrides)
    with pytest.raises(ValueError, match="no Skim"):
        resolve_policy_options(args, replace(get_robot_spec(), skim_adapter=None))
    for overrides in (
        {"planner": "api"},
        {"policy_mode": "code"},
        {"context_strategy": "reconstructed_history"},
        {"explore": True},
    ):
        with pytest.raises(ValueError, match="skim-config"):
            resolve_policy_options(
                Namespace(**(vars(args) | overrides)), get_robot_spec()
            )
    with pytest.raises(ValueError, match="account mode"):
        build_codex_config(
            mcp_url=None,
            base_url=None,
            api_key="dummy",
            cwd=str(tmp_path),
            account_proxy_url="http://127.0.0.1:1235",
        )


def test_direct_skim_thresholds(tmp_path):
    from rpent.cli.main import _build_argparser

    parser = _build_argparser()
    spec = get_robot_spec()

    def resolve(*options):
        args = parser.parse_args(["--robot", "libero", "--planner", "codex", *options])
        return resolve_policy_options(args, spec).skim

    direct = ["--rho-image", "0.2", "--rho-action", "0.3", "--rho-text", "0.4"]
    path = tmp_path / "skim.json"
    path.write_text('{"rho_image":0.2,"rho_action":0.3,"rho_text":0.4}')
    config = resolve(*direct)
    assert config == resolve("--skim-config", str(path))
    assert resolve("--compaction-strategy", "skim", *direct) == config
    with pytest.raises(ValueError, match="requires"):
        resolve("--compaction-strategy", "skim")
    assert config.rho_memory == 1
    assert resolve(*direct, "--rho-memory", "0.6") == replace(config, rho_memory=0.6)
    assert resolve("--rho-action", "1", "--rho-text", "1", "--rho-image", "1") is None
    with pytest.raises(ValueError, match="--rho-text"):
        resolve(*direct[:-2])
    with pytest.raises(ValueError, match="--rho-image"):
        resolve("--rho-memory", "0.5")
    with pytest.raises(ValueError, match="--skim-config"):
        resolve(*direct, "--skim-config", str(path))
    with pytest.raises(ValueError, match="thresholds"):
        resolve(*direct, "--rho-memory", "0")
    with pytest.raises(ValueError, match="--context-strategy"):
        resolve(*direct, "--context-strategy", "reconstructed_history")
