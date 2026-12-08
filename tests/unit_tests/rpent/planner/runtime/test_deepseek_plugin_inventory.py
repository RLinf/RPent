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

"""Pin the complete native SDK profile inventory without booting a model."""

import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

from rpent.planner.deepseek_config import _DISABLED_RUNTIME_PLUGINS, build_runtime_patch


def _pinned_inventory():
    return json.loads((Path(__file__).parent / "fixtures/sdk_plugins.json").read_text())


def test_pinned_sdk_profile_plugin_inventory(tmp_path):
    runtime = pytest.importorskip("deepseek_harness_runtime")
    assert version("deepseek-harness-sdk") == "0.2.1rc2"
    assert version("deepseek-harness-runtime-bin") == "0.2.1rc2"
    result = subprocess.run(
        [
            *runtime.resolve_bundled_launch_args(),
            "--profile",
            "sdk",
            "--dump-default-config",
        ],
        env={
            **os.environ,
            "DSH_HOME": str(tmp_path / "home"),
            "DSH_PRIMARY_RUNTIME": "",
            "DSH_TELEMETRY_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    # BaseLoader keeps native !!js conditions as inert strings for review.
    entries = yaml.load(result.stdout, Loader=yaml.BaseLoader)
    actual = [
        {key: row.get(key, "false") for key in ("id", "name", "disabled")}
        for row in entries
    ]
    assert actual == _pinned_inventory(), (
        "Review every SDK profile plugin before updating the runtime pin"
    )


def test_runtime_patch_disables_plugins_in_the_pinned_profile(tmp_path):
    url = "http://127.0.0.1/mcp"
    bridge = {"toolNames": ["mcp__rpent__observe"]}
    patch = build_runtime_patch(
        mcp_url=url,
        attachment_home=tmp_path,
        tool_timeout_ms=1000,
        bridge_config=bridge,
    )
    defaults = {row["id"] for row in _pinned_inventory()}
    overrides = {row["id"]: row for row in patch if "id" in row}
    assert overrides.keys() <= defaults
    disabled = {name for name, row in overrides.items() if row.get("disabled") is True}
    assert disabled == set(_DISABLED_RUNTIME_PLUGINS)
    assert {"tool-bash", "tool-fs", "tool-subagent"} <= disabled
    assert overrides["agent-loop"]["config"]["maxParallelToolCalls"] == 1
    inserts = {item["id"]: item for row in patch for item in row.get("insert", [])}
    assert inserts["mcp-rpent"]["config"]["url"] == url
    assert inserts["rpent-bridge"]["config"] == bridge
