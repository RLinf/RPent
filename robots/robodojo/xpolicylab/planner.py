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

"""Plan a single official episode with an isolated Codex tool surface."""

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import openai_codex

from rpent.planner.codex import CodexPlanner
from rpent.robots.components.grounding_agent import _isolated_codex_environment, tomllib

RESTRICTIONS = (
    "features.shell_tool=false",
    "features.unified_exec=false",
    "features.view_image=false",
    "features.apps=false",
    "features.plugins=false",
    "features.multi_agent=false",
    "features.multi_agent_v2=false",
    "features.code_mode=false",
    "features.js_repl=false",
    "features.hooks=false",
    "features.goals=false",
    "features.image_generation=false",
    "tools.experimental_request_user_input.enabled=false",
    "features.browser_use=false",
    "features.computer_use=false",
    'web_search="disabled"',
    'mcp_servers.rpent.default_tools_approval_mode="approve"',
)


class EpisodeCodexPlanner(CodexPlanner):
    def __init__(self, *, bridge, **kwargs):
        super().__init__(**kwargs)
        self.bridge = bridge

    async def _solve(self, **kwargs):
        with self.bridge.planner_turn(), tempfile.TemporaryDirectory() as directory:
            self.home = Path(directory) / "home"
            self.home.mkdir()
            work = Path(directory) / "work"
            work.mkdir()
            self._repo_root = str(work)
            for options in (self._thread_options, self._turn_options):
                options.update(cwd=str(work), sandbox=openai_codex.Sandbox.read_only)
            return await super()._solve(**kwargs)

    def _build_config(self, mcp_url, *, trace_root=None):
        from openai_codex.client import CodexClient
        from openai_codex.generated.v2_all import ConfigReadResponse

        config = super()._build_config(mcp_url, trace_root=trace_root)
        env, provider = _isolated_codex_environment(
            config.env, self.home, config.config_overrides
        )
        settings_file = (
            Path(config.env.get("CODEX_HOME", str(Path.home() / ".codex")))
            / "config.toml"
        )
        settings = (
            tomllib.loads(settings_file.read_text()) if settings_file.is_file() else {}
        )
        defaults = tuple(
            f"{key}={json.dumps(settings[key])}"
            for key in ("model", "service_tier")
            if settings.get(key)
        )
        config = replace(
            config,
            env=env,
            config_overrides=defaults
            + provider
            + config.config_overrides
            + RESTRICTIONS,
        )
        with CodexClient(config=config) as client:
            client.initialize()
            effective = client.request(
                "config/read",
                {"cwd": config.cwd, "includeLayers": False},
                response_model=ConfigReadResponse,
            ).config.model_dump()
        servers = {
            name: server
            for name, server in effective.get("mcp_servers", {}).items()
            if server.get("enabled", True)
        }
        if set(servers) != {"rpent"} or servers["rpent"].get("url") != mcp_url:
            raise RuntimeError("Expected only the current RPent MCP server")
        return config


def build_planner(
    backend,
    *,
    bridge,
    output_dir,
    recipe_tag,
    model,
    reasoning_effort,
    timeout_s,
    dashboard_events,
):
    options = {
        "reasoning_effort": reasoning_effort,
        "timeout_s": timeout_s,
        "dashboard_events": dashboard_events,
    }
    if backend == "codex":
        return EpisodeCodexPlanner(
            bridge=bridge,
            output_dir=str(output_dir),
            output_path=output_dir / f"codex_{recipe_tag}.txt",
            model=model,
            **options,
        )
    from rpent.planner.api_loop import ApiAgentLoop
    from rpent.planner.base import build_api_model

    class EpisodeApiPlanner(ApiAgentLoop):
        async def _solve(self, *args, **kwargs):
            with bridge.planner_turn():
                return await super()._solve(*args, **kwargs)

    return EpisodeApiPlanner(model=build_api_model(model), max_tokens=8192, **options)
