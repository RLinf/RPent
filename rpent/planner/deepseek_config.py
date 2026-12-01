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

"""Validate Harness configuration locally before allocating robot resources."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

SDK_VERSION = "0.2.1rc2"


_DISABLED_RUNTIME_PLUGINS = (
    "tool-plugin-manager",
    "plugin-manager",
    "hmr",
    "tool-working-directory",
    "tool-bash",
    "tool-pwsh",
    "tool-jobs",
    "tool-fs",
    "tool-fs-search",
    "agent-instructions",
    "skill",
    "skill-filesystem",
    "tool-skill",
    "skill-office",
    "workspace-dependencies",
    "goal",
    "goal-round-driver",
    "command-goal",
    "plan-mode",
    "subagent",
    "subagent-spawn-in-process",
    "subagent-fork-in-process",
    "tool-subagent-control",
    "tool-subagent-list-agents",
    "tool-subagent",
    "tool-subagent-fork",
    "ptc-runtime",
    "workflow-ptc",
    "tool-workflow",
    "tool-todo",
    "tool-goal",
    "tool-web",
    "mcp-resources",
    "session-telemetry-otel",
    "session-title-llm",
)


def build_runtime_patch(
    *,
    mcp_url: str,
    attachment_home: Path,
    tool_timeout_ms: int,
    bridge_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build the pinned SDK overlay for a single robot session.

    Args:
        mcp_url: Address returned by the session's ToolBoundary MCP server.
        attachment_home: Local directory for the runtime's image attachments.
        tool_timeout_ms: Time the MCP client may wait for an individual call.
        bridge_config: Session tool names, prompt, budget, expected model
            selection, and paths for the native tool log and runtime status.
    """
    return [
        *({"id": name, "disabled": True} for name in _DISABLED_RUNTIME_PLUGINS),
        {"id": "tools", "config": {"mode": "native"}},
        {"id": "agent-loop", "config": {"agents": [], "maxParallelToolCalls": 1}},
        {"id": "llm-pi-ai", "config": {"providers": {"openai-codex": {}}}},
        {"id": "attachment-local", "config": {"dshHome": str(attachment_home)}},
        {
            "id": "sdk-jsonrpc-server",
            "inject": ["sdkAppStartup", "loader", "rpentBridgeReady"],
        },
        {
            "insert": [
                {
                    "id": "mcp-rpent",
                    "name": "@deepseek-ai/dsh-mcp-client",
                    "config": {
                        "serverName": "rpent",
                        "transport": "streamable-http",
                        "url": mcp_url,
                        "toolCallTimeoutMs": tool_timeout_ms,
                        "failOnStartupError": True,
                        "reconnect": {"enabled": False},
                    },
                },
                {
                    "id": "rpent-bridge",
                    "name": str(Path(__file__).with_name("deepseek_bridge.mjs")),
                    "config": bridge_config,
                },
            ]
        },
    ]


def resolve_dsh_home(value: str | Path | None) -> Path:
    """Resolve the explicit runtime home without importing credentials."""
    selected = value or os.environ.get("DSH_HOME")
    if not selected or not str(selected).strip():
        raise ValueError("deepseek_harness requires --dsh-home or DSH_HOME")
    return Path(selected).expanduser().resolve()


def require_dsh_versions() -> None:
    """Require the supported SDK and bundled runtime before launching dsh."""
    try:
        installed = {
            package: version(package)
            for package in ("deepseek-harness-sdk", "deepseek-harness-runtime-bin")
        }
    except PackageNotFoundError as exc:
        raise RuntimeError(f"Install infra-dsh to use DeepSeek Harness: {exc}") from exc
    if set(installed.values()) != {SDK_VERSION}:
        found = ", ".join(f"{package}=={value}" for package, value in installed.items())
        raise RuntimeError(
            f"DeepSeek Harness requires SDK/runtime {SDK_VERSION}, found {found}"
        )


def redact_diagnostics(text: str) -> str:
    """Remove credential values from bounded runtime diagnostics."""
    from rpent.planner.check import redact_secrets

    text = redact_secrets(text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1<redacted>", text)
    return re.sub(
        r"(?i)((?:(?:access|refresh|id)[_-]?token|api[_-]?key)(?:\\?[\"'])?\s*[:=]\s*(?:\\?[\"'])?)[^\\\s,\"'}]+",
        r"\1<redacted>",
        text,
    )


def _preflight_process_state(client: Any) -> tuple[str, int | None]:
    process = getattr(client, "_proc", None)
    poll = getattr(process, "poll", None)
    if not callable(poll):
        return "process state unavailable", None
    try:
        code = poll()
    except Exception:
        return "process state unavailable", None
    if code is None:
        return "running", None
    if type(code) is int:
        return f"exit code: {code}", code
    return "process state unavailable", None


def _preflight_diagnostics(client: Any, state: str) -> str:
    accessor = getattr(client, "_runtime_diagnostics", None)
    if not callable(accessor):
        details = "stderr diagnostics unavailable"
    else:
        try:
            details = redact_diagnostics(str(accessor()))[-8192:]
        except Exception:
            details = "stderr diagnostics unavailable"
        if not details:
            details = "stderr tail is empty"
    return f"runtime {state}\n{details}"


def preflight_configuration(
    *,
    dsh_home: str | Path | None,
    model: str,
    reasoning_effort: str,
    provider: str = "openai-codex",
    require_images: bool = True,
    timeout_s: float = 15,
) -> dict[str, Any]:
    """Check local model capabilities and credential presence without inference.

    The runtime lists credential record metadata; neither token values nor
    grants cross this interface. Presence does not establish server acceptance,
    subscription entitlement, remaining quota, or whether refresh will succeed.
    A separate inference request is required to establish connectivity.

    Args:
        dsh_home: Explicit runtime/credential home, falling back to DSH_HOME.
        model: Exact model identifier in the pinned runtime catalog.
        reasoning_effort: Requested reasoning level, checked against the model.
        provider: Supported runtime provider; currently openai-codex.
        require_images: Require image input support for robot observations.
        timeout_s: Bound on runtime startup and metadata inspection.

    Returns:
        Public model capabilities and credential presence, without secrets.

    Raises:
        ValueError: If configuration or model capabilities are unsupported.
        RuntimeError: If dependencies, credentials, or runtime inspection fail.
        TimeoutError: If the runtime does not report before the deadline.
    """
    if provider != "openai-codex":
        raise ValueError("deepseek_harness currently requires openai-codex")
    if not model or not model.strip() or not reasoning_effort:
        raise ValueError("deepseek_harness requires model and reasoning effort")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("preflight timeout must be finite and positive")
    home = resolve_dsh_home(dsh_home)
    require_dsh_versions()

    from deepseek_harness import HarnessClient, HarnessConfig

    with tempfile.TemporaryDirectory(prefix="rpent-dsh-preflight-") as temporary:
        work = Path(temporary)
        result_path = work / "result.json"
        patch = work / "preflight.patch.json"
        patch.write_text(
            json.dumps(
                [
                    {"id": "agent-loop", "config": {"agents": []}},
                    {"id": "session-telemetry-otel", "disabled": True},
                    {"id": "llm-pi-ai", "config": {"providers": {provider: {}}}},
                    {
                        "insert": [
                            {
                                "id": "rpent-preflight",
                                "name": str(
                                    Path(__file__).with_name("deepseek_preflight.mjs")
                                ),
                                "config": {
                                    "provider": provider,
                                    "model": model,
                                    "reasoningEffort": reasoning_effort,
                                    "requireImages": require_images,
                                    "resultPath": str(result_path),
                                },
                            }
                        ]
                    },
                ]
            )
        )
        client = HarnessClient(
            HarnessConfig(
                profile="sdk",
                dsh_home=str(home),
                cwd=str(work),
                patches=(str(patch),),
                env={"DSH_TELEMETRY_DISABLED": "1", "DSH_PRIMARY_RUNTIME": ""},
                shutdown_timeout_seconds=1,
            )
        )
        deadline = time.monotonic() + timeout_s
        try:
            client.start()
            # No initialize, session/prompt, or prepareCall: this only starts
            # the metadata plugin, so it cannot infer, refresh, or execute tools.
            while not result_path.is_file():
                state, exit_code = _preflight_process_state(client)
                if exit_code is not None:
                    if result_path.is_file():
                        break
                    raise RuntimeError(
                        "DeepSeek Harness runtime exited before preflight report: "
                        + _preflight_diagnostics(client, state)
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "DeepSeek Harness configuration preflight timed out: "
                        + _preflight_diagnostics(client, state)
                    )
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            try:
                result = json.loads(result_path.read_text())
            except (OSError, ValueError) as exc:
                raise RuntimeError("Invalid Harness preflight response") from exc
        finally:
            client.close()

    if not isinstance(result, dict):
        raise RuntimeError("Invalid Harness preflight response")
    if result.get("status") == "missing_credential":
        raise RuntimeError(
            "No ChatGPT grant is configured; run rpent-dsh-login with the same --dsh-home"
        )
    if result.get("status") == "unsupported_capability":
        raise ValueError(
            "Selected model does not support the requested reasoning or image input"
        )
    if result.get("status") == "inspection_failed":
        phase = result.get("phase")
        if phase == "catalog":
            raise RuntimeError("Harness could not inspect the model catalog")
        if phase == "credentials":
            raise RuntimeError("Harness could not inspect credential metadata")
    if result.get("status") != "ready":
        raise RuntimeError(
            "Harness could not inspect the selected model or credential metadata"
        )
    if result.get("provider") != provider or result.get("model") != model:
        raise RuntimeError("Harness preflight returned a different model selection")
    return {
        **{
            key: result[key]
            for key in (
                "status",
                "provider",
                "model",
                "reasoning_effort",
                "reasoning_efforts",
                "input_modalities",
                "credential_configured",
                "credential_kind",
            )
            if key in result
        },
        "dsh_home": str(home),
    }
