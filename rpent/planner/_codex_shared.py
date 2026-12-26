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

"""Shared Codex SDK config builder and usage extraction helpers."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rpent.planner.utils.agent_runtime import agent_environment
from rpent.planner.utils.sdk import get_field

PROVIDER_ID = "rpent_proxy"
PROVIDER_ENV_KEY = "RPENT_CODEX_PROVIDER_KEY"


def _sandbox_modes() -> dict[str, Any]:
    import openai_codex

    # Sandbox applied to model-generated shell commands. ``full-access`` lets the
    # planner reach the same services as its tools; ``read-only`` blocks shell
    # network access, so an evaluation observes only tool-driven robot actions.
    return {
        "read-only": openai_codex.Sandbox.read_only,
        "workspace-write": openai_codex.Sandbox.workspace_write,
        "full-access": openai_codex.Sandbox.full_access,
    }


def _resolve_sandbox(sandbox: str) -> Any:
    modes = _sandbox_modes()
    if sandbox not in modes:
        raise ValueError(f"unsupported sandbox: {sandbox}")
    return modes[sandbox]


def format_disabled_skills_override(paths: Iterable[Path]) -> str | None:
    """Build a ``skills.config=[...]`` TOML override disabling ``SKILL.md`` files."""
    entries = [
        f"{{ path = {json.dumps(str(p), ensure_ascii=False)}, enabled = false }}"
        for p in sorted(set(paths))
    ]
    return f"skills.config=[{', '.join(entries)}]" if entries else None


def build_codex_config(
    *,
    mcp_url: str | None,
    base_url: str | None,
    api_key: str | None,
    cwd: str,
    sandbox: str = "full-access",
    trace_root: Path | None = None,
    account_proxy_url: str | None = None,
) -> Any:
    """Build the Codex child config with optional native rollout tracing.

    Args:
        mcp_url: URL of the in-process RPent MCP server, or ``None`` to attach
            no MCP server at all (used by the connectivity probe).
        base_url: Custom Responses-compatible endpoint, or ``None``.
        api_key: Key exported to the child as ``RPENT_CODEX_PROVIDER_KEY``.
        cwd: Working directory handed to the Codex child process.
        sandbox: Sandbox mode name; restricted modes need the MCP approval
            override to reach RPent tools under ``deny_all``.
        trace_root: Directory where Codex writes native rollout traces. If ``None``,
            the child inherits the parent's ``CODEX_ROLLOUT_TRACE_ROOT`` setting.
        account_proxy_url: Episode-local Responses proxy using Codex account authentication.

    Returns:
        The ``openai_codex.CodexConfig`` to open a session with.
    """
    if account_proxy_url and (base_url or api_key):
        raise ValueError(
            "Skim account mode cannot be combined with CODEX_BASE_URL or CODEX_API_KEY"
        )
    env = agent_environment()
    if api_key:
        env[PROVIDER_ENV_KEY] = api_key
    if trace_root is not None:
        env["CODEX_ROLLOUT_TRACE_ROOT"] = str(trace_root.resolve())
    config_overrides = _codex_mcp_config_overrides(
        mcp_url=mcp_url, base_url=base_url, sandbox=sandbox
    )
    if account_proxy_url:
        config_overrides.extend(
            f"{key}={json.dumps(value)}"
            for key, value in (
                ("model_provider", "rpent_skim"),
                ("model_providers.rpent_skim.name", "RPent Skim"),
                ("model_providers.rpent_skim.base_url", account_proxy_url.rstrip("/")),
                ("model_providers.rpent_skim.wire_api", "responses"),
                ("model_providers.rpent_skim.requires_openai_auth", True),
                ("model_providers.rpent_skim.supports_websockets", True),
            )
        )
    # Project development instructions and skills are excluded from planner context.
    config_overrides.append("project_doc_max_bytes=0")
    skills_override = format_disabled_skills_override(
        path.resolve()
        for path in (Path(cwd) / ".agents" / "skills").glob("*/SKILL.md")
        if path.is_file()
    )
    if skills_override is not None:
        config_overrides.append(skills_override)
    kwargs: dict[str, Any] = {
        "config_overrides": tuple(config_overrides),
        "cwd": cwd,
        "env": env,
        # use True to support (namespace tools,
        # web_search, image_generation).
        "experimental_api": True,
    }
    if codex_bin := os.environ.get("CODEX_BIN"):
        kwargs["codex_bin"] = codex_bin
    import openai_codex

    return openai_codex.CodexConfig(**kwargs)


def _codex_mcp_config_overrides(
    *,
    mcp_url: str | None,
    base_url: str | None,
    sandbox: str = "full-access",
) -> list[str]:
    config: list[tuple[str, Any]] = []
    if mcp_url:
        config.append(("mcp_servers.rpent.url", mcp_url))
        # A restricted sandbox asks for approval before every MCP call, and
        # RPent's policy denies all prompts. The server is the planner's own
        # tool boundary, so approve its tools explicitly. This does not grant
        # shell permissions.
        if sandbox != "full-access":
            config.append(("mcp_servers.rpent.default_tools_approval_mode", "approve"))
    if base_url:
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = normalized + "/v1"
        config.extend(
            [
                ("model_provider", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.name", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.base_url", normalized),
                (f"model_providers.{PROVIDER_ID}.wire_api", "responses"),
                (f"model_providers.{PROVIDER_ID}.env_key", PROVIDER_ENV_KEY),
            ]
        )
    model_context_window = os.environ.get("CODEX_MODEL_CONTEXT_WINDOW", None)
    if model_context_window is not None:
        config.append(("model_context_window", int(model_context_window)))
    auto_compact_token_limit = os.environ.get("CODEX_AUTO_COMPACT_TOKEN_LIMIT", None)
    if auto_compact_token_limit is not None:
        config.append(("model_auto_compact_token_limit", int(auto_compact_token_limit)))
    return [f"{key}={json.dumps(value)}" for key, value in config]


_USAGE_KEYS = (
    ("input_tokens", "inputTokens"),
    ("cached_input_tokens", "cachedInputTokens"),
    ("output_tokens", "outputTokens"),
    ("reasoning_output_tokens", "reasoningOutputTokens"),
)


def _int_any(mapping: Any, *keys: str) -> int:
    for key in keys:
        if (raw := get_field(mapping, key)) is not None:
            with contextlib.suppress(TypeError, ValueError):
                return int(raw)
    return 0


def _extract_usage_tuple(usage: Any) -> tuple[int, int, int, int]:
    """Extract ``(input, cached_input, output, reasoning_output)`` from token usage."""
    if usage is None:
        return (0, 0, 0, 0)
    buckets = [
        b
        for keys in (
            ("total", "total_token_usage", "totalTokenUsage"),
            ("last", "last_token_usage", "lastTokenUsage"),
        )
        if (b := next((v for k in keys if (v := get_field(usage, k))), None))
        is not None
    ] or [usage]
    for bucket in buckets:
        vals = tuple(_int_any(bucket, *pair) for pair in _USAGE_KEYS)
        if any(vals):
            return vals  # type: ignore[return-value]
    return (0, 0, 0, 0)
