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

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from rpent.planner import check as check_mod
from rpent.planner._codex_shared import PROVIDER_ID
from rpent.planner.check import (
    CHECK_STATUSES,
    CLI_LOGIN_TIMEOUT_S,
    DEFAULT_TIMEOUT_S,
    PROBE_PROMPT,
    STATUS_AUTH_FAILED,
    STATUS_INVALID_MODEL,
    STATUS_MISSING_API_KEY,
    STATUS_MISSING_CONFIG,
    STATUS_NETWORK_ERROR,
    STATUS_OK,
    STATUS_PROVIDER_ERROR,
    STATUS_SDK_ERROR,
    STATUS_UNSUPPORTED_PROVIDER,
    LlmCheckRequest,
    check_llm,
)

SENTINEL_KEY = "sk-sentinel-must-never-be-echoed"


@pytest.fixture(autouse=True)
def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real credentials out of every test."""
    for name in (
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "ANTHROPIC_BASE_URL",
        "GEMINI_BASE_URL",
        "OPENAI_BASE_URL",
        "CODEX_BASE_URL",
        "CODEX_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_cli_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Keep the developer's real CLI login out of the no-credential path.

    ``_has_cli_login`` reads machine-local files and config, so isolate those
    sources while still exercising the real lookup in tests.
    """
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


def _reply_model(text: str = "ok") -> FunctionModel:
    """Return a model that answers the probe with ``text``."""

    def respond(messages: Any, info: Any) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(respond)


def _raising_model(exc: Exception) -> FunctionModel:
    """Return a model whose request raises ``exc``."""

    def respond(messages: Any, info: Any) -> ModelResponse:
        raise exc

    return FunctionModel(respond)


def _patch_model(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    """Make build_api_model return ``model`` without touching a provider."""
    monkeypatch.setattr(
        "rpent.planner.base.build_api_model",
        lambda model_id, base_url=None: model,
    )


# ---------------------------------------------------------------------------
# Contract surface
# ---------------------------------------------------------------------------


def test_every_status_is_declared_in_the_public_tuple() -> None:
    assert set(CHECK_STATUSES) == {
        STATUS_OK,
        STATUS_MISSING_CONFIG,
        STATUS_UNSUPPORTED_PROVIDER,
        STATUS_MISSING_API_KEY,
        STATUS_AUTH_FAILED,
        STATUS_INVALID_MODEL,
        STATUS_NETWORK_ERROR,
        STATUS_PROVIDER_ERROR,
        STATUS_SDK_ERROR,
    }


def test_diagnostic_timeouts_never_inherit_the_run_default() -> None:
    assert DEFAULT_TIMEOUT_S == {
        "api": 30,
        "claude_code": 90,
        "codex": 90,
        "gemini_cli": 90,
        "opencode": 90,
    }
    for planner, expected in DEFAULT_TIMEOUT_S.items():
        assert LlmCheckRequest(planner=planner).resolved_timeout_s() == expected
    assert LlmCheckRequest(planner="api", timeout_s=5).resolved_timeout_s() == 5


def test_unknown_planner_is_rejected_without_touching_a_backend() -> None:
    result = check_llm(LlmCheckRequest(planner="telepathy", model="x:y"))

    assert result.ok is False
    assert result.status == STATUS_MISSING_CONFIG
    assert "telepathy" in result.detail


def test_check_refuses_to_run_inside_an_active_event_loop() -> None:
    async def call_from_loop() -> Any:
        return check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    result = asyncio.run(call_from_loop())

    assert result.ok is False
    assert result.status == STATUS_SDK_ERROR
    assert "event loop" in result.detail


def test_check_never_raises_even_when_the_backend_explodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(request: Any) -> Any:
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(check_mod, "_check_api", boom)
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is False
    assert result.status == STATUS_SDK_ERROR
    assert "backend exploded" in result.detail


# ---------------------------------------------------------------------------
# api planner: configuration failures, detected before any request
# ---------------------------------------------------------------------------


def test_api_without_a_model_reports_missing_config() -> None:
    result = check_llm(LlmCheckRequest(planner="api"))

    assert result.status == STATUS_MISSING_CONFIG
    assert "provider prefix" in result.detail


def test_api_model_without_a_provider_prefix_reports_missing_config() -> None:
    result = check_llm(LlmCheckRequest(planner="api", model="gpt-5.5"))

    assert result.status == STATUS_MISSING_CONFIG
    assert "gpt-5.5" in result.detail


def test_api_unknown_provider_prefix_reports_unsupported_provider() -> None:
    result = check_llm(LlmCheckRequest(planner="api", model="nosuchprovider:m"))

    assert result.status == STATUS_UNSUPPORTED_PROVIDER
    assert result.ok is False


@pytest.mark.parametrize(
    ("model", "env_var"),
    [
        ("anthropic:claude-opus-4-8", "ANTHROPIC_API_KEY"),
        ("google:test-model", "GEMINI_API_KEY"),
        ("openai:gpt-5.5", "OPENAI_API_KEY"),
        ("openai-chat:glm-5.2", "OPENAI_API_KEY"),
    ],
)
def test_api_missing_key_names_the_variable_for_each_documented_provider(
    model: str, env_var: str
) -> None:
    result = check_llm(LlmCheckRequest(planner="api", model=model))

    assert result.status == STATUS_MISSING_API_KEY
    assert result.credential_env == env_var
    assert result.credential_present is False
    assert env_var in result.detail


def test_api_empty_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == STATUS_MISSING_API_KEY


@pytest.mark.parametrize(
    ("google_key", "gemini_key", "expected_env"),
    [
        (None, SENTINEL_KEY, "GEMINI_API_KEY"),
        (SENTINEL_KEY, None, "GOOGLE_API_KEY"),
        (SENTINEL_KEY, "fallback-key", "GOOGLE_API_KEY"),
        ("", SENTINEL_KEY, "GEMINI_API_KEY"),
    ],
)
def test_api_google_credentials_match_sdk_precedence(
    monkeypatch: pytest.MonkeyPatch,
    google_key: str | None,
    gemini_key: str | None,
    expected_env: str,
) -> None:
    async def reply(agent_cls, settings_cls, model) -> str:
        assert model.client._api_client.api_key == SENTINEL_KEY
        await model.client.aio.aclose()
        model.client.close()
        return "ok"

    for name, value in (("GOOGLE_API_KEY", google_key), ("GEMINI_API_KEY", gemini_key)):
        if value is not None:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(check_mod, "_run_api_probe", reply)

    result = check_llm(LlmCheckRequest(planner="api", model="google:gemini"))

    assert result.status == STATUS_OK
    assert result.credential_env == expected_env
    assert result.credential_present is True
    assert result.base_url_env == "GEMINI_BASE_URL"


# ---------------------------------------------------------------------------
# api planner: request outcomes
# ---------------------------------------------------------------------------


def test_api_success_reports_reply_and_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(monkeypatch, _reply_model("ok"))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is True
    assert result.status == STATUS_OK
    assert result.reply == "ok"
    assert result.latency_s is not None and result.latency_s >= 0
    assert result.credential_present is True


def test_api_empty_reply_is_a_provider_error_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(monkeypatch, _reply_model("   "))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.ok is False
    assert result.status == STATUS_PROVIDER_ERROR


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (400, STATUS_INVALID_MODEL),
        (401, STATUS_AUTH_FAILED),
        (403, STATUS_AUTH_FAILED),
        (404, STATUS_PROVIDER_ERROR),
        (429, STATUS_PROVIDER_ERROR),
        (500, STATUS_PROVIDER_ERROR),
        (503, STATUS_PROVIDER_ERROR),
    ],
)
def test_api_http_errors_split_auth_from_provider_failures(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(
        monkeypatch,
        _raising_model(
            ModelHTTPError(status_code=status_code, model_name="m", body="denied")
        ),
    )

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == expected
    assert "denied" in result.detail


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("connection refused"),
        httpx.ConnectTimeout("connect timed out"),
        httpx.ReadTimeout("read timed out"),
        httpx.ProxyError("proxy refused"),
    ],
)
def test_api_transport_failures_report_network_error(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(monkeypatch, _raising_model(exc))

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == STATUS_NETWORK_ERROR


def test_api_timeout_reports_network_error_and_names_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)

    async def never_finishes(*args: Any, **kwargs: Any) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    _patch_model(monkeypatch, _reply_model("ok"))
    monkeypatch.setattr(check_mod, "_run_api_probe", never_finishes)

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m", timeout_s=1))

    assert result.status == STATUS_NETWORK_ERROR
    assert "1s" in result.detail


def test_api_user_error_during_resolution_is_classified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)

    def raise_user_error(model_id: str, base_url: str | None = None) -> Any:
        raise UserError("Unknown model: anthropic:m")

    monkeypatch.setattr("rpent.planner.base.build_api_model", raise_user_error)
    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == STATUS_UNSUPPORTED_PROVIDER


@pytest.mark.parametrize(
    ("provider", "key_env"),
    [("anthropic", "ANTHROPIC_API_KEY"), ("google", "GEMINI_API_KEY")],
)
def test_api_base_url_override_is_forwarded_and_reported(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    key_env: str,
) -> None:
    monkeypatch.setenv(key_env, SENTINEL_KEY)
    seen: dict[str, Any] = {}

    def capture(model_id: str, base_url: str | None = None) -> Any:
        seen["model"] = model_id
        seen["base_url"] = base_url
        return _reply_model("ok")

    monkeypatch.setattr("rpent.planner.base.build_api_model", capture)
    result = check_llm(
        LlmCheckRequest(
            planner="api", model=f"{provider}:m", base_url="https://gateway.example"
        )
    )

    assert seen == {"model": f"{provider}:m", "base_url": "https://gateway.example"}
    assert result.base_url == "https://gateway.example"
    assert result.ok is True


# ---------------------------------------------------------------------------
# Secret hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario",
    ["success", "auth_failed", "network_error"],
)
def test_the_api_key_value_never_reaches_the_result(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    models = {
        "success": _reply_model("ok"),
        "auth_failed": _raising_model(
            ModelHTTPError(status_code=401, model_name="m", body="bad key")
        ),
        "network_error": _raising_model(httpx.ConnectError("refused")),
    }
    _patch_model(monkeypatch, models[scenario])

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert SENTINEL_KEY not in repr(result)
    assert SENTINEL_KEY not in str(result.as_dict())
    assert result.credential_env == "ANTHROPIC_API_KEY"


def test_a_provider_error_body_echoing_the_key_is_not_carried_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(
        monkeypatch,
        _raising_model(
            ModelHTTPError(
                status_code=401,
                model_name="m",
                body=f"invalid key: {SENTINEL_KEY}",
            )
        ),
    )

    result = check_llm(LlmCheckRequest(planner="api", model="anthropic:m"))

    assert result.status == STATUS_AUTH_FAILED
    assert SENTINEL_KEY not in result.detail
    assert SENTINEL_KEY not in str(result.as_dict())


@pytest.mark.parametrize("key_env", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_google_key_value_is_redacted(monkeypatch: pytest.MonkeyPatch, key_env) -> None:
    from rpent.planner.gemini_cli import GeminiCliPlanner

    monkeypatch.setenv(key_env, SENTINEL_KEY)
    _patch_model(
        monkeypatch,
        _raising_model(
            ModelHTTPError(status_code=401, model_name="m", body=SENTINEL_KEY)
        ),
    )
    result = check_llm(LlmCheckRequest(planner="api", model="google:m"))

    assert result.status == STATUS_AUTH_FAILED
    assert SENTINEL_KEY not in str(result.as_dict())
    assert check_mod.redact_secrets(SENTINEL_KEY) == f"<{key_env}>"
    assert GeminiCliPlanner._load_secret_redactor()(SENTINEL_KEY) == f"<{key_env}>"


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def test_as_dict_exposes_the_full_documented_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)
    _patch_model(monkeypatch, _reply_model("ok"))

    payload = check_llm(LlmCheckRequest(planner="api", model="anthropic:m")).as_dict()

    assert set(payload) == {
        "ok",
        "status",
        "planner",
        "model",
        "credential_env",
        "credential_present",
        "base_url",
        "base_url_env",
        "detail",
        "reply",
        "latency_s",
    }


# ---------------------------------------------------------------------------
# SDK backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_sdk_backends_report_sdk_error_when_the_package_is_absent(
    monkeypatch: pytest.MonkeyPatch, planner: str
) -> None:
    import builtins

    blocked = {"claude_agent_sdk", "rpent.planner.codex"}
    real_import = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in blocked:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    result = check_llm(LlmCheckRequest(planner=planner, model="m"))

    assert result.ok is False
    assert result.status == STATUS_SDK_ERROR


def test_claude_code_defaults_to_sonnet_and_reports_its_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CLI login carries the probe even with the env var unset."""
    monkeypatch.setattr(
        check_mod, "_has_cli_login", lambda planner, *, base_url=None: True
    )
    # Patched at the SDK boundary, so the probe's own parsing stays under test.
    import claude_agent_sdk
    from claude_agent_sdk import TextBlock

    seen: dict[str, Any] = {}

    async def fake_query(*, prompt: str, options: Any):
        seen["model"] = options.model
        yield _assistant([TextBlock(text="ok")])
        yield _result_message(result="ok")

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)
    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert seen["model"] == "sonnet"
    assert result.ok is True
    assert result.reply == "ok"
    assert result.credential_env == "ANTHROPIC_API_KEY"
    assert result.credential_present is False


def test_codex_probe_runs_without_an_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_config(base_url: str | None = None) -> Any:
        seen["base_url"] = base_url
        return object()

    def fake_probe(
        config: Any, *, prompt: str, model: str | None, timeout_s: int
    ) -> str:
        seen["prompt"] = prompt
        seen["model"] = model
        seen["timeout_s"] = timeout_s
        return "ok"

    # A credential is present, so the probe gets the full default budget.
    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)
    monkeypatch.setattr("rpent.planner.codex.build_probe_config", fake_config)
    monkeypatch.setattr("rpent.planner.codex.run_probe_turn", fake_probe)
    result = check_llm(LlmCheckRequest(planner="codex", model="gpt-5.5"))

    assert result.ok is True
    assert seen["model"] == "gpt-5.5"
    assert seen["timeout_s"] == DEFAULT_TIMEOUT_S["codex"]
    assert seen["prompt"] == PROBE_PROMPT
    assert result.credential_env == "CODEX_API_KEY"


def test_codex_check_prefers_request_base_url_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_config(base_url: str | None = None) -> Any:
        seen["base_url"] = base_url
        return object()

    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("CODEX_BASE_URL", "https://env.example")
    monkeypatch.setattr("rpent.planner.codex.build_probe_config", fake_config)
    monkeypatch.setattr(
        "rpent.planner.codex.run_probe_turn",
        lambda config, *, prompt, model, timeout_s: "ok",
    )

    result = check_mod._check_codex(
        LlmCheckRequest(planner="codex", base_url="https://custom.example")
    )

    assert result.ok is True
    assert seen["base_url"] == "https://custom.example"
    assert result.base_url == "https://custom.example"


def test_codex_check_falls_back_to_env_when_request_base_url_is_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_config(base_url: str | None = None) -> Any:
        seen["base_url"] = base_url
        return object()

    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("CODEX_BASE_URL", "https://env.example")
    monkeypatch.setattr("rpent.planner.codex.build_probe_config", fake_config)
    monkeypatch.setattr(
        "rpent.planner.codex.run_probe_turn",
        lambda config, *, prompt, model, timeout_s: "ok",
    )

    result = check_mod._check_codex(LlmCheckRequest(planner="codex", base_url="   "))

    assert result.ok is True
    assert seen["base_url"] == "https://env.example"
    assert result.base_url == "https://env.example"


def test_codex_check_ignores_blank_env_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whitespace-only ``CODEX_BASE_URL`` is not an endpoint override.

    The planner reads blank as unset, so a probe that kept the raw value would
    point at ``"   /v1"`` and report a failure for a run that works. The probe
    config is built for real here: stubbing it would hide the endpoint the
    probe actually targets.
    """
    seen: dict[str, Any] = {}

    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("CODEX_BASE_URL", "   ")

    def fake_probe(config: Any, **kwargs: Any) -> str:
        seen["config"] = config
        return "ok"

    monkeypatch.setattr("rpent.planner.codex.run_probe_turn", fake_probe)
    result = check_mod._check_codex(LlmCheckRequest(planner="codex"))

    assert result.ok is True
    assert result.base_url is None
    assert not any(
        entry.startswith(f"model_providers.{PROVIDER_ID}.")
        for entry in seen["config"].config_overrides
    )


def test_codex_probe_failure_is_classified_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)

    def failing_probe(config: Any, **kwargs: Any) -> str:
        raise RuntimeError("HTTP 401 Unauthorized")

    monkeypatch.setattr(
        "rpent.planner.codex.build_probe_config", lambda base_url=None: object()
    )
    monkeypatch.setattr("rpent.planner.codex.run_probe_turn", failing_probe)
    result = check_llm(LlmCheckRequest(planner="codex"))

    assert result.ok is False
    assert result.status == STATUS_AUTH_FAILED


def test_codex_probe_timeout_reports_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timing_out_probe(config: Any, **kwargs: Any) -> str:
        raise TimeoutError("the Codex SDK did not finish within 90s.")

    monkeypatch.setenv("CODEX_API_KEY", SENTINEL_KEY)
    monkeypatch.setattr(
        "rpent.planner.codex.build_probe_config", lambda base_url=None: object()
    )
    monkeypatch.setattr("rpent.planner.codex.run_probe_turn", timing_out_probe)
    result = check_llm(LlmCheckRequest(planner="codex"))

    assert result.status == STATUS_NETWORK_ERROR


@pytest.mark.parametrize("key_present", [False, True])
@pytest.mark.parametrize("timeout_s", [None, 120])
@pytest.mark.parametrize("backend", ["gemini_cli", "opencode"])
def test_acp_probe_uses_harness_configuration_and_exact_optional_model(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    key_present: bool,
    timeout_s: int | None,
    backend: str,
) -> None:
    import rpent.planner.gemini_cli as gemini_cli
    from rpent.planner.opencode import OpenCodePlanner

    caplog.set_level("INFO", logger=check_mod.logger.name)
    monkeypatch.setattr(check_mod.logger, "handlers", [caplog.handler])
    seen: dict[str, Any] = {}
    if key_present:
        monkeypatch.setenv("GEMINI_API_KEY", SENTINEL_KEY)

    def fake_probe(self, prompt: str) -> str:
        seen.update(prompt=prompt, model=self._model, timeout_s=self._timeout_s)
        return "ok"

    planner_class = (
        gemini_cli.GeminiCliPlanner if backend == "gemini_cli" else OpenCodePlanner
    )
    monkeypatch.setattr(planner_class, "probe", fake_probe)
    result = check_llm(
        LlmCheckRequest(
            planner=backend, model="provider/exact-model", timeout_s=timeout_s
        )
    )

    assert result.ok is True
    assert result.reply == "ok"
    assert f"probe budget: {seen['timeout_s']}s" in caplog.text
    assert result.credential_env is None
    assert result.credential_present is None
    assert result.base_url_env is None
    assert result.base_url is None
    assert seen == {
        "prompt": PROBE_PROMPT,
        "model": "provider/exact-model",
        "timeout_s": timeout_s
        or (
            CLI_LOGIN_TIMEOUT_S
            if backend == "gemini_cli" and not key_present
            else DEFAULT_TIMEOUT_S[backend]
        ),
    }


@pytest.mark.parametrize(
    ("message", "status"),
    [
        ("TypeError: fetch failed sending request", STATUS_NETWORK_ERROR),
        ("Login failed", STATUS_AUTH_FAILED),
        ("API key rejected", STATUS_AUTH_FAILED),
        (None, STATUS_MISSING_API_KEY),
    ],
)
def test_gemini_cli_probe_classifies_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
    message: str | None,
    status: str,
) -> None:
    from acp import RequestError

    import rpent.planner.gemini_cli as gemini_cli

    def fail(self, prompt: str) -> str:
        if message is None:
            raise RequestError.auth_required()
        raise RuntimeError(message)

    monkeypatch.setattr(gemini_cli.GeminiCliPlanner, "probe", fail)

    result = check_llm(LlmCheckRequest(planner="gemini_cli"))

    assert result.status == status


# ---------------------------------------------------------------------------
# SDK backends: the no-credential budget
#
# These backends accept an interactive CLI login instead of an env var, so a
# missing variable can never skip the probe outright. It only shortens the
# budget and renames the timeout, so a user with no key waits seconds, not a
# minute and a half, and receives a useful configuration error.
# ---------------------------------------------------------------------------


def test_a_login_file_is_detected_as_a_credential(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    login = tmp_path / "auth.json"
    login.write_text("{}")
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {"codex": (str(login),)})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})

    assert check_mod._has_cli_login("codex") is True
    assert check_mod._has_cli_login("claude_code") is False


def test_the_macos_keychain_counts_as_a_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS stores the Claude credential outside the filesystem.

    Without this lookup a logged-in Mac user with no env var would be put on
    the no-credential path and a slow reply misreported as a missing key.
    """
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(
        check_mod,
        "_KEYCHAIN_SERVICES",
        {"claude_code": "Claude Code-credentials"},
    )
    monkeypatch.setattr(check_mod.sys, "platform", "darwin")
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        seen["cmd"] = cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(check_mod.subprocess, "run", fake_run)

    assert check_mod._has_cli_login("claude_code") is True
    # Existence only: -w would read the secret and prompt for the Keychain.
    assert "-w" not in seen["cmd"]


def test_the_keychain_is_not_consulted_off_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(
        check_mod,
        "_KEYCHAIN_SERVICES",
        {"claude_code": "Claude Code-credentials"},
    )
    monkeypatch.setattr(check_mod.sys, "platform", "linux")

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the keychain must not be consulted off macOS")

    monkeypatch.setattr(check_mod.subprocess, "run", explode)

    assert check_mod._has_cli_login("claude_code") is False


def test_a_broken_keychain_lookup_is_not_a_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(
        check_mod,
        "_KEYCHAIN_SERVICES",
        {"claude_code": "Claude Code-credentials"},
    )
    monkeypatch.setattr(check_mod.sys, "platform", "darwin")

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise OSError("security binary is missing")

    monkeypatch.setattr(check_mod.subprocess, "run", explode)

    assert check_mod._has_cli_login("claude_code") is False


GATEWAY_CONFIG = """
model_provider = "gateway"

[model_providers.gateway]
base_url = "https://gateway.invalid/v1"
wire_api = "responses"
http_headers = { "X-Api-Key" = "from-config" }
"""


@pytest.mark.parametrize(
    ("config", "base_url", "expected"),
    [
        (GATEWAY_CONFIG, None, True),
        # RPent's CODEX_BASE_URL provider replaces the configured one.
        (GATEWAY_CONFIG, "https://other.invalid", False),
        (GATEWAY_CONFIG + "requires_openai_auth = true\n", None, False),
        ('model = "gpt-5.5"\n', None, False),
        ("not = [valid toml", None, False),
        (None, None, False),
    ],
)
def test_a_codex_config_provider_without_openai_login_counts_as_a_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    config: str | None,
    base_url: str | None,
    expected: bool,
) -> None:
    """Header-authenticated gateways keep their credential in config.toml."""
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    if base_url is None:
        monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("CODEX_BASE_URL", base_url)
    if config is not None:
        (tmp_path / "config.toml").write_text(config)

    assert check_mod._has_cli_login("codex") is expected
    assert check_mod._has_cli_login("claude_code") is False


def test_codex_explicit_base_url_disables_provider_login_skip_and_blank_preserves_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Explicit request.base_url disables requires_openai_auth = false skip; blank keeps it."""
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        GATEWAY_CONFIG + "requires_openai_auth = false\n"
    )

    assert check_mod._has_cli_login("codex", base_url="https://other.invalid") is False
    assert check_mod._has_cli_login("codex", base_url="   ") is True

    seen: list[str | None] = []

    def fake_config(base_url: str | None = None) -> Any:
        seen.append(base_url)
        return object()

    monkeypatch.setattr("rpent.planner.codex.build_probe_config", fake_config)
    monkeypatch.setattr(
        "rpent.planner.codex.run_probe_turn",
        lambda config, *, prompt, model, timeout_s: "ok",
    )

    explicit = check_llm(
        LlmCheckRequest(planner="codex", base_url="https://other.invalid")
    )
    assert explicit.status == STATUS_MISSING_API_KEY
    assert "custom endpoint" in explicit.detail
    assert seen == []

    blank = check_llm(LlmCheckRequest(planner="codex", base_url="   "))
    assert blank.ok is True
    assert seen == [None]


def test_codex_base_url_ignores_cached_login_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """An explicit endpoint needs CODEX_API_KEY even when a CLI login exists."""
    auth = tmp_path / "auth.json"
    auth.write_text("{}")
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {"codex": (str(auth),)})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))

    assert (
        check_mod._has_cli_login("codex", base_url="https://gateway.invalid") is False
    )
    assert check_mod._has_cli_login("codex") is True
    assert check_mod._has_cli_login("codex", base_url="   ") is True

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no request may be sent without a key")

    monkeypatch.setattr("rpent.planner.codex.build_probe_config", explode)
    result = check_llm(
        LlmCheckRequest(planner="codex", base_url="https://gateway.invalid")
    )
    assert result.status == STATUS_MISSING_API_KEY


def test_codex_env_base_url_requires_api_key_even_with_cached_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """CODEX_BASE_URL alone also replaces the cached login credential."""
    auth = tmp_path / "auth.json"
    auth.write_text("{}")
    monkeypatch.setattr(check_mod, "_CLI_LOGIN_FILES", {"codex": (str(auth),)})
    monkeypatch.setattr(check_mod, "_KEYCHAIN_SERVICES", {})
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setenv("CODEX_BASE_URL", "https://gateway.invalid")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no request may be sent without a key")

    monkeypatch.setattr("rpent.planner.codex.build_probe_config", explode)
    result = check_llm(LlmCheckRequest(planner="codex"))

    assert result.status == STATUS_MISSING_API_KEY
    assert result.base_url == "https://gateway.invalid"


@pytest.mark.parametrize(
    ("planner", "key_env"),
    [("claude_code", "ANTHROPIC_API_KEY"), ("codex", "CODEX_API_KEY")],
)
def test_no_credential_at_all_fails_without_sending_a_request(
    monkeypatch: pytest.MonkeyPatch, planner: str, key_env: str
) -> None:
    """Nothing to authenticate with means the probe can only time out.

    Waiting it out taught users to blame their network for an unset key.
    """

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no request may be sent without a credential")

    monkeypatch.setattr(check_mod, "_run_claude_probe", explode)
    monkeypatch.setattr(
        "rpent.planner.codex.build_probe_config", lambda base_url=None: object()
    )
    monkeypatch.setattr("rpent.planner.codex.run_probe_turn", explode)

    result = check_llm(LlmCheckRequest(planner=planner))

    assert result.status == STATUS_MISSING_API_KEY
    assert key_env in result.detail
    assert "CLI login" in result.detail
    # No request was made, so there is no latency to report.
    assert result.latency_s is None


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_a_cli_login_shortens_the_probe_budget(planner: str) -> None:
    request = LlmCheckRequest(planner=planner)

    budget = check_mod._sdk_probe_budget(request, cli_login_only=True)

    assert budget == CLI_LOGIN_TIMEOUT_S
    assert CLI_LOGIN_TIMEOUT_S < DEFAULT_TIMEOUT_S[planner]


def test_the_cli_login_budget_clears_a_measured_cold_probe() -> None:
    """A slow success must not be cut off.

    A cold Codex probe against a real gateway replied in 15.3s, so a budget
    at or below that turns such a run into a false failure.
    """
    assert CLI_LOGIN_TIMEOUT_S > 15.3


@pytest.mark.parametrize("planner", ["claude_code", "codex"])
def test_an_env_var_keeps_the_full_probe_budget(planner: str) -> None:
    request = LlmCheckRequest(planner=planner)

    budget = check_mod._sdk_probe_budget(request, cli_login_only=False)

    assert budget == DEFAULT_TIMEOUT_S[planner]


def test_an_explicit_timeout_survives_the_cli_login_shortcut() -> None:
    request = LlmCheckRequest(planner="codex", timeout_s=45)

    assert check_mod._sdk_probe_budget(request, cli_login_only=True) == 45


def test_a_cli_login_counts_as_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    """A logged-in user with no env var must not be shortened or misreported."""
    monkeypatch.setattr(
        check_mod, "_has_cli_login", lambda planner, *, base_url=None: True
    )

    async def never_finishes(sdk: Any, model: str) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    monkeypatch.setattr(check_mod, "_run_claude_probe", never_finishes)
    result = check_llm(LlmCheckRequest(planner="claude_code", timeout_s=1))

    assert result.status == STATUS_NETWORK_ERROR


MODEL_ID = "definitely-not-a-real-model"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        # Both verbatim from the same gateway, hours apart. The wording moved;
        # the echoed model id did not.
        (
            f'unexpected status 404 Not Found: Model "{MODEL_ID}" is not '
            "available for this group, url: https://gateway.example/responses",
            STATUS_INVALID_MODEL,
        ),
        (
            f'unexpected status 404 Not Found: Model "{MODEL_ID}" is not '
            "supported by any configured account in this group, "
            "url: https://gateway.example/responses",
            STATUS_INVALID_MODEL,
        ),
        # Verbatim from the Claude Agent SDK against api.anthropic.com. It
        # carries no status code at all, which is why nothing about this rule
        # may depend on one.
        (
            "ResultError: Claude Code returned an error result: There's an "
            f"issue with the selected model ({MODEL_ID}). It may not exist or "
            "you may not have access to it. (exit code: 1)",
            STATUS_INVALID_MODEL,
        ),
        # Wording this rule has never seen, to prove it does not depend on it.
        (
            f"HTTP 422: the model {MODEL_ID} cannot be served right now",
            STATUS_INVALID_MODEL,
        ),
        # A 4xx that names no model is a bad endpoint, not a bad model.
        (
            "unexpected status 404 Not Found: no route for /v1/chat",
            STATUS_SDK_ERROR,
        ),
        # The model id in a 5xx is incidental; the server is the problem.
        (
            f"500 Internal Server Error while serving {MODEL_ID}",
            STATUS_PROVIDER_ERROR,
        ),
    ],
)
def test_a_4xx_naming_the_requested_model_is_a_model_rejection(
    message: str, expected: str
) -> None:
    """Gateways reword model rejections; they still name the model.

    Keying on the wording alone already failed twice against one real
    gateway, so the echoed model id carries this rule instead.
    """
    status = check_mod._classify_sdk_error(
        RuntimeError(message), key_present=True, model=MODEL_ID
    )

    assert status == expected


def test_auth_network_and_server_failures_win_over_the_model_rule() -> None:
    """The model rule fires only once everything else is excluded.

    It has no status-code gate, so ordering is what keeps an error that
    merely mentions the model from being blamed on the model.
    """
    for message, expected in (
        (f"401 Unauthorized while requesting {MODEL_ID}", STATUS_AUTH_FAILED),
        (f"connection reset while requesting {MODEL_ID}", STATUS_NETWORK_ERROR),
        (f"500 Internal Server Error serving {MODEL_ID}", STATUS_PROVIDER_ERROR),
        (f"429 rate limit reached for {MODEL_ID}", STATUS_PROVIDER_ERROR),
    ):
        status = check_mod._classify_sdk_error(
            RuntimeError(message), key_present=True, model=MODEL_ID
        )
        assert status == expected, message


def test_a_model_id_too_short_to_be_distinctive_is_not_matched() -> None:
    status = check_mod._classify_sdk_error(
        RuntimeError("404 not found: o3 lookup failed"), key_present=True, model="o3"
    )

    assert status == STATUS_SDK_ERROR


@pytest.mark.parametrize(
    ("message", "key_present", "expected"),
    [
        ("HTTP 401 Unauthorized", False, STATUS_AUTH_FAILED),
        ("authentication failed", True, STATUS_AUTH_FAILED),
        ("not logged in", False, STATUS_MISSING_API_KEY),
        ("please run login", True, STATUS_AUTH_FAILED),
        ("failed to resolve host", False, STATUS_NETWORK_ERROR),
        ("429 rate limit exceeded", False, STATUS_PROVIDER_ERROR),
        ("400 model does not exist", True, STATUS_INVALID_MODEL),
        ("unknown model 'gpt-9'", True, STATUS_INVALID_MODEL),
        ("HTTP 400 Bad Request", True, STATUS_INVALID_MODEL),
        # Verbatim from a Codex probe against a real gateway: the status is
        # 404, not 400, and the wording matches none of the phrases above.
        (
            'unexpected status 404 Not Found: Model "definitely-not-a-real-model" '
            "is not available for this group, url: https://gateway.example/responses, "
            "cf-ray: a37dbb0389e965c9-FRA",
            True,
            STATUS_INVALID_MODEL,
        ),
        # Verbatim from the Claude Code SDK.
        (
            '[claude-code:unrecognized_model] {"model":"nope"}',
            True,
            STATUS_INVALID_MODEL,
        ),
        # "400" inside a larger number must not trip the bare-status fallback.
        ("served 2400 tokens then crashed", False, STATUS_SDK_ERROR),
        # A bare 404 with no model wording is a bad endpoint, not a bad model.
        (
            "unexpected status 404 Not Found: no route for /v1/chat",
            False,
            STATUS_SDK_ERROR,
        ),
        ("something entirely unexpected", False, STATUS_SDK_ERROR),
    ],
)
def test_sdk_error_messages_are_classified(
    message: str, key_present: bool, expected: str
) -> None:
    status = check_mod._classify_sdk_error(
        RuntimeError(message), key_present=key_present
    )

    assert status == expected


def test_sdk_backend_timeout_reports_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With a credential in hand a timeout really is a transport failure.
    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)

    async def never_finishes(sdk: Any, model: str) -> str:
        await asyncio.sleep(30)
        return "unreachable"

    monkeypatch.setattr(check_mod, "_run_claude_probe", never_finishes)
    result = check_llm(LlmCheckRequest(planner="claude_code", timeout_s=1))

    assert result.status == STATUS_NETWORK_ERROR


# ---------------------------------------------------------------------------
# claude_code probe: SDK message-parsing contract
#
# The probe's success criterion is "a non-empty assistant reply", so it must
# parse the SDK's message stream. These tests pin that parsing against the
# real SDK types instead of a hand-shaped double, the way
# test_codex_contracts.py pins TurnHandle.
# ---------------------------------------------------------------------------


def test_claude_sdk_message_types_carry_the_fields_the_probe_reads() -> None:
    """Pin the SDK surface the probe depends on.

    ``UserMessage.content`` is asserted deliberately: the stream echoes the
    prompt back, so a parser that reads ``content`` off every message would
    mistake our own prompt for the model's reply.
    """
    import claude_agent_sdk as sdk

    assert "content" in sdk.AssistantMessage.__annotations__
    assert "text" in sdk.TextBlock.__annotations__
    # The structured error channels the probe must classify from.
    assert "error" in sdk.AssistantMessage.__annotations__
    assert "api_error_status" in sdk.ResultMessage.__annotations__
    assert "is_error" in sdk.ResultMessage.__annotations__
    # The trap: a user message carries content too.
    assert "content" in sdk.UserMessage.__annotations__
    # Thinking text lives under a different field and must not be collected.
    assert "text" not in sdk.ThinkingBlock.__annotations__
    assert "thinking" in sdk.ThinkingBlock.__annotations__


def _assistant(content: Any, **kwargs: Any) -> Any:
    from claude_agent_sdk import AssistantMessage

    return AssistantMessage(content=content, model="claude-test", **kwargs)


def _result_message(**kwargs: Any) -> Any:
    from claude_agent_sdk import ResultMessage

    defaults: dict[str, Any] = {
        "subtype": "success",
        "duration_ms": 10,
        "duration_api_ms": 10,
        "is_error": False,
        "num_turns": 1,
        "session_id": "s1",
    }
    return ResultMessage(**{**defaults, **kwargs})


def test_probe_ignores_the_echoed_user_prompt() -> None:
    """The stream echoes our prompt; it is not the model's reply."""
    from claude_agent_sdk import UserMessage

    assert check_mod._assistant_text(UserMessage(content=PROBE_PROMPT)) == []


def test_probe_collects_only_assistant_text_blocks() -> None:
    from claude_agent_sdk import TextBlock, ThinkingBlock

    message = _assistant(
        [ThinkingBlock(thinking="pondering", signature="sig"), TextBlock(text="ok")]
    )

    assert check_mod._assistant_text(message) == ["ok"]


def test_probe_ignores_system_and_result_messages() -> None:
    from claude_agent_sdk import SystemMessage

    assert check_mod._assistant_text(SystemMessage(subtype="init", data={})) == []
    assert check_mod._assistant_text(_result_message(result="ok")) == []


def _patch_claude_query(monkeypatch: pytest.MonkeyPatch, messages: list[Any]) -> None:
    """Replace sdk.query at the SDK boundary, keeping our parsing under test.

    Also supplies a credential: without one the check now returns before it
    would ever reach the probe, so every caller of this helper needs it.
    """
    import claude_agent_sdk

    monkeypatch.setenv("ANTHROPIC_API_KEY", SENTINEL_KEY)

    async def fake_query(*, prompt: str, options: Any):
        for message in messages:
            yield message

    monkeypatch.setattr(claude_agent_sdk, "query", fake_query)


def test_claude_code_success_reads_the_assistant_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from claude_agent_sdk import TextBlock, UserMessage

    _patch_claude_query(
        monkeypatch,
        [
            UserMessage(content=PROBE_PROMPT),
            _assistant([TextBlock(text="ok")]),
            _result_message(result="ok"),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is True
    assert result.reply == "ok"


def test_claude_code_echo_only_stream_is_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model said nothing; only our own prompt came back."""
    from claude_agent_sdk import UserMessage

    _patch_claude_query(
        monkeypatch,
        [
            UserMessage(content=PROBE_PROMPT),
            _assistant([]),
            _result_message(is_error=True, subtype="error"),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is False, "an echoed prompt must not count as a reply"


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        ("authentication_failed", STATUS_AUTH_FAILED),
        ("billing_error", STATUS_PROVIDER_ERROR),
        ("rate_limit", STATUS_PROVIDER_ERROR),
        ("invalid_request", STATUS_PROVIDER_ERROR),
        ("server_error", STATUS_PROVIDER_ERROR),
    ],
)
def test_claude_code_structured_error_is_classified(
    monkeypatch: pytest.MonkeyPatch, sdk_error: str, expected: str
) -> None:
    """The SDK reports typed errors; the probe must not flatten them."""
    _patch_claude_query(
        monkeypatch,
        [
            _assistant([], error=sdk_error),
            _result_message(is_error=True, subtype="error"),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.ok is False
    assert result.status == expected
    assert sdk_error in result.detail


def test_claude_code_api_error_status_401_is_auth_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_claude_query(
        monkeypatch,
        [
            _assistant([]),
            _result_message(is_error=True, subtype="error", api_error_status=401),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == STATUS_AUTH_FAILED


def test_claude_code_api_error_status_400_is_invalid_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_claude_query(
        monkeypatch,
        [
            _assistant([]),
            _result_message(is_error=True, subtype="error", api_error_status=400),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == STATUS_INVALID_MODEL


def test_claude_code_api_error_status_429_is_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_claude_query(
        monkeypatch,
        [
            _assistant([]),
            _result_message(is_error=True, subtype="error", api_error_status=429),
        ],
    )

    result = check_llm(LlmCheckRequest(planner="claude_code"))

    assert result.status == STATUS_PROVIDER_ERROR
