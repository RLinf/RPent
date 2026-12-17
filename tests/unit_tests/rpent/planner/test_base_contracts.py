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
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from pydantic_ai import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from rpent.planner.base import PlannerCancellation, build_api_model, run_planner_loop


@pytest.mark.parametrize("source", ["argument", "environment", "override"])
@pytest.mark.parametrize("complete_url", [False, True])
def test_google_endpoint_configuration_preserves_request_url(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    complete_url: bool,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    endpoint = "https://www.packyapi.com/v1beta/models/gemini-4-argon:generateContent"
    configured_url = endpoint if complete_url else "https://www.packyapi.com"
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    if source == "environment":
        monkeypatch.setenv("GEMINI_BASE_URL", configured_url)
    elif source == "override":
        monkeypatch.setenv("GEMINI_BASE_URL", "https://unused.invalid")

    model = build_api_model(
        "google:gemini-4-argon",
        None if source == "environment" else configured_url,
    )

    assert type(model).__name__ == "GoogleModel"
    assert model.model_name == "gemini-4-argon"
    assert model.base_url == "https://www.packyapi.com"

    seen_urls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 2,
                },
            },
        )

    async def request() -> None:
        api_client = model.client._api_client
        original_client = api_client._async_httpx_client
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        api_client._async_httpx_client = mock_client
        api_client._http_options.httpx_async_client = mock_client
        try:
            response = await model.request(
                [ModelRequest(parts=[UserPromptPart(content="hello")])],
                None,
                ModelRequestParameters(),
            )
            assert response.parts[0].content == "ok"
        finally:
            await mock_client.aclose()
            await original_client.aclose()

    asyncio.run(request())

    assert seen_urls == [endpoint]


@pytest.mark.parametrize("source", ["argument", "environment"])
def test_google_endpoint_rejects_conflicting_explicit_model(monkeypatch, source):
    from rpent.planner.check import LlmCheckRequest, check_llm

    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-key")
    endpoint = "https://gateway.invalid/v1beta/models/url-model:generateContent"
    monkeypatch.setenv("GEMINI_BASE_URL", endpoint)
    base_url = endpoint if source == "argument" else None
    with pytest.raises(ValueError, match="does not match"):
        build_api_model("google:explicit-model", base_url)
    result = check_llm(
        LlmCheckRequest(planner="api", model="google:explicit-model", base_url=base_url)
    )
    assert result.status == "missing_config"
    assert result.model == "google:explicit-model"
    assert "does not match" in result.detail


def test_pre_cancelled_planner_skips_solve():
    async def solve():
        pytest.fail("A cancelled planner started solving")

    cancellation = PlannerCancellation()
    cancellation.cancel()
    with pytest.raises(asyncio.CancelledError):
        run_planner_loop(solve(), cancellation)


def test_planner_cancellation_from_another_thread_finishes_solve():
    started = Event()
    finished = Event()
    cancellation = PlannerCancellation()

    async def solve():
        started.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=5)
        finally:
            finished.set()

    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(run_planner_loop, solve(), cancellation)
        assert started.wait(timeout=3)
        cancellation.cancel()
        with pytest.raises(asyncio.CancelledError):
            result.result(timeout=3)
    assert finished.is_set()


def test_build_planner_forwards_model_overrides_to_api_and_rejects_others(
    tmp_path, monkeypatch
):
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.model_settings import ModelRequestOverrides

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    overrides = ModelRequestOverrides(temperature=0.2, parallel_tool_calls=False)
    planner = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="demo",
        robot_name="libero",
        model="openai-chat:gpt-4o",
        use_memory=False,
        dashboard_events=NullDashboardEventSink(),
        model_overrides=overrides,
    )
    assert planner.model_overrides == overrides
    assert planner._model_settings["temperature"] == 0.2
    assert planner._model_settings["parallel_tool_calls"] is False

    with pytest.raises(ValueError, match="model_overrides applies to the 'api'"):
        build_planner(
            "codex",
            output_dir=tmp_path,
            recipe_tag="demo",
            robot_name="libero",
            model="gpt-5.5",
            use_memory=False,
            dashboard_events=NullDashboardEventSink(),
            model_overrides=overrides,
        )
