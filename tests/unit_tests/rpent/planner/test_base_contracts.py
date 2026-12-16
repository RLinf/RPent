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
from pathlib import Path
from threading import Event

import httpx
import pytest
from pydantic_ai import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from rpent.planner.base import (
    PlannerCancellation,
    build_api_model,
    cancel_and_wait,
    run_planner_loop,
)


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


def test_cancel_and_wait_propagates_boolean_result() -> None:
    async def _run() -> None:
        assert await cancel_and_wait(lambda: False) is False
        assert await cancel_and_wait(lambda: True) is True
        assert await cancel_and_wait(lambda: None) is True

    asyncio.run(_run())


def test_planner_cancellation_isolates_callback_errors() -> None:
    cancellation = PlannerCancellation()
    called: list[str] = []

    def _first() -> None:
        called.append("first")

    def _boom() -> None:
        called.append("boom")
        raise RuntimeError("callback failure")

    def _third() -> None:
        called.append("third")

    with cancellation.bind(_first), cancellation.bind(_boom), cancellation.bind(_third):
        cancellation.cancel()

    assert called == ["first", "boom", "third"]
    assert cancellation.requested is True


def test_build_planner_stateless_api_turn_timeout_and_codex_reasoning_effort(
    tmp_path, monkeypatch
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.codex import CodexPlanner
    from rpent.planner.driver.retry import DEFAULT_TURN_TIMEOUT_S

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)

    api_default = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert api_default.turn_timeout_s == DEFAULT_TURN_TIMEOUT_S

    monkeypatch.setenv("CELL_TIMEOUT_S", "420")
    api_env = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert api_env.turn_timeout_s == 420.0

    # CodexPlanner defaults reasoning_effort to 'none'; history_first codex defaults to 'high'.
    codex_stateful = CodexPlanner(
        output_dir=str(tmp_path),
        dashboard_events=NullDashboardEventSink(),
    )
    assert codex_stateful._turn_options["effort"].name == "none"

    built_codex = build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
        reasoning_effort=None,
    )
    assert built_codex.backend.reasoning_effort == "high"


def test_build_planner_stateless_api_reasoning_effort_and_invalid_cell_timeout(
    tmp_path, monkeypatch
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.driver.retry import DEFAULT_TURN_TIMEOUT_S

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)

    # history_first API defaults reasoning_effort to 'high' when omitted; native defaults to 'none'.
    api_stateless = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
        reasoning_effort=None,
    )
    assert api_stateless.backend.reasoning_effort == "high"

    api_stateful = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="native",
        reasoning_effort=None,
    )
    assert api_stateful.reasoning_effort == "none"

    # Empty CELL_TIMEOUT_S falls back to DEFAULT_TURN_TIMEOUT_S.
    monkeypatch.setenv("CELL_TIMEOUT_S", "")
    api_empty = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="history_first",
    )
    assert api_empty.turn_timeout_s == DEFAULT_TURN_TIMEOUT_S

    # Invalid CELL_TIMEOUT_S values fail fast with ValueError.
    for bad_env in ("not-a-number", "0", "-10", "nan", "inf", "-inf"):
        monkeypatch.setenv("CELL_TIMEOUT_S", bad_env)
        with pytest.raises(
            ValueError,
            match="CELL_TIMEOUT_S must be a finite positive number",
        ):
            build_planner(
                "api",
                output_dir=tmp_path,
                recipe_tag="tag",
                robot_name="demo",
                model="openai:gpt-5.4",
                dashboard_events=NullDashboardEventSink(),
                context_strategy="history_first",
            )


def test_build_planner_rejects_model_overrides_for_non_api_planner(tmp_path) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.model_settings import ModelRequestOverrides

    with pytest.raises(
        ValueError,
        match="model_overrides is only supported for the 'api' planner",
    ):
        build_planner(
            "codex",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            dashboard_events=NullDashboardEventSink(),
            model_overrides=ModelRequestOverrides(temperature=0.2),
        )


def test_build_planner_codex_ignores_base_url(tmp_path, monkeypatch) -> None:
    """--base-url applies to the 'api' planner only and is not forwarded to CodexPlanner."""
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner

    monkeypatch.delenv("CODEX_BASE_URL", raising=False)
    planner = build_planner(
        "codex",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        base_url="https://example.invalid/v1",
        dashboard_events=NullDashboardEventSink(),
    )
    assert planner._base_url is None


def test_planner_cancellation_run_pre_cancelled_leaves_no_stray_task_cancel() -> None:
    """Pre-cancelled PlannerCancellation._run raises synchronously without scheduling a stray task.cancel()."""
    import asyncio

    from rpent.planner.base import PlannerCancellation

    cancellation = PlannerCancellation()
    cancellation.cancel()

    async def _exercise() -> None:
        async def _dummy_solve() -> None:
            return None  # pragma: no cover

        coro = _dummy_solve()
        try:
            with pytest.raises(asyncio.CancelledError):
                await cancellation._run(coro)
        finally:
            coro.close()

        # If a stray loop.call_soon_threadsafe(task.cancel) had been enqueued,
        # the next await on this task would raise CancelledError.
        await asyncio.sleep(0)

    asyncio.run(_exercise())


def test_planner_cancellation_closed_loop_does_not_raise() -> None:
    import asyncio

    from rpent.planner.base import PlannerCancellation

    cancellation = PlannerCancellation()
    loop = asyncio.new_event_loop()

    async def _park_and_stop() -> None:
        loop.call_soon(loop.stop)
        await asyncio.Future()

    task = loop.create_task(cancellation._run(_park_and_stop()))
    loop.run_forever()
    loop.close()

    cancellation.cancel()
    assert cancellation.requested is True
    task._log_destroy_pending = False


def test_build_context_planner_forwards_base_url_to_codex_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_context_planner

    captured_kwargs: list[dict[str, object]] = []

    class _FakeCodexBackend:
        capability = None

        def __init__(self, **kwargs: object) -> None:
            from rpent.planner.context.strategy import Capability

            self.capability = Capability.FULL
            captured_kwargs.append(dict(kwargs))

    monkeypatch.setattr(
        "rpent.planner.driver.backends.codex.CodexItemsBackend",
        _FakeCodexBackend,
    )
    monkeypatch.setattr(
        "rpent.planner.driver.backends.codex.CodexTextBackend",
        _FakeCodexBackend,
    )

    for transport in ("auto", "text", "items"):
        captured_kwargs.clear()
        build_context_planner(
            "codex",
            output_dir=tmp_path,
            base_url="https://example.invalid/v1",
            context_strategy="history_first",
            dashboard_events=NullDashboardEventSink(),
            codex_transport=transport,
        )
        assert len(captured_kwargs) == 1
        assert captured_kwargs[0]["base_url"] == "https://example.invalid/v1"


def test_build_context_planner_routes_codex_by_capability_and_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_context_planner
    from rpent.planner.context.strategy import BaseContextStrategy, Capability
    from rpent.planner.driver.backends.codex import (
        CodexItemsBackend,
        CodexTextBackend,
    )

    class _FullStrategy(BaseContextStrategy):
        name = "full_cap"
        required_capability = Capability.FULL

        def build_request(self, ctx):
            raise NotImplementedError

    mod = ModuleType("_test_base_full_mod")
    mod.FullStrategy = _FullStrategy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_test_base_full_mod", mod)
    monkeypatch.setattr(
        "rpent.planner.base.build_api_model",
        lambda model, base_url: SimpleNamespace(model_name="demo-model"),
    )

    text_driver = build_context_planner(
        "codex",
        output_dir=tmp_path,
        context_strategy="history_first",
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(text_driver.backend, CodexTextBackend)

    items_explicit = build_context_planner(
        "codex",
        output_dir=tmp_path,
        context_strategy="history_first",
        dashboard_events=NullDashboardEventSink(),
        codex_transport="items",
    )
    assert isinstance(items_explicit.backend, CodexItemsBackend)

    items_cap = build_context_planner(
        "codex",
        output_dir=tmp_path,
        context_strategy="_test_base_full_mod:FullStrategy",
        dashboard_events=NullDashboardEventSink(),
    )
    assert isinstance(items_cap.backend, CodexItemsBackend)
