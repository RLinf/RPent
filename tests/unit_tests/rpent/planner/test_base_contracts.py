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

from rpent.planner.base import (
    PlannerCancellation,
    build_api_model,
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

    # Binding a failing callback after cancel isolates the error too.
    with cancellation.bind(_boom):
        pass
    assert called == ["first", "boom", "third", "boom"]

    # Bound callbacks run before the asyncio task is cancelled.
    order_cancellation = PlannerCancellation()
    flag_set = Event()
    entered = Event()
    saw_flag_on_cancel = False

    async def _ordered_solve():
        nonlocal saw_flag_on_cancel
        with order_cancellation.bind(flag_set.set):
            entered.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                saw_flag_on_cancel = flag_set.is_set()
                raise

    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(run_planner_loop, _ordered_solve(), order_cancellation)
        assert entered.wait(timeout=3)
        order_cancellation.cancel()
        with pytest.raises(asyncio.CancelledError):
            fut.result(timeout=3)
    assert saw_flag_on_cancel is True


def test_build_planner_stateless_api_turn_timeout_and_codex_reasoning_effort(
    tmp_path, monkeypatch
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.codex import CodexPlanner
    from rpent.planner.stateless.retry import DEFAULT_TURN_TIMEOUT_S

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CODEX_TIMEOUT_S", raising=False)
    monkeypatch.delenv("RPENT_TURN_TIMEOUT_S", raising=False)

    api_default = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="reconstructed_history",
    )
    assert api_default.turn_timeout_s == DEFAULT_TURN_TIMEOUT_S
    assert api_default.planner_timeout_s == 1200.0
    assert api_default.turn_timeout_s < api_default.planner_timeout_s

    monkeypatch.setenv("RPENT_TURN_TIMEOUT_S", "420")
    monkeypatch.setenv("CELL_TIMEOUT_S", "900")
    api_env = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="reconstructed_history",
    )
    assert api_env.turn_timeout_s == 420.0
    assert api_env.planner_timeout_s == 900.0
    monkeypatch.delenv("RPENT_TURN_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)

    # CodexPlanner defaults reasoning_effort to 'none'; reconstructed_history codex defaults to 'high'.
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
        context_strategy="reconstructed_history",
        reasoning_effort=None,
    )
    assert built_codex.backend.reasoning_effort == "high"
    assert built_codex.turn_timeout_s < built_codex.planner_timeout_s


def test_build_planner_stateless_api_reasoning_effort_and_invalid_cell_timeout(
    tmp_path, monkeypatch
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_planner
    from rpent.planner.stateless.retry import DEFAULT_TURN_TIMEOUT_S

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.delenv("CELL_TIMEOUT_S", raising=False)
    monkeypatch.delenv("RPENT_TURN_TIMEOUT_S", raising=False)

    # reconstructed_history API defaults reasoning_effort to 'high' when omitted; default uses 'none'.
    api_stateless = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="reconstructed_history",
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
        context_strategy="default",
        reasoning_effort=None,
    )
    assert api_stateful.reasoning_effort == "none"

    # Empty RPENT_TURN_TIMEOUT_S falls back to DEFAULT_TURN_TIMEOUT_S.
    monkeypatch.setenv("RPENT_TURN_TIMEOUT_S", "")
    api_empty = build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="tag",
        robot_name="demo",
        model="openai:gpt-5.4",
        dashboard_events=NullDashboardEventSink(),
        context_strategy="reconstructed_history",
    )
    assert api_empty.turn_timeout_s == DEFAULT_TURN_TIMEOUT_S

    # Invalid RPENT_TURN_TIMEOUT_S values fail fast with ValueError.
    for bad_env in ("not-a-number", "0", "-10", "nan", "inf", "-inf"):
        monkeypatch.setenv("RPENT_TURN_TIMEOUT_S", bad_env)
        with pytest.raises(
            ValueError,
            match="RPENT_TURN_TIMEOUT_S must be a finite positive number",
        ):
            build_planner(
                "api",
                output_dir=tmp_path,
                recipe_tag="tag",
                robot_name="demo",
                model="openai:gpt-5.4",
                dashboard_events=NullDashboardEventSink(),
                context_strategy="reconstructed_history",
            )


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


def test_build_context_planner_rejects_message_source_and_forwards_base_url(
    tmp_path,
) -> None:
    from rpent.planner.base import build_context_planner
    from rpent.planner.context.prefix_compaction import PrefixCompactionStrategy
    from rpent.planner.stateless.model_backends.codex import CodexTextBackend

    with pytest.raises(ValueError, match="TurnContext"):
        build_context_planner(
            "codex",
            strategy=PrefixCompactionStrategy(),
            output_dir=tmp_path,
        )

    p_text = build_context_planner(
        "codex",
        context_strategy="reconstructed_history",
        output_dir=tmp_path,
        base_url="https://example.invalid/v1",
    )
    assert isinstance(p_text.backend, CodexTextBackend)
    assert p_text.backend.base_url == "https://example.invalid/v1"


def test_build_context_planner_and_build_planner_codex_transport(
    tmp_path, monkeypatch
) -> None:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.base import build_context_planner, build_planner
    from rpent.planner.stateless.model_backends.codex import (
        CodexItemsBackend,
        CodexTextBackend,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")

    for transport, expected_cls in (
        (None, CodexTextBackend),
        ("text", CodexTextBackend),
        ("items", CodexItemsBackend),
    ):
        p_ctx = build_context_planner(
            "codex",
            context_strategy="reconstructed_history",
            output_dir=tmp_path,
            codex_transport=transport,
        )
        assert isinstance(p_ctx.backend, expected_cls)

        p_full = build_planner(
            "codex",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            dashboard_events=NullDashboardEventSink(),
            context_strategy="reconstructed_history",
            codex_transport=transport,
        )
        assert isinstance(p_full.backend, expected_cls)

    with pytest.raises(ValueError, match="codex_transport"):
        build_context_planner(
            "codex",
            context_strategy="reconstructed_history",
            output_dir=tmp_path,
            codex_transport="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="codex_transport"):
        build_planner(
            "codex",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            dashboard_events=NullDashboardEventSink(),
            context_strategy="reconstructed_history",
            codex_transport="bogus",  # type: ignore[arg-type]
        )

    # Non-codex planner with non-None codex_transport raises ValueError.
    with pytest.raises(ValueError, match="codex_transport"):
        build_context_planner(
            "api",
            context_strategy="reconstructed_history",
            output_dir=tmp_path,
            model="openai:gpt-5.4",
            codex_transport="items",
        )
    with pytest.raises(ValueError, match="codex_transport"):
        build_planner(
            "api",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            model="openai:gpt-5.4",
            dashboard_events=NullDashboardEventSink(),
            context_strategy="reconstructed_history",
            codex_transport="text",
        )

    # Default planner path with non-None codex_transport raises ValueError.
    with pytest.raises(ValueError, match="codex_transport"):
        build_planner(
            "codex",
            output_dir=tmp_path,
            recipe_tag="tag",
            robot_name="demo",
            dashboard_events=NullDashboardEventSink(),
            context_strategy="default",
            codex_transport="items",
        )
