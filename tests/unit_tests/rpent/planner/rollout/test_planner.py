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

"""Contracts for RolloutPlanner streaming loop, retries, compaction, budgets, and failure bounds."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rpent.components.env.scene import SceneCache
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.base import PlannerCancellation
from rpent.planner.rollout import (
    TAGGED_TOOL_IMAGE_ENVELOPE,
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
    RolloutItem,
    RolloutModelError,
    RolloutPlanner,
    RolloutRequest,
)
from rpent.planner.rollout.compaction import (
    IMAGE_PLACEHOLDER_PREFIX,
    TextPart,
    TokenBudget,
)
from rpent.tools.base import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import init_output_dir
from rpent.utils.templates import substitute


class _FakeStream:
    def __init__(self, chunks: Sequence[Any]) -> None:
        self._chunks = list(chunks)

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: tuple[int, int, int, int] | None = None,
) -> Any:
    usage_obj = None
    if usage is not None:
        prompt_t, comp_t, total_t, cached_t = usage
        usage_obj = SimpleNamespace(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_t),
        )
    choices = []
    if (
        content is not None
        or reasoning_content is not None
        or tool_calls is not None
        or finish_reason is not None
    ):
        delta = SimpleNamespace(
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )
        choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    return SimpleNamespace(choices=choices, usage=usage_obj)


def _tc_delta(
    index: int, *, call_id: str = "", name: str = "", arguments: str = ""
) -> Any:
    return SimpleNamespace(
        index=index,
        id=call_id or None,
        function=SimpleNamespace(name=name or None, arguments=arguments or None),
    )


class _StubOpenAIClient:
    base_url = "https://mock.local/v1"

    def __init__(self, turns: Sequence[Any]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []
        self.max_retries_seen: list[int] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, *, max_retries: int = 0) -> _StubOpenAIClient:
        self.max_retries_seen.append(max_retries)
        return self

    async def _create(self, **kwargs: Any) -> _FakeStream:
        self.calls.append(kwargs)
        nxt = self._turns.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if callable(nxt):
            nxt = nxt(kwargs)
        return _FakeStream(nxt)


class _EpisodeToolkit(Toolkit):
    _capture_observations = False

    def __init__(
        self,
        *,
        initial_obs: ToolResult | None = None,
        solve_on_act: bool = True,
        infra_on_act: bool = False,
        service_err_on_act: bool = False,
        slow_event: threading.Event | None = None,
        slow_initial_event: threading.Event | None = None,
    ) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            memory=None,
        )
        self._initial = initial_obs
        self._solve_on_act = solve_on_act
        self._infra_on_act = infra_on_act
        self._service_err_on_act = service_err_on_act
        self._slow_event = slow_event
        self._slow_initial_event = slow_initial_event
        self._done = False
        self._solved = False
        self._infra: dict[str, Any] | None = None
        self._service_errors: list[dict[str, Any]] = []
        self.batches_seen: list[list[tuple[str, dict[str, Any]]]] = []
        self.add_tools((self.read_sensor, self.act))

    def _register_common_tools(self) -> None:
        return

    @tool(readonly=True, parallel_batchable=True)
    def read_sensor(self, key: str) -> ToolResult:
        """Read sensor key."""
        return ToolResult(data={"key": key, "value": 42})

    @tool
    def act(self, step: int) -> ToolResult:
        """Perform an action."""
        if self._slow_event is not None:
            self._slow_event.set()
            for _ in range(100):
                self.raise_if_cancelled()
                time.sleep(0.01)
        if self._infra_on_act:
            self._infra = {"message": "sim died", "execution_uncertain": True}
            return ToolResult(data={"error": "sim died"}, execution_uncertain=True)
        if self._service_err_on_act:
            self._service_errors.append({"service": "sam3", "error": "timeout"})
            return ToolResult(data={"error": "sam3 timeout"})
        if self._solve_on_act:
            self._done = True
            self._solved = True
        return ToolResult(data={"step": step, "ok": True})

    def initial_observation(self) -> ToolResult | None:
        if self._slow_initial_event is not None:
            with self.tool_operation(readonly=True, count_tool_call=False):
                self._slow_initial_event.set()
                for _ in range(100):
                    self.raise_if_cancelled()
                    time.sleep(0.01)
        return self._initial

    def execute_readonly_batch(
        self, calls: Sequence[tuple[str, dict[str, Any]]]
    ) -> list[ToolResult]:
        self.batches_seen.append(list(calls))
        return super().execute_readonly_batch(calls)

    def episode_status(self) -> dict[str, Any]:
        return {
            "done": self._done,
            "success": self._solved,
            "truncated": False,
            "progress": 1.0 if self._solved else 0.0,
            "completion": {"status": "completed", "reward": 1.0}
            if self._done
            else None,
            "infrastructure_error": self._infra,
            "service_errors": self._service_errors,
        }


def test_rollout_planner_constructor_validation() -> None:
    stub = _StubOpenAIClient([])
    with pytest.raises(ValueError, match="model"):
        RolloutPlanner(client=stub, model="  ")
    with pytest.raises(ValueError, match="max_tokens"):
        RolloutPlanner(client=stub, model="m", max_tokens=0)
    with pytest.raises(ValueError, match="max_output_retries"):
        RolloutPlanner(client=stub, model="m", max_output_retries=-1)
    with pytest.raises(ValueError, match="max_parallel_read_calls"):
        RolloutPlanner(client=stub, model="m", max_parallel_read_calls=True)  # type: ignore[arg-type]


def test_rollout_planner_streams_parallel_reads_and_completes() -> None:
    client = _StubOpenAIClient(
        [
            # Turn 1: fragmented parallel read-only batch + reasoning_content
            [
                _chunk(reasoning_content="think "),
                _chunk(
                    reasoning_content="more",
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="read_", arguments='{"ke'),
                        _tc_delta(
                            1, call_id="c2", name="read_sensor", arguments='{"key":"b"}'
                        ),
                    ],
                ),
                _chunk(
                    tool_calls=[_tc_delta(0, name="sensor", arguments='y":"a"}')],
                    finish_reason="tool_calls",
                ),
                _chunk(usage=(100, 20, 120, 40)),
            ],
            # Turn 2: action solves episode
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c3", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="tool_calls",
                ),
                _chunk(usage=(150, 15, 165, 90)),
            ],
        ]
    )
    kit = _EpisodeToolkit(initial_obs=ToolResult(data={"task": "demo"}))
    assert kit.parallel_readonly_tools == ("read_sensor",)
    planner = RolloutPlanner(
        client=client,
        model="test-model",
        max_tokens=256,
        max_parallel_read_calls=2,
    )
    result = asyncio.run(
        planner.asolve(
            system_prompt="System.",
            user_message="Solve.",
            toolkit=kit,
            max_turns=5,
        )
    )
    assert client.max_retries_seen == [0]
    assert "extra_body" not in client.calls[0]  # preserve_finish_reason defaults False
    assert client.calls[0]["max_tokens"] == 256
    assert client.calls[0]["parallel_tool_calls"] is True
    # Turn 2 history round-trips reasoning_content on the Turn 1 assistant turn.
    turn2_asst = [
        m for m in client.calls[1]["messages"] if m.get("role") == "assistant"
    ]
    assert turn2_asst[0]["reasoning_content"] == "think more"
    assert kit.batches_seen == [
        [("read_sensor", {"key": "a"}), ("read_sensor", {"key": "b"})]
    ]
    assert result.stop_reason == "success"
    assert result.stop_info is not None and result.stop_info["category"] == "finish"
    assert result.finish_result is not None and result.finish_result["success"] is True
    assert result.stats["turns_used"] == 2
    assert result.stats["tool_calls"] == 3
    assert result.stats["parallel_read_turns"] == 1
    assert result.stats["parallel_read_calls_total"] == 2
    assert result.stats["total_cached_input_tokens"] == 130


def test_rollout_planner_standard_toolkit_schema_placeholders_and_readonly_filter(
    tmp_path: Path,
) -> None:
    # Literal '{{' without a valid placeholder must not trigger default_variables().
    assert substitute({"note": "literal {{ not a placeholder"}) == {
        "note": "literal {{ not a placeholder"
    }

    init_output_dir(tmp_path)
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    memory = MemoryManager(mem_dir, memory_access="read_write")

    class _StandardKit(Toolkit):
        def __init__(self) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                memory=memory,
            )

    client = _StubOpenAIClient(
        [
            # Turn 1: batching finish or write_text_file with read_text_file must be rejected.
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="p1",
                            name="list_dir",
                            arguments="{}",
                        ),
                        _tc_delta(
                            1,
                            call_id="p2",
                            name="finish",
                            arguments='{"status": "success", "summary": "done"}',
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
            ],
            # Turn 2: batching write_text_file must also be rejected (uncertain_on_error=True).
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="p3", name="list_dir", arguments="{}"),
                        _tc_delta(
                            1,
                            call_id="p4",
                            name="write_text_file",
                            arguments='{"path": "a.txt", "content": "hi"}',
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
            ],
            # Turn 3: solo valid finish call succeeds.
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="ok1",
                            name="finish",
                            arguments='{"status": "success", "summary": "done"}',
                        )
                    ],
                    finish_reason="tool_calls",
                ),
            ],
        ]
    )
    kit = _StandardKit()
    assert kit.parallel_readonly_tools == ()
    planner = RolloutPlanner(
        client=client, model="m", max_output_retries=2, max_parallel_read_calls=2
    )
    result = planner.solve(
        system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4
    )
    assert result.stop_reason == "finish"
    assert result.finish_result is not None and result.finish_result["_finish"] is True
    assert client.calls[0]["parallel_tool_calls"] is False
    assert result.stats["protocol_error_kinds"] == [
        "tool_parallel_violation",
        "tool_parallel_violation",
    ]
    # list_dir's {{output_dir}} placeholder inside input_schema must be substituted
    # and strict/additionalProperties must not be injected on wire tool schemas.
    tools_sent = {
        t["function"]["name"]: t["function"] for t in client.calls[0]["tools"]
    }
    assert "strict" not in tools_sent["list_dir"]
    list_dir_schema = json.dumps(tools_sent["list_dir"]["parameters"])
    assert "{{output_dir}}" not in list_dir_schema
    assert str(tmp_path) in list_dir_schema
    kit.close()


def test_rollout_planner_honors_toolkit_tool_budget() -> None:
    kit = _EpisodeToolkit(solve_on_act=False)
    kit.set_tool_budget(1)
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"a"}'
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            # Must never be requested after budget is exhausted on turn 1.
            [_chunk(content="Should not run.", finish_reason="stop")],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m").asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4
        )
    )
    assert res.stop_reason == "tool_limit"
    assert res.stats["turns_used"] == 1
    assert res.stats["tool_calls"] == 1
    assert len(client.calls) == 1

    # Batch of 2 calls with budget=1 counts only the 1 executed call.
    kit2 = _EpisodeToolkit(solve_on_act=False)
    kit2.set_tool_budget(1)
    client2 = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"a"}'
                        ),
                        _tc_delta(
                            1, call_id="c2", name="read_sensor", arguments='{"key":"b"}'
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            ]
        ]
    )
    res2 = asyncio.run(
        RolloutPlanner(client=client2, model="m", max_parallel_read_calls=2).asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit2, max_turns=4
        )
    )
    assert res2.stop_reason == "tool_limit"
    assert res2.stats["tool_calls"] == 1


def test_rollout_planner_overflow_retries_once_without_double_compacting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStatusError(Exception):
        def __init__(self, status_code: int, body: str) -> None:
            super().__init__(body)
            self.status_code = status_code
            self.body = body

    monkeypatch.setattr(
        "rpent.planner.rollout.planner._transport_error_types",
        lambda: (_FakeStatusError, (_FakeStatusError,)),
    )

    client = _StubOpenAIClient(
        [
            # Turn 1 builds history
            [
                _chunk(
                    reasoning_content="r1",
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"x"}'
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                _chunk(usage=(50, 10, 60, 0)),
            ],
            # Turn 2 hits HTTP 400 overflow -> force compact once and retry
            _FakeStatusError(400, "maximum context length exceeded"),
            # Retry succeeds
            [
                _chunk(content="All done.", finish_reason="stop"),
                _chunk(usage=(40, 5, 45, 0)),
            ],
        ]
    )
    kit = _EpisodeToolkit(solve_on_act=False)
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=1,
        context_window=4096,
        max_fraction=None,
        max_tokens=100_000,
        keep_recent_images=0,
        keep_recent_thinking=0,
    )
    planner = RolloutPlanner(client=client, model="m", compaction=cfg)
    result = asyncio.run(
        planner.asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4)
    )
    assert result.stop_reason == "planner_completed"
    assert result.stats["compactions"] == 1
    assert len(client.calls) == 3

    # Non-overflow HTTP error raises RolloutModelError with discard_scene=False.
    err_client = _StubOpenAIClient([_FakeStatusError(502, "bad gateway")])
    err_planner = RolloutPlanner(client=err_client, model="m", compaction=None)
    with pytest.raises(RolloutModelError) as exc_info:
        asyncio.run(
            err_planner.asolve(
                system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2
            )
        )
    assert exc_info.value.status_code == 502
    assert exc_info.value.discard_scene is False


def test_rollout_planner_scene_cache_discard_semantics() -> None:
    class _Scene:
        def __init__(self) -> None:
            self.closed = 0

        def close(self) -> None:
            self.closed += 1

    # 1. Infrastructure / uncertain action discards scene_cache.
    cache1 = SceneCache()
    scene1 = _Scene()
    with cache1.use("k", lambda: scene1):
        kit1 = _EpisodeToolkit(infra_on_act=True)
        client1 = _StubOpenAIClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tc_delta(
                                0, call_id="a1", name="act", arguments='{"step": 1}'
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ]
        )
        res1 = asyncio.run(
            RolloutPlanner(client=client1, model="m").asolve(
                system_prompt="S",
                user_message="U",
                toolkit=kit1,
                max_turns=2,
                scene_cache=cache1,
            )
        )
    assert res1.stop_reason == "execution_state_unknown"
    assert res1.stop_info is not None
    assert res1.stop_info["execution_certain"] is False
    assert res1.stop_info["discard_scene"] is True
    assert scene1.closed == 1

    # 2. External service_errors invalidates episode WITHOUT discarding scene_cache.
    cache2 = SceneCache()
    scene2 = _Scene()
    with cache2.use("k", lambda: scene2):
        kit2 = _EpisodeToolkit(service_err_on_act=True)
        client2 = _StubOpenAIClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tc_delta(
                                0, call_id="a1", name="act", arguments='{"step": 1}'
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                ]
            ]
        )
        res2 = asyncio.run(
            RolloutPlanner(client=client2, model="m").asolve(
                system_prompt="S",
                user_message="U",
                toolkit=kit2,
                max_turns=2,
                scene_cache=cache2,
            )
        )
    assert res2.stop_reason == "service_error"
    assert res2.stop_info is not None and res2.stop_info["discard_scene"] is False
    assert scene2.closed == 0
    cache2.close()


def test_rollout_planner_solve_cancellation_drains_tool_and_blocking_hooks() -> None:
    class _Scene:
        def __init__(self) -> None:
            self.closed = 0

        def close(self) -> None:
            self.closed += 1

    # 1. Cancellation during execute_tool discards scene_cache and marks uncertain.
    started = threading.Event()
    kit = _EpisodeToolkit(slow_event=started)
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="tool_calls",
                )
            ]
        ]
    )
    cancellation = PlannerCancellation()
    cache = SceneCache()
    scene = _Scene()

    def _cancel_once_started(ev: threading.Event, tok: PlannerCancellation) -> None:
        assert ev.wait(timeout=3.0)
        tok.cancel()

    canceller = threading.Thread(
        target=_cancel_once_started, args=(started, cancellation)
    )
    canceller.start()
    try:
        with cache.use("k", lambda: scene):
            res = RolloutPlanner(client=client, model="m").solve(
                system_prompt="S",
                user_message="U",
                toolkit=kit,
                max_turns=2,
                cancellation=cancellation,
                scene_cache=cache,
            )
    finally:
        canceller.join(timeout=3.0)
    assert res.stop_reason == "cancelled"
    assert res.stop_info is not None
    assert res.stop_info["process_interrupted"] is True
    assert res.stop_info["execution_certain"] is False
    assert res.stop_info["discard_scene"] is True
    assert scene.closed == 1

    # 2. Cancellation inside _run_blocking (initial_observation raising ToolCancelled)
    # preserves asyncio.CancelledError so solve() returns cancelled and discards scene.
    init_started = threading.Event()
    kit2 = _EpisodeToolkit(slow_initial_event=init_started)
    cancellation2 = PlannerCancellation()
    cache2 = SceneCache()
    scene2 = _Scene()
    canceller2 = threading.Thread(
        target=_cancel_once_started, args=(init_started, cancellation2)
    )
    canceller2.start()
    try:
        with cache2.use("k", lambda: scene2):
            res2 = RolloutPlanner(client=_StubOpenAIClient([]), model="m").solve(
                system_prompt="S",
                user_message="U",
                toolkit=kit2,
                max_turns=2,
                cancellation=cancellation2,
                scene_cache=cache2,
            )
    finally:
        canceller2.join(timeout=3.0)
    assert res2.stop_reason == "cancelled"
    assert res2.stop_info is not None and res2.stop_info["discard_scene"] is True
    assert scene2.closed == 1

    # 3. Direct asyncio task cancellation of asolve() also discards scene_cache.
    async def _cancel_asolve_directly() -> None:
        gate = asyncio.Event()

        class _SlowClient:
            base_url = "https://mock.local/v1"

            def __init__(self) -> None:
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def with_options(self, *, max_retries: int = 0) -> _SlowClient:
                del max_retries
                return self

            async def _create(self, **_kwargs: Any) -> Any:
                gate.set()
                await asyncio.sleep(10)

        cache3 = SceneCache()
        scene3 = _Scene()
        with cache3.use("k", lambda: scene3):
            pass  # keep scene3 cached without an outer use() frame
        task = asyncio.create_task(
            RolloutPlanner(client=_SlowClient(), model="m").asolve(
                system_prompt="S",
                user_message="U",
                toolkit=_EpisodeToolkit(solve_on_act=False),
                max_turns=2,
                scene_cache=cache3,
            )
        )
        await gate.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert scene3.closed == 1

    asyncio.run(_cancel_asolve_directly())


def test_rollout_planner_wire_format_verbatim_args_jpeg_envelope_and_guard() -> None:
    events: list[str] = []

    class _SpyGuard:
        def on_opening(
            self,
            initial_observation_text,
            initial_image_cameras,
            validators,
            readonly_tools,
            *,
            max_parallel_read_calls,
        ) -> None:
            del initial_observation_text, validators, readonly_tools
            del max_parallel_read_calls
            events.append(f"open:{list(initial_image_cameras)}")

        def validate_call(
            self, name, arguments, *, is_readonly, batch_size
        ) -> tuple[str, str] | None:
            del name, is_readonly, batch_size
            if arguments.get("key") == "blocked":
                return "tool_unseen_view", "Unseen view."
            return None

        def on_tool_result(self, tool_name, text, *, is_readonly) -> None:
            del is_readonly
            events.append(f"result:{tool_name}")

    class _ImgKit(_EpisodeToolkit):
        @tool(readonly=True, parallel_batchable=True)
        def read_sensor(self, key: str) -> ToolResult:
            """Read sensor key."""
            return ToolResult(data={"key": key}, images=[b"\xff\xd8\xff\xe0jpeg"])

    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="c1",
                            name="read_sensor",
                            arguments='{ "key" : "blocked" }',
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="c2",
                            name="read_sensor",
                            arguments='{ "key" : "ok" }',
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    kit = _ImgKit(
        initial_obs=ToolResult(
            data={"images": [{"camera": "cam_a"}]},
            images=[b"\x89PNG\r\n\x1a\n" + b"\x00" * 16],
        ),
        solve_on_act=False,
    )
    planner = RolloutPlanner(
        client=client,
        model="m",
        compaction=None,
        max_output_retries=1,
        tool_guard_factory=_SpyGuard,
        tool_image_envelope=TAGGED_TOOL_IMAGE_ENVELOPE,
    )
    res = asyncio.run(
        planner.asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4)
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["protocol_error_kinds"] == ["tool_unseen_view"]
    assert events == ["open:['cam_a']", "result:read_sensor"]

    turn2_asst = [
        m for m in client.calls[1]["messages"] if m.get("role") == "assistant"
    ]
    assert turn2_asst[-1]["tool_calls"][0]["function"]["arguments"] == (
        '{ "key" : "blocked" }'
    )

    turn3_msgs = client.calls[2]["messages"]
    turn3_asst = [m for m in turn3_msgs if m.get("role") == "assistant"]
    assert (
        turn3_asst[-1]["tool_calls"][0]["function"]["arguments"] == '{ "key" : "ok" }'
    )
    trailing_user = turn3_msgs[-1]
    assert trailing_user["role"] == "user"
    text_parts = [
        p["text"] for p in trailing_user["content"] if p.get("type") == "text"
    ]
    image_urls = [
        p["image_url"]["url"]
        for p in trailing_user["content"]
        if p.get("type") == "image_url"
    ]
    assert any("<tool_response>" in text for text in text_parts)
    assert any("</tool_response>" in text for text in text_parts)
    assert any(url.startswith("data:image/jpeg;base64,") for url in image_urls)

    # PlannerResult.messages remains OpenAI Chat Completions dicts with placeholder
    # image URLs (never base64 data URIs).
    assert all(isinstance(msg, dict) and "role" in msg for msg in res.messages)
    result_img_urls = [
        part["image_url"]["url"]
        for msg in res.messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert result_img_urls
    assert all(url.startswith(IMAGE_PLACEHOLDER_PREFIX) for url in result_img_urls)
    assert not any(url.startswith("data:image/") for url in result_img_urls)


def test_rollout_planner_polymorphic_and_direct_prefix_compaction() -> None:
    class _CustomCompaction:
        name = "custom"

        def compact_request(
            self,
            request: RolloutRequest,
            *,
            budget: TokenBudget | int | None = None,
            current_tokens: int | None = None,
            force: bool = False,
        ) -> RolloutRequest | None:
            del budget, current_tokens, force
            return RolloutRequest(
                system=request.system,
                items=(RolloutItem(role="user", parts=(TextPart("trimmed"),)),),
            )

    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"a"}'
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    kit = _EpisodeToolkit(solve_on_act=False)
    res = asyncio.run(
        RolloutPlanner(client=client, model="m", compaction=_CustomCompaction()).asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3
        )
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["compactions"] >= 1
    assert any(
        m.get("role") == "user" and m.get("content") == "trimmed"
        for m in client.calls[-1]["messages"]
    )

    # Direct PrefixCompactionStrategy binds active tool schemas and custom counters.
    seen_texts: list[str] = []
    seen_images: list[bytes] = []

    def _count_text(text: str) -> int:
        seen_texts.append(text)
        return len(text)

    def _count_image(raw: bytes) -> int:
        seen_images.append(raw)
        return 100

    opening_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    tool_jpeg = b"\xff\xd8\xff\xe0jpeg"

    class _ImgKit(_EpisodeToolkit):
        @tool(readonly=True)
        def read_sensor(self, key: str) -> ToolResult:
            """Read sensor key."""
            return ToolResult(data={"key": key}, images=[tool_jpeg])

    client2 = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"a"}'
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=(10, 5, 15, 0),
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    res2 = asyncio.run(
        RolloutPlanner(
            client=client2,
            model="m",
            compaction=PrefixCompactionStrategy(
                PrefixCompactionConfig(
                    max_tokens=10,
                    keep_recent_images=0,
                    keep_recent_thinking=0,
                    preserve_opening_images=True,
                )
            ),
            count_text=_count_text,
            count_image_tokens=_count_image,
        ).asolve(
            system_prompt="Sys",
            user_message="Go",
            toolkit=_ImgKit(
                initial_obs=ToolResult(
                    data={"images": [{"camera": "cam_a"}]}, images=[opening_png]
                ),
                solve_on_act=False,
            ),
            max_turns=3,
        )
    )
    assert res2.stop_reason == "planner_completed"
    assert res2.stats["compactions"] >= 1
    assert any("Read sensor key." in text for text in seen_texts)
    assert opening_png in seen_images


def test_rollout_planner_preflight_enforces_strict_args_schema_atomically() -> None:
    kit = _EpisodeToolkit(solve_on_act=True)
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="read_sensor", arguments='{"key":"a"}'
                        ),
                        _tc_delta(
                            1,
                            call_id="c2",
                            name="read_sensor",
                            arguments='{"key":"b","extra":1}',
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c3", name="act", arguments='{"step": 1.0}'
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c4", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="tool_calls",
                )
            ],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(
            client=client,
            model="m",
            max_output_retries=2,
            max_parallel_read_calls=2,
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4)
    )
    assert res.stop_reason == "success"
    assert res.stats["protocol_error_kinds"] == ["tool_arguments", "tool_arguments"]
    assert res.stats["tool_calls"] == 1
    assert kit.batches_seen == []


@pytest.mark.parametrize("bad_finish_reason", [None, "abort"])
def test_rollout_planner_rejects_incomplete_stream_before_executing_tools(
    bad_finish_reason: str | None,
) -> None:
    kit = _EpisodeToolkit(solve_on_act=True)
    cache = SceneCache()
    closed = [0]

    class _Scene:
        def close(self) -> None:
            closed[0] += 1

    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason=bad_finish_reason,
                )
            ]
        ]
    )
    with pytest.raises(RolloutModelError, match="finish_reason") as exc_info:
        with cache.use("k", _Scene):
            asyncio.run(
                RolloutPlanner(client=client, model="m").asolve(
                    system_prompt="Sys",
                    user_message="Go",
                    toolkit=kit,
                    max_turns=2,
                    scene_cache=cache,
                )
            )
    assert exc_info.value.discard_scene is False
    assert kit.tool_calls_used == 0
    assert closed[0] == 0
    cache.close()


def test_rollout_planner_allows_stop_finish_reason_with_tool_call() -> None:
    kit = _EpisodeToolkit(solve_on_act=True)
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="stop",
                )
            ]
        ]
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m").asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2
        )
    )
    assert res.stop_reason == "success"
    assert kit.tool_calls_used == 1


def test_rollout_planner_checks_budget_exhausted_before_turn_and_before_tools() -> None:
    from rpent.planner.rollout.planner import _context_overflow

    assert _context_overflow("This model's maximum context length is 65536 tokens")
    assert _context_overflow({"code": "context_length_exceeded"})
    assert not _context_overflow("invalid_api_key")

    # 1. Expired before turn 1 -> 0 LLM calls, 0 tool calls.
    kit1 = _EpisodeToolkit(solve_on_act=True)
    client1 = _StubOpenAIClient([])
    res1 = asyncio.run(
        RolloutPlanner(client=client1, model="m").asolve(
            system_prompt="Sys",
            user_message="Go",
            toolkit=kit1,
            max_turns=3,
            budget_exhausted=lambda: True,
        )
    )
    assert res1.stop_reason == "episode_timeout"
    assert res1.stats["turns_used"] == 0
    assert client1.calls == []
    assert kit1.tool_calls_used == 0

    # 2. Expires during LLM streaming -> 1 LLM call, 0 tool calls executed.
    expired = [False]
    kit2 = _EpisodeToolkit(solve_on_act=True)

    class _SlowClient(_StubOpenAIClient):
        async def _create(self, **kwargs: Any) -> Any:
            expired[0] = True
            return await super()._create(**kwargs)

    client2 = _SlowClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="tool_calls",
                )
            ]
        ]
    )
    res2 = asyncio.run(
        RolloutPlanner(client=client2, model="m").asolve(
            system_prompt="Sys",
            user_message="Go",
            toolkit=kit2,
            max_turns=3,
            budget_exhausted=lambda: expired[0],
        )
    )
    assert res2.stop_reason == "episode_timeout"
    assert res2.stats["turns_used"] == 1
    assert kit2.tool_calls_used == 0


def test_rollout_planner_incremental_tokens_reuse_strategy_vision_counter() -> None:
    opening_png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (32).to_bytes(4, "big")
        + (32).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00open"
    )
    step_png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (32).to_bytes(4, "big")
        + (32).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00step"
    )
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=4096,
        max_fraction=None,
        max_tokens=1400,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )

    class _ImgResultKit(_EpisodeToolkit):
        @tool
        def act(self, step: int) -> ToolResult:
            """Perform an action."""
            return ToolResult(data={"step": step}, images=[step_png])

    def _run(pass_on_strategy: bool) -> int:
        kit = _ImgResultKit(
            initial_obs=ToolResult(
                data={"images": [{"camera": "cam"}]}, images=[opening_png]
            ),
            solve_on_act=False,
        )
        client = _StubOpenAIClient(
            [
                [
                    _chunk(
                        tool_calls=[
                            _tc_delta(
                                0, call_id="c1", name="act", arguments='{"step": 1}'
                            )
                        ],
                        finish_reason="tool_calls",
                    ),
                    _chunk(usage=(600, 70, 670, 0)),
                ],
                [_chunk(content="Done.", finish_reason="stop")],
            ]
        )
        counter = lambda _img: 2200  # noqa: E731
        planner = (
            RolloutPlanner(
                client=client,
                model="m",
                compaction=PrefixCompactionStrategy(cfg, count_image_tokens_fn=counter),
            )
            if pass_on_strategy
            else RolloutPlanner(
                client=client,
                model="m",
                compaction=cfg,
                count_image_tokens=counter,
            )
        )
        res = asyncio.run(
            planner.asolve(
                system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3
            )
        )
        return int(res.stats["compactions"])

    assert _run(pass_on_strategy=True) == _run(pass_on_strategy=False) == 1


def test_rollout_planner_stops_on_tool_cancelled_without_counting_or_looping() -> None:
    kit = _EpisodeToolkit(solve_on_act=False)
    kit.cancel_active_and_wait()
    cache = SceneCache()
    closed = [0]

    class _Scene:
        def close(self) -> None:
            closed[0] += 1

    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(0, call_id="c1", name="act", arguments='{"step": 1}')
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Should not be requested.", finish_reason="stop")],
        ]
    )
    with cache.use("k", _Scene):
        res = asyncio.run(
            RolloutPlanner(client=client, model="m").asolve(
                system_prompt="Sys",
                user_message="Go",
                toolkit=kit,
                max_turns=3,
                scene_cache=cache,
            )
        )
    assert res.stop_reason == "cancelled"
    assert res.stop_info is not None
    assert res.stop_info["process_interrupted"] is True
    assert res.stop_info["discard_scene"] is True
    assert res.stats["turns_used"] == 1
    assert res.stats["tool_calls"] == 0
    assert len(client.calls) == 1
    assert closed[0] == 1


def test_rollout_planner_supports_schema_only_tool_spec() -> None:
    from rpent.tools import ToolSpec

    seen: list[int] = []

    class _SchemaOnlyKit(Toolkit):
        _capture_observations = False

        def __init__(self) -> None:
            super().__init__(dashboard_events=NullDashboardEventSink(), memory=None)
            spec = ToolSpec(
                name="ping",
                description="Ping a target.",
                _input_schema={
                    "type": "object",
                    "properties": {"count": {"type": "integer", "minimum": 1}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
            )
            self.add_tool(
                spec.bind(
                    lambda count: (
                        seen.append(count),
                        ToolResult(data={"pong": count}),
                    )[1]
                )
            )

        def _register_common_tools(self) -> None:
            return

    kit = _SchemaOnlyKit()
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="ping", arguments='{"count": 2}'
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m").asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3
        )
    )
    assert res.stop_reason == "planner_completed"
    assert seen == [2]


def test_rollout_planner_uses_tool_result_image_metadata_for_opening_cameras() -> None:
    from rpent.tools.media import CameraMetadata

    seen_cameras: list[list[str]] = []

    class _CameraGuard:
        def on_opening(
            self,
            initial_observation_text,
            initial_image_cameras,
            validators,
            readonly_tools,
            *,
            max_parallel_read_calls,
        ) -> None:
            del initial_observation_text, validators, readonly_tools
            del max_parallel_read_calls
            seen_cameras.append(list(initial_image_cameras))

        def validate_call(self, name, arguments, *, is_readonly, batch_size):
            del name, arguments, is_readonly, batch_size
            return None

        def on_tool_result(self, tool_name, text, *, is_readonly) -> None:
            del tool_name, text, is_readonly

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    kit = _EpisodeToolkit(
        initial_obs=ToolResult.from_images(
            data={"step": 0},
            images=[
                (
                    png,
                    CameraMetadata(
                        camera="agentview",
                        step=0,
                        image_shape=(1, 1),
                        media_type="image/png",
                    ),
                ),
                (
                    png,
                    CameraMetadata(
                        camera="wrist",
                        step=0,
                        image_shape=(1, 1),
                        media_type="image/png",
                    ),
                ),
            ],
        ),
        solve_on_act=False,
    )
    client = _StubOpenAIClient([[_chunk(content="Done.", finish_reason="stop")]])
    res = asyncio.run(
        RolloutPlanner(
            client=client, model="m", compaction=None, tool_guard_factory=_CameraGuard
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2)
    )
    assert res.stop_reason == "planner_completed"
    assert seen_cameras == [["agentview", "wrist"]]
    opening = client.calls[0]["messages"][1]["content"]
    opening_texts = [p["text"] for p in opening if p.get("type") == "text"]
    assert any('camera="agentview"' in t for t in opening_texts)
    assert any('camera="wrist"' in t for t in opening_texts)


def test_rollout_planner_plain_toolkit_parallel_batchable_without_overrides() -> None:
    """A plain Toolkit with @tool(readonly=True, parallel_batchable=True) batches natively."""
    seen: list[str] = []

    class _PlainBatchKit(Toolkit):
        def __init__(self) -> None:
            super().__init__(memory=None, include_common_tools=False)
            self.add_tool(self.probe)

        @tool(readonly=True, parallel_batchable=True)
        def probe(self, target: str) -> ToolResult:
            """Inspect target."""
            seen.append(target)
            return ToolResult(data={"target": target})

    kit = _PlainBatchKit()
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c1", name="probe", arguments='{"target":"cup"}'
                        ),
                        _tc_delta(
                            1, call_id="c2", name="probe", arguments='{"target":"mug"}'
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m", max_parallel_read_calls=2).asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3
        )
    )
    assert client.calls[0]["parallel_tool_calls"] is True
    assert seen == ["cup", "mug"]
    assert res.stop_reason == "planner_completed"
    assert res.stats["parallel_read_turns"] == 1
    assert res.stats["parallel_read_calls_total"] == 2
    assert res.stats["tool_calls"] == 2
    kit.close()


def test_rollout_planner_turn2_malformed_json_args_and_preserve_finish_reason() -> None:
    """Turn 1 malformed JSON arguments must round-trip verbatim in Turn 2 wire history."""
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="",
                            name="read_sensor",
                            arguments='{"bad": ',
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="",
                            name="act",
                            arguments='{"step": 1}',
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
        ]
    )
    kit = _EpisodeToolkit(solve_on_act=True)
    planner = RolloutPlanner(
        client=client,
        model="m",
        compaction=None,
        preserve_finish_reason=True,
        max_output_retries=1,
    )
    res = asyncio.run(
        planner.asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3)
    )
    assert res.stop_reason == "success"
    assert res.stats["protocol_error_kinds"] == ["tool_arguments"]
    assert client.calls[0]["extra_body"] == {"preserve_finish_reason": True}

    # Turn 2 wire history must carry the raw malformed JSON string verbatim
    # and synthesized fallback ID call_1_0.
    turn2_asst = [
        m for m in client.calls[1]["messages"] if m.get("role") == "assistant"
    ]
    assert len(turn2_asst) == 1
    assert turn2_asst[0]["tool_calls"][0]["id"] == "call_1_0"
    assert turn2_asst[0]["tool_calls"][0]["function"]["arguments"] == '{"bad": '

    # Turn 2 retry feedback must pair with call_1_0 without duplicating retry footer.
    turn2_tool = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert len(turn2_tool) == 1
    assert turn2_tool[0]["tool_call_id"] == "call_1_0"
    assert turn2_tool[0]["content"].count("Fix the errors and try again.") == 1

    # Final PlannerResult.messages has deterministic non-colliding IDs call_1_0 and call_2_0.
    asst_ids = [
        tc["id"]
        for m in res.messages
        if m.get("role") == "assistant"
        for tc in m.get("tool_calls", ())
    ]
    assert asst_ids == ["call_1_0", "call_2_0"]


def test_rollout_planner_tool_call_id_fallback_and_duplicate_rejection() -> None:
    """Missing IDs synthesize collision-free fallback IDs; duplicate IDs trigger retry."""
    client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="",
                            name="read_sensor",
                            arguments='{"key":"a"}',
                        ),
                        _tc_delta(
                            1,
                            call_id="call_1_0",
                            name="read_sensor",
                            arguments='{"key":"b"}',
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    kit = _EpisodeToolkit(solve_on_act=False)
    res = asyncio.run(
        RolloutPlanner(
            client=client, model="m", compaction=None, max_parallel_read_calls=4
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3)
    )
    assert res.stop_reason == "planner_completed"
    asst_ids = [
        tc["id"]
        for m in res.messages
        if m.get("role") == "assistant"
        for tc in m.get("tool_calls", ())
    ]
    assert asst_ids == ["call_1_0_", "call_1_0"]
    tool_ids = [m["tool_call_id"] for m in res.messages if m.get("role") == "tool"]
    assert tool_ids == ["call_1_0_", "call_1_0"]

    # Explicit duplicate model-supplied IDs are rejected with tool_parallel_violation.
    dup_client = _StubOpenAIClient(
        [
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0,
                            call_id="dup",
                            name="read_sensor",
                            arguments='{"key":"a"}',
                        ),
                        _tc_delta(
                            1,
                            call_id="dup",
                            name="read_sensor",
                            arguments='{"key":"b"}',
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            ],
        ]
    )
    dup_res = asyncio.run(
        RolloutPlanner(
            client=dup_client,
            model="m",
            compaction=None,
            max_parallel_read_calls=4,
            max_output_retries=0,
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3)
    )
    assert dup_res.stop_reason == "tool_parallel_violation"


def test_rollout_planner_zero_chunk_stream_maps_to_rollout_model_error() -> None:
    """0-chunk empty stream maps to RolloutModelError without discarding scene."""
    kit = _EpisodeToolkit(solve_on_act=True)
    cache = SceneCache()
    closed = [0]

    class _Scene:
        def close(self) -> None:
            closed[0] += 1

    client = _StubOpenAIClient([[]])
    with pytest.raises(RolloutModelError, match="finish_reason") as exc_info:
        with cache.use("k", _Scene):
            asyncio.run(
                RolloutPlanner(client=client, model="m").asolve(
                    system_prompt="Sys",
                    user_message="Go",
                    toolkit=kit,
                    max_turns=2,
                    scene_cache=cache,
                )
            )
    assert exc_info.value.discard_scene is False
    assert exc_info.value.status_code is None
    assert kit.tool_calls_used == 0
    assert closed[0] == 0
    cache.close()


def test_rollout_planner_import_stays_lightweight() -> None:
    harness_pkg = "_".join(("pydantic", "ai", "harness"))
    forbidden = (
        "openai",
        "pydantic_ai",
        harness_pkg,
        "rpent.planner.context",
        "rpent.planner.stateless",
        "rpent.planner.codex_lento",
        "rpent.cli",
        "PIL",
        "numpy",
        "imageio",
        "rpent.tools.toolkit",
    )
    code = (
        "import json, sys; "
        "import rpent.planner.rollout; "
        f"forbidden = {forbidden!r}; "
        "loaded = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in forbidden)); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout) == []
