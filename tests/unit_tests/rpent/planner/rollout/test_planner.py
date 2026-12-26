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
from rpent.planner.context import (
    BaseContextStrategy,
    MessageContext,
    Request,
)
from rpent.planner.context.prefix_compaction import (
    PrefixCompactionConfig,
    PrefixCompactionStrategy,
)
from rpent.planner.context.reconstructed_history import ReconstructedHistoryStrategy
from rpent.planner.context.types import ImagePart, Item, TextPart
from rpent.planner.rollout import (
    TAGGED_TOOL_IMAGE_ENVELOPE,
    RolloutModelError,
    RolloutPlanner,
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
    for bad_window in (0, -1, True):
        with pytest.raises(ValueError, match="context_window"):
            RolloutPlanner(client=stub, model="m", context_window=bad_window)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="BaseContextStrategy"):
        RolloutPlanner(client=stub, model="m", context_strategy="invalid")  # type: ignore[arg-type]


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
    assert client.calls[0]["parallel_tool_calls"] is True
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
    # list_dir's {{output_dir}} placeholder inside input_schema must be substituted.
    tools_sent = {
        t["function"]["name"]: t["function"] for t in client.calls[0]["tools"]
    }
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
                    reasoning_content="r1 reasoning trace to prune on overflow",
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
    planner = RolloutPlanner(client=client, model="m", context_strategy=cfg)
    result = asyncio.run(
        planner.asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=4)
    )
    assert result.stop_reason == "planner_completed"
    assert result.stats["compactions"] == 1
    assert len(client.calls) == 3

    # Non-overflow HTTP error raises RolloutModelError with discard_scene=False.
    err_client = _StubOpenAIClient([_FakeStatusError(502, "bad gateway")])
    err_planner = RolloutPlanner(client=err_client, model="m", context_strategy=None)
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
        context_strategy=None,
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


def test_rollout_planner_polymorphic_and_direct_prefix_compaction() -> None:
    class _CustomCompaction(BaseContextStrategy[MessageContext]):
        name = "custom"

        def build_request(self, ctx: MessageContext) -> Request:
            return Request(
                system=ctx.request.system,
                items=(Item(role="user", parts=(TextPart("trimmed"),)),),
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
        RolloutPlanner(
            client=client, model="m", context_strategy=_CustomCompaction()
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3)
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["compactions"] >= 1
    assert any(
        m.get("role") == "user" and m.get("content") == "trimmed"
        for m in client.calls[-1]["messages"]
    )

    # Direct PrefixCompactionStrategy binds active tool schemas via TurnContext.tools.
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
            context_strategy=PrefixCompactionStrategy(
                PrefixCompactionConfig(
                    max_tokens=10,
                    keep_recent_images=0,
                    keep_recent_thinking=0,
                    preserve_opening_images=True,
                ),
                count_text=_count_text,
                count_image_tokens_fn=_count_image,
            ),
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

    # Bare PrefixCompactionStrategy(cfg) re-binds planner-level custom token counters.
    rebound_texts: list[str] = []
    rebound_images: list[bytes] = []

    def _planner_count_text(text: str) -> int:
        rebound_texts.append(text)
        return len(text)

    def _planner_count_image(raw: bytes) -> int:
        rebound_images.append(raw)
        return 500

    bare_cfg = PrefixCompactionConfig(
        max_tokens=10,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    bare_strategy = PrefixCompactionStrategy(bare_cfg)
    client3 = _StubOpenAIClient(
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
    res3 = asyncio.run(
        RolloutPlanner(
            client=client3,
            model="m",
            context_strategy=bare_strategy,
            count_text=_planner_count_text,
            count_image_tokens=_planner_count_image,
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
    assert res3.stop_reason == "planner_completed"
    assert res3.stats["compactions"] >= 1
    assert bare_strategy.count_text is None
    assert bare_strategy.count_image_tokens is None
    assert any("Read sensor key." in text for text in rebound_texts)
    assert opening_png in rebound_images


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
                context_strategy=PrefixCompactionStrategy(
                    cfg, count_image_tokens_fn=counter
                ),
            )
            if pass_on_strategy
            else RolloutPlanner(
                client=client,
                model="m",
                context_strategy=cfg,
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


def test_rollout_planner_rejects_event_sourced_strategy() -> None:
    from rpent.planner.rollout.planner import _RolloutHistory

    stub = _StubOpenAIClient([])
    with pytest.raises(ValueError, match="MessageContext"):
        RolloutPlanner(
            client=stub,
            model="m",
            context_strategy=ReconstructedHistoryStrategy(),
        )
    with pytest.raises(ValueError, match="MessageContext"):
        _RolloutHistory(
            system_prompt="Sys",
            user_message="Go",
            tools=[],
            context_strategy=ReconstructedHistoryStrategy(),
        )


def test_rollout_planner_custom_strategy_rewrites_system_prompt() -> None:
    from rpent.planner.rollout.planner import _RolloutHistory

    class _SystemRewriteStrategy(BaseContextStrategy[MessageContext]):
        name = "sys_rewrite"

        def build_request(self, ctx: MessageContext) -> Request:
            return Request(
                system=f"{ctx.request.system} [turn={ctx.turn}]",
                items=ctx.request.items,
            )

    history = _RolloutHistory(
        system_prompt="Base",
        user_message="Go",
        tools=[],
        context_strategy=_SystemRewriteStrategy(),
    )
    history.last_usage = 50
    assert history.compact(tools=[], turn=0) is False
    assert history.system_prompt == "Base"
    assert history.compaction_count == 0
    assert history.last_usage == 0
    assert history.wire_messages()[0] == {"role": "system", "content": "Base [turn=0]"}

    client = _StubOpenAIClient([[_chunk(content="Done.", finish_reason="stop")]])
    kit = _EpisodeToolkit(solve_on_act=False)
    res = asyncio.run(
        RolloutPlanner(
            client=client,
            model="m",
            context_strategy=_SystemRewriteStrategy(),
        ).asolve(system_prompt="Base", user_message="Go", toolkit=kit, max_turns=2)
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["compactions"] == 0
    assert client.calls[0]["messages"][0] == {
        "role": "system",
        "content": "Base [turn=0]",
    }
    assert res.messages[0] == {"role": "system", "content": "Base [turn=0]"}


def test_rollout_planner_unchanged_fresh_tuple_no_count_and_no_400_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.planner.rollout.planner import _RolloutHistory

    class _FreshTupleNoopStrategy(BaseContextStrategy[MessageContext]):
        name = "fresh_tuple_noop"

        def build_request(self, ctx: MessageContext) -> Request:
            return Request(
                system=ctx.request.system,
                items=tuple(m for m in ctx.request.items),
            )

    history = _RolloutHistory(
        system_prompt="Sys",
        user_message="Go",
        tools=[],
        context_strategy=_FreshTupleNoopStrategy(),
    )
    history.last_usage = 123
    assert history.compact(tools=[], force=False, turn=0) is False
    assert history.compaction_count == 0
    assert history.last_usage == 123
    assert history.compact(tools=[], force=True, turn=0) is False
    assert history.compaction_count == 0
    assert history.last_usage == 123

    class _FakeStatusError(Exception):
        def __init__(self, status_code: int, body: str) -> None:
            super().__init__(body)
            self.status_code = status_code
            self.body = body

    monkeypatch.setattr(
        "rpent.planner.rollout.planner._transport_error_types",
        lambda: (_FakeStatusError, (_FakeStatusError,)),
    )
    client = _StubOpenAIClient([_FakeStatusError(400, "context_length_exceeded")])
    kit = _EpisodeToolkit(solve_on_act=False)
    res = asyncio.run(
        RolloutPlanner(
            client=client,
            model="m",
            context_strategy=_FreshTupleNoopStrategy(),
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2)
    )
    assert res.stop_reason == "context_length_exceeded"
    assert res.stats["compactions"] == 0
    assert len(client.calls) == 1

    # Non-shrinking fresh Item on force=True also avoids duplicate HTTP 400 resend.
    class _NonShrinkingStrategy(BaseContextStrategy[MessageContext]):
        name = "non_shrinking"

        def build_request(self, ctx: MessageContext) -> Request:
            if not ctx.force_compact:
                return ctx.request
            return Request(
                system=ctx.request.system,
                items=(Item(role="user", parts=(TextPart("even longer text " * 10),)),),
            )

    client2 = _StubOpenAIClient([_FakeStatusError(400, "context_length_exceeded")])
    res2 = asyncio.run(
        RolloutPlanner(
            client=client2,
            model="m",
            context_strategy=_NonShrinkingStrategy(),
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2)
    )
    assert res2.stop_reason == "context_length_exceeded"
    assert res2.stats["compactions"] == 0
    assert len(client2.calls) == 1


def test_rollout_planner_context_window_scales_default_prefix_compaction() -> None:
    from rpent.planner.rollout.planner import _RolloutHistory

    history = _RolloutHistory(
        system_prompt="Sys",
        user_message="Go",
        tools=[],
        context_window=128_000,
    )
    for i in range(4):
        history.append_assistant(
            content=f"reply {i}",
            reasoning_content=f"thought {i} " * 10,
            tool_calls=[
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "read_sensor", "arguments": '{"key":"a"}'},
                }
            ],
        )
        history.append_tool_result(
            tool_name="read_sensor", tool_call_id=f"c{i}", text=f"ok {i}"
        )
    # 60_000 exceeds default 48K (64K * 0.75) but stays under 96K (128K * 0.75).
    history.last_usage = 60_000
    assert history.compact(tools=[], turn=4) is False
    assert history.compaction_count == 0
    assert history.last_usage == 60_000

    # Once usage exceeds 96K (128K * 0.75), compaction triggers.
    history.last_usage = 100_000
    assert history.compact(tools=[], turn=4) is True
    assert history.compaction_count == 1
    assert history.last_usage == 0


def test_rollout_planner_turn0_force_compact_drops_opening_image(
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

    opening_png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (64).to_bytes(4, "big")
        + (64).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00open"
    )
    client = _StubOpenAIClient(
        [
            _FakeStatusError(400, "maximum context length exceeded"),
            [_chunk(content="Recovered.", finish_reason="stop")],
        ]
    )
    kit = _EpisodeToolkit(
        initial_obs=ToolResult(
            data={"images": [{"camera": "cam_a"}]},
            images=[opening_png],
        ),
        solve_on_act=False,
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m").asolve(
            system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=2
        )
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["compactions"] == 1
    assert len(client.calls) == 2
    retry_user = client.calls[1]["messages"][1]["content"]
    assert not any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in retry_user
    )


def test_rollout_planner_filters_empty_images_and_opening_text() -> None:
    from rpent.planner.rollout.planner import _opening_item, _tool_return_item

    # All-empty text and empty image bytes produce None (no empty TextPart or Item).
    assert _opening_item("", "", [b"", b""], ["cam_0", "cam_1"]) is None

    # Empty image bytes are skipped while preserving camera name alignment.
    valid_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    opening = _opening_item(
        "Go",
        "",
        [b"", valid_png],
        ["cam_empty", "cam_valid"],
    )
    assert opening is not None
    images = [p for p in opening.parts if isinstance(p, ImagePart)]
    texts = [p.text for p in opening.parts if isinstance(p, TextPart)]
    assert len(images) == 1
    assert images[0].data == valid_png
    assert any('camera="cam_valid"' in t for t in texts)
    assert not any("cam_empty" in t for t in texts)

    # Empty user_message with valid image does not emit empty TextPart("").
    img_only = _opening_item("", "", [valid_png], ["cam_only"])
    assert img_only is not None
    assert all(p.text for p in img_only.parts if isinstance(p, TextPart))

    # Tool return filters empty image bytes from both parts and payload references.
    tool_item = _tool_return_item(
        tool_name="read_sensor",
        tool_call_id="c1",
        text="ok",
        images=[b"", valid_png, b""],
        image_envelope=TAGGED_TOOL_IMAGE_ENVELOPE,
    )
    tool_images = [p for p in tool_item.parts if isinstance(p, ImagePart)]
    assert len(tool_images) == 1
    assert tool_images[0].data == valid_png
    assert "See file" in tool_item.parts[0].content  # type: ignore[union-attr]
    assert tool_item.parts[0].content.count("See file") == 1  # type: ignore[union-attr]


def test_rollout_planner_system_rewrite_does_not_accumulate_across_turns_or_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpent.planner.rollout.planner import _RolloutHistory

    class _FakeStatusError(Exception):
        def __init__(self, status_code: int, body: str) -> None:
            super().__init__(body)
            self.status_code = status_code
            self.body = body

    monkeypatch.setattr(
        "rpent.planner.rollout.planner._transport_error_types",
        lambda: (_FakeStatusError, (_FakeStatusError,)),
    )

    class _TrackingRewrite(BaseContextStrategy[MessageContext]):
        name = "tracking_rewrite"

        def __init__(self) -> None:
            self.adapt_calls = 0
            self.seen_systems: list[str] = []

        def adapt_system_prompt(self, system_prompt: str) -> str:
            self.adapt_calls += 1
            return f"{system_prompt} [adapted]"

        def build_request(self, ctx: MessageContext) -> Request:
            self.seen_systems.append(ctx.request.system)
            items = (
                ctx.request.items[:1]
                if ctx.force_compact and len(ctx.request.items) > 1
                else ctx.request.items
            )
            return Request(
                system=f"{ctx.request.system} [turn={ctx.turn}]",
                items=items,
            )

    direct_strat = _TrackingRewrite()
    history = _RolloutHistory(
        system_prompt="Base",
        user_message="Go",
        tools=[],
        context_strategy=direct_strat,
    )
    assert direct_strat.adapt_calls == 1
    assert history.system_prompt == "Base [adapted]"
    assert history.compact(tools=[], turn=0) is False
    assert history.compaction_count == 0
    assert history.wire_messages()[0]["content"] == "Base [adapted] [turn=0]"
    history.append_assistant(
        content="ok",
        reasoning_content=None,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_sensor", "arguments": '{"key":"a"}'},
            }
        ],
    )
    history.append_tool_result(tool_name="read_sensor", tool_call_id="c1", text="val")
    assert history.compact(tools=[], turn=1) is False
    assert history.compaction_count == 0
    assert history.system_prompt == "Base [adapted]"
    assert history.wire_messages()[0]["content"] == "Base [adapted] [turn=1]"
    assert history.compact(tools=[], force=True, turn=2) is True
    assert history.compaction_count == 1
    assert history.system_prompt == "Base [adapted]"
    assert history.wire_messages()[0]["content"] == "Base [adapted] [turn=2]"
    assert direct_strat.adapt_calls == 1
    assert direct_strat.seen_systems == ["Base [adapted]"] * 3

    strat = _TrackingRewrite()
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
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c2", name="read_sensor", arguments='{"key":"b"}'
                        )
                    ],
                    finish_reason="tool_calls",
                )
            ],
            _FakeStatusError(400, "maximum context length exceeded"),
            [_chunk(content="Recovered.", finish_reason="stop")],
        ]
    )
    kit = _EpisodeToolkit(solve_on_act=False)
    res = asyncio.run(
        RolloutPlanner(
            client=client,
            model="m",
            context_strategy=strat,
        ).asolve(system_prompt="Base", user_message="Go", toolkit=kit, max_turns=4)
    )
    assert res.stop_reason == "planner_completed"
    assert strat.adapt_calls == 1
    assert res.stats["compactions"] == 1
    assert [call["messages"][0]["content"] for call in client.calls] == [
        "Base [adapted] [turn=0]",
        "Base [adapted] [turn=1]",
        "Base [adapted] [turn=2]",
        "Base [adapted] [turn=2]",
    ]
    assert all(s == "Base [adapted]" for s in strat.seen_systems)


def test_rollout_planner_preserves_prefix_compaction_subclass_with_planner_counters() -> (
    None
):
    subclass_calls: list[int] = []
    seen_texts: list[str] = []
    seen_images: list[bytes] = []

    class _TrackedPrefix(PrefixCompactionStrategy):
        def build_request(self, ctx: MessageContext) -> Request:
            subclass_calls.append(ctx.turn)
            return super().build_request(ctx)

    def _count_text(text: str) -> int:
        seen_texts.append(text)
        return len(text)

    def _count_image(raw: bytes) -> int:
        seen_images.append(raw)
        return 500

    opening_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    tool_jpeg = b"\xff\xd8\xff\xe0jpeg"

    class _ImgKit(_EpisodeToolkit):
        @tool(readonly=True)
        def read_sensor(self, key: str) -> ToolResult:
            """Read sensor key."""
            return ToolResult(data={"key": key}, images=[tool_jpeg])

    sub = _TrackedPrefix(
        PrefixCompactionConfig(
            max_tokens=10,
            keep_recent_images=0,
            keep_recent_thinking=0,
            preserve_opening_images=True,
        )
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
                    usage=(10, 5, 15, 0),
                )
            ],
            [_chunk(content="Done.", finish_reason="stop")],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(
            client=client,
            model="m",
            context_strategy=sub,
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
    assert res.stop_reason == "planner_completed"
    assert subclass_calls
    assert any("Read sensor key." in text for text in seen_texts)
    assert opening_png in seen_images
    assert sub.count_text is None
    assert sub.count_image_tokens is None


def test_rollout_planner_force_compact_requires_net_token_reduction_not_item_or_system_len(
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
    kit = _EpisodeToolkit(solve_on_act=False)

    # 1. Fewer items on force=True, but higher net tokens -> rejected.
    class _FewerItemsMoreTokens(BaseContextStrategy[MessageContext]):
        name = "fewer_items_more_tokens"

        def build_request(self, ctx: MessageContext) -> Request:
            if not ctx.force_compact:
                return ctx.request
            return Request(
                system=ctx.request.system,
                items=(
                    Item(
                        role="user",
                        parts=(TextPart("MUCH LONGER REPLACEMENT " * 20),),
                    ),
                ),
            )

    client1 = _StubOpenAIClient(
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
            _FakeStatusError(400, "context_length_exceeded"),
        ]
    )
    res1 = asyncio.run(
        RolloutPlanner(
            client=client1, model="m", context_strategy=_FewerItemsMoreTokens()
        ).asolve(system_prompt="Sys", user_message="Go", toolkit=kit, max_turns=3)
    )
    assert res1.stop_reason == "context_length_exceeded"
    assert res1.stats["compactions"] == 0
    assert len(client1.calls) == 2

    # 2. Shorter system prompt on force=True, but inflated items -> rejected.
    class _ShorterSystemMoreTokens(BaseContextStrategy[MessageContext]):
        name = "shorter_system_more_tokens"

        def build_request(self, ctx: MessageContext) -> Request:
            if not ctx.force_compact:
                return ctx.request
            return Request(
                system="S",
                items=(Item(role="user", parts=(TextPart("INFLATED " * 40),)),),
            )

    client2 = _StubOpenAIClient([_FakeStatusError(400, "context_length_exceeded")])
    res2 = asyncio.run(
        RolloutPlanner(
            client=client2, model="m", context_strategy=_ShorterSystemMoreTokens()
        ).asolve(
            system_prompt="Long system " * 10,
            user_message="Go",
            toolkit=kit,
            max_turns=2,
        )
    )
    assert res2.stop_reason == "context_length_exceeded"
    assert res2.stats["compactions"] == 0
    assert len(client2.calls) == 1

    # 3. System already shrunk on force=False; same payload on force=True -> rejected.
    class _AlreadyShrankSystem(BaseContextStrategy[MessageContext]):
        name = "already_shrank_system"

        def build_request(self, ctx: MessageContext) -> Request:
            return Request(system="Base", items=ctx.request.items)

    client3 = _StubOpenAIClient([_FakeStatusError(400, "context_length_exceeded")])
    res3 = asyncio.run(
        RolloutPlanner(
            client=client3, model="m", context_strategy=_AlreadyShrankSystem()
        ).asolve(
            system_prompt="Base " + ("S" * 200),
            user_message="Go",
            toolkit=kit,
            max_turns=2,
        )
    )
    assert res3.stop_reason == "context_length_exceeded"
    assert res3.stats["compactions"] == 0
    assert len(client3.calls) == 1


def test_rollout_planner_non_force_tiny_image_expansion_does_not_count_or_reset_usage() -> (
    None
):
    from rpent.planner.rollout.planner import _RolloutHistory

    opening_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    tiny_png = b"\x89PNG\r\n\x1a\n" + b"\x01" * 16
    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=4,
        context_window=4096,
        max_fraction=None,
        max_tokens=10,
        keep_recent_images=0,
        keep_recent_thinking=0,
        preserve_opening_images=True,
    )
    history = _RolloutHistory(
        system_prompt="Sys",
        user_message="Go",
        tools=[],
        initial_images=[opening_png],
        initial_image_cameras=["cam_0"],
        context_strategy=PrefixCompactionStrategy(
            cfg, count_image_tokens_fn=lambda _raw: 1
        ),
    )
    history.append_assistant(
        content=None,
        reasoning_content=None,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_sensor", "arguments": '{"key":"a"}'},
            }
        ],
    )
    history.append_tool_result(
        tool_name="read_sensor",
        tool_call_id="c1",
        text="ok",
        images=[tiny_png],
    )
    history.last_usage = 500
    assert history.compact(tools=[], force=False, turn=1) is False
    assert history.compaction_count == 0
    assert history.last_usage == 500
    tool_user_msg = history.wire_messages()[-1]
    assert isinstance(tool_user_msg["content"], list)
    assert any(
        part.get("type") == "image_url"
        for part in tool_user_msg["content"]
        if isinstance(part, dict)
    )


def test_rollout_planner_turn1_force_compact_drops_images_after_sliding_short_turn(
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

    opening_png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (512).to_bytes(4, "big")
        + (512).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00open"
    )
    recent_png = (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (256).to_bytes(4, "big")
        + (256).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00rcnt"
    )

    class _MixedKit(_EpisodeToolkit):
        def __init__(self) -> None:
            super().__init__(
                initial_obs=ToolResult(
                    data={"images": [{"camera": "cam_a"}]}, images=[opening_png]
                ),
                solve_on_act=False,
            )
            self.add_tool(self.read_img)

        @tool(readonly=True)
        def read_img(self, label: str) -> ToolResult:
            """Return an image."""
            return ToolResult(data={"label": label}, images=[recent_png])

    cfg = PrefixCompactionConfig(
        max_messages=None,
        keep_messages=2,
        context_window=4096,
        max_fraction=None,
        max_tokens=200,
        keep_recent_images=1,
        keep_recent_thinking=0,
        preserve_opening_images=True,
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
                    usage=(10, 5, 15, 0),
                )
            ],
            [
                _chunk(
                    tool_calls=[
                        _tc_delta(
                            0, call_id="c2", name="read_img", arguments='{"label":"r1"}'
                        )
                    ],
                    finish_reason="tool_calls",
                    usage=(20, 5, 25, 0),
                )
            ],
            _FakeStatusError(400, "maximum context length exceeded"),
            [_chunk(content="Recovered.", finish_reason="stop")],
        ]
    )
    res = asyncio.run(
        RolloutPlanner(client=client, model="m", context_strategy=cfg).asolve(
            system_prompt="Sys", user_message="Go", toolkit=_MixedKit(), max_turns=4
        )
    )
    assert res.stop_reason == "planner_completed"
    assert res.stats["compactions"] == 1
    retry_msgs = client.calls[-1]["messages"]
    assert not any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for msg in retry_msgs
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
    )


def test_rollout_planner_effective_system_prompt_delegates_to_strategy() -> None:
    class _AdaptStrategy(BaseContextStrategy[MessageContext]):
        name = "adapt"

        def adapt_system_prompt(self, system_prompt: str) -> str:
            return f"ADAPTED:{system_prompt}"

        def build_request(self, ctx: MessageContext) -> Request:
            return ctx.request

    adapted = RolloutPlanner(
        client=_StubOpenAIClient([]), model="m", context_strategy=_AdaptStrategy()
    )
    assert adapted.effective_system_prompt("hello") == "ADAPTED:hello"

    default_planner = RolloutPlanner(client=_StubOpenAIClient([]), model="m")
    assert default_planner.effective_system_prompt("hello") == "hello"


def test_rollout_planner_import_stays_lightweight() -> None:
    code = (
        "import json, sys; "
        "import rpent.planner.rollout; "
        "loaded = sorted(m for m in ('openai', 'pydantic_ai', 'PIL', 'numpy', 'imageio', 'rpent.tools.toolkit') if m in sys.modules); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout) == []
