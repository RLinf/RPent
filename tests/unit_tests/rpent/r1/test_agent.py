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


"""Exercise the native API agent against a local streaming transport."""

import asyncio
import io
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from PIL import Image

from rpent.r1.agent import R1ModelError, run_r1_session
from rpent.r1.client import EpisodeClient, EpisodeError
from rpent.r1.compaction import R1_CONTEXT, next_prompt_tokens
from rpent.r1.episode import Episode


def _png(n):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (n, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _call(name, index=0, args=None):
    return {
        "id": f"call_{index}_0",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args or {})},
    }


def _response(i, finish, calls, length, *, padded=False):
    delta = {
        "role": "assistant",
        "reasoning_content": f"thought-{i}",
        "content": None if calls else "done",
    }
    if padded:
        delta.update(content="\n hello \n", reasoning_content=f"\n thought-{i}\n")
    if calls is None:
        delta = {"role": "assistant", "content": None}
    if calls:
        delta["tool_calls"] = [dict(c, index=j) for j, c in enumerate(calls)]
    chunk = {
        "id": f"chatcmpl-{i}",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "qwen",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": length,
            "completion_tokens": 32,
            "total_tokens": length + 32,
        },
    }
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n",
    )


def _opening(**settings):
    tools = []
    for name, arg in [
        ("view_env", None),
        ("segment", "prompt"),
        ("back_project", "mask_id"),
    ]:
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        if arg:
            schema["properties"][arg] = {"type": "string"}
            schema["required"] = [arg]
        tools.append(
            {
                "type": "function",
                "function": {"name": name, "parameters": schema},
            }
        )
    return {
        "session_id": "one",
        "system_prompt": "system",
        "user_message": "task",
        "initial_observation": "opening",
        "image_cameras": ["front"],
        "tools": tools,
        "environment": "libero",
        "done": False,
        **settings,
    }


def _episode(**options):
    return Episode(
        AsyncMock(spec=EpisodeClient),
        "http://test",
        _opening(),
        [_png(0)],
        compaction=R1_CONTEXT,
        max_output_retries=options.pop("max_output_retries", 0),
        **options,
    )


def _run(turns, *, limit=12, outcome=None, failure=None, episode=None):
    episode = episode or _episode()
    history = episode.conversation
    requests, batches = [], []

    def reply(request):
        assert request.url.path == "/sessions/one/v1/chat/completions"
        body = json.loads(request.content)
        assert body["tools"] == history.tools
        assert body["preserve_finish_reason"] is True
        assert body["stream"] is True
        i = len(requests)
        requests.append(body)
        finish, calls, tokens = turns[i]
        if finish in ("overflow", "minimum_output_tokens"):
            code = "context_length_exceeded" if finish == "overflow" else finish
            return httpx.Response(
                400,
                json={"error": {"message": "limit", "code": code}},
            )
        if finish == "overflow_text":
            return httpx.Response(
                400, json={"error": {"message": "maximum context length exceeded"}}
            )
        if finish == "gone":
            return httpx.Response(410, json={"error": {"message": "discarded"}})
        if finish == "bad":
            return httpx.Response(400, json={"error": {"message": "bad request"}})
        if failure == "padded":
            return _response(i, finish, calls, tokens, padded=True)
        return _response(i, finish, calls, tokens)

    async def execute_batch(endpoint, sid, calls):
        assert endpoint == "http://test" and sid == "one"
        batches.append(calls)
        await asyncio.sleep(0)
        if failure == "tool":
            assert len(batches) == 1
            raise ConnectionError("failed batch")
        if failure == "second_receipt":
            return [
                ({"text": "first", "done": False}, [_png(1)]),
                (
                    {
                        "text": "second",
                        "done": False,
                        "sam3_service_errors": ["timeout"],
                    },
                    [],
                ),
            ]
        if outcome is not None:
            return [({"text": "terminal", "done": True, **outcome}, [])]
        if len(calls) > 1:
            return [
                ({"text": args["prompt"], "done": False}, [_png(j + 1)])
                for j, (_, args) in enumerate(calls)
            ]
        i = len(batches)
        return [({"text": json.dumps({"step": i}), "done": False}, [_png(i)])]

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(reply), trust_env=False
        ) as client:
            try:
                episode.client.execute_batch.side_effect = execute_batch
                api = AsyncOpenAI(
                    base_url="http://test/sessions/one/v1",
                    http_client=client,
                    api_key="test",
                    timeout=30,
                )
                return await run_r1_session(
                    episode=episode,
                    model_client=api,
                    max_turns=limit,
                    max_tokens=8192,
                    budget_exhausted=lambda: failure == "budget",
                )
            finally:
                assert not client.is_closed

    result = asyncio.run(run())
    return requests, batches, result


def test_r1_wire_matches_retained_history_across_compaction():
    calls = [_call("view_env", i) for i in range(7)]
    turns = [
        ("tool_calls", [call], 49000 if i == 5 else 200) for i, call in enumerate(calls)
    ]
    requests, batches, result = _run(turns, limit=7)
    assert result.stop_reason == "request_limit"
    assert len(requests) == len(batches) == result.stats["turns_used"] == 7
    history = _episode().conversation
    for i, req in enumerate(requests):
        if i == 6:
            assert history.maybe_compact(current_tokens=49032)
        assert req["messages"] == history.wire_messages(inline_base64=True)
        history.append_assistant(
            reasoning_content=f"thought-{i}", tool_calls=[calls[i]]
        )
        history.append_tool_result(
            tool_name="view_env",
            tool_call_id=calls[i]["id"],
            text=json.dumps({"step": i + 1}),
            images=[_png(i + 1)],
        )


@pytest.mark.parametrize(
    "outcome,reason",
    [
        ({"status": "completed", "success": True, "truncated": False}, "success"),
        (
            {"status": "completed", "success": False, "truncated": True},
            "environment_step_limit",
        ),
        ({"status": "error", "reason": "infrastructure_error"}, "infrastructure_error"),
    ],
)
def test_r1_ends_at_native_terminal(outcome, reason):
    requests, batches, result = _run(
        [("tool_calls", [_call("view_env")], 200)], limit=1, outcome=outcome
    )
    assert len(requests) == len(batches) == 1
    assert result.stop_reason == reason and result.finish_result["done"]
    assert result.finish_result["status"] == outcome["status"]


@pytest.mark.parametrize(
    "finish,calls,reason",
    [
        ("content_filter", [_call("view_env")], "content_filter"),
        ("content_filter", None, "content_filter"),
        ("length", None, "response_truncated"),
        ("length", [], "response_truncated"),
        ("length", [_call("view_env")], "response_truncated"),
        (
            "tool_calls",
            [_call("view_env"), _call("view_env", 1)],
            "tool_parallel_violation",
        ),
        (
            "tool_calls",
            [_call("segment", args={"prompt": "a"}), _call("segment", 1)],
            "tool_arguments",
        ),
        (
            "tool_calls",
            [{**_call("view_env"), "function": {"name": "view_env", "arguments": "{"}}],
            "tool_arguments",
        ),
        ("tool_calls", [_call("read_image")], "tool_name"),
        (
            "tool_calls",
            [_call("segment", i, {"prompt": "cup"}) for i in range(9)],
            "tool_parallel_violation",
        ),
        (
            "tool_calls",
            [
                _call("segment", 0, {"prompt": "cup"}),
                _call("back_project", 1, {"mask_id": "seen"}),
            ],
            "tool_unknown_mask_id",
        ),
    ],
)
def test_r1_rejects_whole_turn_before_dispatch(finish, calls, reason):
    requests, batches, result = _run(
        [(finish, calls, 200)], episode=_episode(max_parallel_read_calls=8)
    )
    assert len(requests) == 1 and not batches
    assert result.stop_reason == reason


@pytest.mark.parametrize(
    "second,expected",
    [("stop", "planner_completed"), ("overflow", "context_length_exceeded")],
)
@pytest.mark.parametrize("code", ["overflow", "minimum_output_tokens", "overflow_text"])
def test_r1_overflow_only_retries_the_model_once(second, expected, code):
    turns = [("tool_calls", [_call("view_env", i)], 200) for i in range(6)]
    requests, batches, result = _run([*turns, (code, [], 0), (second, [], 200)])
    assert result.stop_reason == expected
    assert len(requests) == 8 and len(batches) == 6
    assert len(requests[-1]["messages"]) < len(requests[-2]["messages"])
    assert requests[-1]["messages"][0:2] == requests[0]["messages"]


@pytest.mark.parametrize("kind,status", [("bad", 400), ("gone", 410)])
def test_model_request_error_is_not_a_sample_or_a_retry(kind, status):
    with pytest.raises(R1ModelError) as exc:
        _run([(kind, [], 0)])
    assert exc.value.status_code == status


@pytest.mark.parametrize("failure", [None, "tool", "budget"])
def test_one_dispatch_per_validated_turn(failure):
    calls = [_call("segment", i, {"prompt": x}) for i, x in enumerate(["cup", "dish"])]
    turns = [("tool_calls", calls, 200), ("tool_calls", [_call("view_env", 2)], 200)]
    if failure == "tool":
        with pytest.raises(ConnectionError, match="failed batch"):
            _run(turns, failure=failure, episode=_episode(max_parallel_read_calls=2))
        return
    requests, batches, result = _run(
        turns, limit=2, failure=failure, episode=_episode(max_parallel_read_calls=2)
    )
    assert requests[0]["parallel_tool_calls"] is True
    assert batches[0] == [
        ("segment", {"prompt": "cup"}),
        ("segment", {"prompt": "dish"}),
    ]
    if failure == "budget":
        assert result.stop_reason == "episode_timeout"
        assert len(requests) == len(batches) == 1
    else:
        assert batches[1:] == [[("view_env", {})]]
        assert [
            json.loads(m["content"])[0]
            for m in requests[1]["messages"]
            if m["role"] == "tool"
        ] == ["cup", "dish"]
        assert result.stats["response_lengths"] == [32, 32]
        assert result.stats["parallel_read_turns"] == 1
        assert result.stats["parallel_read_calls_total"] == 2
        assert result.stats["tool_calls"] == 3


def test_call_ids_are_scoped_to_their_turn_even_after_compaction():
    # Some servers start their call counter from zero on every request.
    turns = [
        ("tool_calls", [_call("view_env")], 62_000 if i == 5 else 200) for i in range(7)
    ]
    requests, _, _ = _run(turns, limit=7)

    def thoughts(req):
        return [
            m.get("reasoning_content")
            for m in req["messages"]
            if m["role"] == "assistant"
        ]

    assert thoughts(requests[2]) == ["thought-0", "thought-1"]
    assert thoughts(requests[-1]) == [
        None,
        "thought-4",
        "thought-5",
    ]


def test_duplicate_ids_within_one_turn_do_not_dispatch():
    call = _call("segment", args={"prompt": "cup"})
    _, batches, result = _run(
        [("tool_calls", [call, call], 200)], episode=_episode(max_parallel_read_calls=2)
    )
    assert not batches
    assert result.stop_reason == "tool_parallel_violation"


def test_single_read_session_disables_parallel_calls_before_dispatch():
    episode = _episode()
    calls = [_call("segment", i, {"prompt": "cup"}) for i in range(2)]
    requests, batches, result = _run([("tool_calls", calls, 200)], episode=episode)
    assert requests[0]["parallel_tool_calls"] is False
    assert not batches
    assert result.stop_reason == "tool_parallel_violation"


def test_failed_read_batch_publishes_no_partial_feedback():
    episode = _episode(max_parallel_read_calls=2)
    calls = [_call("segment", i, args={"prompt": str(i)}) for i in range(2)]
    with pytest.raises(EpisodeError) as exc:
        _run([("tool_calls", calls, 200)], episode=episode, failure="second_receipt")
    assert exc.value.kind == "tool_infrastructure"
    assert episode.conversation.wire_messages()[-1]["role"] == "assistant"


@pytest.mark.parametrize(
    "native, expected",
    [
        ({}, "success"),
        ({"termination_reason": "submit_painting"}, "submit_painting"),
        (
            {"termination_reason": "environment_step_limit", "truncated": True},
            "environment_step_limit",
        ),
    ],
)
def test_terminal_receipt_is_returned_without_another_model_request(native, expected):
    episode = _episode()
    outcome = {
        "success": True,
        "truncated": False,
        "reward": 0.75,
        "task_id": "test",
        **native,
    }
    requests, batches, result = _run(
        [("tool_calls", [_call("view_env")], 200)],
        episode=episode,
        outcome=outcome,
    )
    assert len(requests) == len(batches) == 1
    assert result.finish_result == {"done": True, "text": "terminal", **outcome}
    assert result.finish_result is episode.outcome
    summary = asyncio.run(episode.finish())
    assert result.stop_reason == summary["termination_reason"] == expected
    assert summary["success"] and "task_id" not in summary
    assert episode.conversation.wire_messages()[-1]["role"] == "assistant"


@pytest.mark.parametrize(
    "failure",
    [
        {"sam3_service_errors": ["unavailable"]},
        {"infrastructure_error": "worker lost"},
        {"reward": float("nan")},
        {"done": "false"},
        {"success": "false"},
        {"truncated": "false"},
        {"done": False, "reward": 0.5},
    ],
)
def test_service_failure_takes_precedence_over_success(failure):
    with pytest.raises(EpisodeError) as exc:
        _run(
            [("tool_calls", [_call("view_env")], 200)],
            outcome={"success": True, "truncated": False, **failure},
        )
    assert exc.value.kind == "tool_infrastructure"
    assert not exc.value.retryable


def test_history_normalizes_response_whitespace_before_and_after_compaction():
    turns = [
        ("tool_calls", [_call("view_env", i)], 49000 if i == 5 else 200)
        for i in range(7)
    ]
    requests, _, _ = _run(turns, limit=7, failure="padded")
    for i in (1, 6):
        replies = [m for m in requests[i]["messages"] if m["role"] == "assistant"]
        assert all(m["content"] == "hello" for m in replies)
        assert [
            m["reasoning_content"] for m in replies if "reasoning_content" in m
        ] == [f"thought-{j}" for j in range(max(0, i - 2), i)]


@pytest.mark.parametrize("retry", [False, True])
def test_session_preserves_retry_feedback_and_parallel_image_order(retry):
    episode = _episode(max_parallel_read_calls=2)
    expected = _episode(max_parallel_read_calls=2).conversation
    if retry:
        for conv in (episode.conversation, expected):
            conv.append_assistant(content="missing call")
            conv.append_retry_feedback("use a tool")
    prompts = ["杯子", "dish"]
    calls = [_call("segment", i) for i in range(2)]
    for call, prompt in zip(calls, prompts, strict=True):
        call["function"]["arguments"] = f'{{ "prompt" : "{prompt}" }}'
    requests, batches, _ = _run(
        [("tool_calls", calls, 200), ("stop", [], 200)], episode=episode
    )
    assert requests[0]["messages"] == expected.wire_messages(inline_base64=True)
    assert batches == [
        [("segment", {"prompt": "杯子"}), ("segment", {"prompt": "dish"})]
    ]
    expected.append_assistant(reasoning_content="thought-0", tool_calls=calls)
    for i, prompt in enumerate(prompts):
        expected.append_tool_result(
            tool_name="segment",
            tool_call_id=calls[i]["id"],
            text=prompt,
            images=[_png(i + 1)],
        )
    assert requests[1]["messages"] == expected.wire_messages(inline_base64=True)


def test_invalid_calls_retry_once_per_streak_and_plain_text_stops_without_success():
    bad = ("tool_calls", [_call("segment")], 200)
    ok = ("tool_calls", [_call("view_env", 1)], 240)
    requests, batches, result = _run(
        [bad, ok, bad, ("stop", [], 250)], episode=_episode(max_output_retries=1)
    )
    assert result.stop_reason == "planner_completed"
    assert result.finish_result is None
    assert batches == [[("view_env", {})]]
    assert result.stats["turns_used"] == len(requests) == 4
    assert result.stats["protocol_error_tools"] == ["segment", "segment"]
    for i in (1, 3):
        last = requests[i]["messages"][-2:]
        assert last[0]["tool_calls"][0]["function"]["name"] == "segment"
        assert last[1]["role"] == "user"
        assert "Validation feedback" in last[1]["content"]


@pytest.mark.parametrize("limit, reason", [(1, "request_limit"), (2, "tool_arguments")])
def test_invalid_calls_respect_the_turn_and_retry_limits(limit, reason):
    bad = ("tool_calls", [_call("segment")], 100)
    requests, batches, result = _run(
        [bad, bad], limit=limit, episode=_episode(max_output_retries=1)
    )
    assert not batches and len(requests) == limit
    assert result.stop_reason == reason


@pytest.mark.parametrize(
    "success, reason", [(True, "success"), (False, "environment_step_limit")]
)
def test_terminal_opening_skips_generation_and_tools(success, reason):
    opening = _opening(
        done=True, success=success, truncated=not success, reward=float(success)
    )
    episode = Episode(AsyncMock(), "http://test", opening, [_png(0)])
    requests, batches, result = _run([], episode=episode)
    assert result.stop_reason == episode.reason == reason
    assert result.finish_result == {
        "done": True,
        "success": success,
        "truncated": not success,
        "reward": asyncio.run(episode.finish())["reward"],
    }
    assert result.stats["turns_used"] == result.stats["tool_calls"] == 0
    assert requests == batches == []


def test_trainer_requires_explicit_finish_reason_before_dispatch():
    client = AsyncMock()
    episode = Episode(client, "http://test", _opening(), [])
    message = {"tool_calls": [_call("view_env")]}
    with pytest.raises(TypeError, match="finish_reason"):
        asyncio.run(episode.step(message))
    asyncio.run(episode.step(message, finish_reason="length"))
    assert episode.reason == "response_truncated"
    assert episode.turns == 1
    client.execute_batch.assert_not_awaited()


def test_duplicate_ids_are_local_to_one_reply_on_both_paths():
    client = AsyncMock()
    client.execute_batch.return_value = [({"text": "ok", "done": False}, [])] * 2
    episode = Episode(
        client, "http://test", _opening(max_parallel_read_calls=2), [_png(0)]
    )
    calls = [_call("segment", args={"prompt": item}) for item in ("cup", "plate")]
    requests, batches, _ = _run(
        [("tool_calls", calls, 100), ("stop", [], 10)],
        episode=_episode(max_parallel_read_calls=2, max_output_retries=1),
    )
    error = asyncio.run(episode.step({"tool_calls": calls}, finish_reason="tool_calls"))
    assert error == "tool_parallel_violation"
    assert not batches
    client.execute_batch.assert_not_awaited()
    assert episode.conversation.wire_messages()[-1] == requests[1]["messages"][-1]
    # Calls without provider IDs and IDs reused on later turns are valid.
    calls[0]["id"] = "call_1_1"  # Would collide with the fallback for the second call.
    calls[1].pop("id")
    for _ in range(2):
        assert (
            asyncio.run(episode.step({"tool_calls": calls}, finish_reason="tool_calls"))
            is None
        )
    assert client.execute_batch.await_count == 2
    replies = [m for m in episode.conversation.messages if m.kind == "assistant"]
    assert len(replies) == 3
    for reply in replies[1:]:
        first, second = reply.tool_call_ids
        assert first == "call_1_1"
        assert second and second != first


def test_trainer_prepares_the_same_next_request_as_the_agent():
    client = AsyncMock()
    opening = _opening()
    episode = Episode(client, "http://test", opening, [_png(0)])
    calls = [_call("view_env", i) for i in range(4)]
    calls[1]["id"] = "provider-id"
    requests, _, _ = _run(
        [
            *(
                ("tool_calls", [c], 49_000 if i == 3 else 100)
                for i, c in enumerate(calls)
            ),
            ("stop", [], 10),
        ]
    )
    for i, call in enumerate(calls):
        client.execute_batch.return_value = [
            ({"text": json.dumps({"step": i + 1}), "done": False}, [_png(i + 1)])
        ]
        asyncio.run(
            episode.step(
                {"reasoning_content": f"thought-{i}", "tool_calls": [call]},
                finish_reason="tool_calls",
            )
        )
    history = episode.conversation
    before = history.chat_payload(current_tokens=48_000)
    budget = next_prompt_tokens(history.messages, history.tools, 49_000 + 32)
    after = history.chat_payload(current_tokens=budget)
    assert sum(bool(m.get("reasoning_content")) for m in before["messages"]) == 4
    assert sum(bool(m.get("reasoning_content")) for m in after["messages"]) == 2
    assert after["messages"] == requests[-1]["messages"]
    assert after["tools"] == requests[-1]["tools"]
    assert client.execute_batch.await_count == 4


@pytest.mark.parametrize("at_limit", [True, False])
@pytest.mark.parametrize("verdict", ["success", "failure"])
def test_agent_grades_once_before_closing(at_limit, verdict):
    episode = Episode(
        AsyncMock(spec=EpisodeClient),
        "http://test",
        _opening(finalize_on_exit=True),
        [_png(0)],
    )
    success = verdict == "success"
    episode.client.finalize_episode.return_value = (
        verdict,
        19,
        at_limit and not success,
    )
    requests, batches, result = _run(
        [("tool_calls", [_call("view_env")], 32)],
        limit=1,
        episode=episode,
        outcome=(
            {
                "success": False,
                "truncated": True,
                "termination_reason": "environment_step_limit",
            }
            if at_limit
            else None
        ),
    )
    cause = "environment_step_limit" if at_limit else "request_limit"
    assert result.stop_reason == ("success" if success else cause)
    assert result.finish_result["verdict"] == verdict
    assert result.finish_result["success"] is success
    assert result.finish_result["env_steps"] == 19
    assert len(requests) == len(batches) == 1
    assert asyncio.run(episode.finish())["termination_reason"] == result.stop_reason
    if at_limit:
        assert result.finish_result["termination_reason"] == "environment_step_limit"
    episode.client.finalize_episode.assert_awaited_once_with("http://test", "one")
