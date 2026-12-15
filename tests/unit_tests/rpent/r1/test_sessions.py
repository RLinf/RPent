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

"""Exercise the HTTP boundary, exclusive ownership and idle recovery."""

from __future__ import annotations

import asyncio
import base64
import threading
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import Mock

import httpx
import pytest

from rpent.r1.client import EpisodeClient, EpisodeError
from rpent.r1.scene import SceneCache
from rpent.r1.server import EpisodeService, OpenRequest, create_app
from rpent.r1.wire import (
    pack_execute_batch_response,
    pack_execute_response,
    unpack_execute_batch_response,
    unpack_execute_response,
)
from rpent.tools import ToolResult


class Episode:
    init_state_id = 2
    finalize_on_exit = False
    infrastructure_error = None
    truncated = False
    sam3_service_errors = ()

    def __init__(self):
        self.calls = []
        self.threads = []
        self.closed = 0
        self.failure = False
        self.ended = False

    @contextmanager
    def open(self, task, **options):
        self.threads.append(threading.get_ident())
        if self.failure:
            raise ValueError("bad task")
        try:
            yield self
        finally:
            self.threads.append(threading.get_ident())
            self.closed += 1

    def render_prompts(self, **kw):
        return "tools", "task"

    def tool_schemas(self):
        return []

    def initial_observation(self):
        return ToolResult(data={"images": [{"camera": "wrist"}]}, images=[b"png"])

    def progress(self):
        return 0.25

    def solved(self):
        return self.ended

    def completion_result(self):
        return {"success": True} if self.ended else None

    def execute_tool(self, name, arguments):
        self.threads.append(threading.get_ident())
        self.calls.append((name, arguments))
        if name == "lose_control":
            return ToolResult(data={"error": "lost"}, execution_uncertain=True)
        if name == "solve":
            self.ended = True
        return ToolResult(data={"name": name}, images=[name.encode()])

    def execute_readonly_batch(self, calls):
        return [self.execute_tool(*call) for call in calls]


@asynccontextmanager
async def connected(episode):
    app = create_app("arm", episode.open)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http,
    ):
        yield http, EpisodeClient(http)


def test_failed_close_is_a_typed_error():
    def disconnect(request):
        raise httpx.ConnectError("lost session", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(disconnect)) as http:
            with pytest.raises(EpisodeError, match="lost session") as error:
                await EpisodeClient(http).close_session("http://sim", "sid")
        assert error.value.kind == "env_close" and not error.value.retryable

    asyncio.run(run())


def test_exclusive_session_and_ordered_receipts():
    kit = Episode()

    async def run():
        async with connected(kit) as (http, client):
            endpoint = "http://test"
            async with client.session(endpoint, {"environment": "arm"}) as (meta, pngs):
                sid = meta["session_id"]
                assert meta["init_state_id"] == 2 and pngs == [b"png"]
                assert meta["image_cameras"] == ["wrist"]
                assert (await client.health(endpoint))["active_sessions"] == 1
                with pytest.raises(EpisodeError, match="429") as busy:
                    await client.open_session(endpoint, {})
                assert busy.value.kind == "env_busy" and busy.value.retryable
                with pytest.raises(EpisodeError, match="404"):
                    await client.execute(endpoint, "other", "solve", {})
                calls = [("segment", {"prompt": "cup"}), ("back_project", {"step": 0})]
                with pytest.raises(EpisodeError, match="422"):
                    await client.execute_batch(endpoint, sid, [calls[0], ("move", {})])
                assert not kit.calls
                scores = iter([0.25, 0.5, 1.0])
                kit.progress = lambda: next(scores)
                receipts = await client.execute_batch(endpoint, sid, calls)
                assert kit.calls == calls
                assert [r["progress_score"] for r, _ in receipts] == [0.25, 0.25]
                assert [imgs for _, imgs in receipts] == [
                    [b"segment"],
                    [b"back_project"],
                ]
                with pytest.raises(EpisodeError, match="422"):
                    await client.execute(endpoint, sid, "finish", {}, finalize=True)
                assert not kit.solved()
                result, _ = await client.execute(endpoint, sid, "solve", {})
                assert result["done"] and result["success"]
                with pytest.raises(EpisodeError, match="409"):
                    await client.execute(endpoint, sid, "solve", {})
            await client.close_session(endpoint, sid)
            assert kit.closed == 1 and len(set(kit.threads)) == 1
            assert (await client.health(endpoint))["active_sessions"] == 0
            assert (
                await http.post(
                    "/sessions/open", json={"task": {"environment": "other"}}
                )
            ).status_code == 422
            assert (
                await http.post(
                    "/sessions/open", json={"task": {}, "output_dir": "/other"}
                )
            ).status_code == 422

    asyncio.run(run())


def test_unknown_action_outcome_closes_session_without_replay():
    kit = Episode()

    async def run():
        async with connected(kit) as (_http, client):
            async with client.session("http://test", {}) as (meta, _):
                with pytest.raises(EpisodeError) as exc:
                    await client.execute(
                        "http://test", meta["session_id"], "lose_control", {}
                    )
                assert exc.value.kind == "execution_uncertain"
                assert not exc.value.retryable
                assert kit.closed == 1
                assert kit.calls == [("lose_control", {})]

    asyncio.run(run())


def test_session_opening_sets_the_parallel_read_limit():
    from rpent.r1.conversation import EpisodeConversation

    kit = Episode()
    kit.tool_schemas = lambda: [
        {"type": "function", "function": {"name": "segment", "parameters": {}}}
    ]

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {}, max_parallel_read_calls=2) as opening,
        ):
            conv = EpisodeConversation.from_session(*opening)
            call = {"name": "segment", "arguments": {"prompt": "cup"}}
            assert conv.validate_batch([call] * 2)[0] is None
            assert conv.validate_batch([call] * 3)[0] == "tool_parallel_violation"

    asyncio.run(run())


def test_open_failure_and_client_exit_reclaim_capacity():
    kit = Episode()

    async def run():
        async with connected(kit) as (http, client):
            kit.failure = True
            with pytest.raises(EpisodeError) as error:
                await client.open_session("http://test", {})
            assert not error.value.retryable
            kit.failure = False
            with pytest.raises(LookupError):
                async with client.session("http://test", {}) as _:
                    raise LookupError
            assert kit.closed == 1
            opened = await http.post("/sessions/open", json={"task": {}})
            assert opened.json()["images_b64"] == [base64.b64encode(b"png").decode()]
        assert kit.closed == 2

    asyncio.run(run())


def test_idle_expiry_does_not_close_next_session(monkeypatch):
    kit = Episode()
    svc = EpisodeService("arm", kit.open, timeout_s=10, options={})
    now = [10.0]
    monkeypatch.setattr("rpent.utils.rpc.rpc_facade.time.monotonic", lambda: now[0])
    old = svc.open(OpenRequest(task={}), False, "old")["session_id"]
    now[0] += 11
    svc.expire()
    assert kit.closed == 1
    second = svc.open(OpenRequest(task={}), False, "new")
    assert old != second["session_id"]
    svc.drop_session(old)
    assert svc.health()["active_sessions"] == 1
    svc.close()
    assert kit.closed == 2


def test_warm_scene_is_exclusive_and_invalidated_on_error():
    slot = SceneCache()
    a, b = Mock(), Mock()
    make = Mock(side_effect=[a, b])
    with slot.use(1, make) as scene:
        assert scene is a
        with pytest.raises(RuntimeError, match="already in use"), slot.use(1, make):
            pytest.fail("double lease")
    with slot.use(1, make) as scene:
        assert scene is a and make.call_count == 1
    with pytest.raises(RuntimeError, match="reset"), slot.use(2, make):
        raise RuntimeError("reset")
    slot.close()
    a.close.assert_called_once_with()
    b.close.assert_called_once_with()


def test_binary_protocol_rejects_partial_and_ambiguous_frames():
    payload = pack_execute_response({"ok": True}, [b"one", b"two"])
    assert unpack_execute_response(payload) == ({"ok": True}, [b"one", b"two"])
    for end in range(len(payload)):
        with pytest.raises(ValueError):
            unpack_execute_response(payload[:end])
    with pytest.raises(ValueError):
        unpack_execute_response(payload + b"x")
    batch = pack_execute_batch_response([{}, {"ok": True}], [[b"abc"], []])
    assert unpack_execute_batch_response(batch) == [({}, [b"abc"]), ({"ok": True}, [])]
    for n in (-1, 0, True, 2):
        with pytest.raises(ValueError):
            unpack_execute_batch_response(
                pack_execute_response({"batch": [{}], "image_counts": [n]}, [b"x"])
            )


@pytest.mark.parametrize("phase", ["reset", "execute"])
def test_cancel_during_native_work_releases_only_the_abandoned_session(phase):
    entered = threading.Event()
    resume = threading.Event()
    kit = Episode()

    def pause():
        entered.set()
        assert resume.wait(5)

    @contextmanager
    def delayed(*args, **kwargs):
        with kit.open(*args, **kwargs) as episode:
            if phase == "reset":
                pause()
            yield episode

    def delayed_action(name, arguments):
        result = Episode.execute_tool(kit, name, arguments)
        pause()
        return result

    kit.execute_tool = delayed_action

    async def run():
        app = create_app("arm", delayed)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as http,
        ):
            client = EpisodeClient(http)
            if phase == "reset":
                request = client.open_session("http://test", {})
            else:
                meta, _ = await client.open_session("http://test", {})
                request = client.execute("http://test", meta["session_id"], "move", {})
            pending = asyncio.create_task(request)
            assert await asyncio.to_thread(entered.wait, 5)
            assert (await http.get("/health")).json()["busy"]
            pending.cancel()
            resume.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert kit.closed == 1
            assert kit.calls == ([("move", {})] if phase == "execute" else [])
            assert len(set(kit.threads)) == 1
            assert (
                await http.post("/sessions/open", json={"task": {}})
            ).status_code == 200

    asyncio.run(run())
    assert kit.closed == 2


def test_main_thread_owns_reset_actions_and_close():
    import signal
    import threading

    from rpent.cli.r1 import _SimulatorThread

    kit = Episode()
    ident = threading.get_ident()
    previous = signal.getsignal(signal.SIGTERM)
    owner = _SimulatorThread()
    app = create_app("arm", kit.open, executor=owner)

    async def request():
        assert ident != threading.get_ident()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://worker"
            ) as http,
        ):
            client = EpisodeClient(http)
            async with client.session("http://worker", {}) as (start, _):
                await client.execute(
                    "http://worker", start["session_id"], "back_project", {}
                )
            assert kit.closed == 1
        assert await asyncio.wrap_future(owner.submit(threading.get_ident)) == ident

    class Server:
        def run(self):
            asyncio.run(request())

        def handle_exit(self, *args):
            raise AssertionError

    owner.serve(Server())
    assert kit.threads == [ident, ident, ident]
    assert signal.getsignal(signal.SIGTERM) == previous


def recording_kit():
    kit = Episode()
    kit.tool_schemas = lambda: [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in ["solve", "view_env"]
    ]
    return kit


@pytest.mark.parametrize("overflow", [False, True])
def test_collect_cli_keeps_the_full_episode_across_r1_compaction(
    tmp_path, monkeypatch, overflow
):
    import json
    import sys

    from rpent.cli.r1 import main

    kit = recording_kit()
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        turn = len(requests)
        if overflow and turn > 6:
            return httpx.Response(
                400, json={"error": {"code": "minimum_output_tokens"}}
            )
        name = "view_env" if turn <= 6 else "solve"
        message = {
            "reasoning_content": f"review {turn}",
            "tool_calls": [{"function": {"name": name, "arguments": "{}"}}],
        }
        return httpx.Response(
            200,
            json={
                "usage": {
                    "prompt_tokens": 48000 if turn == 6 and not overflow else 50,
                    "completion_tokens": 1,
                },
                "choices": [{"message": message, "finish_reason": "tool_calls"}],
            },
        )

    client = httpx.AsyncClient

    @asynccontextmanager
    async def offline(**kwargs):
        app = create_app("arm", kit.open)
        async with (
            app.router.lifespan_context(app),
            client(
                mounts={
                    "http://sim": httpx.ASGITransport(app=app),
                    "http://model": httpx.MockTransport(respond),
                },
                **kwargs,
            ) as http,
        ):
            yield http

    monkeypatch.setattr(httpx, "AsyncClient", offline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent-r1",
            "collect",
            "--endpoint",
            "http://sim",
            "--model-url",
            "http://model/v1",
            "--task",
            '{"seed":2}',
            "--model",
            "test",
            "--context-policy",
            "r1",
            "--output",
            str(tmp_path / "episode"),
        ],
    )
    main()
    record = json.loads((tmp_path / "episode" / "trajectory.json").read_text())
    assert len(requests) == (8 if overflow else 7)
    assert [name for name, _ in kit.calls] == ["view_env"] * 6 + (
        [] if overflow else ["solve"]
    )
    assert kit.closed == 1
    assert record["outcome"]["termination_reason"] == (
        "context_length_exceeded" if overflow else "success"
    )
    assert len(record["compaction_events"]) == 1
    assert [
        m["reasoning_content"]
        for m in requests[-1]["messages"]
        if m.get("reasoning_content")
    ] == [f"review {i}" for i in range(3, 7)]
    assert sum("reasoning_content" in m for m in record["full_messages"]) == len(
        kit.calls
    )
    assert len(record["chains"]) == (1 if overflow else 2)


def test_recorded_replies_share_the_online_contract(tmp_path):
    import json

    from components.tools.flywheel.r1 import export_episodes
    from rpent.r1.conversation import CompactionConfig
    from rpent.r1.recording import collect_episode

    kit = recording_kit()
    destination = tmp_path / "episode"
    replies = iter(["bad", "view_env", "view_env", "solve"])

    async def model(request):
        assert request.headers["authorization"] == "Bearer test"
        query = json.loads(request.content)
        assert any("data:image/png;base64," in str(m) for m in query["messages"])
        name = next(replies)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<think>review</think>",
                            "tool_calls": [
                                {
                                    "id": "same",
                                    "function": {"name": name, "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    async def run():
        app = create_app("arm", kit.open)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                mounts={
                    "http://sim": httpx.ASGITransport(app=app),
                    "http://model": httpx.MockTransport(model),
                }
            ) as http,
        ):
            return await collect_episode(
                http,
                endpoint="http://sim",
                model_url="http://model/v1",
                api_key="test",
                task={"seed": 2},
                model="test",
                max_turns=4,
                output=destination,
                compaction=CompactionConfig(max_messages=3, keep_messages=2),
            )

    outcome = asyncio.run(run())
    assert outcome["success"] and outcome["turns"] == 4
    assert outcome["protocol_error_kinds"] == ["tool_name"]
    assert kit.closed == 1
    assert [n for n, _ in kit.calls] == ["view_env", "view_env", "solve"]
    with pytest.raises(FileExistsError):
        asyncio.run(run())
    for fmt in ("flywheel", "ms_swift", "qwen_hf", "openai_messages"):
        output = tmp_path / fmt
        report = export_episodes(destination, output, format=fmt, require_thinking=True)
        assert report["image_count"] == 2
        rows = [
            json.loads(line)
            for line in (output / "samples.jsonl").read_text().splitlines()
        ]
        if fmt == "flywheel":
            assert len(rows) == 3
            assert [row["target"]["tool_calls"][0]["name"] for row in rows] == [
                "view_env",
                "view_env",
                "solve",
            ]
            assert "review" not in str(rows)
        else:
            assert sum(r["metadata"]["supervised_turns"] for r in rows) == 3
            assert all((output / p).is_file() for r in rows for p in r["images"])
    path = destination / "trajectory.json"
    trajectory = json.loads(path.read_text())
    trajectory["images"] = dict.fromkeys(trajectory["images"], "../not-a-frame.png")
    path.write_text(json.dumps(trajectory))
    rejected = export_episodes(destination, tmp_path / "rejected")
    assert rejected["sample_count"] == 0
    assert "invalid_image_path" in rejected["exclusions"]


@pytest.mark.parametrize(
    "finish,reason",
    [("length", "response_truncated"), ("content_filter", "content_filter")],
)
def test_rejected_response_never_moves_and_finalization_is_idempotent(finish, reason):
    from rpent.r1.episode import Episode as ModelEpisode

    kit = Episode()

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {}) as opening,
        ):
            episode = ModelEpisode(client, "http://test", *opening)
            await episode.step(
                {"tool_calls": [{"function": {"name": "solve", "arguments": {}}}]},
                finish_reason=finish,
            )
            first = await episode.finish()
            assert first == await episode.finish()
            assert not first["success"] and first["termination_reason"] == reason
            assert not kit.calls

    asyncio.run(run())


@pytest.mark.parametrize(
    "finish, expected", [("tool_calls", 1), ("length", 0), ("content_filter", 0)]
)
def test_open_verifier_runs_once_only_at_a_normal_limit(finish, expected):
    from rpent.r1.episode import Episode as ModelEpisode

    kit = recording_kit()
    kit.finalize_on_exit = True

    def grade():
        kit.ended = True
        return ToolResult(data={"verdict": "success", "env_steps": 1})

    kit.finalize_episode = Mock(side_effect=grade)

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {}) as opening,
        ):
            episode = ModelEpisode(client, "http://test", *opening)
            await episode.step(
                {"tool_calls": [{"function": {"name": "view_env", "arguments": "{}"}}]},
                finish_reason=finish,
            )
            first = await episode.finish()
            assert first == await episode.finish()
            assert first["success"] is bool(expected)
            assert kit.finalize_episode.call_count == expected
            if expected:
                assert first["verdict"] == "success"
                assert first["env_steps"] == 1

    asyncio.run(run())


def test_context_limit_does_not_shorten_the_requested_answer(tmp_path):
    from rpent.r1.conversation import CompactionConfig
    from rpent.r1.recording import collect_episode

    kit = Episode()

    async def run():
        async with connected(kit) as (http, _):
            return await collect_episode(
                http,
                endpoint="http://test",
                model_url="http://not-used",
                model="test",
                task={"seed": 2},
                output=tmp_path / "run",
                max_turns=1,
                max_tokens=200,
                compaction=CompactionConfig(context_window=220),
            )

    result = asyncio.run(run())
    assert result["termination_reason"] == "context_length_exceeded"
    assert kit.closed == 1 and not kit.calls


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("valid", [True, False])
def test_json_receipts_preserve_images_and_never_replay(count, valid):
    sent = []

    def respond(req):
        sent.append(req.url.path)
        item = {"text": "view", "images_b64": ["cG5n" if valid else "???"]}
        return httpx.Response(
            200, json=item if count == 1 else {"results": [item] * count}
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            return await EpisodeClient(http).execute_batch(
                "http://sim", "sid", [("view_env", {})] * count
            )

    if valid:
        assert asyncio.run(run()) == [({"text": "view"}, [b"png"])] * count
    else:
        with pytest.raises(EpisodeError) as error:
            asyncio.run(run())
        assert error.value.kind == "tool_infrastructure" and not error.value.retryable
    assert sent == ["/sessions/sid/execute" + ("_batch" if count > 1 else "")]
