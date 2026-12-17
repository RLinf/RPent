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
    argument_hints = {}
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
        self.options = options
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
async def connected(episode, **options):
    app = create_app("arm", episode.open, **options)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http,
    ):
        yield http, EpisodeClient(http)


@pytest.mark.parametrize(
    "failure", [None, ValueError("model"), asyncio.CancelledError()]
)
def test_failed_close_preserves_the_episode_error(failure):
    sent = []

    def disconnect(request):
        sent.append(request.url.path)
        if request.url.path == "/sessions/open":
            return httpx.Response(200, json={"session_id": "sid"})
        raise httpx.ConnectError("lost session", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(disconnect)) as http:
            with pytest.raises(type(failure) if failure else EpisodeError) as error:
                async with EpisodeClient(http).session("http://sim", {}):
                    if failure:
                        raise failure
        if failure:
            assert error.value is failure
        else:
            assert error.value.kind == "env_close" and not error.value.retryable
        assert sent == ["/sessions/open", "/sessions/sid/close"]

    asyncio.run(run())


def test_exclusive_session_and_ordered_receipts():
    kit = Episode()

    async def run():
        async with connected(kit) as (http, client):
            endpoint = "http://test"
            async with client.session(
                endpoint, {"environment": "arm"}, max_parallel_read_calls=2
            ) as (meta, pngs):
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


def test_invalid_arguments_use_the_robot_hint_only_for_the_retry():
    from rpent.r1.conversation import EpisodeConversation

    kit = tool_kit()
    hint = "Choose a camera on this arm."
    kit.argument_hints = {"view_env": hint}

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {}) as opening,
        ):
            conv = EpisodeConversation.from_session(*opening)
            assert hint not in str(conv.chat_payload())
            error, feedback, _, retry = conv.validate_or_retry_batch(
                [{"name": "view_env", "arguments": "null"}]
            )
            assert error == "tool_arguments" and retry
            assert hint in feedback and hint in conv.wire_messages()[-1]["content"]
            assert not kit.calls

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


def test_bad_first_frame_releases_the_episode():
    kit = Episode()
    kit.initial_observation = Mock(side_effect=KeyError("depth_near"))
    svc = EpisodeService("arm", kit.open, timeout_s=10, options={})
    with pytest.raises(KeyError, match="depth_near"):
        svc.open(OpenRequest(task={}), False, "bad")
    assert kit.closed == 1
    assert svc.health()["active_sessions"] == 0
    svc.close()


def test_idle_expiry_does_not_close_next_session(monkeypatch):
    kit = Episode()
    svc = EpisodeService("arm", kit.open, timeout_s=10, options={})
    now = [10.0]
    monkeypatch.setattr("rpent.r1.server.time.monotonic", lambda: now[0])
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


def test_expiring_session_is_busy_until_native_close_returns():
    closing, release = threading.Event(), threading.Event()

    class SlowClose(Episode):
        @contextmanager
        def open(self, *args, **kwargs):
            with super().open(*args, **kwargs) as kit:
                yield kit
                closing.set()
                assert release.wait(5)

    async def run():
        async with connected(SlowClose(), timeout_s=0.05) as (http, client):
            await client.open_session("http://test", {})
            try:
                assert await asyncio.to_thread(closing.wait, 5)
                assert (await client.health("http://test"))["busy"]
                assert (
                    await http.post("/sessions/open", json={"task": {}})
                ).status_code == 429
            finally:
                release.set()

    asyncio.run(run())


def test_failed_native_close_is_reported_and_quarantines_the_scene():
    scene = Mock()

    @contextmanager
    def broken(task, *, cache, **options):
        with cache.use(1, lambda: scene):
            yield Episode()
        raise RuntimeError("native teardown failed")

    async def run():
        app = create_app("arm", broken)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as http,
        ):
            client = EpisodeClient(http)
            meta, _ = await client.open_session("http://test", {})
            with pytest.raises(EpisodeError) as exc:
                await client.close_session("http://test", meta["session_id"])
            assert exc.value.kind == "env_close"
            assert not (await client.health("http://test"))["healthy"]
            assert (
                await http.post("/sessions/open", json={"task": {}})
            ).status_code == 503
        scene.close.assert_called_once_with()

    asyncio.run(run())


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
    a.close.assert_called_once_with()
    b.close.assert_called_once_with()


def test_switching_tasks_after_a_failed_teardown_requires_restart():
    cache, first, create = SceneCache(), Mock(), Mock()
    first.close.side_effect = RuntimeError("failed to unload")
    with cache.use(1, lambda: first):
        pass
    with pytest.raises(RuntimeError, match="failed to unload"), cache.use(2, create):
        pytest.fail("another scene was created")
    assert not cache.healthy
    first.close.assert_called_once_with()
    create.assert_not_called()


def test_discard_releases_each_scene_once_and_keeps_its_runtime():
    cache, runtime, discard = SceneCache(), Mock(), Mock()
    create = Mock(return_value=runtime)
    for count in (1, 2):
        with (
            pytest.raises(RuntimeError, match="lost"),
            cache.use(1, create, discard=discard),
        ):
            cache.discard()
            raise RuntimeError("lost")
        cache.discard()
        assert discard.call_count == count
        discard.assert_called_with(runtime)
    create.assert_called_once_with()
    runtime.close.assert_not_called()
    cache.close()
    runtime.close.assert_called_once_with()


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

    scene = Mock()

    @contextmanager
    def delayed(*args, cache, **kwargs):
        with cache.use(1, lambda: scene), kit.open(*args, **kwargs) as episode:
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
            scene.close.assert_called_once_with()
            assert kit.calls == ([("move", {})] if phase == "execute" else [])
            assert len(set(kit.threads)) == 1
            assert (
                await http.post("/sessions/open", json={"task": {}})
            ).status_code == 200

    asyncio.run(run())
    assert kit.closed == 2


def test_r1_cli_only_serves_simulator_sessions(monkeypatch, capsys):
    from rpent.cli.r1 import main

    monkeypatch.setattr("sys.argv", ["rpent-r1", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert (
        "serve" in help_text
        and "collect" not in help_text
        and "export" not in help_text
    )


@pytest.mark.parametrize(
    ("robot", "port", "timeout", "error"),
    [
        ("sim", "0", "10", "--port"),
        ("sim", "65536", "10", "--port"),
        ("sim", "8000", "nan", "--session-timeout"),
        ("sim", "8000", "0", "--session-timeout"),
        ("unknown", "8000", "10", "Unknown robot"),
        ("no_r1", "8000", "10", "does not provide simulated"),
        ("hardware", "8000", "10", "does not provide simulated"),
        ("sim", "8000", "10", None),
    ],
)
def test_serve_only_starts_a_simulated_episode_factory(
    monkeypatch, capsys, robot, port, timeout, error
):
    from types import SimpleNamespace

    from rpent.cli.r1 import main
    from rpent.robots import base

    monkeypatch.setattr(
        "sys.argv",
        [
            "rpent-r1",
            "serve",
            "--robot",
            robot,
            "--port",
            port,
            "--session-timeout",
            timeout,
            "--host",
            "127.0.0.2",
            "--sam3-endpoint",
            "http://127.0.0.1:8800",
        ],
    )
    monkeypatch.setattr(base, "enumerate_robots", lambda: ["sim", "hardware", "no_r1"])
    episode = Episode()
    monkeypatch.setattr(
        base,
        "get_robot_spec",
        lambda name: SimpleNamespace(
            is_real_robot=name == "hardware",
            open_episode=None if name == "no_r1" else episode.open,
        ),
    )
    serve = Mock()
    build = Mock(wraps=create_app)
    monkeypatch.setattr("rpent.r1.server.create_app", build)
    monkeypatch.setattr("rpent.cli.r1._SimulatorThread.serve", serve)
    if error:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        assert error in capsys.readouterr().err
        serve.assert_not_called()
    else:
        main()
        config = serve.call_args.args[0].config
        assert (config.host, config.port, config.workers) == ("127.0.0.2", int(port), 1)
        assert build.call_args.kwargs["sam3_endpoint"] == "http://127.0.0.1:8800"
        assert "/sessions/open" in {route.path for route in config.app.routes}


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


def tool_kit():
    kit = Episode()
    kit.tool_schemas = lambda: [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in ["solve", "view_env"]
    ]
    return kit


def test_online_episode_retries_once_and_compacts_before_the_next_action():
    from rpent.r1.compaction import CompactionConfig
    from rpent.r1.episode import Episode as ModelEpisode

    kit = tool_kit()

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {"seed": 2}) as opening,
        ):
            episode = ModelEpisode(
                client,
                "http://test",
                *opening,
                record_history=False,
                compaction=CompactionConfig(max_messages=3, keep_messages=2),
            )
            history = episode.conversation
            for name in ("bad", "view_env", "view_env", "solve"):
                error = await episode.step(
                    {
                        "tool_calls": [
                            {
                                "id": "same",
                                "function": {"name": name, "arguments": "{}"},
                            }
                        ]
                    },
                    finish_reason="tool_calls",
                )
                if name == "bad":
                    assert error == "tool_name" and not kit.calls
                    assert (
                        "Validation feedback" in history.wire_messages()[-1]["content"]
                    )
                if name == "view_env":
                    assert history.maybe_compact()
                    assert history.images() == [b"png", b"view_env"]
                    assert [m["role"] for m in history.wire_messages()[-3:]] == [
                        "assistant",
                        "tool",
                        "user",
                    ]
            return await episode.finish()

    outcome = asyncio.run(run())
    assert outcome["success"] and outcome["turns"] == 4
    assert outcome["protocol_error_kinds"] == ["tool_name"]
    assert kit.closed == 1
    assert [name for name, _ in kit.calls] == ["view_env", "view_env", "solve"]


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

    kit = tool_kit()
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


def test_external_planner_retries_per_streak_and_stops_on_plain_text():
    from rpent.r1.episode import Episode as ModelEpisode

    kit = tool_kit()

    async def run():
        async with (
            connected(kit) as (_, client),
            client.session("http://test", {}) as opening,
        ):
            episode = ModelEpisode(client, "http://test", *opening)
            for name in ("bad", "view_env", "bad"):
                error = await episode.step(
                    {"tool_calls": [{"function": {"name": name, "arguments": "{}"}}]},
                    finish_reason="tool_calls",
                )
                assert error == ("tool_name" if name == "bad" else None)
                assert episode.reason is None
            assert await episode.step({"content": "done"}, finish_reason="stop") is None
            final = await episode.finish()
            assert final["termination_reason"] == "planner_completed"
            assert not final["success"] and final["invalid_tool_turns"] == 2
            assert kit.calls == [("view_env", {})]

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode, group, expected",
    [("", 5, None), ("stage3", 0, None), ("stage3", 5, 3915118990)],
)
def test_simulator_uses_group_seed_only_for_stage3(monkeypatch, mode, group, expected):
    monkeypatch.setenv("RPENT_SIM2REAL_CONFIG", mode)
    kit = Episode()

    async def run():
        async with connected(kit) as (_, client):
            for cohort in ("first", "second"):
                async with client.session(
                    "http://test",
                    {"task_name": "pick", "seed": 2},
                    sim2real_group_seed=group,
                    cohort_id=cohort,
                ) as (opening, _):
                    assert opening["max_parallel_read_calls"] == 1
                    assert kit.options.get("sim2real_seed") == expected
                    assert "cohort_id" not in kit.options
                    assert "sim2real_group_seed" not in kit.options
        assert kit.closed == 2

    asyncio.run(run())


@pytest.mark.parametrize("already_scored", [False, True])
@pytest.mark.parametrize("verdict", ["success", "failure", "inconclusive"])
def test_step_limit_allows_only_one_pending_verification(already_scored, verdict):
    from rpent.r1.episode import Episode as ModelEpisode

    kit = tool_kit()
    kit.finalize_on_exit = True
    score = {"verdict": verdict, "env_steps": 1}
    kit.solved = lambda: kit.ended and verdict == "success"
    kit.completion_result = lambda: (
        score if kit.ended else ({} if kit.truncated else None)
    )

    def grade():
        kit.ended = True
        kit.truncated = not kit.solved()
        return ToolResult(data=score)

    def step(*_):
        if already_scored:
            return grade()
        kit.truncated = True
        return ToolResult(data={"status": "truncated"})

    kit.execute_tool = Mock(side_effect=step)
    kit.finalize_episode = Mock(side_effect=grade)

    async def run():
        async with (
            connected(kit) as (http, client),
            client.session("http://test", {}) as opening,
        ):
            ep = ModelEpisode(client, "http://test", *opening)
            await ep.step(
                {"tool_calls": [{"function": {"name": "view_env", "arguments": "{}"}}]},
                finish_reason="tool_calls",
            )
            expected = "success" if verdict == "success" else "environment_step_limit"
            assert ep.reason == (
                expected if already_scored else "environment_step_limit"
            )
            # A caller collecting the trajectory needs the last tool observation.
            assert ep.conversation.wire_messages()[-1]["role"] == "tool"
            url = f"/sessions/{ep.session_id}/execute"
            assert (await http.post(url, json={"name": "view_env"})).status_code == 409
            outcome = await ep.finish()
            assert outcome["verdict"] == verdict and outcome["env_steps"] == 1
            assert ep.reason == outcome["termination_reason"] == expected
            assert outcome["success"] is (verdict == "success")
            assert outcome["truncated"] is (verdict != "success")
            assert outcome == await ep.finish()
            assert await client.finalize_episode("http://test", ep.session_id) == (
                verdict,
                1,
                verdict != "success",
            )
            assert (await http.post(url, json={"name": "finish"})).status_code == 409
            assert kit.finalize_episode.call_count == int(not already_scored)
            assert kit.execute_tool.call_count == 1

    asyncio.run(run())


@pytest.mark.parametrize("raised", [True, False])
def test_uncertain_native_operation_discards_warm_scene(raised):
    kit = Episode()
    scenes = [Mock(), Mock()]
    create = Mock(side_effect=scenes)
    original = kit.open

    @contextmanager
    def opened(task, *, cache, **options):
        with cache.use("arm", create), original(task, **options) as episode:
            yield episode

    kit.open = opened
    if raised:
        kit.execute_tool = Mock(side_effect=RuntimeError("lost control"))

    async def run():
        async with connected(kit) as (_, client):
            async with client.session("http://test", {}) as (meta, _):
                with pytest.raises(RuntimeError if raised else EpisodeError):
                    await client.execute(
                        "http://test", meta["session_id"], "lose_control", {}
                    )
                scenes[0].close.assert_called_once_with()
            async with client.session("http://test", {}):
                assert create.call_count == 2

    asyncio.run(run())
