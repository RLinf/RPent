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

"""Offline unit tests for CodexStatelessBackend and Codex isolation helpers."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sys
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rpent.planner.codex import PROVIDER_ID
from rpent.planner.stateless import contracts as c_mod
from rpent.planner.stateless.backends import _codex_config as cfg_mod
from rpent.planner.stateless.backends import codex as codex_mod
from rpent.planner.stateless.backends.codex import CodexStatelessBackend
from rpent.planner.stateless.retry import _is_transient_turn_error
from rpent.planner.utils import http_mcp_server


def _ev(method: str, **payload: Any) -> dict[str, Any]:
    return {"method": method, "payload": payload}


def _mcp_done(code: str, cid: str = "c1", server: str = "rpent") -> dict[str, Any]:
    it = {"type": "mcpToolCall", "server": server, "tool": "python", "id": cid}
    it.update(status="completed", arguments={"code": code})
    return _ev("item/completed", item=it)


def _turn_done(status: str = "interrupted", err: Any = None) -> dict[str, Any]:
    turn = {"status": status, **({"error": err} if err else {})}
    return _ev("turn/completed", turn=turn)


_CAP_ERR = {"message": "Reconnecting", "additional_details": "model is at capacity"}
_CAP_EV = _ev("error", will_retry=True, error=_CAP_ERR)


async def _cap_stream(_i: int, _t: Any):
    yield _CAP_EV
    await asyncio.sleep(5.0)


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "_codex_home"))


def _fake_codex(
    monkeypatch: pytest.MonkeyPatch, scripts: list[Any] | None = None, **opts: Any
) -> types.SimpleNamespace:
    queue = list(scripts or [])
    tel = types.SimpleNamespace(instances=[], threads=[], interrupts=[], attempt=0)
    keys = "deny_all read_only workspace_write full_access none low medium high xhigh"
    enum = types.SimpleNamespace(**{k: k for k in keys.split()})

    async def _hang(stage: str) -> None:
        if opts.get("hang_stage") == stage:
            if entered := opts.get("entered"):
                entered.set()
            await asyncio.sleep(30.0)

    class _Turn:
        def __init__(self, idx: int, script: Any) -> None:
            self.id, self._idx, self._script = f"turn_{idx}", idx, script
            self.interrupted = asyncio.Event()

        async def interrupt(self) -> None:
            tel.interrupts.append(self._idx)
            self.interrupted.set()
            if opts.get("hang_interrupt"):
                await asyncio.sleep(10.0)

        async def stream(self):
            await _hang("stream")
            if isinstance(self._script, list):
                for ev in self._script:
                    yield ev
            elif callable(self._script):
                async for ev in self._script(self._idx, self):
                    yield ev

    class _Thread:
        def __init__(self, idx: int) -> None:
            self.id, self._idx = f"thread_{idx}", idx

        async def turn(self, *_a: Any, **_kw: Any) -> _Turn:
            await _hang("thread_turn")
            return _Turn(self._idx, queue.pop(0) if queue else [])

    class _Codex:
        # Public AsyncCodex surface only; runtime must never touch SDK privates.
        def __init__(self, cfg: Any) -> None:
            self.cfg, self.closed = cfg, False
            tel.instances.append(self)

        async def thread_start(self, **kw: Any) -> _Thread:
            if (err := opts.get("thread_start_error")) is not None:
                raise err
            tel.attempt += 1
            tel.threads.append(dict(kw))
            await _hang("thread_start")
            return _Thread(tel.attempt)

        async def close(self) -> None:
            self.closed = True
            if opts.get("hang_close"):
                await asyncio.sleep(10.0)

    cfg_fields = ("codex_bin", "config_overrides", "cwd", "env", "experimental_api")
    fake_cfg = dataclasses.make_dataclass("_Cfg", [(f, Any, None) for f in cfg_fields])
    v2 = types.ModuleType("openai_codex.generated.v2_all")
    v2.ReasoningEffort = enum  # type: ignore[attr-defined]
    gen = types.ModuleType("openai_codex.generated")
    gen.v2_all = v2  # type: ignore[attr-defined]
    sdk = types.ModuleType("openai_codex")
    sdk.__dict__.update(
        __version__="0.172.0-test",
        JsonRpcError=Exception,
        ApprovalMode=enum,
        Sandbox=enum,
        TextInput=lambda t: {"type": "text", "text": t},
        ImageInput=lambda u: {"type": "image", "url": u},
        CodexConfig=fake_cfg,
        AsyncCodex=_Codex,
    )
    # Restore sys.modules and planner package attr so serial sibling tests keep live bindings.
    if "rpent.planner.codex" not in sys.modules:
        monkeypatch.setitem(sys.modules, "rpent.planner.codex", None)
    monkeypatch.delitem(sys.modules, "rpent.planner.codex", raising=False)
    import rpent.planner as pkg

    monkeypatch.setattr(pkg, "codex", getattr(pkg, "codex", None), raising=False)
    monkeypatch.setitem(sys.modules, "openai_codex", sdk)
    monkeypatch.setitem(sys.modules, "openai_codex.generated", gen)
    monkeypatch.setitem(sys.modules, "openai_codex.generated.v2_all", v2)

    def _mcp(toolkit: Any) -> Any:
        if cb := opts.get("on_mcp"):
            cb(toolkit)
        url = "http://127.0.0.1:0/mcp/"
        return types.SimpleNamespace(
            toolkit=toolkit, url=url, start=lambda: url, stop=lambda: True
        )

    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _mcp)
    return tel


@contextlib.contextmanager
def _backend(out: Path, timeout_s: float = 5.0) -> Iterator[CodexStatelessBackend]:
    b = CodexStatelessBackend(output_dir=out, timeout_s=timeout_s)
    try:
        yield b
    finally:
        b.close()


@contextlib.contextmanager
def _cancel_on(ev: threading.Event, b: CodexStatelessBackend) -> Iterator[None]:
    t = threading.Thread(target=lambda: ev.wait(5.0) and b.cancel(), daemon=True)
    t.start()
    try:
        yield
    finally:
        t.join(timeout=2.0)


def _submit(b: CodexStatelessBackend, turn: int = 1, **kw: Any) -> Any:
    kw.setdefault("images", ())
    return b.submit_turn(
        turn=turn, next_cell_index=turn, system_prompt="SYS", user_text="{}", **kw
    )


def _solve_ping(
    run_dir: Path,
    monkeypatch: Any,
    start_task: bool = False,
    max_turns: int = 2,
    turns_out: list[int] | None = None,
) -> Any:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.planner.stateless.loop import StatelessCodeLoop
    from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
    from rpent.session import EnvState, Payload
    from rpent.tools import Toolkit, ToolResult, tool
    from rpent.utils import logging as log_mod

    run_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(log_mod, "_output_dir", run_dir)
    state = EnvState(run_dir / "env")
    if start_task:
        state.start_task(instruction="Ping", config=Payload("test", {}))

    class _PingTk(Toolkit):
        _capture_observations = False

        @tool
        def ping(self) -> ToolResult:
            return ToolResult(data={"ok": True})

    robot = _PingTk(dashboard_events=NullDashboardEventSink(), state=state, memory=None)
    robot.add_tools((robot.ping,))
    policy = StatelessCodePolicyTools(
        robot, output_dir=run_dir, timeout_s=30.0, max_calls=4
    )
    b = CodexStatelessBackend(output_dir=run_dir / "stateless", timeout_s=5.0)
    if turns_out is not None:
        orig = b.submit_turn
        monkeypatch.setattr(
            b, "submit_turn", lambda **kw: (turns_out.append(kw["turn"]), orig(**kw))[1]
        )
    try:
        args: dict[str, Any] = {"system_prompt": "SYS", "user_message": "Ping"}
        loop = StatelessCodeLoop(backend=b, output_dir=run_dir)
        return loop.solve(toolkit=policy, max_turns=max_turns, **args)
    finally:
        policy.close()
        robot.close()


def test_lazy_import_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "openai_codex", None)
    b = CodexStatelessBackend(model="gpt-6-astra", reasoning_effort="high")
    assert b.model == "gpt-6-astra" and b.reasoning_effort == "high"
    assert b.transport_name == "codex" and not hasattr(b, "attach_capture")
    b.close()
    bad = (({"reasoning_effort": "x"}, "effort"), ({"sandbox": "x"}, "sandbox"))
    for kw, pat in (*bad, ({"timeout_s": 0.0}, "timeout")):
        with pytest.raises(ValueError, match=pat):
            CodexStatelessBackend(**kw)  # type: ignore[arg-type]


def test_submission_bridge() -> None:
    sub = c_mod.CodeSubmission()
    sub.begin(turn=1, next_cell_index=1)
    bridge = codex_mod._SubmissionBridgeToolkit(sub)
    (td,) = bridge.list_tools()
    assert td.name == "python" and td.description == c_mod.PYTHON_TOOL_DESCRIPTION
    assert td.input_schema == c_mod.PYTHON_TOOL_SCHEMA
    assert not bridge.execute_tool("python", {"code": "def bad(:"}).data["accepted"]
    ok = bridge.execute_tool("python", {"code": "x = 1"}).data
    assert ok["accepted"] and ok["cell_id"] == "cell_000001"


def test_ephemeral_turn_images_and_usage(tmp_path: Path, monkeypatch: Any) -> None:
    last = {"input_tokens": 2500, "cached_input_tokens": 1200}
    last.update(output_tokens=180, reasoning_output_tokens=140)

    async def _t1(_i: int, _t: Any):
        item = {"type": "reasoning", "id": "r1", "summary": [{"text": "Align"}]}
        yield _ev("item/completed", item=item)
        b._submission.submit("python", {"code": "x = 1"})
        yield _mcp_done("x = 1", "c1")
        await asyncio.sleep(0.02)
        usage = {"total": {"input_tokens": 0}, "last": last}
        yield _ev("thread/tokenUsage/updated", token_usage=usage)
        yield _turn_done()

    tel = _fake_codex(monkeypatch, [_t1])
    monkeypatch.setattr(codex_mod, "DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S", 0.06)
    png, jpg = b"\x89PNG\r\n\x1a\nA", b"\xff\xd8\xff\xe0B"
    imgs = [
        c_mod.TurnImage("A", png, meta={"camera": "agentview"}),
        c_mod.TurnImage("B", jpg, meta={"camera": "wrist"}),
    ]
    with _backend(tmp_path) as b:
        res = _submit(b, images=imgs)
    assert (res.status, res.code, res.tool_call_id) == ("completed", "x = 1", "c1")
    assert res.input_tokens == 2500 and res.cached_input_tokens == 1200
    assert res.reasoning_output_tokens == 140 and res.metadata["usage_observed"]
    assert (tmp_path / "input-images/turn_0001_00_agentview.png").read_bytes() == png
    assert (tmp_path / "input-images/turn_0001_01_wrist.jpg").read_bytes() == jpg
    assert res.metadata["reasoning"][0]["text"] == "Align"
    assert (
        tel.threads[0]["ephemeral"] and tel.threads[0]["developer_instructions"] == ""
    )
    assert tel.interrupts == [1]


def test_usage_grace_timeout(tmp_path: Path, monkeypatch: Any) -> None:
    async def _t(_i: int, turn_obj: Any):
        b._submission.submit("python", {"code": "x = 2"})
        yield _mcp_done("x = 2", "c2")
        await turn_obj.interrupted.wait()
        yield _turn_done()

    tel = _fake_codex(monkeypatch, [_t])
    monkeypatch.setattr(codex_mod, "DEFAULT_CODEX_POST_ACCEPT_USAGE_WAIT_S", 0.04)
    with _backend(tmp_path) as b:
        res = _submit(b)
    assert res.status == "completed" and res.code == "x = 2"
    assert res.metadata["usage_observed"] is False and tel.interrupts == [1]


@pytest.mark.parametrize(
    "case", ["missing_turn", "wrong_server", "args_mismatch", "failed", "stream_err"]
)
def test_rejects_unconfirmed_accept(
    case: str, tmp_path: Path, monkeypatch: Any
) -> None:
    async def _script(_i: int, _t: Any):
        b._submission.submit("python", {"code": "x = 1"})
        if case == "stream_err":
            yield _ev("error", will_retry=False, message="fatal")
        code = "x = 9" if case == "args_mismatch" else "x = 1"
        srv = "other" if case == "wrong_server" else "rpent"
        yield _mcp_done(code, server=srv)
        if case != "missing_turn":
            st = "failed" if case == "failed" else "completed"
            yield _turn_done(st, {"message": "fail"})

    _fake_codex(monkeypatch, [_script])
    with _backend(tmp_path) as b:
        res = _submit(b)
        assert res.status == "error" and res.code == "x = 1"
        assert res.accepted_cell is not None and not res.retryable and b._needs_reset


def test_cancel_and_post_interrupt_timeout(tmp_path: Path, monkeypatch: Any) -> None:
    _fake_codex(monkeypatch)
    with _backend(tmp_path / "pre") as pre:
        pre.cancel()
        assert _submit(pre).status == "cancelled"

    async def _flood(_i: int, _t: Any):
        b._submission.submit("python", {"code": "x = 1"})
        yield _mcp_done("x = 1")
        for _ in range(30):
            await asyncio.sleep(0.02)
            yield _ev("item/started")

    _fake_codex(monkeypatch, [_flood], hang_interrupt=True, hang_close=True)
    monkeypatch.setattr(codex_mod, "_POST_INTERRUPT_TIMEOUT_S", 0.08)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.05)
    b = CodexStatelessBackend(output_dir=tmp_path / "flood", timeout_s=5.0)
    res = _submit(b)
    with pytest.raises(TimeoutError, match=r"Codex close\(\) timed out"):
        b.close()
    assert res.status == "error" and "post-accept interrupt" in (res.error or "")


def test_timeout_capacity_and_reconnect(tmp_path: Path, monkeypatch: Any) -> None:
    gates: list[c_mod.CodeSubmission] = []

    async def _t1(_i: int, _t: Any):
        gates.append(b._submission)
        await asyncio.sleep(5.0)
        yield _turn_done("completed")

    async def _t2(_i: int, _t: Any):
        assert not gates[0].submit("python", {"code": "STALE = 1"})["accepted"]
        yield _CAP_EV
        await asyncio.sleep(10.0)

    async def _t3(_i: int, _t: Any):
        yield _ev("error", will_retry=True, error={"message": "Connection reset"})
        assert b._submission.submit("python", {"code": "OK = 1"})["accepted"]
        yield _mcp_done("OK = 1", "ok")
        yield _turn_done()

    tel = _fake_codex(monkeypatch, [_t1, _t2, _t3])
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.05)
    with _backend(tmp_path, timeout_s=0.08) as b:
        r1 = _submit(b)
        assert r1.status == "error" and r1.retryable and b._needs_reset
        r2 = _submit(b, timeout_s=5.0)
        assert r2.retryable and r2.metadata["retry_kind"] == "capacity_fast_retry"
        r3 = _submit(b, timeout_s=5.0)
        assert r3.status == "completed" and r3.code == "OK = 1"
        assert r3.metadata["retries"] == 1
    assert len(tel.instances) == 3 and all(i.closed for i in tel.instances[:2])


def test_capacity_closes_gate_before_interrupt(
    tmp_path: Path, monkeypatch: Any
) -> None:
    late: list[dict[str, Any]] = []

    _fake_codex(monkeypatch, [_cap_stream])
    orig_int = CodexStatelessBackend._safe_interrupt

    async def _int_late(turn_obj: Any, **kw: Any) -> None:
        late.append(b._submission.submit("python", {"code": "LATE = 1"}))
        await orig_int(turn_obj, **kw)

    monkeypatch.setattr(
        CodexStatelessBackend, "_safe_interrupt", staticmethod(_int_late)
    )
    with _backend(tmp_path) as b:
        res = _submit(b)
    assert len(late) == 1 and not late[0]["accepted"]
    assert res.retryable and res.metadata.get("retry_kind") == "capacity_fast_retry"


def test_capacity_never_resubmits_accepted_cell(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from rpent.planner.stateless import retry as retry_mod

    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_BACKOFF_S", 0.0)
    injected, orig_close = False, c_mod.CodeSubmission.close

    def _close_with_accept(sub: c_mod.CodeSubmission) -> None:
        nonlocal injected
        if not injected and sub._open and sub.accepted is None:
            injected = True
            assert sub.submit("python", {"code": "robo.ping()"})["accepted"]
        orig_close(sub)

    _fake_codex(monkeypatch, [_cap_stream, _cap_stream])
    monkeypatch.setattr(c_mod.CodeSubmission, "close", _close_with_accept)
    turns: list[int] = []
    res = _solve_ping(tmp_path / "run", monkeypatch, max_turns=3, turns_out=turns)
    assert injected and turns == [1] and res.stop_reason == "host_error"
    assert res.stats["transient_retries"] == 0 == res.stats["capacity_fast_retries"]


def test_pin_model_catalog(tmp_path: Path, monkeypatch: Any) -> None:
    cache = tmp_path / "h/models_cache.json"
    cache.parent.mkdir()
    cache.write_text('{"account_id":"s","models":[{"slug":"m1"}]}')
    monkeypatch.setenv("CODEX_HOME", str(cache.parent))
    pinned = cfg_mod._pin_model_catalog(tmp_path / "out", "m1")
    assert pinned is not None and "account_id" not in pinned.read_text()
    assert cfg_mod._pin_model_catalog(tmp_path / "skip", "unknown") is None
    cache.write_text("{bad-json")
    assert cfg_mod._pin_model_catalog(tmp_path / "bad", "m1") is None
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "absent"))
    assert cfg_mod._pin_model_catalog(tmp_path / "none", "m1") is None


def test_config_isolation_and_provider_retries(
    tmp_path: Path, monkeypatch: Any
) -> None:
    home, ext = tmp_path / "h", tmp_path / "ext"
    skill_a = home / "skills/.system/sys/SKILL.md"
    for p in (skill_a, ext / "SKILL.md"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# skill\n")
    (home / "skills/linked").symlink_to(ext)
    (home / "models_cache.json").write_text('{"models":[{"slug":"m1"}]}')
    monkeypatch.setenv("CODEX_HOME", str(home))
    _fake_codex(monkeypatch)
    kw: dict[str, Any] = {"mcp_url": "http://127.0.0.1:9/mcp/", "model": "m1"}
    kw.update({"cwd": str(tmp_path), "sandbox": "read-only"})
    c1 = cfg_mod.build_stateless_codex_config(
        base_url=None, api_key=None, output_dir=tmp_path / "b1", **kw
    )
    c2 = cfg_mod.build_stateless_codex_config(
        base_url="http://127.0.0.1:9000", api_key="k", output_dir=tmp_path / "b2", **kw
    )
    ov1, ov2 = set(c1.config_overrides), set(c2.config_overrides)
    feats = cfg_mod.CODEX_STATELESS_DISABLED_FEATURES
    assert {f"features.{f}=false" for f in feats} <= ov1
    assert {"features.skip_host_skill_discovery=true", "tools.view_image=false"} <= ov1
    assert {"features.code_mode_host=true", "project_doc_max_bytes=0"} <= ov1
    assert {'web_search="disabled"', "memories.use_memories=false"} <= ov1
    assert 'developer_instructions=""' in ov1
    assert any(x.startswith("mcp_servers={rpent={") for x in ov1)
    sk = next(x for x in ov1 if x.startswith("skills.config=["))
    assert str(skill_a.resolve()) in sk and str((ext / "SKILL.md").resolve()) in sk
    assert not any(x.startswith("model_provider=") or "rpent_openai" in x for x in ov1)
    assert (tmp_path / "b1/model-catalog.json").is_file()
    p = f"model_providers.{PROVIDER_ID}"
    assert {f'model_provider="{PROVIDER_ID}"', f"{p}.stream_max_retries=0"} <= ov2
    assert f'{p}.base_url="http://127.0.0.1:9000/v1"' in ov2
    assert f"{p}.request_max_retries=0" in ov2
    assert c2.experimental_api and "CODEX_ROLLOUT_TRACE_ROOT" not in c2.env


def test_real_mcp_adapter_settles_once(tmp_path: Path, monkeypatch: Any) -> None:
    from mcp.shared.memory import create_connected_server_and_client_session

    from rpent.planner.utils.http_mcp_server import build_mcp_server

    bridges: list[Any] = []
    code = "robo.ping(); robo.finish(status='success', summary='done')"

    async def _t1(_i: int, _t: Any):
        srv = build_mcp_server(bridges[0])
        async with create_connected_server_and_client_session(srv) as sess:
            meta = {"codex_bridge_mcp_call_id": "b1"}
            actual = await sess.call_tool("python", {"code": code}, meta=meta)
        assert not actual.isError, actual.content
        yield _mcp_done(code, "c1")
        yield _turn_done()

    tel = _fake_codex(monkeypatch, [_t1], on_mcp=bridges.append)
    res = _solve_ping(tmp_path / "run", monkeypatch, start_task=True)
    assert res.stop_reason == "finish" and res.error is None
    assert res.stats["cells_executed"] == 1 and "codex_trace" not in res.stats
    assert res.finish_result and res.finish_result["status"] == "success"
    assert "CODEX_ROLLOUT_TRACE_ROOT" not in tel.instances[0].cfg.env


def _ei(val: Any, key: str = "codex_error_info") -> dict[str, Any]:
    return {key: val}


def _http(code: int) -> dict[str, Any]:
    return _ei({"http_connection_failed": {"http_status_code": code}})


@pytest.mark.parametrize(
    "case",
    [
        (False, "at capacity", _ei("serverOverloaded"), True, "capacity_fast_retry"),
        (False, "503: at capacity", _http(503), True, "capacity_fast_retry"),
        (
            False,
            "drop",
            _ei({"response_stream_disconnected": {}}),
            True,
            "timeout_or_other",
        ),
        (False, "401 Unauthorized: invalid_api_key", {}, False, None),
        (True, "limit", _ei("usageLimitExceeded", "codexErrorInfo"), False, None),
        (True, "at capacity? forbidden", _http(403), False, None),
    ],
)
def test_direct_failure_classification(
    case: tuple[Any, ...], tmp_path: Path, monkeypatch: Any
) -> None:
    pre_retry, msg, extra, retryable, kind = case
    body = {"message": msg, **extra}
    pre = [_ev("error", will_retry=True, error={"message": "Reconnecting"})]
    evs = [*(pre if pre_retry else []), _ev("error", will_retry=False, error=body)]
    evs.append(_turn_done("failed", body))
    _fake_codex(monkeypatch, [evs])
    with _backend(tmp_path, timeout_s=30.0) as b:
        res = _submit(b)
    assert res.status == "error" and res.retryable is retryable
    assert res.metadata.get("retry_kind") == kind
    assert _is_transient_turn_error(res) is retryable


_HANGS = [
    *((s, c) for c in (True, False) for s in ("thread_start", "thread_turn")),
    ("stream", True),
]


@pytest.mark.parametrize(("stage", "do_cancel"), _HANGS)
def test_cancel_and_deadline_bound_hangs(
    stage: str, do_cancel: bool, tmp_path: Path, monkeypatch: Any
) -> None:
    entered = threading.Event()
    tel = _fake_codex(monkeypatch, hang_stage=stage, entered=entered)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.08)
    started = time.monotonic()
    with _backend(tmp_path, timeout_s=60.0 if do_cancel else 0.25) as b:
        with _cancel_on(entered, b) if do_cancel else contextlib.nullcontext():
            res = _submit(b)
    assert time.monotonic() - started < 3.0 and any(i.closed for i in tel.instances)
    if do_cancel:
        assert entered.is_set() and res.status == "cancelled"
        assert stage != "stream" or len(tel.interrupts) == 1
    else:
        assert res.status == "error" and res.retryable
        assert "timed out" in (res.error or "").lower()


def test_cancelled_turn_drains_usage(tmp_path: Path, monkeypatch: Any) -> None:
    entered = threading.Event()

    async def _script(_i: int, turn_obj: Any):
        entered.set()
        await turn_obj.interrupted.wait()
        usage = {"total": {"input_tokens": 90}}
        yield _ev("thread/tokenUsage/updated", token_usage=usage)
        yield _turn_done("interrupted")

    _fake_codex(monkeypatch, [_script])
    with _backend(tmp_path, timeout_s=10.0) as b, _cancel_on(entered, b):
        res = _submit(b)
    assert res.status == "cancelled" and res.input_tokens == 90
    assert res.metadata["terminal_status"] == "interrupted"


def test_no_code_weird_status_and_exception(tmp_path: Path, monkeypatch: Any) -> None:
    item = {"type": "agentMessage", "text": "thinking"}
    no_code = [_ev("item/completed", item=item), _turn_done("completed")]
    _fake_codex(monkeypatch, [no_code, [_turn_done("aborted")]])
    with _backend(tmp_path) as b:
        r1, r2 = _submit(b, 1), _submit(b, 2)
    assert r1.status == "no_code" and r1.assistant_text == "thinking"
    assert r2.status == "error" and not r2.retryable
    assert "unexpected" in (r2.error or "")

    _fake_codex(monkeypatch, thread_start_error=ConnectionError("reset"))
    with _backend(tmp_path / "exc") as b2:
        r3 = _submit(b2)
    assert r3.status == "error" and r3.retryable
    assert "ConnectionError" in (r3.error or "")


def test_close_cleans_up_on_error(tmp_path: Path, monkeypatch: Any) -> None:
    stopped, fail = [], [True]
    b = CodexStatelessBackend(output_dir=tmp_path)
    b._ensure_loop()

    async def _close() -> None:
        if fail[0]:
            raise RuntimeError("codex close failed")

    b._codex = types.SimpleNamespace(close=_close)
    b._mcp_server = types.SimpleNamespace(stop=lambda: not stopped.append(True))
    with pytest.raises(RuntimeError, match="codex close failed"):
        b.close()
    assert stopped == [True] and b._mcp_server is None and b._loop is None
    assert b._codex is not None
    fail[0] = False
    b.close()
    assert b._codex is None

    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.05)
    b2 = CodexStatelessBackend(output_dir=tmp_path / "lock")
    with b2._run_lock, pytest.raises(TimeoutError, match=r"close\(\) timed out"):
        b2.close()


def test_host_mcp_servers_rejected(tmp_path: Path, monkeypatch: Any) -> None:
    home, proj = tmp_path / "home", tmp_path / "proj"
    home.mkdir()
    proj.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(home))
    tel = _fake_codex(monkeypatch)
    (home / "config.toml").write_text(
        '[mcp_servers.extra]\nurl = "http://127.0.0.1:1"\n'
    )
    with _backend(tmp_path / "out") as b:
        res = _submit(b)
    assert res.status == "error" and not res.retryable and not tel.instances
    assert "extra" in (res.error or "") and "planner-codex-isolation" in (
        res.error or ""
    )

    (home / "config.toml").write_text("[mcp_servers.rpent]\nenabled = false\n")
    with pytest.raises(RuntimeError, match=r"mcp_servers\.rpent"):
        cfg_mod.build_stateless_codex_config(
            mcp_url="http://127.0.0.1:1/mcp/",
            base_url=None,
            api_key=None,
            model="m1",
            cwd=str(proj),
            sandbox="read-only",
            output_dir=tmp_path,
        )

    (home / "config.toml").write_text("[mcp_servers.extra]\nenabled = false\n")
    (proj / ".codex").mkdir()
    (proj / ".codex/config.toml").write_text(
        '[mcp_servers.proj_srv]\nurl = "http://x"\n'
    )
    with pytest.raises(RuntimeError, match="proj_srv"):
        cfg_mod.build_stateless_codex_config(
            mcp_url="http://127.0.0.1:1/mcp/",
            base_url=None,
            api_key=None,
            model="m1",
            cwd=str(proj),
            sandbox="read-only",
            output_dir=tmp_path,
        )
    (proj / ".codex/config.toml").unlink()
    assert cfg_mod.build_stateless_codex_config(
        mcp_url="http://127.0.0.1:1/mcp/",
        base_url=None,
        api_key=None,
        model="m1",
        cwd=str(proj),
        sandbox="read-only",
        output_dir=tmp_path,
    )


def test_cancel_during_reset_stops_mcp_server(tmp_path: Path, monkeypatch: Any) -> None:
    from rpent.utils import logging as log_mod

    monkeypatch.setattr(log_mod, "_output_dir", tmp_path)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.5)
    b = CodexStatelessBackend(output_dir=tmp_path, cwd=tmp_path)
    srv = http_mcp_server.HttpMcpServer(
        codex_mod._SubmissionBridgeToolkit(b._submission)
    )
    srv.start()
    entered, allow_close = threading.Event(), [False]

    async def _hang_close() -> None:
        if not allow_close[0]:
            entered.set()
            await asyncio.Event().wait()

    b._needs_reset, b._mcp_server = True, srv
    b._codex = types.SimpleNamespace(close=_hang_close)
    try:
        with _cancel_on(entered, b):
            res = _submit(b)
        assert res.status == "cancelled" and b._mcp_server is None
        assert not (srv._thread and srv._thread.is_alive())
        assert b._codex is not None
        allow_close[0] = True
        b.close()
        assert b._codex is None
    finally:
        srv.stop()


def test_concurrent_submit_and_running_loop_rejected(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b = CodexStatelessBackend(output_dir=tmp_path)

        async def _nested() -> tuple[str, str]:
            errs = []
            for fn in (lambda: _submit(b), b.close):
                with pytest.raises(RuntimeError, match="active event loop") as info:
                    fn()
                errs.append(str(info.value))
            return errs[0], errs[1]

        asyncio.run(_nested())
        assert not b._closed
        assert not [w for w in caught if "was never awaited" in str(w.message)]
        b.close()
        assert _submit(b).status == "cancelled" and b._loop is None

    entered, woke = threading.Event(), [False]
    b2 = CodexStatelessBackend(output_dir=tmp_path / "conc")

    async def _wait_cancel(*_a: Any) -> c_mod.BackendTurnResult:
        ev = asyncio.Event()
        with b2._turn_lock:
            b2._cancel_event = ev
        entered.set()
        await asyncio.wait_for(ev.wait(), timeout=2.0)
        woke[0] = True
        return c_mod.BackendTurnResult(code=None, status="cancelled", error="cancelled")

    monkeypatch.setattr(b2, "_submit_turn_async", _wait_cancel)
    t = threading.Thread(target=_submit, args=(b2, 1))
    t.start()
    assert entered.wait(2.0)
    with pytest.raises(RuntimeError, match="concurrent"):
        _submit(b2, 2)
    b2.cancel()
    t.join(2.0)
    b2.close()
    assert woke[0]


def test_bounded_stream_cleanup_and_task_reap(tmp_path: Path, monkeypatch: Any) -> None:
    entered, release = threading.Event(), threading.Event()

    async def _sticky(_i: int, _t: Any):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
        if False:
            yield

    _fake_codex(monkeypatch, [_sticky])
    monkeypatch.setattr(codex_mod, "_STREAM_CLEANUP_GRACE_S", 0.05)
    b = CodexStatelessBackend(output_dir=tmp_path, timeout_s=0.35)
    started = time.monotonic()
    res = _submit(b)
    b.close()
    release.set()
    assert time.monotonic() - started < 2.0 and entered.is_set()
    assert res.status == "error" and res.metadata.get("cleanup_incomplete") is True

    b2 = CodexStatelessBackend(output_dir=tmp_path / "ki")

    class _KiSession:
        async def thread_start(self, **_kw: Any) -> Any:
            asyncio.get_running_loop().call_soon(
                lambda: (_ for _ in ()).throw(KeyboardInterrupt())
            )
            await asyncio.Event().wait()

    async def _rt(*_a: Any) -> Any:
        return _KiSession()

    monkeypatch.setattr(b2, "_ensure_runtime_async", _rt)
    with pytest.raises(KeyboardInterrupt):
        _submit(b2)
    loop = b2._loop
    assert loop is not None
    b2.close()
    assert loop.is_closed() and not [t for t in asyncio.all_tasks(loop) if not t.done()]


def test_bounded_interrupt_and_close_timeout(tmp_path: Path, monkeypatch: Any) -> None:
    async def _slow_cancel() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.25)

    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.035)
    b = CodexStatelessBackend(output_dir=tmp_path / "bnd")
    b._codex = types.SimpleNamespace(close=_slow_cancel)

    async def _check() -> tuple[float, bool, float, bool]:
        t0 = time.monotonic()
        ok_i = await b._safe_interrupt(types.SimpleNamespace(interrupt=_slow_cancel))
        di = time.monotonic() - t0
        t0 = time.monotonic()
        ok_c = await b._teardown_runtime_async()
        return di, ok_i, time.monotonic() - t0, ok_c

    di, ok_i, dc, ok_c = asyncio.run(_check())
    assert di < 0.15 and not ok_i and dc < 0.15 and not ok_c and b._codex is not None
    b._codex = None
    b.close()


def test_reasoning_deltas_fallback_and_partial(
    tmp_path: Path, monkeypatch: Any
) -> None:
    evs = [
        _ev("item/reasoning/summaryTextDelta", item_id="r1", delta="step "),
        _ev("item/reasoning/textDelta", item_id="r1", delta="one"),
        _ev("item/completed", item={"type": "reasoning", "id": "r1"}),
        _ev("item/reasoning/summaryTextDelta", item_id="r2", delta="still thinking"),
        _turn_done("completed"),
    ]
    _fake_codex(monkeypatch, [evs])
    with _backend(tmp_path) as b:
        res = _submit(b)
    assert res.status == "no_code"
    assert res.metadata["reasoning"] == [
        {"id": "r1", "text": "step one"},
        {"text": "still thinking", "partial": True, "id": "r2"},
    ]


def test_codex_prompt_and_capacity_retry_policy(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from rpent.planner.stateless import retry as retry_mod
    from rpent.planner.stateless.loop import StatelessCodeLoop
    from rpent.prompt.stateless_code import adapt_stateless_system_prompt

    from .conftest import FakeBackend, bind_inprocess_executor, make_fake_policy

    raw = (
        "Use the registered `python(code=...)` tool to submit.\n"
        "TASK: Use the registered `python(code=...)` tool to submit."
    )
    adapted = adapt_stateless_system_prompt(raw, transport="codex")
    head, tail = adapted.split("\nTASK:", 1)
    assert (
        "tools.mcp__rpent__python(code=...)" in head
        and "tools.mcp__rpent__" not in tail
    )
    assert adapt_stateless_system_prompt(adapted, transport="codex") == adapted

    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_MAX_BACKOFF_S", 0.0)
    robot, policy = make_fake_policy(tmp_path)
    bind_inprocess_executor(
        policy,
        monkeypatch,
        lambda _c, _n: (policy._dispatch("finish", {"status": "success"}) and {}) or {},
    )
    cap = c_mod.BackendTurnResult(
        code=None,
        status="error",
        error="cap",
        retryable=True,
        metadata={"retry_kind": "capacity_fast_retry"},
    )
    other = c_mod.BackendTurnResult(
        code=None, status="error", error="timeout", retryable=True
    )
    ok = c_mod.BackendTurnResult(
        code="robo.finish(status='success')",
        metadata={"thread_id": "t1", "turn_id": "u1"},
    )
    try:
        fb = FakeBackend([cap] * 5 + [other, ok])
        fb.transport_name = "codex"
        res = StatelessCodeLoop(backend=fb, output_dir=tmp_path / "cx").solve(
            system_prompt="SYS", user_message="Go", toolkit=policy, max_turns=2
        )
        api_res = StatelessCodeLoop(
            backend=FakeBackend([ok]), output_dir=tmp_path / "api"
        ).solve(system_prompt="SYS", user_message="Go", toolkit=policy, max_turns=2)
    finally:
        policy.close()
        robot.close()
    assert (
        res.stop_reason,
        res.stats["capacity_fast_retries"],
        res.stats["transient_retries"],
    ) == ("native_task_success", 5, 6)
    import json

    api_report = json.loads((tmp_path / "api/stateless/report.json").read_text())
    assert "capacity_fast_retries" not in api_res.stats
    assert "capacity_fast_retries" not in api_report


def test_stream_disconnect_race_preserves_receipt_without_retry(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import json

    from rpent.planner.stateless import retry as retry_mod

    monkeypatch.setattr(retry_mod, "DEFAULT_TURN_RETRY_BACKOFF_S", 0.0)
    writing, closing, bridges = threading.Event(), threading.Event(), []
    orig_write = Path.write_text

    def _gated_write(self_path: Path, *a: Any, **kw: Any) -> Any:
        if self_path.suffix == ".json" and self_path.parent.name == "submissions":
            writing.set()
            assert closing.wait(2.0)
        return orig_write(self_path, *a, **kw)

    orig_close = c_mod.CodeSubmission.close

    def _notify_close(self_sub: c_mod.CodeSubmission) -> None:
        closing.set()
        orig_close(self_sub)

    async def _drop(_i: int, _t: Any):
        t = threading.Thread(
            target=lambda: bridges[0].execute_tool("python", {"code": "robo.ping()"})
        )
        t.start()
        assert writing.wait(2.0)
        raise ConnectionResetError("transport disconnected")
        yield  # pragma: no cover

    _fake_codex(monkeypatch, [_drop, [_turn_done("completed")]], on_mcp=bridges.append)
    monkeypatch.setattr(Path, "write_text", _gated_write)
    monkeypatch.setattr(c_mod.CodeSubmission, "close", _notify_close)
    turns: list[int] = []
    res = _solve_ping(tmp_path / "race", monkeypatch, max_turns=2, turns_out=turns)
    rec = json.loads((tmp_path / "race/stateless/turn_0001.json").read_text())
    assert turns == [1] and res.stop_reason == "host_error"
    assert res.stats["cells_executed"] == 0
    assert rec["code"] == "robo.ping()" and rec["accepted_cell"]["accepted"] is True


def test_cancel_during_delayed_mcp_start_stops_on_completion(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from rpent.utils import logging as log_mod

    monkeypatch.setattr(log_mod, "_output_dir", tmp_path)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.2)
    entered, release, started = threading.Event(), threading.Event(), threading.Event()
    servers: list[http_mcp_server.HttpMcpServer] = []
    orig_build = http_mcp_server._build_asgi_app

    def _delayed(*a: Any, **kw: Any) -> Any:
        entered.set()
        assert release.wait(5.0)
        return orig_build(*a, **kw)

    class _Local(http_mcp_server.HttpMcpServer):
        def start(self, *, ready_timeout_s: float = 30.0) -> str:
            servers.append(self)
            url = super().start(ready_timeout_s=ready_timeout_s)
            started.set()
            return url

    monkeypatch.setattr(http_mcp_server, "_build_asgi_app", _delayed)
    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _Local)
    b = CodexStatelessBackend(output_dir=tmp_path, cwd=tmp_path)
    t = threading.Thread(target=_submit, args=(b,))
    t.start()
    try:
        assert entered.wait(5.0)
        b.cancel()
        t.join(3.0)
        assert not t.is_alive() and b._mcp_server is servers[0]
        with pytest.raises(TimeoutError, match=r"MCP server"):
            b.close()
        assert b._mcp_server is servers[0]
        release.set()
        assert started.wait(4.0)
        end = time.monotonic() + 3.0
        while (
            servers[0]._thread
            and servers[0]._thread.is_alive()
            and time.monotonic() < end
        ):
            time.sleep(0.02)
        assert not (servers[0]._thread and servers[0]._thread.is_alive())
    finally:
        release.set()
        if servers:
            servers[0].stop()


def test_failed_reset_teardown_blocks_next_turn(tmp_path: Path) -> None:
    b = CodexStatelessBackend(output_dir=tmp_path, cwd=tmp_path)
    called = [False]

    class _BadSdk:
        async def close(self) -> None:
            raise RuntimeError("close incomplete")

        async def thread_start(self, **_kw: Any) -> Any:
            called[0] = True
            return self

    gate = b._submission
    b._codex = _BadSdk()
    b._mcp_server = types.SimpleNamespace(stop=lambda: False)
    b._needs_reset = True
    res = _submit(b, 2)
    assert res.status == "error" and not res.retryable and not called[0]
    assert b._submission is gate and b._needs_reset
    assert b._codex is not None and b._mcp_server is not None
    b._codex = b._mcp_server = None
    b.close()

    stuck = types.SimpleNamespace(join=lambda timeout=None: None, is_alive=lambda: True)
    srv = http_mcp_server.HttpMcpServer(codex_mod._SubmissionBridgeToolkit(gate))
    srv._thread = stuck  # type: ignore[assignment]
    assert srv.stop(timeout_s=0.01) is False and srv._thread is stuck


def test_turn_failing_before_gate_opens_reports_no_earlier_receipt(
    tmp_path: Path, monkeypatch: Any
) -> None:
    bridges: list[Any] = []

    async def _accept(_i: int, _t: Any):
        assert bridges[0].execute_tool("python", {"code": "robo.ping()"}).data
        yield _mcp_done("robo.ping()")
        yield _turn_done()

    _fake_codex(monkeypatch, [_accept], on_mcp=bridges.append)
    build = CodexStatelessBackend._build_turn_request

    def _slow_build(b: CodexStatelessBackend, turn: int, *a: Any) -> Any:
        time.sleep(0.09 if turn == 2 else 0.0)
        return build(b, turn, *a)

    monkeypatch.setattr(CodexStatelessBackend, "_build_turn_request", _slow_build)
    with _backend(tmp_path) as b:
        first = _submit(b, 1)
        late = _submit(b, 2, timeout_s=0.05)
    assert first.status == "completed" and first.accepted_cell["planner_turn"] == 1
    assert late.status == "error" and late.retryable
    assert (late.code, late.accepted_cell, late.submission_attempts) == (None, None, ())


def test_reset_teardown_hitting_turn_deadline_is_not_retried(
    tmp_path: Path, monkeypatch: Any
) -> None:
    tel = _fake_codex(monkeypatch, [[_turn_done("completed")]], hang_close=True)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.2)
    b = CodexStatelessBackend(output_dir=tmp_path, cwd=tmp_path)
    old = sys.modules["openai_codex"].AsyncCodex(None)
    b._codex, b._needs_reset = old, True
    res = _submit(b, 2, timeout_s=0.08)
    assert res.status == "error" and not res.retryable
    assert "runtime reset failed" in res.error and not tel.threads
    assert b._codex is old and b._needs_reset
    b._codex = None
    b.close()


@pytest.mark.parametrize("dispatched", [False, True])
def test_cancelled_mcp_start_always_lets_close_reclaim_server(
    tmp_path: Path, monkeypatch: Any, dispatched: bool
) -> None:
    entered, release = threading.Event(), threading.Event()
    calls = types.SimpleNamespace(start=0, stop=0)

    class _Server:
        def __init__(self, _toolkit: Any) -> None:
            time.sleep(0.0 if dispatched else 0.1)

        def start(self) -> None:
            calls.start += 1
            entered.set()
            assert release.wait(4.0)

        def stop(self) -> bool:
            calls.stop += 1
            if dispatched and calls.stop == 1:
                raise OSError("transient stop error")
            return True

    monkeypatch.setattr(http_mcp_server, "HttpMcpServer", _Server)
    monkeypatch.setattr(codex_mod, "_CLEANUP_TIMEOUT_S", 0.06)
    b = CodexStatelessBackend(output_dir=tmp_path, cwd=tmp_path)
    t = threading.Thread(target=_submit, args=(b,), kwargs={"timeout_s": 0.04})
    t.start()
    t.join(3.0)
    release.set()
    assert not t.is_alive() and calls.start == int(dispatched)
    if dispatched:
        assert b._mcp_startup is not None and b._mcp_startup.done.wait(2.0)
    b.close()
    assert b._mcp_server is None and calls.stop >= 1
    # A stop dispatched for the reclaimed server must not cancel a newer startup.
    b._mcp_server, b._mcp_startup = object(), codex_mod._McpStartup()
    b._stop_mcp_sync(_Server(None), wait_s=0.01)
    assert not b._mcp_startup.cancel.is_set()
    b._mcp_server = b._mcp_startup = None
