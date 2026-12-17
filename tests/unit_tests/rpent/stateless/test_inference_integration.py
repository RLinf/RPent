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

"""Unit tests for rpent.stateless integration with components.infra.inference."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from components.infra.inference import (
    JSON_MEDIA_TYPE,
    InferenceConfig,
    ModelRole,
    RoleEndpointConfig,
    build_inference_context,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import build_planner
from rpent.session import EnvState
from rpent.stateless import (
    ApiStatelessBackend,
    AsyncEnvironmentObserver,
    AsyncObserverConfig,
    BackendTurnResult,
    StatelessCodeLoop,
)
from rpent.stateless.map_input import MAP_TABLE_SCHEMA
from rpent.tools import Toolkit, ToolResult, tool


@contextlib.contextmanager
def _http_server(
    handler_fn: Callable[
        [str, str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]
    ],
) -> Iterator[str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k.lower(): v for k, v in self.headers.items()}
            status, resp_headers, resp_body = handler_fn(
                method, self.path, headers, body
            )
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_async_observer_defaults_keep_all_three_stages_enabled() -> None:
    cfg = AsyncObserverConfig(base_url="http://127.0.0.1:18001/v1", model="obs")
    assert cfg.planning_poll_interval_s > 0
    assert cfg.enable_mid_act_observer is True
    assert cfg.interrupt_planner_on_post_act is True


def test_async_observer_and_backend_bind_from_inference_context(
    tmp_path: Path,
) -> None:
    inf_cfg = InferenceConfig(
        planner=RoleEndpointConfig(
            role=ModelRole.PLANNER,
            url="http://127.0.0.1:18000/v1",
            model_id="Qwen3.8-27B",
            api_key="planner-key",
        ),
        observer=RoleEndpointConfig(
            role=ModelRole.OBSERVER,
            url="http://127.0.0.1:18001/v1",
            model_id="Qwen3.8-Obs",
            api_key="obs-key",
        ),
    )
    with build_inference_context(inf_cfg) as ctx:
        backend = ApiStatelessBackend(inference_context=ctx, output_dir=tmp_path)
        assert backend.planner_endpoint == ctx.planner
        assert "Qwen3.8-27B" in backend.model_name
        backend.close()

        observer = AsyncEnvironmentObserver.from_inference_context(
            ctx, output_dir=tmp_path
        )
        try:
            assert observer.config.base_url == "http://127.0.0.1:18001/v1"
            assert observer.config.model == "Qwen3.8-Obs"
            assert observer.config.api_key == "obs-key"
            assert observer.config.planning_poll_interval_s > 0
            assert observer.config.enable_mid_act_observer is True
            assert observer.config.interrupt_planner_on_post_act is True
        finally:
            observer.close()


def test_build_planner_respects_disabled_async_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-async-observer keeps the loop from binding the context observer."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    inf_cfg = InferenceConfig(
        planner=RoleEndpointConfig(
            role=ModelRole.PLANNER,
            url="http://127.0.0.1:18000/v1",
            model_id="Qwen3.8-27B",
            api_key="planner-key",
        ),
        observer=RoleEndpointConfig(
            role=ModelRole.OBSERVER,
            url="http://127.0.0.1:18001/v1",
            model_id="Qwen3.8-Obs",
        ),
    )
    with build_inference_context(inf_cfg) as ctx:
        planner = build_planner(
            "stateless",
            output_dir=tmp_path,
            recipe_tag="test",
            robot_name="libero",
            model="openai-chat:Qwen3.8-27B",
            stateless_backend="api",
            dashboard_events=NullDashboardEventSink(),
            async_observer=False,
            inference_context=ctx,
        )
        try:
            assert isinstance(planner, StatelessCodeLoop)
            assert planner.async_observer is None
        finally:
            planner.backend.close()


def test_stateless_loop_auto_binds_observer_and_sends_turn_end_evict(
    tmp_path: Path,
) -> None:
    evict_requests: list[dict[str, Any]] = []

    def _planner_handler(
        method: str, path: str, headers: dict[str, str], body: bytes
    ) -> tuple[int, dict[str, str], bytes]:
        del headers
        if method == "POST" and path == "/v1/ruainfer/evict":
            evict_requests.append(json.loads(body.decode("utf-8")))
            return 200, {"Content-Type": JSON_MEDIA_TYPE}, b'{"ok": true}'
        if method == "POST" and path == "/v1/chat/completions":
            return (
                200,
                {"Content-Type": JSON_MEDIA_TYPE},
                json.dumps(
                    {"choices": [{"message": {"content": '{"anomaly": false}'}}]}
                ).encode("utf-8"),
            )
        return 404, {"Content-Type": JSON_MEDIA_TYPE}, b"{}"

    class _DummyBackend:
        transport_name = "api"
        model_name = "dummy-planner"

        def __init__(self) -> None:
            self.turns = 0

        def submit_turn(
            self,
            *,
            turn: int,
            next_cell_index: int,
            system_prompt: str,
            user_text: str,
            images: Any,
            timeout_s: float | None = None,
        ) -> BackendTurnResult:
            del next_cell_index, system_prompt, user_text, images, timeout_s
            self.turns += 1
            if turn == 1:
                return BackendTurnResult(
                    code="robo.move_pose()\n",
                    status="ok",
                    elapsed_s=0.01,
                )
            return BackendTurnResult(
                code='robo.finish(status="success", summary="done")\n',
                status="ok",
                elapsed_s=0.01,
            )

        def cancel(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _MiniToolkit(Toolkit):
        def __init__(self, state_dir: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(state_dir),
                memory=None,
            )
            self.add_tools((self.move_pose, self.data_state))
            self.add_tool(self.finish, replace=True)

        @tool
        def move_pose(self) -> ToolResult:
            """Dummy move."""
            return ToolResult(data={"status": "completed"})

        @tool(readonly=True)
        def finish(self, status: str, summary: str) -> ToolResult:
            """Finish episode."""
            return ToolResult(
                data={"_finish": True, "status": status, "summary": summary}
            )

        def get_env_state(
            self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
        ) -> ToolResult:
            del command, elapsed_s
            return ToolResult(data=result)

        @tool(readonly=True)
        def data_state(self) -> ToolResult:
            """State."""
            return ToolResult(data={"step": 1})

    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path)

    with _http_server(_planner_handler) as planner_base:
        inf_cfg = InferenceConfig(
            planner=RoleEndpointConfig(
                role=ModelRole.PLANNER,
                url=f"{planner_base}/v1",
                model_id="dummy-planner",
            ),
            observer=RoleEndpointConfig(
                role=ModelRole.OBSERVER,
                url=f"{planner_base}/v1",
                model_id="dummy-observer",
            ),
        )
        with build_inference_context(inf_cfg) as ctx:
            loop = StatelessCodeLoop(
                backend=_DummyBackend(),
                output_dir=tmp_path,
                max_cells=5,
                inference_context=ctx,
            )
            assert loop.async_observer is not None
            assert loop.async_observer.config.enable_mid_act_observer is True
            assert loop.async_observer.config.planning_poll_interval_s > 0
            assert loop.async_observer.config.interrupt_planner_on_post_act is True

            toolkit = CodePolicyTools(
                _MiniToolkit(tmp_path / "env_state"),
                output_dir=tmp_path,
                data_tool_prefix="data_",
                finish_any_tool=True,
            )
            try:
                result = loop.solve(
                    system_prompt="system",
                    user_message="go",
                    toolkit=toolkit,
                    max_turns=5,
                )
            finally:
                toolkit.close()

            assert result.stop_reason == "finish"
            assert [req["turn"] for req in evict_requests] == [1, 2]
            assert all(req["episode_id"] == tmp_path.name for req in evict_requests)


def test_map_table_schema_uses_lento_namespace() -> None:
    assert MAP_TABLE_SCHEMA == "rpent.lento.map_table.v1"
