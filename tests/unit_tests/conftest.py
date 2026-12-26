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

"""Shared logging isolation and loopback RPC fixtures."""

import os
import threading
from contextlib import contextmanager

import pytest

from rpent.utils import logging as run_logging

TRANSPORTS = ["socket", "http"]

_ISOLATED_ENV_VARS = (
    "CODEX_TIMEOUT_S",
    "CELL_TIMEOUT_S",
    "RPENT_TURN_TIMEOUT_S",
    "GEMINI_CLI_TIMEOUT_S",
    "MAX_BUDGET_USD",
    "MCP_CALL_TIMEOUT_S",
    "CODEX_HOME",
    "CODEX_API_KEY",
    "CODEX_BASE_URL",
    "CODEX_BIN",
    "CODEX_MODEL",
    "CODEX_MODEL_CONTEXT_WINDOW",
    "CODEX_ROLLOUT_TRACE_ROOT",
    "CODEX_SERVICE_TIER",
    "CODEX_AUTO_COMPACT_TOKEN_LIMIT",
    "RPENT_CODEX_PROVIDER_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_BASE_URL",
    "GEMINI_BIN",
    "OPENCODE_BIN",
    "OPENCODE_CONFIG_CONTENT",
    "RPENT_REPO_ROOT",
    "RPENT_DEFAULT_ROOT",
    "LIBERO_TYPE",
    "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT",
    "RLDX_KEEP_HEAVY_NPY",
)


@pytest.fixture(autouse=True)
def isolate_ambient_env():
    """Keep host shell env vars and in-test os.environ edits isolated per test."""
    original = {name: os.environ.get(name) for name in _ISOLATED_ENV_VARS}
    for name in _ISOLATED_ENV_VARS:
        os.environ.pop(name, None)
    try:
        yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def isolate_run_logging():
    """Restore process-wide logging after planner, CLI, or robot tests."""
    logger = run_logging.get_logger()
    handlers = list(logger.handlers)
    level, propagate = logger.level, logger.propagate
    log_initialized = run_logging._log_initialized
    output_dir = run_logging._output_dir
    override_token = run_logging._output_dir_override.set(
        run_logging._output_dir_override.get()
    )
    try:
        yield
    finally:
        for handler in logger.handlers:
            if handler not in handlers:
                handler.close()
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate
        run_logging._log_initialized = log_initialized
        run_logging._output_dir = output_dir
        run_logging._output_dir_override.reset(override_token)


@pytest.fixture(params=TRANSPORTS)
def transport(request):
    return request.param


@pytest.fixture
def make_server_and_client():
    """Serve a facade on a loopback transport and yield its client."""
    from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer
    from rpent.utils.rpc.socket_rpc import SocketRpcClient, SocketRpcServer

    @contextmanager
    def _ctx(facade, transport, *, enable_sessions=False):
        if transport == "socket":
            server = SocketRpcServer(("127.0.0.1", 0), facade._dispatch)
        else:
            server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            if transport == "socket":
                client = SocketRpcClient(
                    "127.0.0.1", port, enable_sessions=enable_sessions
                )
            else:
                client = HttpRpcClient(
                    f"http://127.0.0.1:{port}", enable_sessions=enable_sessions
                )
            yield client
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    return _ctx
