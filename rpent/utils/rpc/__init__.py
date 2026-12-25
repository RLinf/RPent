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

"""RPC utilities and transport implementations (HTTP exports lazy for stdlib tools)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rpent.utils.rpc.client_utils import make_rpc_client, parse_endpoint, wait_for_ready
from rpent.utils.rpc.rpc_client import RpcClient, RpcError
from rpent.utils.rpc.rpc_facade import LocalRpcClient, RpcFacade
from rpent.utils.rpc.socket_rpc import SocketRpcClient, SocketRpcServer

if TYPE_CHECKING:
    from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer


def __getattr__(name: str) -> Any:
    if name in ("HttpRpcClient", "HttpRpcServer"):
        from rpent.utils.rpc import http_rpc

        return getattr(http_rpc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "HttpRpcClient",
    "HttpRpcServer",
    "LocalRpcClient",
    "RpcClient",
    "RpcError",
    "RpcFacade",
    "SocketRpcClient",
    "SocketRpcServer",
    "make_rpc_client",
    "parse_endpoint",
    "wait_for_ready",
]
