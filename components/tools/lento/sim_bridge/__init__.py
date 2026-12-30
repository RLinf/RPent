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

"""Cross-venv Unix-socket simulator bridge and Lento toolkit for external benchmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .client import SimBridgeClient, pack_obj, recv_msg, send_msg, unpack_obj

if TYPE_CHECKING:
    from .toolkit import (
        LentoBridgeToolkit,
        MolmoTarget,
        build_lento_system_prompt,
        run_lento_episode,
    )

__all__ = [
    "LentoBridgeToolkit",
    "MolmoTarget",
    "SimBridgeClient",
    "build_lento_system_prompt",
    "pack_obj",
    "recv_msg",
    "run_lento_episode",
    "send_msg",
    "unpack_obj",
]


def __getattr__(name: str) -> object:
    if name in {
        "LentoBridgeToolkit",
        "MolmoTarget",
        "build_lento_system_prompt",
        "run_lento_episode",
    }:
        from . import toolkit

        return getattr(toolkit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
