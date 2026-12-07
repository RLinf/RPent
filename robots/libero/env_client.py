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

"""LIBERO env client that forwards calls over an RPC transport.

Lives in :mod:`robots.libero` because the methods exposed
here (``raw_obs`` / ``render_camera`` / ``get_camera_meta`` / …)
reference LIBERO-specific obs dict keys and camera names. The generic
transport layer lives in :mod:`rpent.utils.rpc.socket_rpc`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc import RpcClient


class LiberoEnvClient(BaseEnvClient):
    """Remote implementation of the LIBERO env protocol."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.render_camera": 120.0,
    }
    _CAPABILITY_META_KEYS = frozenset({"reset_protocol"})

    def __init__(
        self,
        client: RpcClient,
        *,
        expected_meta: dict,
        return_all_frames: bool = False,
        reset_on_connect: bool = True,
        required_reset_protocol: str | None = None,
    ):
        self.return_all_frames = return_all_frames
        self.terminated = False
        self.truncated = False
        self._client = client
        server_meta = self._client.call(
            "env.get_env_meta",
            timeout_s=self._TIMEOUT_S["default"],
        )
        self.server_meta = dict(server_meta)
        expected_core = {
            k: v
            for k, v in expected_meta.items()
            if k not in self._CAPABILITY_META_KEYS
        }
        actual_core = {
            k: v for k, v in server_meta.items() if k not in self._CAPABILITY_META_KEYS
        }
        assert actual_core == expected_core, (
            f"env_meta mismatch: expected={expected_core!r} actual={actual_core!r}. "
            "The env_server was launched with different args than this client "
            "expects — kill the stale env_server and relaunch."
        )
        eff_reset_protocol = (
            required_reset_protocol
            if required_reset_protocol is not None
            else expected_meta.get("reset_protocol")
        )
        if eff_reset_protocol is not None:
            actual_protocol = server_meta.get("reset_protocol")
            assert actual_protocol == eff_reset_protocol, (
                f"reset_protocol mismatch: expected={eff_reset_protocol!r} "
                f"actual={actual_protocol!r}."
            )
        if reset_on_connect:
            self.reset()

    def check_done(self, term, trunc) -> None:
        self.terminated |= bool(np.asarray(term).any())
        self.truncated |= bool(np.asarray(trunc).any())

    def reset(self) -> tuple[dict, Any]:
        self.last_obs, info = super().reset()
        self.terminated = False
        self.truncated = False
        return self.last_obs, info

    def step(self, action) -> tuple[dict, Any, np.ndarray, Any, Any]:
        assert not (self.terminated or self.truncated), (
            "env.step called after the episode signaled term/trunc"
        )
        ret = super().step(action)
        _, _, term, trunc, _ = ret
        self.check_done(term, trunc)
        return ret

    def chunk_step(
        self, actions, *, return_all_frames: bool | None = None
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Run an action chunk in one RPC. Returns the 5-positional tuple
        ``(obs_or_list, reward, terminated, truncated, info)``.

        ``obs`` is ``list[Obs]`` when ``return_all_frames`` is True
        (one entry per chunk step), otherwise the final ``Obs`` dict.
        Terminated / truncated have shape ``[chunk_size]`` after the
        server strips the env dim.
        """
        assert not (self.terminated or self.truncated), (
            "env.chunk_step called after the episode signaled term/trunc"
        )
        if return_all_frames is None:
            return_all_frames = self.return_all_frames
        ret = super().chunk_step(
            actions,
            return_all_frames=return_all_frames,
        )
        _, _, term, trunc, _ = ret
        self.check_done(term, trunc)
        return ret

    def raw_obs(self) -> dict:
        return self._client.call("env.raw_obs", timeout_s=self._TIMEOUT_S["default"])

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ):
        return super().render_camera(
            camera_name, height=height, width=width, depth=depth
        )

    def get_camera_meta(
        self,
        camera_name: str = "agentview",
        height: int = 256,
        width: int = 256,
    ) -> dict | None:
        return super().get_camera_meta(camera_name, height=height, width=width)

    def check_success(self) -> bool:
        """Read native LIBERO task-success predicate without stepping physics."""
        return bool(
            self._client.call("env.check_success", timeout_s=self._TIMEOUT_S["default"])
        )

    def get_pad_contacts(self) -> dict[str, Any]:
        """Read raw Panda finger-pad contacts without stepping or mutating physics."""
        return self._client.call(
            "env.get_pad_contacts", timeout_s=self._TIMEOUT_S["default"]
        )
