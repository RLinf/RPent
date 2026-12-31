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

"""RoboCasa VLA client — thin RPC layer over the VLA server."""

from __future__ import annotations

from rpent.components.models.client import BaseVLAClient


class RoboCasaVLAClient(BaseVLAClient):
    """RoboCasa VLA client over the session-bound RLDX RPC server.

    The session id is the client's private one (injected by the RPC
    facade); the caller does not pass it. ``predict`` does not set
    ``options["session_ids"]`` — the server injects it.
    """

    is_stateless: bool = False
    _TIMEOUT_S = BaseVLAClient._TIMEOUT_S

    def __init__(self, client):
        super().__init__(client)
        self._pending_reset_memory: bool = False

    def request_reset(self) -> None:
        """Schedule ``reset_memory=[True]`` for the next single-arg ``predict``."""
        self._pending_reset_memory = True

    def get_modality_config(self) -> dict:
        return self._client.call(
            "vla.get_modality_config",
            timeout_s=self._TIMEOUT_S["default"],
        )

    def predict(self, obs_dict: dict, options: dict | None = None) -> dict:
        """Run inference; returns raw actions dict.

        Actions are numpy arrays.
        """
        clear_pending = False
        if options is None:
            options = {"reset_memory": [self._pending_reset_memory]}
            clear_pending = self._pending_reset_memory
        elif "reset_memory" in options:
            reset_flag = options["reset_memory"]
            clear_pending = (
                any(bool(flag) for flag in reset_flag)
                if isinstance(reset_flag, (list, tuple))
                else bool(reset_flag)
            )
        result = super().predict(obs_dict, options)
        if clear_pending:
            self._pending_reset_memory = False
        return result

    def reset_session(self) -> dict:
        """Reset RLDX internal state (memory/RTC) for this client's session.

        The session stays live for subsequent calls.
        """
        result = self._client.call(
            "vla.reset_session",
            timeout_s=self._TIMEOUT_S["default"],
        )
        self._pending_reset_memory = False
        return result
