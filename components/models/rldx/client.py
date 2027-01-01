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

from typing import Any, NamedTuple

from rpent.components.models.client import BaseAMClient


class RLDXRequest(NamedTuple):
    """Single-argument prediction bundle for :class:`RoboCasaVLAClient`."""

    obs: dict[str, Any]
    options: dict[str, Any] | None = None


class RoboCasaVLAClient(BaseAMClient):
    """RoboCasa VLA client over the session-bound RLDX RPC server.

    The session id is the client's private one (injected by the RPC
    facade); the caller does not pass it. ``predict`` does not set
    ``options["session_ids"]`` — the server injects it.
    """

    def get_modality_config(self) -> dict[str, Any]:
        return self._client.call(
            "vla.get_modality_config",
            timeout_s=self.DEFAULT_TIMEOUT_S,
        )

    def predict(self, request: RLDXRequest) -> dict[str, Any]:
        """Run inference from an ``RLDXRequest``; returns raw actions dict."""
        if not isinstance(request, RLDXRequest):
            raise TypeError(f"Expected RLDXRequest, got {type(request).__name__}")
        return self._client.call(
            "vla.predict",
            args=(request.obs, request.options),
            timeout_s=self._timeout_s,
        )

    def reset(self) -> None:
        """Reset RLDX internal state (memory/RTC) for this client's session.

        The session stays live for subsequent calls.
        """
        self._client.call(
            "vla.reset_session",
            timeout_s=self.DEFAULT_TIMEOUT_S,
        )
