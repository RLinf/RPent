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

"""XPolicyLab VLA client — shared ``BaseVLAClient`` RPC surface."""

from __future__ import annotations

from typing import Any

from rpent.components.models.client import BaseVLAClient


class XPolicyLabVLAClient(BaseVLAClient):
    """Client for the shared XPolicyLab WebSocket policy adapter.

    Uses the shared :class:`BaseVLAClient` wire protocol (``vla.predict``);
    the shared XPolicyLab adapter translates WebSocket Pi_05 calls into
    that protocol, including the backend's stateful ``reset`` operation.
    """

    is_stateless: bool = False

    def healthz(self) -> dict[str, Any]:
        return self._client.call("healthz")

    def reset(self) -> None:
        self._client.call("reset")
