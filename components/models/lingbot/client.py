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

"""LingBot-VLA websocket client using the checkpoint's official runtime."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from components.sim.robotwin.observation import physical_observation
from rpent.components.models.client import BaseVLAClient


class LingBotWebSocketTransport:
    """Adapt LingBot's official WebSocket client to the RPent RPC interface."""

    def __init__(
        self,
        host: str,
        port: int,
    ):
        self._host = host
        self._port = int(port)
        self._policy = None

    def _get_policy(self):
        if self._policy is None:
            if self._host in {"127.0.0.1", "localhost", "::1"}:
                current = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
                hosts = {item.strip() for item in current.split(",") if item.strip()}
                hosts.update({self._host, "127.0.0.1", "localhost"})
                os.environ["NO_PROXY"] = ",".join(sorted(hosts))
            from deploy.websocket_client_policy import WebsocketClientPolicy

            self._policy = WebsocketClientPolicy(host=self._host, port=self._port)
        return self._policy

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Map ``vla.predict`` to LingBot's native ``infer`` call.

        The native LingBot WebSocket client doesn't expose a per-call receive
        timeout, so ``timeout_s`` is accepted to satisfy the common transport
        interface but isn't enforced by this transport.
        """
        if method != "vla.predict":
            raise ValueError(f"unsupported LingBot VLA method: {method!r}")
        if kwargs:
            raise ValueError("LingBot vla.predict does not accept keyword arguments")
        if len(args) != 2 or args[1] is not None:
            raise ValueError("LingBot vla.predict requires one payload and no options")
        return self._get_policy().infer(args[0])

    def get_server_metadata(self) -> dict[str, Any]:
        return self._get_policy().get_server_metadata()

    def close(self) -> None:
        """Close the cached LingBot websocket connection if opened."""
        policy = self._policy
        self._policy = None
        if policy is None:
            return
        close_fn = getattr(policy, "close", None)
        if callable(close_fn):
            close_fn()
            return
        ws = getattr(policy, "_ws", None)
        ws_close = getattr(ws, "close", None)
        if callable(ws_close):
            ws_close()


class LingBotVLAClient(BaseVLAClient):
    """Wrap ``deploy.websocket_client_policy.WebsocketClientPolicy``."""

    is_stateless: bool = True

    def __init__(
        self,
        host: str,
        port: int,
    ):
        self._transport = LingBotWebSocketTransport(host, port)
        super().__init__(self._transport)

    def validate_contract(self, expected_meta: dict[str, Any]) -> None:
        """Connect and require the expected LingBot runtime identity."""
        actual_meta = self._transport.get_server_metadata()
        if actual_meta != expected_meta:
            raise RuntimeError(
                "LingBot VLA metadata mismatch: "
                f"expected={expected_meta!r} actual={actual_meta!r}. "
                "Connect to the RoboTwin EEF16 LingBot server."
            )

    def predict(
        self, observation: dict[str, Any], options: dict | None = None
    ) -> np.ndarray:
        """Encode ``observation``, infer one eef16 action chunk, and validate shape."""
        physical = physical_observation(observation)
        views = physical["images"]
        state = physical["state"]
        left_pose = np.asarray(state["left_eef_pose"], dtype=np.float32)
        right_pose = np.asarray(state["right_eef_pose"], dtype=np.float32)
        if left_pose.shape != (7,) or right_pose.shape != (7,):
            raise RuntimeError("RoboTwin end-effector poses must have shape (7,)")
        policy_state = np.concatenate(
            [
                left_pose,
                np.asarray(state["left_gripper"], dtype=np.float32),
                right_pose,
                np.asarray(state["right_gripper"], dtype=np.float32),
            ]
        )
        payload = {
            "observation.images.cam_high": views["head"],
            "observation.images.cam_left_wrist": views["left_wrist"],
            "observation.images.cam_right_wrist": views["right_wrist"],
            "observation.state": policy_state,
            "task": physical["instruction"],
        }
        actions = np.asarray(
            super().predict(payload, options)["action"], dtype=np.float64
        )
        if actions.ndim != 2 or actions.shape[1] != 16:
            raise RuntimeError(
                f"LingBot returned {actions.shape}; expected [chunk, 16]"
            )
        return actions

    def infer(self, observation: dict[str, Any]) -> np.ndarray:
        """Infer one eef16 action chunk."""
        return self.predict(observation)
