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

"""LingBot-VLA 2.0 prediction over LingBot's native WebSocket protocol."""

from threading import Lock
from typing import Any

import msgpack
import numpy as np
from packaging.version import Version

from components.models.lingbotvla2.contracts import (
    ROBOTWIN_IMAGES,
    LingBotVLA2Meta,
    robotwin_runtime_contract,
)
from components.sim.robotwin.observation import physical_observation
from rpent.components.models.client import BaseVLAClient
from rpent.components.models.contracts import AMObservation
from rpent.utils.rpc import RpcClient


def _pack_array(value: np.ndarray) -> dict[bytes, Any]:
    """LingBot's MessagePack array keys are binary, unlike the RPC codec's text keys."""
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "iuf":
        raise TypeError(f"Expected a numeric NumPy array, got {type(value).__name__}")
    return {
        b"__ndarray__": True,
        b"data": value.tobytes(),
        b"dtype": value.dtype.str,
        b"shape": value.shape,
    }


def _unpack_array(value: dict) -> dict | np.ndarray:
    if b"__ndarray__" not in value:
        return value
    dtype = np.dtype(value[b"dtype"])
    if dtype.kind not in "iuf":
        raise ValueError(f"Expected a numeric LingBot array, got {dtype}")
    return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])


class LingBotVLA2WebSocketTransport(RpcClient):
    """Use LingBot's metadata-first WebSocket protocol without a model SDK."""

    def __init__(self, host: str, port: int) -> None:
        super().__init__()
        from websockets import __version__
        from websockets.sync.client import connect

        self._connect = connect
        self._uri = f"ws://{host}:{port}"
        self._options = {}
        # Automatic proxy selection and keepalive were added in websockets 15.
        if Version(__version__).major >= 15:
            self._options["ping_interval"] = None
            if host in {"127.0.0.1", "localhost", "::1"}:
                self._options["proxy"] = None
        self._ws = None
        self._lock = Lock()

    def close(self) -> None:
        """Release only this connection to the worker."""
        super().close()
        if self._ws is not None:
            self._ws.close()
            self._ws = None

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Read the greeting once, then exchange one binary frame per prediction."""
        if kwargs or method not in {"healthz", "vla.get_model_meta", "vla.predict"}:
            raise ValueError(f"Unsupported LingBot-VLA 2.0 request: {method} {kwargs}")
        with self._lock:
            if self._closed:
                raise RuntimeError("LingBot-VLA 2.0 WebSocket is closed")
            if self._ws is None:
                ws = self._connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    open_timeout=timeout_s,
                    **self._options,
                )
                try:
                    self._metadata = msgpack.unpackb(ws.recv(timeout=timeout_s))
                except Exception:
                    ws.close()
                    raise
                self._ws = ws
            if method == "healthz":
                return {"status": "ok"}
            if method == "vla.get_model_meta":
                return self._metadata
            if len(args) != 2 or args[1] is not None:
                raise ValueError(
                    "LingBot-VLA 2.0 expects one observation and no options"
                )
            frame = msgpack.packb(args[0], default=_pack_array)
            try:
                self._ws.send(frame)
                reply = self._ws.recv(timeout=timeout_s)
            except Exception:
                # A delayed response must never become the next observation's action.
                self.close()
                raise
            if isinstance(reply, str):
                raise RuntimeError(f"LingBot-VLA 2.0 inference failed: {reply}")
            return msgpack.unpackb(reply, object_hook=_unpack_array)


def _eef16_state(state: dict[str, np.ndarray]) -> np.ndarray:
    """Pack XYZ, WXYZ and gripper for each arm, left arm first."""
    parts = []
    for arm in ("left", "right"):
        pose = np.asarray(state[f"{arm}_eef_pose"], dtype=np.float32)
        gripper = np.asarray(state[f"{arm}_gripper"], dtype=np.float32)
        if pose.shape != (7,) or gripper.shape != (1,):
            raise ValueError(
                f"Expected {arm} pose (7,) and gripper (1,), got {pose.shape} and {gripper.shape}"
            )
        parts.extend((pose, gripper))
    return np.concatenate(parts)


class LingBotVLA2Client(BaseVLAClient):
    """Predict named action chunks from RGB images, state vectors and an instruction.

    Use the keys in ``model_meta["image_keys"]`` and ``model_meta["state_dims"]``
    for the observation's ``images`` and ``state`` dictionaries respectively.
    """

    model_meta: LingBotVLA2Meta

    def __init__(self, client: RpcClient) -> None:
        super().__init__(client)
        try:
            if self.model_meta.get("runtime") != "lingbotvla2":
                raise ValueError(
                    f"Expected a LingBot-VLA 2.0 worker, got {self.model_meta}"
                )
        except Exception:
            self.close()
            raise

    def predict(
        self, obs: AMObservation, options: dict | None = None
    ) -> dict[str, np.ndarray]:
        """Return one finite [chunk, width] array per configured action field."""
        payload = {
            **{key: obs["images"][key] for key in self.model_meta["image_keys"]},
            **{key: obs["state"][key] for key in self.model_meta["state_dims"]},
            "task": obs["instruction"],
        }
        result = super().predict(payload, options)
        dims = self.model_meta["action_dims"]
        if not isinstance(result, dict):
            raise ValueError(
                f"Expected named action chunks, got {type(result).__name__}"
            )
        # WebsocketPolicyServer adds per-request timings alongside the actions.
        if result.keys() - {"server_timing"} != dims.keys():
            raise ValueError(f"Expected action fields {list(dims)}, got {list(result)}")
        actions = {}
        for key, width in dims.items():
            values = np.asarray(result[key])
            shape = (self.model_meta["chunk_size"], width)
            if (
                values.shape != shape
                or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    f"Expected finite {key} actions of shape {shape}, got {values.shape} {values.dtype}"
                )
            actions[key] = values
        return actions


class RoboTwinLingBotVLA2Client(LingBotVLA2Client):
    """Connect only to a worker configured for absolute RoboTwin EEF16 actions."""

    def __init__(self, client: RpcClient) -> None:
        super().__init__(client)
        expected = robotwin_runtime_contract()
        if self.model_meta != expected:
            self.close()
            raise ValueError(
                f"Expected a RoboTwin EEF16 worker (--robotwin-eef) with {expected}, got {self.model_meta}"
            )

    def infer(self, observation: dict[str, Any]) -> np.ndarray:
        """Predict a native EE chunk from the current task and three RGB views."""
        physical = physical_observation(observation)
        obs: AMObservation = {
            "images": {
                key: physical["images"][role] for role, key in ROBOTWIN_IMAGES.items()
            },
            "state": {"observation.state": _eef16_state(physical["state"])},
            "instruction": physical["instruction"],
        }
        return self.predict(obs)["action"].astype(np.float64, copy=False)
