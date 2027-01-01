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

"""Shared action-model transport and VLA/WAM client contracts."""

from __future__ import annotations

from functools import cached_property
from typing import Any, ClassVar, Protocol

import numpy as np

from rpent.components.models.contracts import (
    AMControlSpec,
    WAMModelMeta,
    WAMPrediction,
    WAMRequest,
)
from rpent.utils.rpc import RpcClient


class ActionModelClient(Protocol):
    """Minimal lifecycle and statelessness contract shared by all action-model clients."""

    @property
    def is_stateless(self) -> bool: ...

    def reset(self) -> None: ...


class BaseAMClient:
    """Shared timeout, statelessness, reset, and close lifecycle for AM clients."""

    DEFAULT_TIMEOUT_S: float = 30.0
    PREDICTION_TIMEOUT_S: float = 120.0
    _IS_STATELESS: ClassVar[bool] = False

    def __init__(self, client: Any, *, timeout_s: float | None = None) -> None:
        self._client = client
        default = self.PREDICTION_TIMEOUT_S
        self._timeout_s = float(default if timeout_s is None else timeout_s)

    @property
    def is_stateless(self) -> bool:
        """Whether each prediction is independent of prior calls."""
        return self._IS_STATELESS

    def reset(self) -> None:
        """Clear any session state before a new episode."""

    def close(self) -> None:
        """Release the transport session and the model state behind it."""
        self._client.close()


class _RpcAMClient(BaseAMClient):
    """Request-response RPC client with one-time metadata lookup."""

    PREDICT_METHOD: str
    MODEL_META_METHOD: str

    @cached_property
    def model_meta(self) -> Any:
        """Query the worker once and reuse the answer for this connection."""
        return self._client.call(
            self.MODEL_META_METHOD, timeout_s=self.DEFAULT_TIMEOUT_S
        )

    def _predict(self, *args: Any) -> Any:
        """Forward the subclass's prediction arguments without conversion."""
        return self._client.call(
            self.PREDICT_METHOD, args=args, timeout_s=self._timeout_s
        )


class BaseVLAClient(_RpcAMClient):
    """Preserve the VLA RPC contract for existing model clients."""

    PREDICT_METHOD = "vla.predict"
    MODEL_META_METHOD = "vla.get_model_meta"

    def predict(self, obs: Any, options: dict[str, Any] | None = None) -> Any:
        """Request a single VLA action chunk from observations and options."""
        return self._predict(obs, options)


class BaseWAMClient(_RpcAMClient):
    """Client for ``wam.*`` RPCs, with metadata fetched once on connection."""

    PREDICT_METHOD = "wam.predict"
    MODEL_META_METHOD = "wam.get_model_meta"
    PREDICTION_TIMEOUT_S = 300.0

    model_meta: WAMModelMeta

    def __init__(self, client: RpcClient, *, timeout_s: float | None = None) -> None:
        super().__init__(client, timeout_s=timeout_s)
        # Reading the property connects immediately, and a worker may declare a
        # longer budget than the default. A pinned timeout still wins over it.
        if timeout_s is None:
            self._timeout_s = float(
                self.model_meta.get("prediction_timeout_s", self.PREDICTION_TIMEOUT_S)
            )

    @property
    def uses_sessions(self) -> bool:
        """Whether the remote WAM worker maintains cross-call session state."""
        if not isinstance(raw := self.model_meta.get("uses_sessions"), bool):
            raise ValueError(f"uses_sessions must be a bool, got {raw!r}")
        return raw

    @property
    def is_stateless(self) -> bool:
        """Whether each prediction is independent of prior calls."""
        return not self.uses_sessions

    def validate_contract(self, expected: AMControlSpec) -> None:
        """Require matching control metadata and a bool ``uses_sessions`` flag."""
        actual = self.model_meta["control"]
        if actual != expected:
            raise ValueError(
                f"WAM control mismatch: expected={expected!r}, actual={actual!r}"
            )
        _ = self.uses_sessions

    def predict(self, request: WAMRequest) -> WAMPrediction:
        """Request actions and check their shape and values before execution."""
        model_meta = self.model_meta
        prediction = self._predict(request)
        actions = np.asarray(prediction["actions"])
        action_dim = len(model_meta["control"]["action_schema"])
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != action_dim:
            raise ValueError(
                f"WAM actions must have non-empty [chunk, {action_dim}] shape"
            )
        chunk_size = model_meta["chunk_size"]
        if chunk_size is not None and len(actions) != chunk_size:
            raise ValueError(f"WAM prediction must contain {chunk_size} actions")
        if actions.dtype.kind not in "iuf" or not np.isfinite(actions).all():
            raise ValueError("WAM actions must be numeric without NaN or Inf")
        prediction["actions"] = actions
        return prediction

    def reset(self) -> None:
        """Clear this session's model history before a new episode."""
        self._client.call("wam.reset", timeout_s=self._timeout_s)
