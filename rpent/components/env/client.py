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

"""Unified env client base class."""

from __future__ import annotations

from functools import cached_property
from typing import Any, Protocol

import numpy as np

from rpent.components.env.action_spec import validate_action


class _EnvTransport(Protocol):
    """Minimal RPC transport contract required by ``BaseEnvClient``."""

    def call(
        self,
        method: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any: ...

    def close(self) -> None: ...


class BaseEnvClient:
    """Unified env client base class."""

    _client: _EnvTransport | None = None

    _TIMEOUT_S: dict[str, float] = {
        "default": 30.0,
        "env.reset": 120.0,
        "env.step": 60.0,
        "env.chunk_step": 120.0,
        "env.render_camera": 120.0,
    }

    def __init__(self, client, *, expected_meta: dict, reset_on_connect: bool = True):
        self._client = client
        server_meta = self._client.call(
            "env.get_env_meta",
            timeout_s=self._TIMEOUT_S["default"],
        )
        assert server_meta == expected_meta, (
            f"env_meta mismatch: expected={expected_meta!r} actual={server_meta!r}. "
            "The env_server was launched with different args than this client "
            "expects — kill the stale env_server and relaunch."
        )
        if reset_on_connect:
            self.reset()

    @cached_property
    def action_specs(self) -> dict[str, dict[str, Any]]:
        """Fetch native action layouts only when direct actions are enabled or used."""
        return self._client.call(
            "env.get_action_spec", timeout_s=self._TIMEOUT_S["default"]
        )

    def validate_action(
        self, values: list[float], action_type: str | None = None
    ) -> np.ndarray:
        """Validate a direct action before issuing a state-changing RPC."""
        if action_type is None:
            action_type = next(iter(self.action_specs))
        if action_type not in self.action_specs:
            raise ValueError(f"unsupported environment action type: {action_type!r}")
        return validate_action(values, self.action_specs[action_type])

    def reset(self):
        """Reset the env and return the initial obs. Also updates the
        ``self.last_obs`` cache."""
        self.last_obs = self._client.call(
            "env.reset",
            timeout_s=self._TIMEOUT_S["env.reset"],
        )
        return self.last_obs

    def step(self, flat_action, *, capture: bool = False):
        """Execute one env action. Returns the backend's gym tuple.

        Also updates the ``self.last_obs`` cache with the first element (obs)
        of the returned tuple.

        With ``capture=True``, supporting backends return execution details
        with the original tuple under ``result``. The cache uses that tuple.
        """
        result = self._client.call(
            "env.step",
            args=(flat_action,),
            kwargs={"capture": True} if capture else None,
            timeout_s=self._TIMEOUT_S["env.step"],
        )
        self.last_obs = (result["result"] if capture else result)[0]
        return result

    def chunk_step(self, flat_actions, *, return_all_frames: bool = False):
        """Execute N actions in one batch. Returns the 5-tuple
        ``(obs, rew, term, trunc, info)``.

        - ``obs_or_list``: ``list[Obs]`` when ``return_all_frames=True`` (one
          per step, carrying the per-step render); the final obs dict when
          ``False``.
        - Updates the ``self.last_obs`` cache: if the returned obs is a list,
          take the last element; otherwise assign directly.

        ``return_all_frames`` is the standard perf-vs-video switch. ``True``
        renders agentview per step (high-density video); ``False`` renders only
        the final obs (fast).
        """
        result = self._client.call(
            "env.chunk_step",
            args=(flat_actions,),
            kwargs={"return_all_frames": return_all_frames},
            timeout_s=self._TIMEOUT_S["env.chunk_step"],
        )
        obs_field = result[0]
        if isinstance(obs_field, list):
            self.last_obs = obs_field[-1]
        else:
            self.last_obs = obs_field
        return result

    def get_camera_meta(self, camera_name, **kwargs):
        return self._client.call(
            "env.get_camera_meta",
            kwargs={"camera_name": camera_name, **kwargs},
            timeout_s=self._TIMEOUT_S["default"],
        )

    def render_camera(self, camera_name, **kwargs):
        return self._client.call(
            "env.render_camera",
            kwargs={"camera_name": camera_name, **kwargs},
            timeout_s=self._TIMEOUT_S["env.render_camera"],
        )

    def get_task_language(self) -> str | None:
        """Return the language description of the current task."""
        return self._client.call(
            "env.get_task_language", timeout_s=self._TIMEOUT_S["default"]
        )

    def close_transport(self) -> None:
        """Close the local RPC/HTTP transport pool and session handle.

        Never sends an ``env.close`` RPC, so calling this on a client attached
        to a borrowed ``--env-endpoint`` server releases local resources
        without tearing down the remote environment.
        """
        if self._client is not None:
            self._client.close()
