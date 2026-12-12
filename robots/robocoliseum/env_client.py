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

"""Boundary-checked RPC client for one paused-frame RoboColiseum episode."""

from __future__ import annotations

from typing import Any

from rpent.components.env.client import BaseEnvClient


class RoboColiseumEnvClient(BaseEnvClient):
    """RPC client tracking episode identity and control-step boundaries."""

    def __init__(self, client: Any, *, expected_meta: dict[str, Any]) -> None:
        self._client = client
        self.meta: dict[str, Any] = self._client.call(
            "env.get_env_meta", timeout_s=30.0
        )
        for key, value in expected_meta.items():
            if self.meta.get(key) != value:
                raise ValueError(
                    f"RoboColiseum server metadata mismatch for {key}: "
                    f"{self.meta.get(key)!r} != {value!r}"
                )
        self.episode_id: str | None = None
        self.control_steps = 0
        self.terminated = self.truncated = self._unknown = False
        self.last_obs: dict[str, Any] | None = None
        self.last_info: dict[str, Any] = {}
        self.reset()

    def _accept(
        self, state: dict[str, Any], *, initial: bool = False
    ) -> dict[str, Any]:
        ep, steps = state["episode_id"], state["control_steps"]
        if not isinstance(ep, str) or not ep or type(steps) is not int or steps < 0:
            raise ValueError("missing native episode identity")
        if not initial and (ep != self.episode_id or steps != self.control_steps):
            raise RuntimeError(
                "RoboColiseum observation belongs to a different execution boundary"
            )
        st = state.get("task_status", state)
        if st["episode_id"] != ep or st["control_steps"] != steps:
            raise ValueError("native motion and task boundaries disagree")
        if not all(
            type(st[k]) is bool for k in ("task_success", "terminated", "truncated")
        ):
            raise ValueError("invalid native task status")
        self.episode_id, self.control_steps = ep, steps
        self.terminated, self.truncated = st["terminated"], st["truncated"]
        self.last_info = dict(st)
        return state

    def _ready(self) -> None:
        if self._unknown:
            raise RuntimeError("RoboColiseum execution state unknown; reset required")

    def reset(self) -> dict[str, Any]:
        self._unknown = True
        state = self._client.call("env.reset", timeout_s=300)
        if state["control_steps"] != 0 or state["episode_id"] == self.episode_id:
            raise RuntimeError("reset did not produce a fresh native episode")
        self.last_obs = self._accept(state, initial=True)
        self._unknown = False
        return self.last_obs

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.meta)

    def model_state(self) -> dict[str, Any]:
        self._ready()
        return self._accept(self._client.call("env.model_state", timeout_s=120))

    def sensor_snapshot(self, cameras: list[str] | None = None) -> dict[str, Any]:
        self._ready()
        raw = self._client.call(
            "env.sensor_snapshot", kwargs={"cameras": cameras}, timeout_s=120
        )
        self._accept(raw)
        if cameras is not None and [c["camera"] for c in raw["cameras"]] != list(
            cameras
        ):
            raise ValueError(
                "native camera identities differ from the requested cameras"
            )
        return raw

    def task_status(self) -> dict[str, Any]:
        self._ready()
        return self._accept(self._client.call("env.task_status", timeout_s=30))

    def evaluate_current(self, *, close: bool, reason: str) -> dict[str, Any]:
        self._ready()
        try:
            st = self._client.call(
                "env.evaluate_current",
                kwargs={
                    "episode_id": self.episode_id,
                    "control_steps": self.control_steps,
                    "close": close,
                    "reason": reason,
                },
                timeout_s=120,
            )
            return self._accept(st)
        except Exception as exc:
            self._unknown = True
            raise RuntimeError(
                "native episode scoring outcome unknown; reset required"
            ) from exc

    def solve_ik(
        self,
        *,
        episode_id: str,
        control_steps: int,
        targets: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        self._ready()
        resp = self._client.call(
            "env.solve_ik",
            kwargs={
                "episode_id": episode_id,
                "control_steps": control_steps,
                "targets": targets,
                **kwargs,
            },
            timeout_s=120,
        )
        if type(resp.get("ok")) is not bool:
            raise RuntimeError("malformed native IK receipt")
        return resp

    def apply_joint_target(
        self,
        *,
        episode_id: str,
        control_steps: int,
        arm_targets: dict[str, Any] | None = None,
        gripper_targets: dict[str, Any] | None = None,
        waist_yaw_target: float | None = None,
    ) -> dict[str, Any]:
        self._ready()
        kwargs: dict[str, Any] = {
            "episode_id": episode_id,
            "control_steps": control_steps,
            "arm_targets": arm_targets,
            "gripper_targets": gripper_targets,
        }
        if waist_yaw_target is not None:
            kwargs["waist_yaw_target"] = float(waist_yaw_target)
        try:
            resp = self._client.call(
                "env.apply_joint_target", timeout_s=120, kwargs=kwargs
            )
            accepted = resp["accepted"]
            if (
                type(accepted) is not bool
                or type(resp["executed_steps"]) is not int
                or resp["executed_steps"] != int(accepted)
            ):
                raise RuntimeError("malformed native execution receipt")
            if accepted:
                if episode_id != self.episode_id or control_steps != self.control_steps:
                    raise RuntimeError(
                        "native step acknowledged at an unexpected boundary"
                    )
                self.control_steps += 1
            self.last_obs = self._accept(resp["state"])
            return resp
        except Exception as exc:
            self._unknown = True
            raise RuntimeError(
                "RoboColiseum execution state unknown; reset required"
            ) from exc

    def close(self) -> None:
        if callable(closer := getattr(self._client, "close", None)):
            closer()
