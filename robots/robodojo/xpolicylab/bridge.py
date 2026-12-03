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

"""Synchronize RPent actions with the observations from the official evaluator."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from queue import Queue
from threading import Condition, Event, Lock
from typing import Any

import numpy as np

from rpent.tools.toolkit import ToolCancelled


class Bridge:
    """Pair each submitted action or refresh with its official observation."""

    def __init__(self) -> None:
        self.condition = Condition()
        self.cancelled = Event()
        self.actions = Queue()
        self.obs = None
        self.status = None
        self.terminated = False
        self.truncated = False
        self.pending = False
        self.exchange_lock = Lock()
        self.revision = 0

    def check(self) -> None:
        if self.cancelled.is_set():
            raise ToolCancelled("Official episode closed")

    def stop(self) -> None:
        self.cancelled.set()
        with self.condition:
            self.condition.notify_all()

    def observe(self, obs: dict[str, Any]) -> None:
        receipt = obs["episode_status"]
        step = receipt["step"]
        with self.condition:
            expected = (
                0 if self.status is None else self.status["step"] + int(self.pending)
            )
            if step != expected:
                self.stop()
                raise RuntimeError(f"Observation step mismatch: {step} != {expected}")
            self.obs = obs
            self.status = {"step": step, "step_limit": receipt["step_limit"]}
            self.terminated = receipt["terminated"]
            self.truncated = receipt["truncated"]
            if self.terminated or self.truncated:
                self.status["success"] = receipt["success"]
            self.revision += 1
            self.pending = False
            self.condition.notify_all()

    def refresh_observation(self) -> dict[str, Any]:
        """Ask the evaluator for a fresh observation without advancing the step."""
        with self.exchange_lock, self.condition:
            self.check()
            revision = self.revision
            self.actions.put({"_rpent_capture": True})
            if not self.condition.wait_for(
                lambda: self.revision > revision or self.cancelled.is_set(),
                timeout=120,
            ):
                self.stop()
                raise TimeoutError("Official observation refresh was not acknowledged")
            self.check()
            return self.obs

    def send(self, action: dict[str, Any], expected_step: int) -> dict[str, Any]:
        """Return a receipt only after the official action counter has advanced."""
        with self.exchange_lock, self.condition:
            self.check()
            if (
                self.pending
                or expected_step != self.status["step"]
                or self.terminated
                or self.truncated
            ):
                raise RuntimeError("Action is out of sequence or episode ended")
            self.pending = True
            self.actions.put(action)
            if not self.condition.wait_for(
                lambda: not self.pending or self.cancelled.is_set(), timeout=120
            ):
                self.stop()
                raise TimeoutError("Official action feedback did not arrive")
            self.check()
            return {
                "step_before": expected_step,
                "step_after": self.status["step"],
                "executed_actions": 1,
                "episode_status": dict(self.status),
                "observation": self.obs,
                "terminated": self.terminated,
                "truncated": self.truncated,
            }


class ExternalEnvironment:
    """Adapt the RoboDojo client routes to the official episode and controller."""

    def __init__(
        self,
        bridge: Bridge,
        plan_arm_path: Callable[[str, list[float], list[float]], dict[str, Any]],
    ) -> None:
        self.bridge = bridge
        self.plan_arm_path = plan_arm_path
        self.attached = False
        self.held = None

    def targets(self) -> dict[str, list[float]]:
        if self.held is not None:
            return deepcopy(self.held)
        state = self.bridge.obs["state"]
        return {
            f"{arm}_{field}": np.asarray(state[f"{arm}_{field}"]).tolist()
            for arm in ("left", "right")
            for field in ("arm_joint_state", "ee_joint_state")
        }

    def call(
        self, method: str, *, kwargs: dict | None = None, timeout_s: float | None = None
    ) -> Any:
        """Implement the in-process transport used by RoboDojoEnvClient."""
        bridge = self.bridge
        bridge.check()
        kw = kwargs or {}
        if method == "env.get_env_meta":
            return {"mode": "xpolicylab"}
        if method == "env.reset":
            if self.attached or bridge.status["step"] != 0:
                raise RuntimeError("Only the official client may reset an episode")
            self.attached = True
            return bridge.obs
        if method == "env.get_task_language":
            return bridge.obs["instruction"]
        if method == "env.get_obs":
            return bridge.refresh_observation()
        if method == "env.get_status":
            return dict(bridge.status)
        if method == "env.get_motion_state":
            targets = self.targets()
            state = bridge.obs["state"]
            return {
                "targets": targets,
                **{
                    f"{arm}_eef_pose": state[f"{arm}_ee_pose"]
                    for arm in ("left", "right")
                },
                **{
                    f"{arm}_gripper_target": targets[f"{arm}_ee_joint_state"][0]
                    for arm in ("left", "right")
                },
            }
        if method == "env.plan_arm_path":
            arm = kw["arm"]
            return self.plan_arm_path(
                arm, kw["target_pose"], bridge.obs["state"][f"{arm}_arm_joint_state"]
            )
        if method == "env.step_joint_update":
            arm = kw["arm"]
            action = self.targets()
            if kw.get("arm_qpos") is not None:
                action[f"{arm}_arm_joint_state"] = kw["arm_qpos"]
            if kw.get("gripper") is not None:
                action[f"{arm}_ee_joint_state"] = [kw["gripper"]]
            return self._step(action, kw, action_type="joint")
        if method == "env.step":
            return self._step(kw["flat_action"], kw, action_type="ee")
        if method == "env.close":
            return None
        raise NotImplementedError(method)

    def _step(self, action: dict, kwargs: dict, *, action_type: str) -> Any:
        capture = kwargs.get("capture", False)
        before = self.bridge.obs
        receipt = self.bridge.send(action, kwargs["expected_step"])
        # The simulator keeps the IK joint targets for EE actions internal.
        joint = action_type == "joint"
        self.held = deepcopy(action) if joint else None
        if joint and not capture:
            return receipt
        info = {key: val for key, val in receipt.items() if key != "observation"}
        info["status"] = info["episode_status"]
        step = receipt["observation"], None, receipt["terminated"], info
        result = receipt if joint else step
        if not capture:
            return result
        return {
            "result": result,
            "step_result": step,
            "before_observation": before,
            "action": action,
            "action_type": action_type,
        }
