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

"""RPent agent operations over the RLinf RoboDojo training adapter."""

from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv

from components.sim.robodojo import x5_tcp
from components.sim.robodojo.agent_support import (
    _arm_target,
    _gripper_value,
    _motion_robot,
    _motion_state,
    _obs_dict,
    _plan_arm_path,
    _reward_details,
    _SafetyMonitor,
    _solve_ik_position,
    _status,
    _VideoRecorder,
)
from rpent.utils.logging import get_logger

logger = get_logger(__name__)


def _infer_action_type(action: dict) -> str:
    return "ee" if any(key.endswith("_ee_pose") for key in action) else "joint"


def _policy_action(action: Any) -> dict:
    """Convert one ARX-X5 policy vector to the native four-joint-key action."""
    if isinstance(action, dict):
        return action
    array = np.asarray(action, dtype=np.float64)
    if array.shape != (14,) or not np.isfinite(array).all():
        raise ValueError(
            "RoboDojo policy action must have shape (14,) and finite values"
        )
    return dict(
        zip(
            (
                "left_arm_joint_state",
                "right_arm_joint_state",
                "left_ee_joint_state",
                "right_ee_joint_state",
            ),
            np.split(array, [6, 12, 13]),
        )
    )


class RoboDojoAgentEnv(RoboDojoEnv):
    """Single-scene agent adapter with native RPC observations and diagnostics."""

    def __init__(self, cfg, *, meta: dict, video_dir: str = "") -> None:
        self.meta = meta
        self.eval_fair = meta.get("mode", "dev") == "eval-fair"
        self.recorder = _VideoRecorder(video_dir)
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        self._fresh_reset = False
        self._closed = False
        super().__init__(cfg, 1, 0, 1, None, record_metrics=False)
        try:
            seed_manager = self.env.seed_manager
            seed_manager.config["seed"] = meta.get("seed", 0)
            seed_manager.init_eval()
            self.reset(env_seeds=[meta["layout"]])
            self._fresh_reset = True
        except BaseException:
            self.close()
            raise

    def _init_reset_state_ids(self) -> None:
        """Agent episodes use the requested official layout ID."""
        self.update_reset_state_ids()

    def update_reset_state_ids(self, env_idx=None) -> None:
        """Agent episodes use the requested official layout ID."""
        self.reset_state_ids = torch.tensor([self.meta["layout"]], dtype=torch.long)

    def _sub_env(self, env_id: int = 0) -> Any:
        """Return the local runtime slot; RPC owns exactly one environment."""
        if env_id != 0:
            raise IndexError(f"invalid RoboDojo env_id: {env_id}")
        return self.venv.envs[env_id]

    @property
    def env(self) -> Any:
        return self._sub_env().env

    def get_native_obs(self, *, capture: bool = True) -> dict:
        """Return native observations, optionally recording their RGB frames."""
        return _obs_dict(self.env, self.recorder if capture else None)

    def reset(self, env_idx=None, env_seeds=None):
        """Reset through RLinf and reinitialize agent episode diagnostics."""
        result = super().reset(env_idx=env_idx, env_seeds=env_seeds)
        self._x5_calibrated = False
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        return result

    def _observation(self, *, capture: bool = True) -> dict:
        obs = self.get_native_obs(capture=capture)
        if self.eval_fair:
            from components.sim.robodojo.access import public_observation

            return public_observation(obs)
        return obs

    # ---- unified facade contract ----
    def get_env_meta(self) -> dict[str, Any]:
        """Return the meta info this server was launched with."""
        return dict(self.meta)

    def get_task_language(self) -> str:
        from components.sim.robodojo.tasks import resolve_instruction

        return resolve_instruction(self.env)

    def get_camera_meta(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, Any]:
        cam = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if cam is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        meta: dict[str, Any] = {
            "camera_name": camera_name,
            "intrinsic_matrix": cam.get("intrinsic_matrix"),
            "extrinsic_matrix": cam.get("extrinsic_matrix"),
        }
        color = cam.get("color")
        if color is not None:
            shape = np.asarray(color).shape
            meta["height"], meta["width"] = int(shape[0]), int(shape[1])
        return meta

    def render_camera(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
        depth: bool = False,
    ) -> Any:
        del height, width  # Isaac Sim cameras render at a fixed resolution
        cam = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if cam is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        rgb = np.asarray(cam.get("color"))
        if not depth:
            return rgb
        depth_map = cam.get("distance_to_image_plane")
        if depth_map is None:
            depth_map = cam.get("depth")
        return rgb, (np.asarray(depth_map) if depth_map is not None else None)

    def reset_episode(self) -> dict[str, Any]:
        if self.eval_fair:
            raise RuntimeError("eval-fair does not allow episode reset")
        if self._fresh_reset and int(self.env.take_action_cnt[0]) == 0:
            self._fresh_reset = False
            self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
            return self.get_native_obs()
        self.reset(env_seeds=[self.meta["layout"]])
        self._fresh_reset = False
        return self.get_native_obs()

    def get_motion_state(self) -> dict[str, Any]:
        """Return measured robot poses/openings and held controller targets."""
        return _motion_state(self.env)

    def _check_x5_calibration(self) -> None:
        if self._x5_calibrated:
            return
        roots = set()
        for side in ("left", "right"):
            robot = _motion_robot(self.env, side)
            if robot.ee_link_name != "link6" or len(robot.arm_joint_indices) != 6:
                raise ValueError(
                    f"X5 TCP requires six joints and link6 on the {side} arm"
                )
            roots.add(Path(robot.robot_file))
        for root in roots:
            x5_tcp.validate_assets(root)
        self._x5_calibrated = True

    def plan_arm_path(
        self,
        arm: str,
        target_pose: list[float],
        *,
        pose_reference: str | None = None,
    ) -> dict[str, Any]:
        """Plan a native pose or a calibrated X5 TCP goal."""
        if pose_reference is None:
            return _plan_arm_path(self.env, arm, target_pose)
        if pose_reference != x5_tcp.POSE_REFERENCE:
            return {"status": "unsupported_pose_reference"}
        try:
            self._check_x5_calibration()
        except (OSError, ValueError) as exc:
            return {"status": f"calibration_failed: {exc}"}
        try:
            native = x5_tcp.native_from_tcp(target_pose)
            return _plan_arm_path(self.env, arm, native, validate_path=True)
        except (TypeError, ValueError) as exc:
            return {"status": f"invalid_trajectory: {exc}"}

    def step_joint_update(
        self,
        arm: str,
        arm_qpos: list[float] | None = None,
        gripper: float | None = None,
        *,
        expected_step: int | None = None,
        capture: bool = False,
    ) -> dict[str, Any]:
        """Execute one waypoint while retaining every unspecified target."""
        try:
            robot = _motion_robot(self.env, arm)
            if arm_qpos is None and gripper is None:
                raise ValueError("set arm_qpos and/or gripper")
            if arm_qpos is not None:
                arm_qpos = _arm_target(self.env, robot, arm_qpos)
            if gripper is not None:
                gripper = _gripper_value(gripper)
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return self._action_receipt(self._rejected(str(exc), capture=capture))
        info = self._receipt(int(self.env.take_action_cnt[0]))
        if info["terminated"] or info["truncated"]:
            return self._action_receipt(self._stopped_step(info, capture=capture))
        action = self.get_motion_state()["targets"]
        if arm_qpos is not None:
            action[f"{arm}_arm_joint_state"] = arm_qpos
        if gripper is not None:
            action[f"{arm}_ee_joint_state"] = [gripper]
        return self._action_receipt(
            self.step_native(action, expected_step=expected_step, capture=capture)
        )

    def step_native(
        self, flat_action, *, expected_step: int | None = None, capture: bool = False
    ):
        """Apply one native action, returning observation and authoritative counts.

        Compare expected_step with the native action count before execution.
        Execution exceptions propagate without a zero-action receipt.
        """
        try:
            flat_action = _policy_action(flat_action)
            action_type = _infer_action_type(flat_action)
        except (ValueError, TypeError, KeyError) as exc:
            if expected_step is None:
                raise
            return self._rejected(str(exc), capture=capture)
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return self._rejected(
                "native action counter differs from expected_step", capture=capture
            )
        info = self._receipt(before)
        if info["terminated"] or info["truncated"]:
            if (
                self.eval_fair
                and expected_step is None
                and before >= info["status"]["step_limit"]
            ):
                raise RuntimeError("Episode step budget exhausted")
            return self._stopped_step(info, capture=capture)
        if capture:
            # Flush the previous camera frame before reading each captured observation.
            self.env.get_obs(env_idx=0)
            before_observation = deepcopy(self._observation(capture=False))
        self._fresh_reset = False
        self._sub_env(0).apply_action(
            flat_action, action_type, eval_fair=self.eval_fair
        )
        if capture:
            self.env.get_obs(env_idx=0)
        if self.eval_fair:
            result = self._observation(), 0.0, False, self._receipt(before)
        else:
            alarms = self.bottle_mon.check(self.env)
            if alarms:
                logger.warning("SAFETY ALARM: %s", alarms)
            obs = self.get_native_obs()
            reward_details = _reward_details(self.env, self.bottle_mon)
            reward = float(reward_details.get("reward", 0.0) or 0.0)
            info = self._receipt(before)
            info.update(step_limit=int(self.env.step_lim), safety=alarms)
            result = obs, reward, info["terminated"], info
        if capture:
            return {
                "result": result,
                "before_observation": before_observation,
                "action": flat_action,
                "action_type": action_type,
            }
        return result

    # ---- RoboDojo-specific RPC ----
    def get_obs(self) -> dict[str, Any]:
        return self._observation()

    def get_status(self) -> dict[str, Any]:
        if self.eval_fair:
            return {
                "step": int(self.env.take_action_cnt[0]),
                "step_limit": int(self.env.step_lim),
            }
        return _status(self.env, self.bottle_mon)

    def get_reward_details(self) -> dict[str, Any]:
        return _reward_details(self.env, self.bottle_mon)

    def solve_ik_position(self, arm: str, xyz: list) -> dict[str, Any]:
        return _solve_ik_position(self.env, arm, xyz)

    def get_safety_status(self) -> dict[str, Any]:
        return self.bottle_mon.status()

    def is_success(self) -> bool:
        return bool(self.env.is_success(env_idx=0))

    def get_score(self) -> float:
        """Read cached native scoring state after is_success finalizes rewards."""
        if not hasattr(self.env, "get_score"):
            return 0.0
        return float(self.env.reward_manager.get_score()[0])

    def close(self, clear_cache: bool = True) -> None:
        """Flush video before the bridge releases cameras and the Isaac app."""
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        logger.info("[robodojo-env] shutdown begin")
        try:
            paths = self.recorder.close()
            logger.info("[robodojo-env] videos written: %s", paths)
        finally:
            self._closed = True
            super().close(clear_cache)
            logger.info("[robodojo-env] shutdown complete")

    def _receipt(self, before, *, rejection=None):
        status = self.get_status()
        return {
            "step_before": before,
            "step_after": status["step"],
            "executed_actions": status["step"] - before,
            "status": status,
            "terminated": not self.eval_fair and bool(status.get("success")),
            "truncated": status["step"] >= status["step_limit"]
            or bool(self.env.end_flag[0]),
            **({"rejection": rejection} if rejection else {}),
        }

    def _rejected(self, message, *, capture):
        before = int(self.env.take_action_cnt[0])
        return self._stopped_step(
            self._receipt(before, rejection=message), capture=capture
        )

    def _stopped_step(self, info, *, capture):
        result = self._observation(), 0.0, info["terminated"], info
        return {"result": result} if capture else result

    @staticmethod
    def _action_receipt(response):
        captured = isinstance(response, dict)
        result = response["result"] if captured else response
        obs, _, _, info = result
        receipt = dict(info)
        receipt["episode_status"] = receipt.pop("status")
        if captured:
            return {**response, "result": receipt, "step_result": result}
        receipt["observation"] = obs
        return receipt
