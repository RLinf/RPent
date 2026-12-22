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

import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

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


def _ensure_curobo_configs(assets_path: str) -> None:
    """Expand ``curobo_tmp.yml`` -> ``curobo.yml`` without importing curobo or rlinf."""
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot_dir in sorted(robots_dir.iterdir()):
        if not robot_dir.is_dir():
            continue
        cfg = robot_dir / "curobo.yml"
        if cfg.is_file():
            try:
                text = cfg.read_text()
                if "${ASSETS_PATH}" not in text and assets_path in text:
                    continue
            except OSError:
                pass
        tpl = robot_dir / "curobo_tmp.yml"
        if not tpl.is_file():
            continue
        content = tpl.read_text().replace("${ASSETS_PATH}", str(assets_path))
        tmp = cfg.with_name(f".{cfg.name}.{os.getpid()}.tmp")
        tmp.write_text(content)
        try:
            os.replace(tmp, cfg)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _read_robodojo_progress_score(env: Any, slot_id: int) -> float:
    """Read normalized ``[0.0, 1.0]`` process score for ``slot_id`` (0..100 -> /100)."""
    if not hasattr(env, "get_score"):
        return 0.0
    rm = getattr(env, "reward_manager", None)
    if rm is None or not hasattr(rm, "get_score"):
        return 0.0
    try:
        scores = rm.get_score()
        raw = float(scores[slot_id])
    except Exception:
        return 0.0
    if not np.isfinite(raw):
        return 0.0
    return float(np.clip(raw / 100.0, 0.0, 1.0))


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


def _bind_sorting_demo(
    scene, eval_seed: int, *, graceful_unstable: bool = False
) -> None:
    """Keep native support-arm demonstrations/opponents synchronized with robot actions.

    Covers all RoboDojo ``interact=True`` tasks (``imitate_sorting_sequence``,
    ``make_kong``, ``play_tic_tac_toe``). Idempotent across warm reuses.
    """
    scene.eval_seed = eval_seed
    scene._rpent_unstable_slots = set()
    scene._rpent_graceful_unstable = bool(graceful_unstable)
    if getattr(scene, "_rpent_sorting_bound", False):
        return
    native_apply = scene.apply_target

    def apply_target(control, env_idx=0):
        manager = scene.robot_manager.control_manager
        native_push = manager.push
        scene._rpent_active_apply_slot = int(env_idx)

        def push_with_demo(indices, sequences):
            if hasattr(scene, "support_arm_action"):
                for index, sequence in zip(indices, sequences, strict=True):
                    pending = scene.support_arm_action[index]
                    count = min(len(pending), len(sequence))
                    for substep, target in zip(
                        sequence[:count], pending[:count], strict=True
                    ):
                        substep.update(target)
                    del pending[:count]
            native_push(indices, sequences)

        manager.push = push_with_demo
        try:
            native_apply(control, env_idx)
        finally:
            manager.push = native_push
            scene._rpent_active_apply_slot = None
        if hasattr(scene, "query_support_arm_traj"):
            scene.query_support_arm_traj(env_idx=env_idx)
        if hasattr(scene, "check_support_arm_stable"):
            scene.check_support_arm_stable(env_idx=env_idx)

    def reject_unstable_demo(env_idx):
        slot = int(env_idx)
        unstable = getattr(scene, "_rpent_unstable_slots", None)
        if isinstance(unstable, set):
            unstable.add(slot)
        if hasattr(scene, "unstable_envs") and isinstance(scene.unstable_envs, set):
            scene.unstable_envs.add(slot)
        if getattr(scene, "_rpent_graceful_unstable", False):
            # PEAR semantics: an unstable support-arm outcome ends the episode
            # cleanly as truncated/unstable rather than crashing the worker.
            scene.end_flag[slot] = True
            scene.success[slot] = False
            return
        active = getattr(scene, "_rpent_active_apply_slot", None)
        if active is None or active == slot:
            raise RuntimeError(
                f"RoboDojo sorting demonstration was unstable in slot {slot}"
            )

    scene.apply_target = apply_target
    scene.mark_env_unstable = reject_unstable_demo
    scene._rpent_sorting_bound = True


class RoboDojoAgentEnv:
    """Own RLinf's single-scene runtime directly on the RPC server main thread."""

    def __init__(self, cfg, *, meta: dict, video_dir: str = "") -> None:
        self.meta = meta
        self.eval_fair = meta.get("mode", "dev") == "eval-fair"
        self.recorder = _VideoRecorder(video_dir)
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        from robodojo_runtime.bridge import VectorEnv

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac construction must run on the main thread")
        assets = cfg.get("assets_path") or os.environ.get("ROBODOJO_ASSETS_ROOT")
        if assets:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets)
            _ensure_curobo_configs(str(assets))
        self._fresh_reset = False
        self._closed = False
        max_steps = int(
            cfg.get("max_episode_steps")
            or cfg.task_config.get("max_episode_steps")
            or meta.get("max_episode_steps")
            or 10000
        )
        self._max_episode_steps = max_steps
        os.environ["ROBODOJO_STEP_LIM"] = str(max_steps)
        self.venv = VectorEnv(
            task_config=OmegaConf.to_container(cfg.task_config, resolve=True),
            n_envs=1,
            env_seeds=[meta["layout"]],
        )
        try:
            self.env.step_lim = self._max_episode_steps
            seed_manager = self.env.seed_manager
            seed_manager.config["seed"] = meta.get("seed", 0)
            seed_manager.init_eval()
            if meta.get("task") == "imitate_sorting_sequence":
                _bind_sorting_demo(self.env, seed_manager.eval_seed)
            self.venv.reset(env_seeds=[meta["layout"]])
            self.env.step_lim = self._max_episode_steps
            self._fresh_reset = True
        except BaseException:
            self.close()
            raise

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
        result = self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        if getattr(self, "_max_episode_steps", None) is not None:
            self.env.step_lim = self._max_episode_steps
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

        return resolve_instruction(self.env, task_name=self.meta.get("task"))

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

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return _plan_arm_path(self.env, arm, target_pose)

    def step_joint_update(
        self,
        arm: str,
        arm_qpos: list[float] | None = None,
        gripper: float | None = None,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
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
            return self._action_receipt(
                self._stopped_step(info, capture=capture, render=render)
            )
        action = self.get_motion_state()["targets"]
        if arm_qpos is not None:
            action[f"{arm}_arm_joint_state"] = arm_qpos
        if gripper is not None:
            action[f"{arm}_ee_joint_state"] = [gripper]
        if not render:
            return self._action_receipt(
                self.step_native(
                    action, expected_step=expected_step, capture=capture, render=False
                )
            )
        return self._action_receipt(
            self.step_native(action, expected_step=expected_step, capture=capture)
        )

    def step_joint_trajectory(
        self,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        """Execute a sequence of joint/gripper waypoints in one RPC call.

        Skips intermediate RGB-D camera rendering when ``render=False``,
        eliminating per-waypoint observation serialization overhead during
        planned trajectories and settling hold steps.
        """
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return self._action_receipt(
                self._rejected(
                    "native action counter differs from expected_step",
                    capture=False,
                    render=render,
                )
            )
        try:
            robot = _motion_robot(self.env, arm)
            validated: list[tuple[list[float] | None, float | None]] = []
            for item in updates:
                arm_qpos = item.get("arm_qpos")
                gripper = item.get("gripper")
                if arm_qpos is None and gripper is None:
                    raise ValueError("set arm_qpos and/or gripper")
                q = (
                    _arm_target(self.env, robot, arm_qpos)
                    if arm_qpos is not None
                    else None
                )
                g = _gripper_value(gripper) if gripper is not None else None
                validated.append((q, g))
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return self._action_receipt(
                self._rejected(str(exc), capture=False, render=render)
            )

        info = self._receipt(before)
        if not validated or info["terminated"] or info["truncated"]:
            return self._action_receipt(
                self._stopped_step(info, capture=False, render=render)
            )

        action = self.get_motion_state()["targets"]
        sub_env = self._sub_env(0)
        for q, g in validated:
            cur_step = int(self.env.take_action_cnt[0])
            if cur_step >= int(self.env.step_lim) or bool(self.env.end_flag[0]):
                break
            if q is not None:
                action[f"{arm}_arm_joint_state"] = q
            if g is not None:
                action[f"{arm}_ee_joint_state"] = [g]
            flat_action = _policy_action(action)
            action_type = _infer_action_type(flat_action)
            sub_env.apply_action(flat_action, action_type, eval_fair=self.eval_fair)
            if self.meta.get("episode_protocol") and self.is_success():
                break

        obs = self._observation() if render else None
        final_info = self._receipt(before)
        receipt = self._action_receipt((obs, 0.0, final_info["terminated"], final_info))
        receipt["motion_state"] = self.get_motion_state()
        return receipt

    def step_native(
        self,
        flat_action,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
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
            return self._rejected(str(exc), capture=capture, render=render)
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return self._rejected(
                "native action counter differs from expected_step",
                capture=capture,
                render=render,
            )
        info = self._receipt(before)
        if info["terminated"] or info["truncated"]:
            if (
                self.eval_fair
                and expected_step is None
                and before >= info["status"]["step_limit"]
            ):
                raise RuntimeError("Episode step budget exhausted")
            return self._stopped_step(info, capture=capture, render=render)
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
            obs = self._observation() if (render or capture) else None
            result = obs, 0.0, False, self._receipt(before)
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
            status: dict[str, Any] = {
                "step": int(self.env.take_action_cnt[0]),
                "step_limit": int(self.env.step_lim),
            }
            if self.meta.get("episode_protocol"):
                status["success"] = self.is_success()
                status["score"] = _read_robodojo_progress_score(self.env, 0)
            return status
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
            self.venv.close(clear_cache)
            logger.info("[robodojo-env] shutdown complete")

    def _receipt(self, before, *, rejection=None):
        status = self.get_status()
        return {
            "step_before": before,
            "step_after": status["step"],
            "executed_actions": status["step"] - before,
            "status": status,
            "terminated": bool(status.get("success")),
            "truncated": status["step"] >= status["step_limit"]
            or bool(self.env.end_flag[0]),
            **({"rejection": rejection} if rejection else {}),
        }

    def _rejected(self, message, *, capture, render: bool = True):
        before = int(self.env.take_action_cnt[0])
        return self._stopped_step(
            self._receipt(before, rejection=message), capture=capture, render=render
        )

    def _stopped_step(self, info, *, capture, render: bool = True):
        obs = self._observation() if (render or capture) else None
        result = obs, 0.0, info["terminated"], info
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
