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

"""RPC server owning one RLinf dual-Franka ``RealWorldEnv`` worker."""

from __future__ import annotations

import queue
import threading
import time
from functools import partial
from typing import Any
from uuid import uuid4

import numpy as np

from robots.dual_franka.runtime_config import JOINT_POSITION_LIMITS, load_runtime_config
from robots.franka.env_server import FrankaEnvFacade, main
from robots.franka.native.waypoint_protocol import (
    WAYPOINT_PROTOCOL,
    ControllerStopped,
    waypoint_protocol_error,
)
from rpent.utils.logging import get_logger
from rpent.utils.serialization import to_numpy_tree

logger = get_logger("dual_franka_env_server")
_ARM_INDEX = {"left": 0, "right": 1}


class DualFrankaEnvFacade(FrankaEnvFacade):
    """Expose dual-arm-only recovery in addition to the common Franka RPCs."""

    _METHODS = (*FrankaEnvFacade._METHODS, "recover_joint_posture")
    _OPTIONAL_METHODS = (
        *FrankaEnvFacade._OPTIONAL_METHODS,
        "get_native_state",
        "set_origin_recording",
        "reconnect_stopped_arms",
        "open_robotiq",
        "reactivate_gripper",
    )
    _ARM_METHODS = (set(_METHODS) | set(_OPTIONAL_METHODS)) - {
        "get_env_meta",
        "get_camera_meta",
        "set_origin_recording",
        "reconnect_stopped_arms",
    }

    def _register_rpc(self) -> None:
        super()._register_rpc()
        if callable(getattr(self._backend, "guarded_arm_call", None)):
            # Reading metadata can retire a past fault after manual recovery.
            self._readonly_methods.discard("env.get_env_meta")
            for name in self._ARM_METHODS:
                if f"env.{name}" in self._rpc:
                    self._rpc[f"env.{name}"] = partial(self._arm_call, name)

    def _arm_call(self, name: str, /, *args, **kwargs) -> Any:
        # Only the HTTP/socket layer may raise. RLinf treats a failed wait on
        # a worker as fatal, including for an ordinary controller stop.
        result = self._backend.guarded_arm_call(name, *args, **kwargs)
        if isinstance(result, dict) and result.get("gripper_fault"):
            raise RuntimeError(result["gripper_fault"])
        if isinstance(result, dict) and result.get("controller_fault"):
            raise ControllerStopped(result["controller_fault"])
        return result


def _batch_raw_obs(raw_obs: dict[str, Any]) -> dict[str, Any]:
    """Add the vector-env batch axis to one raw real-world observation."""
    output: dict[str, Any] = {}
    for section, values in raw_obs.items():
        if isinstance(values, dict):
            output[section] = {
                key: np.expand_dims(np.asarray(value), axis=0)
                for key, value in values.items()
            }
        else:
            output[section] = np.expand_dims(np.asarray(values), axis=0)
    return output


def _matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Encode a 3x3 rotation as its first two columns (RLinf rot6d convention)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    return np.concatenate([matrix[:, 0], matrix[:, 1]]).astype(np.float32)


def _pack_dual_action(
    left_xyz: np.ndarray,
    left_rot6d: np.ndarray,
    right_xyz: np.ndarray,
    right_rot6d: np.ndarray,
    *,
    left_grip: float = 0.0,
    right_grip: float = 0.0,
) -> np.ndarray:
    """Assemble a 20-D ``[L_xyz, L_rot6d, L_grip, R_xyz, R_rot6d, R_grip]`` action."""
    left = np.concatenate(
        [
            np.asarray(left_xyz, dtype=np.float32),
            np.asarray(left_rot6d, dtype=np.float32),
            np.array([left_grip], dtype=np.float32),
        ]
    )
    right = np.concatenate(
        [
            np.asarray(right_xyz, dtype=np.float32),
            np.asarray(right_rot6d, dtype=np.float32),
            np.array([right_grip], dtype=np.float32),
        ]
    )
    return np.concatenate([left, right]).astype(np.float32)


def _create_worker_class():
    """Build the Worker subclass only inside the RLinf server environment."""
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.robotics.parts.cameras import Camera, CameraInfo
    from rlinf.scheduler import Worker
    from scipy.spatial.transform import Rotation as Rotation
    from scipy.spatial.transform import Slerp

    from robots.dual_franka.perception import (
        load_calibration_bundle,
        transform_pose_between_base_frames,
    )

    class DualFrankaEnvWorker(Worker):
        """Ray worker that owns both physical Franka arms and camera resources."""

        _controller_fault: str | None = None
        _fault_id: str | None = None
        _checked_hands: dict[str, Any] = {}

        def __init__(self, cfg: Any, controller_config: dict[str, Any]):
            super().__init__()
            from robots.dual_franka.rpent_env import register_rpent_dual_franka_env

            register_rpent_dual_franka_env()
            self.cfg = cfg
            self.controller = dict(controller_config)
            self._dual_franka_calibration_bundle: dict[str, Any] | None = None
            from robots.franka.runtime_config import (
                set_robot_config_path,
                validate_calibration_sources,
            )

            set_robot_config_path(self.controller.get("robot_config_path"))
            validate_calibration_sources()
            self.env = RealWorldEnv(
                cfg.env.eval,
                num_envs=1,
                seed_offset=0,
                total_num_processes=1,
                worker_info=self.worker_info,
            )
            self.action_dim = int(self.env.action_space.shape[-1])
            self.per_arm_dim = int(
                self.env.env.call("get_wrapper_attr", "PER_ARM_ACTION_DIM")[0]
            )
            self.gripper_idx = int(
                self.env.env.call("get_wrapper_attr", "GRIPPER_IDX_IN_ARM")[0]
            )
            if self.per_arm_dim != 10 or self.action_dim != 2 * self.per_arm_dim:
                raise ValueError(
                    "dual-Franka RPent bridge requires the TCP rot6d env "
                    f"(20-D); got action_dim={self.action_dim}, "
                    f"per_arm_dim={self.per_arm_dim}"
                )
            env_config = self.env.env.call("get_wrapper_attr", "config")[0]
            gripper_threshold = float(env_config.binary_gripper_threshold)
            if not np.isfinite(gripper_threshold) or gripper_threshold <= 0:
                self.env.close()
                raise ValueError(
                    "binary_gripper_threshold must be positive so zero holds "
                    "the gripper without issuing an open/close command"
                )
            self.action_scale = np.asarray(env_config.action_scale, dtype=np.float32)
            self._perception_cameras: dict[str, Any] = {}
            self._perception_camera_meta: dict[str, dict[str, Any]] = {}
            try:
                self._raw_rlinf_env().initialize_at_current_pose(self.env)
                self._checked_hands = getattr(
                    self._raw_rlinf_env(), "checked_hands", {}
                )
                self._waypoint_arms = self._raw_rlinf_env().waypoint_arms()
                self._open_perception_cameras()
            except Exception:
                self.env.close()
                raise

        # ------------------------------------------------------------ lifecycle

        def _refresh_controller_fault(self) -> None:
            if self._controller_fault and self._raw_rlinf_env().refresh_stopped_arms():
                logger.info(
                    "Cleared resolved controller fault: %s", self._controller_fault
                )
                self._controller_fault = self._fault_id = None

        def get_env_meta(self) -> dict[str, Any]:
            self._refresh_controller_fault()
            return {
                "ok": True,
                "action_dim": self.action_dim,
                "per_arm_dim": self.per_arm_dim,
                "action_scale": self.action_scale.tolist(),
                "arms": ["left", "right"],
                "explicit_reset_only": True,
                "supports_set_gripper_width": True,
                "supports_open_robotiq": sorted(self._checked_hands),
                "supports_gripper_reactivation": sorted(self._checked_hands),
                "gripper_fault": self._gripper_fault(),
                "supports_move_pose": True,
                "waypoint_protocol": WAYPOINT_PROTOCOL,
                "waypoint_arms": self._waypoint_arms,
                "supports_arm_reconnect": True,
                "joint_position_limits": self.controller["joint_position_limits"],
                "controller_fault": self._controller_fault,
                "fault_id": self._fault_id,
                "supports_origin_recording": True,
                "perception_cameras": sorted(self._perception_cameras),
                "agent_observation": self.controller.get("agent_observation", {}),
                "projection_views": self.controller.get("projection_views", {}),
            }

        def guarded_arm_call(self, name: str, /, *args: Any, **kwargs: Any) -> Any:
            """Keep an arm stop latched while allowing a manual Robotiq release."""
            if name not in DualFrankaEnvFacade._ARM_METHODS:
                return {"ok": False, "error": "Unknown arm method"}
            if name == "open_robotiq":
                return self.open_robotiq(*args, **kwargs)
            if (
                name in {"set_gripper", "set_gripper_width"}
                and self._controller_fault
                and (args[0] if args else kwargs.get("arm")) in self._checked_hands
                and self._raw_rlinf_env().reported_stops_are_idle()
            ):
                # A hand can operate while an idle arm still needs a tracker reconnect.
                return getattr(self, name)(*args, **kwargs)
            if not self._controller_fault:
                try:
                    # Gripper commands check the selected hand in command_width.
                    # A fault on the other hand must not prevent a release.
                    if name not in {
                        "get_robot_state",
                        "get_observation",
                        "reactivate_gripper",
                        "set_gripper",
                        "set_gripper_width",
                    }:
                        fault = self._gripper_fault()
                        if fault:
                            return {"ok": False, "gripper_fault": fault, "error": fault}
                    return getattr(self, name)(*args, **kwargs)
                except ControllerStopped as exc:
                    self._controller_fault = str(exc)
                    self._fault_id = uuid4().hex
                    logger.error("Controller stopped during %s: %s", name, exc)
            return {
                "ok": False,
                "error": self._controller_fault,
                "controller_fault": self._controller_fault,
                "fault_id": self._fault_id,
            }

        def reconnect_stopped_arms(
            self, *, fault_id: str, confirmed: bool
        ) -> dict[str, Any]:
            """Accept one operator acknowledgement for this specific stop only."""
            if (
                confirmed is not True
                or not self._fault_id
                or self._fault_id != fault_id
            ):
                return {"ok": False, "error": "未确认当前故障，取消重连"}
            self._fault_id = uuid4().hex
            try:
                arms = self._raw_rlinf_env().reconnect_stopped_arms()
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            self._controller_fault = self._fault_id = None
            return {"ok": True, "arms": arms}

        def close_env(self) -> None:
            for camera in self._perception_cameras.values():
                try:
                    camera.disconnect()
                except Exception:
                    pass
            self._perception_cameras.clear()
            try:
                self.env.close()
            except Exception:
                pass

        def set_origin_recording(self, *, marker: str, enabled: bool) -> dict[str, Any]:
            """Control only the camera encoders, without a robot observation or reset."""
            try:
                return self._raw_rlinf_env().set_origin_recording(marker, enabled)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def reset(self) -> dict[str, Any]:
            _, info = self.env.reset()
            return {
                "ok": True,
                "info": to_numpy_tree(info),
                "robot_state": self.get_robot_state(),
            }

        # --------------------------------------------------------- observation

        @staticmethod
        def _strip_batch(value: Any) -> Any:
            array = to_numpy_tree(value)
            if isinstance(array, np.ndarray) and array.ndim > 0 and array.shape[0] == 1:
                return array[0]
            if isinstance(array, list) and len(array) == 1:
                return array[0]
            return array

        def get_observation(self) -> dict[str, Any]:
            # Reading the scene must never reset or move the physical robot.
            self._refresh_robot_state()
            raw_obs = self._raw_rlinf_env()._get_observation()
            observation = self.env._wrap_obs(_batch_raw_obs(raw_obs))
            return self._observation_payload(observation)

        def _observation_payload(self, observation: dict[str, Any]) -> dict[str, Any]:
            """Attach camera data to this acquisition, without a server cache."""
            output = {
                key: self._strip_batch(value) for key, value in observation.items()
            }
            value = output.get("extra_view_images")
            if (
                isinstance(value, np.ndarray)
                and value.ndim == 5
                and value.shape[0] == 1
            ):
                output["extra_view_images"] = value[0]
            snapshot_getter = self.env.env.call(
                "get_wrapper_attr", "get_raw_camera_snapshot"
            )[0]
            snapshot = to_numpy_tree(snapshot_getter())
            output["raw_camera_frames"] = snapshot.get("raw_frames", {})
            output["raw_camera_depths"] = snapshot.get("raw_depths", {})
            perception = self._capture_perception_camera_snapshot()
            for raw_key, frame in perception["raw_frames"].items():
                alias = raw_key.removesuffix("_rgb")
                output[f"{alias}_images"] = frame
            for raw_key, depth in perception["raw_depths"].items():
                alias = raw_key.removesuffix("_rgb")
                output[f"{alias}_depths"] = depth
            return output

        # --------------------------------------------------------- arm state

        def _arm_states(self) -> tuple[Any, Any]:
            left = self.env.env.call("get_wrapper_attr", "_left_state")[0]
            right = self.env.env.call("get_wrapper_attr", "_right_state")[0]
            return left, right

        @property
        def _raw_env(self) -> Any:
            return self.env.env.envs[0]

        def _raw_rlinf_env(self) -> Any:
            # Joint recovery and state refresh require methods below the
            # vector-environment wrapper.
            return self._raw_env.unwrapped

        def _refresh_robot_state(self) -> None:
            # The official accessor refreshes the arm states without moving them.
            raw = self._raw_rlinf_env()
            if raw.config.is_dummy:
                return
            raw.get_tcp_pose()

        def _gripper_fault(self) -> str | None:
            for arm, hand in self._checked_hands.items():
                feedback = hand.read_feedback()
                if not feedback["ok"]:
                    return f"{arm}: {feedback['error']}"
            return None

        def reactivate_gripper(self, *, arm: str, confirmed: bool) -> dict[str, Any]:
            """Recalibrate one empty hand in place, leaving both arms untouched."""
            if confirmed is not True or arm not in self._checked_hands:
                return {"ok": False, "error": "Select and confirm one empty 2F-85"}
            state = self.get_robot_state()
            for side in ("left", "right"):
                velocity = np.asarray(state[f"{side}_arm"].get("arm_joint_velocity"))
                if (
                    velocity.shape != (7,)
                    or not np.isfinite(velocity).all()
                    or np.max(np.abs(velocity)) >= 0.015
                    or state["joint_health"][side]["status"] == "critical"
                ):
                    return {"ok": False, "error": f"Check {side} arm before activation"}
            return {"arm": arm, **self._checked_hands[arm].reactivate_empty()}

        def _gripper_states(self) -> dict[str, dict[str, Any]]:
            """Read each independent hand; arm snapshots do not contain its state."""
            raw = self._raw_rlinf_env()
            states: dict[str, dict[str, Any]] = {}
            for arm in ("left", "right"):
                if raw.config.is_dummy:
                    states[arm] = {
                        "gripper_open": None,
                        "gripper_position": None,
                        "gripper_max_width": 0.085,
                    }
                    continue
                if arm in self._checked_hands:
                    hand = self._checked_hands[arm]
                    feedback = hand.read_feedback()
                    states[arm] = {
                        "gripper_open": bool(hand.is_open) if feedback["ok"] else None,
                        "gripper_position": feedback.get("width_m"),
                        "gripper_max_width": float(hand.max_width),
                        "gripper_feedback": feedback,
                    }
                    continue
                hand = raw.robot.child(arm).child("end_effector")
                states[arm] = {
                    "gripper_open": bool(hand.is_open),
                    "gripper_position": float(hand.position),
                    "gripper_max_width": float(
                        getattr(hand, "max_width", 0.085) or 0.085
                    ),
                }
            return states

        def _reset_both_joints_no_gripper(self, reset_qpos: Any) -> dict[str, Any]:
            # Reset joints directly so the episode reset does not change grippers.
            raw = self._raw_rlinf_env()
            results: dict[str, Any] = {}
            errors: dict[str, BaseException] = {}

            def run(arm: str, ctrl: Any, qpos: Any) -> None:
                try:
                    results[arm] = ctrl.reset_joint(qpos)
                except BaseException as exc:
                    errors[arm] = exc

            threads = [
                threading.Thread(
                    target=run,
                    args=("left", raw.robot.child("left").child("arm"), reset_qpos[0]),
                    daemon=True,
                ),
                threading.Thread(
                    target=run,
                    args=(
                        "right",
                        raw.robot.child("right").child("arm"),
                        reset_qpos[1],
                    ),
                    daemon=True,
                ),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if errors:
                arm, exc = next(iter(errors.items()))
                raise RuntimeError(f"{arm} reset_joint failed: {exc}") from exc
            return results

        def _arm_poses(self) -> tuple[np.ndarray, np.ndarray]:
            left, right = self._arm_states()
            return (
                np.asarray(left.tcp_pose, dtype=np.float32),
                np.asarray(right.tcp_pose, dtype=np.float32),
            )

        def _calibration_bundle(self) -> dict[str, Any]:
            bundle = self._dual_franka_calibration_bundle
            if bundle is None:
                bundle = load_calibration_bundle()
                self._dual_franka_calibration_bundle = bundle
            return bundle

        def _pose_to_world(self, arm: str, pose: Any) -> np.ndarray:
            source = "left_base" if arm == "left" else "right_base"
            return transform_pose_between_base_frames(
                pose,
                target="right_base",
                source=source,
                calibration=self._calibration_bundle(),
            ).astype(np.float32)

        def _pose_from_world(self, arm: str, pose: Any) -> np.ndarray:
            target = "left_base" if arm == "left" else "right_base"
            return transform_pose_between_base_frames(
                pose,
                target=target,
                source="right_base",
                calibration=self._calibration_bundle(),
            ).astype(np.float32)

        def _world_arm_poses(self) -> tuple[np.ndarray, np.ndarray]:
            left, right = self._arm_poses()
            return self._pose_to_world("left", left), self._pose_to_world(
                "right", right
            )

        def _arm_rot6d(self, pose: np.ndarray) -> np.ndarray:
            return _matrix_to_rot6d(Rotation.from_quat(pose[3:]).as_matrix())

        def _hold_action(
            self,
            left: np.ndarray,
            right: np.ndarray,
            *,
            left_grip: float = 0.0,
            right_grip: float = 0.0,
        ) -> np.ndarray:
            """Hold both poses without reissuing a gripper command by default."""
            return _pack_dual_action(
                left[:3],
                self._arm_rot6d(left),
                right[:3],
                self._arm_rot6d(right),
                left_grip=left_grip,
                right_grip=right_grip,
            )

        def _joint_health_from_raw(self, raw: dict[str, Any]) -> dict[str, Any]:
            return {
                arm: self._joint_health_for_arm(arm, raw.get(arm))
                for arm in ("left", "right")
            }

        def _joint_health_for_arm(self, arm: str, state: Any) -> dict[str, Any]:
            if not isinstance(state, dict):
                return {"status": "unknown", "reason": "missing arm state"}
            native = self._native_joint_health(state)
            q = state.get("arm_joint_position")
            if not isinstance(q, (list, tuple, np.ndarray)) or len(q) != 7:
                status = (
                    "critical"
                    if native["critical_reasons"]
                    else "warning"
                    if native["warning_reasons"]
                    else "unknown"
                )
                return {
                    "status": status,
                    "reason": "missing arm_joint_position",
                    "native": native["summary"],
                    "reasons": native["critical_reasons"] or native["warning_reasons"],
                }
            q_arr = np.asarray(q, dtype=np.float32)
            raw = self._raw_rlinf_env()
            reset_qpos = raw.config.joint_reset_qpos
            if isinstance(reset_qpos, (list, tuple)) and len(reset_qpos) >= 2:
                reset_idx = 0 if arm == "left" else 1
                nominal = np.asarray(reset_qpos[reset_idx], dtype=np.float32)
            else:
                nominal = np.zeros(7, dtype=np.float32)
            drift = q_arr - nominal
            low, high = JOINT_POSITION_LIMITS[self.controller["joint_position_limits"]]
            margin = np.minimum(q_arr - low, high - q_arr)
            jacobian = state.get("arm_jacobian")
            sigma_min = None
            condition_number = None
            if isinstance(jacobian, (list, tuple, np.ndarray)):
                try:
                    sv = np.linalg.svd(
                        np.asarray(jacobian, dtype=np.float32),
                        compute_uv=False,
                    )
                    sigma_min = float(np.min(sv))
                    condition_number = float(np.max(sv) / max(np.min(sv), 1e-12))
                except Exception:
                    pass

            thresholds = self.controller["joint_health_thresholds"].get(arm, {})
            reasons: list[str] = []
            critical_reasons: list[str] = []
            reasons.extend(native["warning_reasons"])
            critical_reasons.extend(native["critical_reasons"])

            def check(name: str, value: float | None, warning_op, critical_op) -> None:
                if value is None:
                    return
                warning = thresholds.get(f"warning_{name}")
                critical = thresholds.get(f"critical_{name}")
                if critical is not None and critical_op(value, float(critical)):
                    critical_reasons.append(f"{name}={value:.4g}")
                elif warning is not None and warning_op(value, float(warning)):
                    reasons.append(f"{name}={value:.4g}")

            drift_l2 = float(np.linalg.norm(drift))
            min_joint_margin = float(np.min(margin))
            check("drift_l2", drift_l2, lambda v, t: v > t, lambda v, t: v > t)
            check("q1", float(q_arr[0]), lambda v, t: v > t, lambda v, t: v > t)
            check("q3", float(q_arr[2]), lambda v, t: v < t, lambda v, t: v < t)
            check(
                "condition_number",
                condition_number,
                lambda v, t: v > t,
                lambda v, t: v > t,
            )
            check("sigma_min", sigma_min, lambda v, t: v < t, lambda v, t: v < t)
            check(
                "min_joint_margin",
                min_joint_margin,
                lambda v, t: v < t,
                lambda v, t: v < t,
            )
            status = "critical" if critical_reasons else "warning" if reasons else "ok"
            return {
                "status": status,
                "reasons": critical_reasons or reasons,
                "q": q_arr.round(5).tolist(),
                "nominal_q": nominal.round(5).tolist(),
                "drift_from_nominal": drift.round(5).tolist(),
                "drift_l2": round(drift_l2, 5),
                "max_abs_drift": round(float(np.max(np.abs(drift))), 5),
                "min_joint_margin": round(min_joint_margin, 5),
                "worst_margin_joint": int(np.argmin(margin)) + 1,
                "condition_number": round(condition_number, 5)
                if condition_number is not None
                else None,
                "sigma_min": round(sigma_min, 5) if sigma_min is not None else None,
                "native": native["summary"],
            }

        @staticmethod
        def _native_joint_health(state: dict[str, Any]) -> dict[str, Any]:
            def active_flags(value: Any) -> list[str]:
                if not isinstance(value, dict):
                    return []
                return [
                    str(name)
                    for name, enabled in value.items()
                    if isinstance(enabled, (bool, np.bool_)) and bool(enabled)
                ]

            def any_array(value: Any) -> bool:
                if not isinstance(value, (list, tuple, np.ndarray)):
                    return False
                return bool(np.asarray(value, dtype=bool).any())

            warning_reasons: list[str] = []
            critical_reasons: list[str] = []
            mode = state.get("robot_mode")
            mode_text = str(mode) if mode is not None else None
            mode_lower = mode_text.lower() if mode_text else ""
            if bool(state.get("has_errors")):
                critical_reasons.append("franka_has_errors")
            for name in active_flags(state.get("current_errors")):
                critical_reasons.append(f"current_error:{name}")
            # Previous motion errors are warnings; active errors are critical.
            for name in active_flags(state.get("last_motion_errors")):
                warning_reasons.append(f"last_motion_error:{name}")
            if mode_lower and any(token in mode_lower for token in ("error", "reflex")):
                critical_reasons.append(f"robot_mode:{mode_text}")
            elif mode_lower and "userstopped" in mode_lower:
                warning_reasons.append(f"robot_mode:{mode_text}")
            if any_array(state.get("joint_collision")):
                critical_reasons.append("joint_collision")
            if any_array(state.get("cartesian_collision")):
                critical_reasons.append("cartesian_collision")
            if any_array(state.get("joint_contact")):
                warning_reasons.append("joint_contact")
            if any_array(state.get("cartesian_contact")):
                warning_reasons.append("cartesian_contact")
            return {
                "critical_reasons": critical_reasons,
                "warning_reasons": warning_reasons,
                "summary": {
                    "robot_mode": mode_text,
                    "has_errors": state.get("has_errors"),
                    "current_errors": active_flags(state.get("current_errors")),
                    "last_motion_errors": active_flags(state.get("last_motion_errors")),
                    "joint_contact": any_array(state.get("joint_contact")),
                    "cartesian_contact": any_array(state.get("cartesian_contact")),
                    "joint_collision": any_array(state.get("joint_collision")),
                    "cartesian_collision": any_array(state.get("cartesian_collision")),
                },
            }

        def get_robot_state(self) -> dict[str, Any]:
            self._refresh_robot_state()
            left, right = self._arm_states()
            left_raw = to_numpy_tree(left)
            right_raw = to_numpy_tree(right)
            grippers = self._gripper_states()
            left_out = {**left_raw, **grippers["left"]}
            right_out = {**right_raw, **grippers["right"]}
            if "tcp_pose" in left_raw:
                left_out["raw_tcp_pose"] = left_raw["tcp_pose"]
                left_out["raw_tcp_pose_frame"] = "left_base"
                left_out["tcp_pose"] = self._pose_to_world("left", left_raw["tcp_pose"])
                left_out["tcp_pose_frame"] = "right_base"
            if "tcp_pose" in right_raw:
                right_out["raw_tcp_pose"] = right_raw["tcp_pose"]
                right_out["raw_tcp_pose_frame"] = "right_base"
                right_out["tcp_pose_frame"] = "right_base"
            return {
                "coordinate_frame": "right_base",
                "left_arm": left_out,
                "right_arm": right_out,
                "joint_health": self._joint_health_from_raw(
                    {
                        "left": left_raw,
                        "right": right_raw,
                    }
                ),
                "action_dim": self.action_dim,
                "per_arm_dim": self.per_arm_dim,
                "action_scale": self.action_scale.tolist(),
            }

        def get_camera_meta(self) -> dict[str, Any] | None:
            metadata: dict[str, Any] = {}
            try:
                specs_getter = self.env.env.call(
                    "get_wrapper_attr", "_all_camera_specs"
                )[0]
                specs = list(specs_getter())
            except Exception as exc:
                return metadata or {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            cameras = {
                name: {"serial": serial, "type": camera_type}
                for name, serial, camera_type in specs
            }
            main_key = self.cfg.env.eval.get("main_image_key")
            extras = [name for name, _, _ in specs if name != main_key]
            metadata.update(
                {
                    name: {"serial": serial, "type": camera_type}
                    for name, serial, camera_type in specs
                }
            )
            metadata_getter = self.env.env.call(
                "get_wrapper_attr", "get_raw_camera_metadata"
            )[0]
            metadata.update(to_numpy_tree(metadata_getter()))
            metadata.update(self._perception_camera_meta)
            return {
                "cameras": cameras,
                "observation_camera_map": {
                    "main": main_key,
                    **{f"extra_{index}": name for index, name in enumerate(extras)},
                },
                "agent_observation": self.controller.get("agent_observation", {}),
                "projection_views": self.controller.get("projection_views", {}),
                **metadata,
            }

        def _open_perception_cameras(self) -> None:
            if self._raw_rlinf_env().config.is_dummy:
                return
            for alias, raw_config in self.controller["perception"]["cameras"].items():
                resolution = tuple(
                    int(value) for value in raw_config.get("resolution", [640, 480])
                )
                if len(resolution) != 2:
                    raise ValueError(
                        f"perception camera {alias!r} resolution must have two values"
                    )
                info = CameraInfo(
                    name=f"{alias}_rgb",
                    serial_number=str(raw_config["serial_number"]),
                    camera_type=str(raw_config.get("camera_type", "realsense")),
                    resolution=resolution,
                    fps=int(raw_config.get("fps", 15)),
                    enable_depth=bool(raw_config.get("enable_depth", True)),
                )
                camera = Camera.of(info)
                camera.connect()
                try:
                    camera.get_frame(timeout=8)
                except Exception:
                    camera.disconnect()
                    raise
                self._perception_cameras[str(alias)] = camera

        def _capture_perception_camera_snapshot(self) -> dict[str, dict[str, Any]]:
            # Deferred: the helper imports RLinf camera types with the single-arm env.
            from robots.franka.rpent_env import realsense_color_intrinsics

            output: dict[str, dict[str, Any]] = {
                "raw_frames": {},
                "raw_depths": {},
                "camera_meta": {},
            }
            for alias, camera in self._perception_cameras.items():
                try:
                    reading = camera.get_observation(timeout=2)
                except queue.Empty as exc:
                    raise RuntimeError(
                        f"Camera {alias} did not return a fresh frame; refusing cached RGBD"
                    ) from exc
                frame = np.asarray(reading["frame"])
                if frame.ndim != 3 or frame.shape[-1] < 3:
                    continue
                rgb = frame[..., :3][..., ::-1].astype(np.uint8, copy=True)
                raw_key = f"{alias}_rgb"
                output["raw_frames"][raw_key] = rgb
                depth = None
                if "depth" in reading:
                    depth = np.asarray(reading["depth"], dtype=np.float32).copy()
                    output["raw_depths"][raw_key] = depth
                intrinsics = realsense_color_intrinsics(camera)
                info = camera.camera_info
                height, width = rgb.shape[:2]
                meta = {
                    "name": raw_key,
                    "serial_number": info.serial_number,
                    "camera_type": info.camera_type,
                    "raw_resolution": [width, height],
                    "output_resolution": [width, height],
                    "crop_bounds_xyxy": [0, 0, width, height],
                    "crop_region": None,
                    "depth_scale": float(camera.depth_scale),
                    "depth_unit": "m" if depth is not None else None,
                    "depth_aligned_to_color": bool(info.enable_depth),
                    "extrinsic_cam2base": None,
                    "extrinsic_cam2ee": None,
                    "raw_color_intrinsics": intrinsics,
                    "intrinsic_K": [
                        [intrinsics["fx"], 0.0, intrinsics["ppx"]],
                        [0.0, intrinsics["fy"], intrinsics["ppy"]],
                        [0.0, 0.0, 1.0],
                    ],
                    "depth_enabled": bool(info.enable_depth),
                    "depth_available": depth is not None,
                    "projection_supported": depth is not None,
                    "camera_alias": alias,
                    "rgb_shape": list(rgb.shape),
                    "depth_shape": list(depth.shape) if depth is not None else None,
                }
                output["camera_meta"][raw_key] = meta
                self._perception_camera_meta[raw_key] = meta
            return output

        # --------------------------------------------------------- primitives

        def _arm_index(self, arm: str) -> int:
            index = _ARM_INDEX.get(str(arm).strip().lower())
            if index is None:
                raise ValueError("arm must be 'left' or 'right'")
            return index

        def move_delta(self, arm: str, delta_xyz: Any) -> dict[str, Any]:
            arm_idx = self._arm_index(arm)
            arm_name = ["left", "right"][arm_idx]
            requested = np.asarray(delta_xyz, dtype=np.float32)
            self._refresh_robot_state()
            left, right = self._arm_poses()
            start_local = left if arm_idx == 0 else right
            start_world = self._pose_to_world(arm_name, start_local)
            target_world = start_world.copy()
            target_world[:3] = start_world[:3] + requested
            max_step = self.controller["move_max_step_m"]
            deadline = time.time() + self.controller["move_timeout_s"]
            max_iterations = max(
                self.controller["min_iterations"],
                int(np.ceil(np.max(np.abs(requested)) / max_step))
                * self.controller["iteration_multiplier"],
            )
            iterations = 0
            while iterations < max_iterations and time.time() < deadline:
                left, right = self._arm_poses()
                current_local = left if arm_idx == 0 else right
                current_world = self._pose_to_world(arm_name, current_local)
                remaining = target_world[:3] - current_world[:3]
                if np.linalg.norm(remaining) <= self.controller["move_tolerance_m"]:
                    break
                step_xyz = np.clip(remaining, -max_step, max_step)
                next_world = current_world.copy()
                next_world[:3] = current_world[:3] + step_xyz
                next_local = self._pose_from_world(arm_name, next_world)
                action = self._hold_action(left, right)
                base = arm_idx * self.per_arm_dim
                action[base : base + 3] = next_local[:3]
                self.env.step(action[None, :], auto_reset=False)
                iterations += 1
            left, right = self._arm_poses()
            final_local = left if arm_idx == 0 else right
            final_world = self._pose_to_world(arm_name, final_local)
            error = float(np.linalg.norm(target_world[:3] - final_world[:3]))
            return {
                "ok": error <= self.controller["move_tolerance_m"],
                "arm": arm_name,
                "coordinate_frame": "right_base",
                "requested_delta_xyz": requested.tolist(),
                "start_tcp_pose": start_world.tolist(),
                "final_tcp_pose": final_world.tolist(),
                "target_tcp_pose": target_world.tolist(),
                "raw_tcp_pose_frame": "left_base"
                if arm_name == "left"
                else "right_base",
                "start_raw_tcp_pose": start_local.tolist(),
                "final_raw_tcp_pose": final_local.tolist(),
                "final_error_m": error,
                "steps_used": iterations,
            }

        def rotate_delta(self, arm: str, delta_rpy: Any) -> dict[str, Any]:
            arm_idx = self._arm_index(arm)
            arm_name = ["left", "right"][arm_idx]
            requested = np.asarray(delta_rpy, dtype=np.float32)
            self._refresh_robot_state()
            left, right = self._arm_poses()
            start_local = left if arm_idx == 0 else right
            start_world = self._pose_to_world(arm_name, start_local)
            start_rot = Rotation.from_quat(start_world[3:])
            target_rot = Rotation.from_euler("xyz", requested) * start_rot
            target_angle = float((target_rot * start_rot.inv()).magnitude())
            rotation_path = Slerp([0, 1], Rotation.concatenate([start_rot, target_rot]))
            max_step = self.controller["rotate_max_step_rad"]
            reference_steps = int(np.ceil(target_angle / max_step))
            deadline = time.time() + self.controller["rotate_timeout_s"]
            max_iterations = max(
                self.controller["min_iterations"],
                int(np.ceil(np.linalg.norm(requested) / max_step))
                * self.controller["iteration_multiplier"],
            )
            iterations = 0
            error = float("inf")
            drift_limit = self.controller["rotate_max_drift_m"]
            while iterations < max_iterations and time.time() < deadline:
                left, right = self._arm_poses()
                current_local = left if arm_idx == 0 else right
                current_world = self._pose_to_world(arm_name, current_local)
                current_rot = Rotation.from_quat(current_world[3:])
                error_rotvec = (target_rot * current_rot.inv()).as_rotvec()
                error = float(np.linalg.norm(error_rotvec))
                position_error = float(
                    np.linalg.norm(current_world[:3] - start_world[:3])
                )
                if position_error > drift_limit:
                    raise RuntimeError(
                        f"{arm_name} rotation aborted: position drift "
                        f"{position_error:.4f} m exceeds {drift_limit:.4f} m"
                    )
                if (
                    iterations >= reference_steps
                    and error <= self.controller["rotate_tolerance_rad"]
                ):
                    break
                # Preserve the skill's step limit even if hardware compliance
                # allows larger steps, without changing the shared VLA controller.
                step_rot = (
                    target_rot
                    if iterations + 1 >= reference_steps
                    else rotation_path((iterations + 1) * max_step / target_angle)
                )
                next_world = start_world.copy()
                next_world[3:] = step_rot.as_quat()
                next_local = self._pose_from_world(arm_name, next_world)
                action = self._hold_action(left, right)
                base = arm_idx * self.per_arm_dim
                action[base : base + 3] = next_local[:3]
                action[base + 3 : base + 9] = _matrix_to_rot6d(
                    Rotation.from_quat(next_local[3:]).as_matrix()
                )
                self.env.step(action[None, :], auto_reset=False)
                iterations += 1
            left, right = self._arm_poses()
            final_local = left if arm_idx == 0 else right
            final_world = self._pose_to_world(arm_name, final_local)
            error = float(
                (target_rot * Rotation.from_quat(final_world[3:]).inv()).magnitude()
            )
            position_error = float(np.linalg.norm(final_world[:3] - start_world[:3]))
            if position_error > drift_limit:
                raise RuntimeError(
                    f"{arm_name} rotation aborted: position drift "
                    f"{position_error:.4f} m exceeds {drift_limit:.4f} m"
                )
            move_ok = True
            if position_error > self.controller["move_tolerance_m"]:
                correction = self.move_delta(
                    arm_name, start_world[:3] - final_world[:3]
                )
                move_ok = correction["ok"]
                # Include both rotation and translation compensation steps.
                iterations += correction["steps_used"]
                left, right = self._arm_poses()
                final_local = left if arm_idx == 0 else right
                final_world = self._pose_to_world(arm_name, final_local)
                position_error = float(
                    np.linalg.norm(final_world[:3] - start_world[:3])
                )
                error = float(
                    (target_rot * Rotation.from_quat(final_world[3:]).inv()).magnitude()
                )
            return {
                "ok": move_ok
                and error <= self.controller["rotate_tolerance_rad"]
                and position_error <= self.controller["move_tolerance_m"],
                "arm": arm_name,
                "coordinate_frame": "right_base",
                "requested_delta_rpy": requested.tolist(),
                "start_tcp_pose": start_world.tolist(),
                "final_tcp_pose": final_world.tolist(),
                "raw_tcp_pose_frame": "left_base"
                if arm_name == "left"
                else "right_base",
                "start_raw_tcp_pose": start_local.tolist(),
                "final_raw_tcp_pose": final_local.tolist(),
                "final_error_rad": error,
                "steps_used": iterations,
            }

        def open_robotiq(self, *, arm: str) -> dict[str, Any]:
            """Fully open one serial hand without querying or recovering either arm."""
            if arm not in ("left", "right") or arm not in self._checked_hands:
                return {"ok": False, "gripper_fault": f"No Robotiq 2F-85 on {arm!r}"}
            return self.set_gripper_width(
                arm, width_m=self._checked_hands[arm].max_width
            )

        def set_gripper(self, arm: str, *, open: bool) -> dict[str, Any]:
            arm_idx = self._arm_index(arm)
            arm_name = ["left", "right"][arm_idx]
            if arm_name in self._checked_hands:
                width = self._checked_hands[arm_name].max_width if open else 0.0
                return {
                    **self.set_gripper_width(arm_name, width_m=width),
                    "target_gripper_open": bool(open),
                }
            self._refresh_robot_state()
            deadline = time.time() + self.controller["gripper_timeout_s"]
            command = 1.0 if open else -1.0
            iterations = 0
            reached = False
            while (
                iterations < self.controller["gripper_max_iterations"]
                and time.time() < deadline
            ):
                left, right = self._arm_poses()
                action = self._hold_action(left, right)
                action[arm_idx * self.per_arm_dim + self.gripper_idx] = command
                self.env.step(action[None, :], auto_reset=False)
                time.sleep(self.controller["gripper_settle_s"])
                state = self._gripper_states()[arm_name]
                reached = state["gripper_open"] == bool(open)
                iterations += 1
                if reached:
                    break
            return {
                "ok": reached,
                "arm": arm_name,
                "target_gripper_open": bool(open),
                "steps_used": iterations,
                "robot_state": self.get_robot_state(),
            }

        def set_gripper_width(self, arm: str, *, width_m: float) -> dict[str, Any]:
            arm_idx = self._arm_index(arm)
            arm_name = ["left", "right"][arm_idx]
            if arm_name in self._checked_hands:
                hand = self._checked_hands[arm_name]
                feedback = hand.command_width(float(width_m))
                if not feedback["ok"]:
                    return {
                        "ok": False,
                        "arm": arm_name,
                        "gripper_fault": feedback["error"],
                    }
                return {
                    "ok": True,
                    "arm": arm_name,
                    "target_width_m": width_m,
                    "gripper_position": feedback["width_m"],
                    "gripper_max_width": hand.max_width,
                    "gripper_feedback": feedback,
                    "steps_used": 1,
                }
            self._refresh_robot_state()
            raw = self._raw_rlinf_env()
            if raw.config.is_dummy:
                return {
                    "ok": True,
                    "arm": arm_name,
                    "target_width_m": float(width_m),
                    "gripper_position": float(width_m),
                    "gripper_max_width": 0.085,
                    "steps_used": 1,
                    "robot_state": self.get_robot_state(),
                }
            hand = raw.robot.child(arm_name).child("end_effector")
            max_w = float(getattr(hand, "max_width", 0.085) or 0.085)
            clamped = float(np.clip(width_m, 0.0, max_w))
            if clamped <= 0.002 and callable(getattr(hand, "close", None)):
                hand.close()
            elif clamped >= max_w - 0.002 and callable(getattr(hand, "open", None)):
                hand.open()
            elif callable(getattr(hand, "move", None)):
                hand.move(clamped)
            else:
                return self.set_gripper(arm_name, open=clamped >= 0.5 * max_w)
            time.sleep(self.controller["gripper_settle_s"])
            gstate = self._gripper_states()[arm_name]
            measured = float(gstate.get("gripper_position") or 0.0)
            return {
                "ok": abs(measured - clamped) <= max(0.01, 0.08 * max_w),
                "arm": arm_name,
                "target_width_m": clamped,
                "gripper_position": measured,
                "gripper_max_width": max_w,
                "steps_used": 1,
                "robot_state": self.get_robot_state(),
            }

        def get_native_state(self, *, arm: str, pad: list[float]) -> dict[str, Any]:
            """Read the native controller frame for comparison with the rig's TCP."""
            if arm not in self._checked_hands:
                return {"ok": False, "error": "Select an arm with a 2F-85"}
            feedback = self._checked_hands[arm].read_feedback()
            if not feedback["ok"]:
                return feedback
            return self._raw_rlinf_env().get_native_state(arm, pad, feedback)

        def move_native_pose(
            self, *, arm: str, request: dict[str, Any]
        ) -> dict[str, Any]:
            """Read the selected Robotiq on its owner before each native motion."""
            if error := waypoint_protocol_error(request):
                return {"ok": False, "error": error}
            if arm not in self._checked_hands:
                return {"ok": False, "error": "Native motion needs a selected 2F-85"}
            feedback = self._checked_hands[arm].read_feedback()
            if not feedback["ok"]:
                return feedback
            return self._raw_rlinf_env().move_native_pose(arm, request, feedback)

        def move_pose(
            self,
            arm: str,
            target_pose_xyzw: Any,
            *,
            pos_tolerance_m: float | None = None,
            rot_tolerance_rad: float | None = None,
            timeout_s: float | None = None,
        ) -> dict[str, Any]:
            """Move one arm's O_T_EE to target [x,y,z,qx,qy,qz,qw] in right_base via simultaneous 10Hz Slerp + stagnation exit."""
            arm_idx = self._arm_index(arm)
            arm_name = ["left", "right"][arm_idx]
            target_world = np.asarray(target_pose_xyzw, dtype=np.float32).reshape(7)
            pos_tol = (
                float(pos_tolerance_m)
                if pos_tolerance_m is not None
                else max(float(self.controller["move_tolerance_m"]), 0.011)
            )
            rot_tol = (
                float(rot_tolerance_rad)
                if rot_tolerance_rad is not None
                else max(float(self.controller["rotate_tolerance_rad"]), 0.11)
            )
            base_timeout = float(timeout_s) if timeout_s is not None else 6.5
            max_step_m = min(float(self.controller["move_max_step_m"]), 0.015)
            max_step_rad = min(float(self.controller["rotate_max_step_rad"]), 0.055)
            try:
                is_dummy = bool(getattr(self._raw_rlinf_env().config, "is_dummy", True))
            except Exception:
                is_dummy = True

            self._refresh_robot_state()
            hold_left, hold_right = self._arm_poses()
            start_local = hold_left if arm_idx == 0 else hold_right
            start_world = self._pose_to_world(arm_name, start_local)
            start_rot = Rotation.from_quat(start_world[3:])
            target_rot = Rotation.from_quat(target_world[3:])
            total_dist = float(np.linalg.norm(target_world[:3] - start_world[:3]))
            total_angle = float((target_rot * start_rot.inv()).magnitude())
            ref_steps = max(
                1,
                int(np.ceil(total_dist / max_step_m)),
                int(np.ceil(total_angle / max_step_rad)),
            )
            move_timeout = max(base_timeout, 0.12 * ref_steps + 3.0)
            slerp = (
                Slerp([0.0, 1.0], Rotation.concatenate([start_rot, target_rot]))
                if total_angle > 1e-5
                else None
            )
            deadline = time.time() + move_timeout
            max_iterations = ref_steps + 25
            iterations = 0
            settle_history: list[tuple[float, float]] = []

            while iterations < max_iterations and time.time() < deadline:
                left, right = self._arm_poses()
                cur_local = left if arm_idx == 0 else right
                cur_world = self._pose_to_world(arm_name, cur_local)
                pos_err = float(np.linalg.norm(target_world[:3] - cur_world[:3]))
                rot_err = float(
                    (target_rot * Rotation.from_quat(cur_world[3:]).inv()).magnitude()
                )
                if pos_err <= pos_tol and rot_err <= rot_tol:
                    break
                if iterations >= ref_steps:
                    settle_history.append((pos_err, rot_err))
                    if len(settle_history) >= 8:
                        prev_pos, prev_rot = settle_history[-8]
                        if (prev_pos - pos_err) < 0.0015 and (
                            prev_rot - rot_err
                        ) < 0.008:
                            break
                alpha = min(1.0, float(iterations + 1) / float(ref_steps))
                next_world = start_world.copy()
                next_world[:3] = start_world[:3] + alpha * (
                    target_world[:3] - start_world[:3]
                )
                next_world[3:] = (
                    target_rot.as_quat()
                    if (slerp is None or alpha >= 1.0)
                    else slerp(alpha).as_quat()
                )
                next_local = self._pose_from_world(arm_name, next_world)
                action = self._hold_action(hold_left, hold_right)
                base = arm_idx * self.per_arm_dim
                action[base : base + 3] = next_local[:3]
                action[base + 3 : base + 9] = _matrix_to_rot6d(
                    Rotation.from_quat(next_local[3:]).as_matrix()
                )
                t_step = time.time()
                self.env.step(action[None, :], auto_reset=False)
                if not is_dummy:
                    rem_dt = 0.08 - (time.time() - t_step)
                    if rem_dt > 0.0:
                        time.sleep(rem_dt)
                iterations += 1

            self._refresh_robot_state()
            left, right = self._arm_poses()
            final_local = left if arm_idx == 0 else right
            final_world = self._pose_to_world(arm_name, final_local)
            pos_err = float(np.linalg.norm(target_world[:3] - final_world[:3]))
            rot_err = float(
                (target_rot * Rotation.from_quat(final_world[3:]).inv()).magnitude()
            )
            return {
                "ok": pos_err <= pos_tol and rot_err <= rot_tol,
                "arm": arm_name,
                "coordinate_frame": "right_base",
                "start_tcp_pose": start_world.tolist(),
                "final_tcp_pose": final_world.tolist(),
                "target_tcp_pose": target_world.tolist(),
                "final_error_m": pos_err,
                "final_error_rad": rot_err,
                "steps_used": iterations,
                "robot_state": self.get_robot_state(),
            }

        def recover_joint_posture(
            self,
            reason: str = "",
            return_to_start: bool = True,
        ) -> dict[str, Any]:
            # Preserve gripper state while resetting both arms' joint posture.
            before_state = self.get_robot_state()
            start_left, start_right = self._arm_poses()
            start_raw = {"left": start_left, "right": start_right}
            start = {
                "left": self._pose_to_world("left", start_left),
                "right": self._pose_to_world("right", start_right),
            }

            def gripper_open_from_state(
                state: dict[str, Any],
            ) -> dict[str, bool | None]:
                gripper_open: dict[str, bool | None] = {}
                for arm in ("left", "right"):
                    arm_state = state.get(f"{arm}_arm", {})
                    value = (
                        arm_state.get("gripper_open")
                        if isinstance(arm_state, dict)
                        else None
                    )
                    gripper_open[arm] = bool(value) if value is not None else None
                return gripper_open

            start_gripper_open = gripper_open_from_state(before_state)

            def restore_grippers(stage: str) -> dict[str, Any]:
                current_state = self.get_robot_state()
                before = gripper_open_from_state(current_state)
                commands: dict[str, Any] = {}
                for arm in ("left", "right"):
                    target_open = start_gripper_open[arm]
                    current_open = before[arm]
                    if target_open is None:
                        commands[arm] = {
                            "ok": False,
                            "skipped": True,
                            "reason": "missing initial gripper_open state",
                        }
                    elif current_open == target_open:
                        commands[arm] = {
                            "ok": True,
                            "already_at_target": True,
                            "target_gripper_open": target_open,
                        }
                    else:
                        commands[arm] = self.set_gripper(arm, open=target_open)

                after_state = self.get_robot_state()
                after = gripper_open_from_state(after_state)
                ok = all(
                    target is not None and after[arm] == target
                    for arm, target in start_gripper_open.items()
                )
                return {
                    "ok": ok,
                    "stage": stage,
                    "target_gripper_open": start_gripper_open,
                    "before_gripper_open": before,
                    "after_gripper_open": after,
                    "commands": to_numpy_tree(commands),
                }

            raw = self._raw_rlinf_env()

            def command_grippers_directly(stage: str) -> dict[str, Any]:
                if raw.config.is_dummy:
                    return {
                        "ok": True,
                        "stage": stage,
                        "skipped": True,
                        "reason": "dummy environment",
                    }

                hands = {
                    arm: raw.robot.child(arm).child("end_effector")
                    for arm in ("left", "right")
                }
                results: dict[str, Any] = {}
                errors: dict[str, BaseException] = {}

                def run(arm: str) -> None:
                    target_open = start_gripper_open[arm]
                    if target_open is None:
                        results[arm] = {
                            "ok": False,
                            "skipped": True,
                            "reason": "missing initial gripper_open state",
                        }
                        return
                    try:
                        hand = hands[arm]
                        method = hand.open if target_open else hand.close
                        results[arm] = method()
                    except BaseException as exc:
                        errors[arm] = exc

                threads = [
                    threading.Thread(target=run, args=(arm,), daemon=True)
                    for arm in ("left", "right")
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                time.sleep(self.controller["gripper_settle_s"])
                self._refresh_robot_state()
                after = gripper_open_from_state(self.get_robot_state())
                return {
                    "ok": (not errors)
                    and all(
                        target is not None and after[arm] == target
                        for arm, target in start_gripper_open.items()
                    ),
                    "stage": stage,
                    "target_gripper_open": start_gripper_open,
                    "after_gripper_open": after,
                    "results": to_numpy_tree(results),
                    "errors": {arm: str(exc) for arm, exc in errors.items()},
                    "reclamp_closed_grippers": True,
                }

            reset_qpos = raw.config.joint_reset_qpos
            if not isinstance(reset_qpos, (list, tuple)) or len(reset_qpos) < 2:
                raise RuntimeError(
                    "raw.config.joint_reset_qpos must contain left/right qpos"
                )

            direct_gripper_command_results: dict[str, Any] = {
                "before_joint_reset": command_grippers_directly("before_joint_reset")
            }
            if raw.config.is_dummy:
                reset_results = {"left": "dummy", "right": "dummy"}
            else:
                reset_results = self._reset_both_joints_no_gripper(reset_qpos)
                time.sleep(0.5)
                self._refresh_robot_state()

            after_reset_state = self.get_robot_state()
            direct_gripper_command_results["after_joint_reset"] = (
                command_grippers_directly("after_joint_reset")
            )
            gripper_restore_results: dict[str, Any] = {
                "after_joint_reset": restore_grippers("after_joint_reset")
            }
            return_results: dict[str, Any] = {}
            if return_to_start:
                for arm in ("left", "right"):
                    current_raw = self._arm_poses()[self._arm_index(arm)]
                    current = self._pose_to_world(arm, current_raw)
                    target = start[arm]
                    return_results[f"{arm}_move"] = self.move_delta(
                        arm,
                        target[:3] - current[:3],
                    )
                    current_raw = self._arm_poses()[self._arm_index(arm)]
                    current = self._pose_to_world(arm, current_raw)
                    delta_rot = (
                        Rotation.from_quat(target[3:].copy())
                        * Rotation.from_quat(current[3:].copy()).inv()
                    )
                    return_results[f"{arm}_rotate"] = self.rotate_delta(
                        arm,
                        delta_rot.as_euler("xyz").astype(np.float32),
                    )
                    # Orientation correction can shift the TCP position.
                    current_raw = self._arm_poses()[self._arm_index(arm)]
                    current = self._pose_to_world(arm, current_raw)
                    return_results[f"{arm}_final_move"] = self.move_delta(
                        arm,
                        target[:3] - current[:3],
                    )

            direct_gripper_command_results["after_return_to_start"] = (
                command_grippers_directly("after_return_to_start")
            )
            gripper_restore_results["final_check"] = restore_grippers("final_check")
            final_state = self.get_robot_state()
            final_left_raw, final_right_raw = self._arm_poses()
            final_raw = {"left": final_left_raw, "right": final_right_raw}
            final = {
                "left": self._pose_to_world("left", final_left_raw),
                "right": self._pose_to_world("right", final_right_raw),
            }
            final_gripper_open = gripper_open_from_state(final_state)
            gripper_preserved = all(
                target is not None and final_gripper_open[arm] == target
                for arm, target in start_gripper_open.items()
            )
            pose_error = {}
            for arm in ("left", "right"):
                target = start[arm]
                actual = final[arm]
                pose_error[arm] = {
                    "translation_m": float(np.linalg.norm(actual[:3] - target[:3])),
                    "rotation_rad": float(
                        np.linalg.norm(
                            (
                                Rotation.from_quat(target[3:].copy())
                                * Rotation.from_quat(actual[3:].copy()).inv()
                            ).as_rotvec()
                        )
                    ),
                }

            translation_return_ok = all(
                value["translation_m"] <= self.controller["move_tolerance_m"]
                for value in pose_error.values()
            )
            non_rotation_return_ok = all(
                bool(value.get("ok"))
                for key, value in return_results.items()
                if isinstance(value, dict) and not str(key).endswith("_rotate")
            )
            rotation_return_ok = all(
                bool(value.get("ok"))
                for key, value in return_results.items()
                if isinstance(value, dict) and str(key).endswith("_rotate")
            )
            final_joint_health = final_state.get("joint_health")
            final_joint_health_ok = (
                True
                if not isinstance(final_joint_health, dict)
                else all(
                    (final_joint_health.get(arm) or {}).get("status") == "ok"
                    for arm in ("left", "right")
                )
            )
            return_ok = (not return_to_start) or (
                translation_return_ok and non_rotation_return_ok
            )
            gripper_restore_ok = all(
                bool(value.get("ok"))
                for value in gripper_restore_results.values()
                if isinstance(value, dict)
            )
            direct_gripper_command_ok = all(
                bool(value.get("ok"))
                for value in direct_gripper_command_results.values()
                if isinstance(value, dict)
            )
            return {
                "ok": ((not return_to_start) or return_ok)
                and direct_gripper_command_ok
                and gripper_restore_ok
                and gripper_preserved
                and final_joint_health_ok,
                "primitive": "recover_joint_posture",
                "reason": str(reason or ""),
                "return_to_start": bool(return_to_start),
                "preserve_gripper_state": True,
                "behavior": (
                    "record each gripper open/closed state, directly re-command "
                    "that state before joint reset, reset both arms to configured "
                    "joint_reset_qpos, directly re-command grippers again, then "
                    "optionally return TCPs to their pre-recovery poses and verify "
                    "grippers once more"
                ),
                "start": {
                    "coordinate_frame": "right_base",
                    "left_tcp_pose": start["left"].tolist(),
                    "right_tcp_pose": start["right"].tolist(),
                    "left_raw_tcp_pose": start_raw["left"].tolist(),
                    "right_raw_tcp_pose": start_raw["right"].tolist(),
                    "gripper_open": start_gripper_open,
                    "joint_health": before_state.get("joint_health"),
                },
                "after_joint_reset": {
                    "joint_health": after_reset_state.get("joint_health"),
                    "gripper_open": gripper_open_from_state(after_reset_state),
                    "reset_results": to_numpy_tree(reset_results),
                },
                "direct_gripper_command_results": to_numpy_tree(
                    direct_gripper_command_results
                ),
                "gripper_restore_results": to_numpy_tree(gripper_restore_results),
                "return_results": to_numpy_tree(return_results),
                "return_evaluation": {
                    "ok": return_ok,
                    "translation_return_ok": translation_return_ok,
                    "non_rotation_return_ok": non_rotation_return_ok,
                    "rotation_return_ok": rotation_return_ok,
                    "rotation_is_diagnostic_only": True,
                    "final_joint_health_ok": final_joint_health_ok,
                    "move_tolerance_m": self.controller["move_tolerance_m"],
                    "rotate_tolerance_rad": self.controller["rotate_tolerance_rad"],
                },
                "final": {
                    "coordinate_frame": "right_base",
                    "joint_health": final_state.get("joint_health"),
                    "gripper_open": final_gripper_open,
                    "gripper_preserved": gripper_preserved,
                    "left_raw_tcp_pose": final_raw["left"].tolist(),
                    "right_raw_tcp_pose": final_raw["right"].tolist(),
                    "pose_error_from_start": pose_error,
                },
                "robot_state": final_state,
            }

        def chunk_step(
            self,
            actions: Any,
            *,
            return_all_frames: bool = False,
        ) -> dict[str, Any]:
            observations = []
            terminated = False
            truncated = False
            last_info: Any = None
            for action in np.asarray(actions, dtype=np.float32):
                observation, _reward, term, trunc, info = self.env.step(
                    action[None, :], auto_reset=False
                )
                # step already acquired the action's observation and raw frames.
                observations.append(self._observation_payload(observation))
                terminated = terminated or bool(np.asarray(to_numpy_tree(term)).any())
                truncated = truncated or bool(np.asarray(to_numpy_tree(trunc)).any())
                last_info = to_numpy_tree(info)
                if terminated or truncated:
                    break
            return {
                "observation": observations if return_all_frames else observations[-1],
                "terminated": terminated,
                "truncated": truncated,
                "info": last_info,
            }

    return DualFrankaEnvWorker


if __name__ == "__main__":
    raise SystemExit(
        main(
            create_worker_class=_create_worker_class,
            load_runtime_config=load_runtime_config,
            facade_class=DualFrankaEnvFacade,
        )
    )
