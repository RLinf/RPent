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

"""RPC server owning one RLinf single-Franka ``RealWorldEnv`` worker."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from robots.franka.native.waypoint_protocol import (
    WAYPOINT_PROTOCOL,
    waypoint_protocol_error,
)
from robots.franka.runtime_config import load_runtime_config
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.logging import get_logger
from rpent.utils.serialization import to_numpy_tree

logger = get_logger("franka_env_server")


class FrankaEnvFacade(BaseEnvFacade):
    """Expose the single-Franka ``env.*`` protocol from a Ray-backed worker."""

    _METHODS = (
        "get_env_meta",
        "reset",
        "get_robot_state",
        "get_observation",
        "get_camera_meta",
        "move_delta",
        "rotate_delta",
        "set_gripper",
        "chunk_step",
    )
    _OPTIONAL_METHODS = (
        "set_gripper_width",
        "move_pose",
        "move_native_pose",
    )

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        super().__init__()

    def _register_rpc(self) -> None:
        for name in self._METHODS:
            self._rpc[f"env.{name}"] = getattr(self._backend, name)
        for name in self._OPTIONAL_METHODS:
            method = getattr(self._backend, name, None)
            if callable(method):
                self._rpc[f"env.{name}"] = method
        self._readonly_methods.update(
            {
                "env.get_env_meta",
                "env.get_robot_state",
                "env.get_observation",
                "env.get_camera_meta",
            }
        )


class _RayBackend:
    """Turn RLinf Ray method handles into a synchronous facade backend."""

    def __init__(self, worker: Any) -> None:
        self.worker = worker

    def __getattr__(self, name: str):
        remote_method = getattr(self.worker, name)

        def invoke(*args, **kwargs):
            return remote_method(*args, **kwargs).wait()[0]

        return invoke


def _create_worker_class():
    """Build the Worker subclass only inside the RLinf server environment."""
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.scheduler import Worker
    from scipy.spatial.transform import Rotation as Rotation

    class FrankaEnvWorker(Worker):
        """Ray worker that owns the physical Franka and camera resources."""

        def __init__(self, cfg: Any, controller_config: dict[str, Any]):
            super().__init__()
            from robots.franka.rpent_env import (
                register_rpent_franka_env,
            )

            register_rpent_franka_env()
            self.cfg = cfg
            self.controller = dict(controller_config)
            self.env = RealWorldEnv(
                cfg.env.eval,
                num_envs=1,
                seed_offset=0,
                total_num_processes=1,
                worker_info=self.worker_info,
            )
            self.action_dim = int(self.env.action_space.shape[-1])
            env_config = self.env.env.call("get_wrapper_attr", "config")[0]
            self.action_scale = np.asarray(env_config.action_scale, dtype=np.float32)
            self.use_relative_frame = bool(cfg.env.eval.get("use_relative_frame", True))

            self._supports_waypoint = self._raw_rlinf_env().supports_waypoints()

        def get_env_meta(self) -> dict[str, Any]:
            return {
                "ok": True,
                "action_dim": self.action_dim,
                "action_scale": self.action_scale.tolist(),
                "use_relative_frame": self.use_relative_frame,
                "supports_set_gripper_width": True,
                "supports_move_pose": True,
                "arms": ["single"],
                "waypoint_protocol": WAYPOINT_PROTOCOL,
                "supports_waypoint": self._supports_waypoint,
            }

        def close_env(self) -> None:
            try:
                self.env.close()
            except Exception:
                pass

        def reset(self) -> dict[str, Any]:
            observation, info = self.env.reset()
            return {
                "ok": True,
                "info": to_numpy_tree(info),
                "robot_state": self.get_robot_state(),
                "states": self._strip_batch(observation.get("states")),
            }

        @staticmethod
        def _strip_batch(value: Any) -> Any:
            array = to_numpy_tree(value)
            if isinstance(array, np.ndarray) and array.ndim > 0 and array.shape[0] == 1:
                return array[0]
            if isinstance(array, list) and len(array) == 1:
                return array[0]
            return array

        def _strip_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
            """Strip the leading batch dimension from a wrapped observation."""
            output = {
                key: self._strip_batch(value) for key, value in observation.items()
            }
            for key, ndim in (("extra_view_images", 5), ("extra_view_depths", 4)):
                value = output.get(key)
                if (
                    isinstance(value, np.ndarray)
                    and value.ndim == ndim
                    and value.shape[0] == 1
                ):
                    output[key] = value[0]
            return output

        def _raw_rlinf_env(self) -> Any:
            """Return RPent's unwrapped RLinf environment compatibility layer."""
            return self.env.env.envs[0].unwrapped

        def get_observation(self) -> dict[str, Any]:
            # Live camera read only; proprio state is supplied by the client cache.
            try:
                return self._read_live_frames()
            except Exception as exc:
                logger.warning("live camera refresh failed: %s", exc)
                return {}

        def _read_live_frames(self) -> dict[str, Any]:
            """Re-read the cameras live and map them to policy image keys.

            Frames pass through the observation wrappers unchanged, so re-reading
            them without a robot step yields the same format as a stepped obs.
            """
            frames, depths = self._raw_rlinf_env().get_live_camera_observation()
            main_key = self.cfg.env.eval.get("main_image_key")
            output: dict[str, Any] = {"main_images": np.asarray(frames[main_key])}
            extras = [
                np.asarray(frames[name]) for name in sorted(frames) if name != main_key
            ]
            if extras:
                output["extra_view_images"] = np.stack(extras, axis=0)
            if depths:
                if main_key in depths:
                    output["main_depths"] = np.asarray(depths[main_key])
                extra_depths = [
                    np.asarray(depths[name])
                    for name in sorted(depths)
                    if name != main_key
                ]
                if extra_depths:
                    output["extra_view_depths"] = np.stack(extra_depths, axis=0)
            raw_env = self._raw_rlinf_env()
            raw_snap_fn = getattr(raw_env, "get_raw_camera_snapshot", None)
            if callable(raw_snap_fn):
                raw_snap = to_numpy_tree(raw_snap_fn())
                output["raw_camera_frames"] = raw_snap.get("raw_frames", {})
                output["raw_camera_depths"] = raw_snap.get("raw_depths", {})
            return output

        def _raw_state(self) -> Any:
            return self.env.env.call("get_wrapper_attr", "_franka_state")[0]

        def _raw_tcp_pose(self) -> np.ndarray:
            return np.asarray(self._raw_state().tcp_pose, dtype=np.float32)

        def _gripper_info(self) -> dict[str, float | bool | None]:
            raw = self._raw_rlinf_env()
            if getattr(raw.config, "is_dummy", False):
                return {
                    "gripper_open": None,
                    "gripper_position": None,
                    "gripper_max_width": 0.085,
                }
            ee = getattr(raw, "_end_effector", None)
            if ee is None:
                return {
                    "gripper_open": None,
                    "gripper_position": None,
                    "gripper_max_width": 0.085,
                }
            return {
                "gripper_open": bool(getattr(ee, "is_open", True)),
                "gripper_position": float(getattr(ee, "position", 0.0)),
                "gripper_max_width": float(getattr(ee, "max_width", 0.085) or 0.085),
            }

        def get_robot_state(self) -> dict[str, Any]:
            raw = self._raw_rlinf_env()
            if not getattr(raw.config, "is_dummy", False) and callable(
                getattr(raw, "_read_robot", None)
            ):
                raw._franka_state = raw._read_robot()
            return {
                "raw_base_state": to_numpy_tree(self._raw_state()),
                **self._gripper_info(),
                "action_dim": self.action_dim,
                "action_scale": self.action_scale.tolist(),
                "use_relative_frame": self.use_relative_frame,
            }

        def get_camera_meta(self) -> dict[str, Any] | None:
            try:
                raw_env = self._raw_rlinf_env()
                metadata = raw_env.get_camera_metadata()
                raw_meta_fn = getattr(raw_env, "get_raw_camera_metadata", None)
                if callable(raw_meta_fn):
                    metadata["raw_cameras"] = raw_meta_fn()
            except Exception as exc:
                return {"error": str(exc), "error_type": type(exc).__name__}
            metadata = to_numpy_tree(metadata)
            main_key = self.cfg.env.eval.get("main_image_key")
            names = sorted(metadata.get("cameras", {}))
            extras = [name for name in names if name != main_key]
            metadata["observation_camera_map"] = {
                "main": main_key,
                **{f"extra_{index}": name for index, name in enumerate(extras)},
            }
            return metadata

        def _step_delta(
            self,
            delta_xyz: np.ndarray,
            delta_rpy: np.ndarray,
            *,
            frame: str,
            gripper: float | None = None,
        ) -> Any:
            action = np.zeros(self.action_dim, dtype=np.float32)
            twist = np.zeros(6, dtype=np.float32)
            twist[:3] = delta_xyz / max(float(self.action_scale[0]), 1e-6)
            twist[3:6] = delta_rpy / max(float(self.action_scale[1]), 1e-6)
            if frame == "base" and self.use_relative_frame:
                from rlinf.envs.real.utils.pose import construct_adjoint_matrix

                twist = (
                    np.linalg.inv(construct_adjoint_matrix(self._raw_tcp_pose()))
                    @ twist
                )
            elif frame not in {"base", "eef"}:
                raise ValueError("frame must be 'base' or 'eef'")
            action[: min(6, self.action_dim)] = twist[: min(6, self.action_dim)]
            if self.action_dim >= 7:
                if gripper is None:
                    gripper_open = self._raw_state().gripper_open
                    if gripper_open is None:
                        raise ValueError(
                            "Cannot preserve gripper: open/closed state unavailable"
                        )
                    gripper = 1.0 if gripper_open else -1.0
                action[-1] = float(gripper)
            result = self.env.step(action[None, :])
            return self._strip_batch(result[0].get("states"))

        def move_delta(self, delta_xyz: Any) -> dict[str, Any]:
            requested = np.asarray(delta_xyz, dtype=np.float32)
            start = self._raw_tcp_pose()
            target = start[:3] + requested
            deadline = time.time() + self.controller["move_timeout_s"]
            max_iterations = max(
                self.controller["min_iterations"],
                int(np.ceil(np.max(np.abs(requested)) / self.action_scale[0]))
                * self.controller["iteration_multiplier"],
            )
            iterations = 0
            states: Any = None
            while iterations < max_iterations and time.time() < deadline:
                remaining = target - self._raw_tcp_pose()[:3]
                if np.linalg.norm(remaining) <= self.controller["move_tolerance_m"]:
                    break
                step = np.clip(
                    remaining,
                    -float(self.action_scale[0]),
                    float(self.action_scale[0]),
                )
                states = self._step_delta(
                    step, np.zeros(3, dtype=np.float32), frame="base"
                )
                iterations += 1
            final = self._raw_tcp_pose()
            error = float(np.linalg.norm(target - final[:3]))
            return {
                "ok": error <= self.controller["move_tolerance_m"],
                "requested_delta_xyz_base": requested.tolist(),
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": final.tolist(),
                "final_error_m": error,
                "steps_used": iterations,
                "states": states,
            }

        def rotate_delta(self, delta_rpy: Any) -> dict[str, Any]:
            requested = np.asarray(delta_rpy, dtype=np.float32)
            start = self._raw_tcp_pose()
            target_rotation = Rotation.from_euler(
                "xyz", requested
            ) * Rotation.from_quat(start[3:])
            deadline = time.time() + self.controller["rotate_timeout_s"]
            max_iterations = max(
                self.controller["min_iterations"],
                int(np.ceil(np.linalg.norm(requested) / self.action_scale[1]))
                * self.controller["iteration_multiplier"],
            )
            iterations = 0
            error = float("inf")
            states: Any = None
            while iterations < max_iterations and time.time() < deadline:
                current = Rotation.from_quat(self._raw_tcp_pose()[3:])
                error_eef = current.inv().apply(
                    (target_rotation * current.inv()).as_rotvec()
                )
                error = float(np.linalg.norm(error_eef))
                if error <= self.controller["rotate_tolerance_rad"]:
                    break
                max_step = float(self.action_scale[1])
                if error > max_step:
                    error_eef *= max_step / error
                step_rpy = Rotation.from_rotvec(error_eef).as_euler("xyz")
                states = self._step_delta(
                    np.zeros(3, dtype=np.float32),
                    step_rpy.astype(np.float32),
                    frame="eef",
                )
                iterations += 1
            final = self._raw_tcp_pose()
            error = float(
                (target_rotation * Rotation.from_quat(final[3:]).inv()).magnitude()
            )
            return {
                "ok": error <= self.controller["rotate_tolerance_rad"],
                "requested_delta_rpy_base": requested.tolist(),
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": final.tolist(),
                "final_error_rad": error,
                "steps_used": iterations,
                "states": states,
            }

        def set_gripper(self, *, open: bool) -> dict[str, Any]:
            if self.action_dim < 7:
                return {"ok": False, "error": "action space has no gripper dimension"}
            deadline = time.time() + self.controller["gripper_timeout_s"]
            command = 1.0 if open else -1.0
            iterations = 0
            reached = False
            states: Any = None
            while (
                iterations < self.controller["gripper_max_iterations"]
                and time.time() < deadline
            ):
                states = self._step_delta(
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    frame="base",
                    gripper=command,
                )
                time.sleep(self.controller["gripper_settle_s"])
                state = to_numpy_tree(self._raw_state())
                reached = bool(state.get("gripper_open")) == bool(open)
                iterations += 1
                if reached:
                    break
            return {
                "ok": reached,
                "target_gripper_open": bool(open),
                "steps_used": iterations,
                "robot_state": self.get_robot_state(),
                "states": states,
            }

        def set_gripper_width(self, *, width_m: float) -> dict[str, Any]:
            raw = self._raw_rlinf_env()
            ee = getattr(raw, "_end_effector", None)
            if ee is None or not callable(getattr(ee, "move", None)):
                return self.set_gripper(open=float(width_m) >= 0.04)
            max_w = float(getattr(ee, "max_width", 0.085) or 0.085)
            clamped = float(np.clip(width_m, 0.0, max_w))
            if clamped <= 0.002 and callable(getattr(ee, "close", None)):
                ee.close()
            elif clamped >= max_w - 0.002 and callable(getattr(ee, "open", None)):
                ee.open()
            else:
                ee.move(clamped)
            time.sleep(max(float(self.controller["gripper_settle_s"]), 0.6))
            if not getattr(raw.config, "is_dummy", False) and callable(
                getattr(raw, "_read_robot", None)
            ):
                raw._franka_state = raw._read_robot()
            ginfo = self._gripper_info()
            measured = float(ginfo.get("gripper_position") or 0.0)
            return {
                "ok": abs(measured - clamped) <= max(0.01, 0.08 * max_w),
                "target_width_m": clamped,
                "gripper_position": measured,
                "gripper_max_width": max_w,
                "steps_used": 1,
                "robot_state": self.get_robot_state(),
            }

        def move_native_pose(self, *, request: dict[str, Any]) -> dict[str, Any]:
            """Dispatch an absolute waypoint without replaying it on failure."""
            if error := waypoint_protocol_error(request):
                return {"ok": False, "error": error}
            if not self._supports_waypoint:
                return {"ok": False, "error": "Waypoint controller unavailable"}
            return self._raw_rlinf_env().move_native_pose(request)

        def move_pose(
            self,
            target_pose_xyzw: Any,
            *,
            pos_tolerance_m: float | None = None,
            rot_tolerance_rad: float | None = None,
            timeout_s: float | None = None,
        ) -> dict[str, Any]:
            target = np.asarray(target_pose_xyzw, dtype=np.float64).reshape(7)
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
            try:
                raw = self._raw_rlinf_env()
                is_dummy = bool(getattr(raw.config, "is_dummy", True))
            except Exception:
                raw = None
                is_dummy = True
            if (
                raw is not None
                and not is_dummy
                and callable(getattr(raw, "_read_robot", None))
            ):
                raw._franka_state = raw._read_robot()
            start = self._raw_tcp_pose().astype(np.float64)
            target_rot = Rotation.from_quat(target[3:7])
            max_pos_step = min(float(self.action_scale[0]), 0.015)
            max_rot_step = min(float(self.action_scale[1]), 0.055)
            total_dist = float(np.linalg.norm(target[:3] - start[:3]))
            total_angle = float(
                (target_rot * Rotation.from_quat(start[3:7]).inv()).magnitude()
            )
            ref_steps = max(
                1,
                int(np.ceil(total_dist / max(max_pos_step, 1e-4))),
                int(np.ceil(total_angle / max(max_rot_step, 1e-4))),
            )
            move_timeout = max(base_timeout, 0.12 * ref_steps + 3.0)
            deadline = time.time() + move_timeout
            max_iterations = max(80, ref_steps + 25)
            iterations = 0
            states: Any = None
            settle_history: list[tuple[float, float]] = []

            while iterations < max_iterations and time.time() < deadline:
                cur = self._raw_tcp_pose().astype(np.float64)
                cur_rot = Rotation.from_quat(cur[3:7])
                rem_xyz = target[:3] - cur[:3]
                pos_err = float(np.linalg.norm(rem_xyz))
                rotvec_base = (target_rot * cur_rot.inv()).as_rotvec()
                rot_err = float(np.linalg.norm(rotvec_base))
                if pos_err <= pos_tol and rot_err <= rot_tol:
                    break
                settle_history.append((pos_err, rot_err))
                if len(settle_history) >= 8:
                    prev_pos, prev_rot = settle_history[-8]
                    if (
                        pos_err < 3.0 * max_pos_step
                        and rot_err < 3.0 * max_rot_step
                        and (prev_pos - pos_err) < 0.0015
                        and (prev_rot - rot_err) < 0.008
                    ):
                        break
                step_xyz = np.clip(rem_xyz, -max_pos_step, max_pos_step).astype(
                    np.float32
                )
                if rot_err > max_rot_step:
                    rotvec_base = rotvec_base * (max_rot_step / rot_err)
                step_rpy = (
                    Rotation.from_rotvec(rotvec_base).as_euler("xyz").astype(np.float32)
                )
                t_step = time.time()
                states = self._step_delta(step_xyz, step_rpy, frame="base")
                if not is_dummy:
                    rem_dt = 0.08 - (time.time() - t_step)
                    if rem_dt > 0.0:
                        time.sleep(rem_dt)
                iterations += 1

            final = self._raw_tcp_pose().astype(np.float64)
            pos_err = float(np.linalg.norm(target[:3] - final[:3]))
            rot_err = float(
                (target_rot * Rotation.from_quat(final[3:7]).inv()).magnitude()
            )
            return {
                "ok": pos_err <= pos_tol and rot_err <= rot_tol,
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": final.tolist(),
                "target_tcp_pose": target.tolist(),
                "final_error_m": pos_err,
                "final_error_rad": rot_err,
                "steps_used": iterations,
                "robot_state": self.get_robot_state(),
                "states": states,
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
                observation, _reward, term, trunc, info = self.env.step(action[None, :])
                observations.append(self._strip_observation(observation))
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

    return FrankaEnvWorker


def _launch_worker(
    cfg: Any,
    controller_config: dict[str, Any],
    *,
    create_worker_class: Callable[[], Any],
):
    import os
    from pathlib import Path

    from omegaconf import OmegaConf
    from rlinf.scheduler import Cluster, ComponentPlacement

    repo_root = str(Path(__file__).resolve().parents[2])
    existing_py_path = os.environ.get("PYTHONPATH", "")
    py_path = os.pathsep.join(
        [repo_root]
        + [p for p in existing_py_path.split(os.pathsep) if p and p != repo_root]
    )
    for ng in cfg.cluster.get("node_groups") or ():
        if ng.get("env_configs") is None:
            OmegaConf.update(
                ng,
                "env_configs",
                [
                    {
                        "node_ranks": str(ng.get("node_ranks", "0")),
                        "env_vars": [{"PYTHONPATH": py_path}],
                    }
                ],
                force_add=True,
            )

    worker_class = create_worker_class()
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ComponentPlacement(cfg, cluster).get_strategy("env")
    worker = worker_class.create_group(cfg, controller_config).launch(
        cluster=cluster,
        name="FrankaRPentEnvGroup",
        placement_strategy=placement,
    )
    worker.get_env_meta().wait()
    return worker


def main(
    *,
    create_worker_class: Callable[[], Any],
    load_runtime_config: Callable[..., Any],
    facade_class: type[FrankaEnvFacade] = FrankaEnvFacade,
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["http", "socket"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--robot-config", default=None)
    parser.add_argument("--task-description", required=True)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved RLinf config and exit without launching.",
    )
    args = parser.parse_args()

    runtime = load_runtime_config(
        args.robot_config,
        task_description=args.task_description,
    )
    if args.print_config:
        from omegaconf import OmegaConf

        print(OmegaConf.to_yaml(runtime.rlinf))
        return 0
    worker = _launch_worker(
        runtime.rlinf, runtime.controller, create_worker_class=create_worker_class
    )
    facade = facade_class(_RayBackend(worker))
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        worker.close_env().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(
        main(
            create_worker_class=_create_worker_class,
            load_runtime_config=load_runtime_config,
        )
    )
