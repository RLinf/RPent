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
import os
import pickle
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from robots.franka.runtime_config import load_runtime_config
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.logging import get_logger
from rpent.utils.serialization import to_numpy_tree

logger = get_logger("franka_env_server")


class _AbortState:
    """Out-of-band atomic abort generation shared between facade and worker."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._gen = 0

    def read(self) -> int:
        if self.path is None:
            with self._lock:
                return self._gen
        try:
            raw = self.path.read_text(encoding="utf-8").strip()
            return int(raw) if raw else 0
        except (OSError, ValueError):
            return 0

    def bump(self) -> int:
        with self._lock:
            if self.path is None:
                self._gen += 1
                return self._gen
            next_gen = self.read() + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(str(next_gen), encoding="utf-8")
            os.replace(tmp, self.path)
            self._gen = next_gen
            return next_gen


class _LiveFrameSidecar:
    """Latest-frame sidecar file allowing lock-free camera reads during motion."""

    _KEYS = ("main_images", "extra_view_images", "states")

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()

    def write(self, observation: dict[str, Any]) -> None:
        if self.path is None:
            return
        payload = {k: observation[k] for k in self._KEYS if k in observation}
        if not payload:
            return
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                with tmp.open("wb") as handle:
                    pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, self.path)
            except OSError:
                pass

    def read(self) -> dict[str, Any] | None:
        if self.path is None:
            return None
        try:
            with self.path.open("rb") as handle:
                data = pickle.load(handle)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, pickle.PickleError, EOFError):
            return None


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

    def __init__(
        self,
        backend: Any,
        *,
        abort_flag_path: str | Path | None = None,
        live_frames_path: str | Path | None = None,
    ) -> None:
        self._backend = backend
        self._abort_state = _AbortState(abort_flag_path)
        self._live_frames = _LiveFrameSidecar(live_frames_path)
        super().__init__()

    def _register_rpc(self) -> None:
        for name in self._METHODS:
            self._rpc[f"env.{name}"] = getattr(self._backend, name)
        if hasattr(self._backend, "move_pose"):
            self._rpc["env.move_pose"] = self._backend.move_pose
        self._rpc["env.abort_motion"] = self.abort_motion
        self._rpc["env.get_live_frames"] = self.get_live_frames
        self._readonly_methods.update(
            {
                "env.get_env_meta",
                "env.get_robot_state",
                "env.get_observation",
                "env.get_camera_meta",
                "env.abort_motion",
                "env.get_live_frames",
            }
        )

    def abort_motion(self) -> dict[str, Any]:
        """Trigger non-blocking soft abort for the active motion loop."""
        gen = self._abort_state.bump()
        if self._abort_state.path is None and hasattr(self._backend, "abort_motion"):
            try:
                self._backend.abort_motion()
            except Exception as exc:
                logger.warning("Backend abort_motion hook failed: %s", exc)
        return {"ok": True, "abort_generation": gen}

    def get_live_frames(self) -> dict[str, Any]:
        """Return latest sidecar camera frames without queuing behind active motions."""
        snap = self._live_frames.read()
        if snap is not None:
            return snap
        return self._backend.get_observation()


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

        def __init__(
            self,
            cfg: Any,
            controller_config: dict[str, Any],
            *,
            abort_flag_path: str | None = None,
            live_frames_path: str | None = None,
        ):
            super().__init__()
            from robots.franka.rpent_env import (
                register_rpent_franka_env,
            )

            register_rpent_franka_env()
            self.cfg = cfg
            self.controller = dict(controller_config)
            self._abort_state = _AbortState(abort_flag_path)
            self._live_frames = _LiveFrameSidecar(live_frames_path)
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

        def get_env_meta(self) -> dict[str, Any]:
            return {
                "ok": True,
                "action_dim": self.action_dim,
                "action_scale": self.action_scale.tolist(),
                "use_relative_frame": self.use_relative_frame,
            }

        def close_env(self) -> None:
            try:
                self.env.close()
            except Exception:
                pass

        def _publish_live_observation(self, observation: Any) -> None:
            if self._live_frames.path is None or not isinstance(observation, dict):
                return
            self._live_frames.write(self._strip_observation(observation))

        def reset(self) -> dict[str, Any]:
            observation, info = self.env.reset()
            self._publish_live_observation(observation)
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
            self._live_frames.write(output)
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
            return output

        def _raw_state(self) -> Any:
            return self.env.env.call("get_wrapper_attr", "_franka_state")[0]

        def _raw_tcp_pose(self) -> np.ndarray:
            return np.asarray(self._raw_state().tcp_pose, dtype=np.float32)

        def get_robot_state(self) -> dict[str, Any]:
            return {
                "raw_base_state": to_numpy_tree(self._raw_state()),
                "action_dim": self.action_dim,
                "action_scale": self.action_scale.tolist(),
                "use_relative_frame": self.use_relative_frame,
            }

        def get_camera_meta(self) -> dict[str, Any] | None:
            try:
                metadata = self._raw_rlinf_env().get_camera_metadata()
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
            self._publish_live_observation(result[0])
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
            start_abort_gen = self._abort_state.read()
            aborted = False
            iterations = 0
            states: Any = None
            while iterations < max_iterations and time.time() < deadline:
                if self._abort_state.read() != start_abort_gen:
                    aborted = True
                    break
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
            payload = {
                "ok": (not aborted) and error <= self.controller["move_tolerance_m"],
                "requested_delta_xyz_base": requested.tolist(),
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": final.tolist(),
                "final_error_m": error,
                "steps_used": iterations,
                "states": states,
            }
            if aborted:
                payload["aborted"] = True
                payload["status"] = "aborted"
            return payload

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
            start_abort_gen = self._abort_state.read()
            aborted = False
            iterations = 0
            error = float("inf")
            states: Any = None
            while iterations < max_iterations and time.time() < deadline:
                if self._abort_state.read() != start_abort_gen:
                    aborted = True
                    break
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
            payload = {
                "ok": (not aborted)
                and error <= self.controller["rotate_tolerance_rad"],
                "requested_delta_rpy_base": requested.tolist(),
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": final.tolist(),
                "final_error_rad": error,
                "steps_used": iterations,
                "states": states,
            }
            if aborted:
                payload["aborted"] = True
                payload["status"] = "aborted"
            return payload

        def set_gripper(self, *, open: bool) -> dict[str, Any]:
            if self.action_dim < 7:
                return {"ok": False, "error": "action space has no gripper dimension"}
            deadline = time.time() + self.controller["gripper_timeout_s"]
            command = 1.0 if open else -1.0
            start_abort_gen = self._abort_state.read()
            aborted = False
            iterations = 0
            reached = False
            states: Any = None
            while (
                iterations < self.controller["gripper_max_iterations"]
                and time.time() < deadline
            ):
                if self._abort_state.read() != start_abort_gen:
                    aborted = True
                    break
                states = self._step_delta(
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=np.float32),
                    frame="base",
                    gripper=command,
                )
                time.sleep(self.controller["gripper_settle_s"])
                state = to_numpy_tree(self._raw_state())
                measured = state.get("gripper_open")
                reached = measured is not None and bool(measured) == open
                iterations += 1
                if reached:
                    break
            payload = {
                "ok": (not aborted) and reached,
                "target_gripper_open": bool(open),
                "steps_used": iterations,
                "robot_state": self.get_robot_state(),
                "states": states,
            }
            if aborted:
                payload["aborted"] = True
                payload["status"] = "aborted"
            return payload

        def chunk_step(
            self,
            actions: Any,
            *,
            return_all_frames: bool = False,
        ) -> dict[str, Any]:
            observations = []
            terminated = False
            truncated = False
            aborted = False
            last_info: Any = None
            start_abort_gen = self._abort_state.read()
            for action in np.asarray(actions, dtype=np.float32):
                if self._abort_state.read() != start_abort_gen:
                    aborted = True
                    break
                observation, _reward, term, trunc, info = self.env.step(action[None, :])
                self._publish_live_observation(observation)
                observations.append(self._strip_observation(observation))
                terminated = terminated or bool(np.asarray(to_numpy_tree(term)).any())
                truncated = truncated or bool(np.asarray(to_numpy_tree(trunc)).any())
                last_info = to_numpy_tree(info)
                if terminated or truncated:
                    break
            obs_out = (
                observations
                if return_all_frames
                else (observations[-1] if observations else {})
            )
            payload: dict[str, Any] = {
                "ok": not aborted,
                "observation": obs_out,
                "terminated": terminated,
                "truncated": truncated,
                "info": last_info,
            }
            if aborted:
                payload["aborted"] = True
                payload["status"] = "aborted"
            return payload

    return FrankaEnvWorker


def _launch_worker(
    cfg: Any,
    controller_config: dict[str, Any],
    *,
    create_worker_class: Callable[[], Any],
    abort_flag_path: str | None = None,
    live_frames_path: str | None = None,
):
    from rlinf.scheduler import Cluster, ComponentPlacement

    worker_class = create_worker_class()
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ComponentPlacement(cfg, cluster).get_strategy("env")
    worker = worker_class.create_group(
        cfg,
        controller_config,
        abort_flag_path=abort_flag_path,
        live_frames_path=live_frames_path,
    ).launch(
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
    with tempfile.TemporaryDirectory(prefix="franka_env_") as sidecar_dir:
        abort_flag_path = Path(sidecar_dir) / "abort.gen"
        live_frames_path = Path(sidecar_dir) / "live_frames.pkl"
        worker = _launch_worker(
            runtime.rlinf,
            runtime.controller,
            create_worker_class=create_worker_class,
            abort_flag_path=str(abort_flag_path),
            live_frames_path=str(live_frames_path),
        )
        facade = facade_class(
            _RayBackend(worker),
            abort_flag_path=abort_flag_path,
            live_frames_path=live_frames_path,
        )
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
