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

"""RPC server owning one RLinf SO-101 ``RealWorldEnv`` worker."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from gymnasium.error import ResetNeeded

from robots.so101.contracts import (
    ACTION_DIM,
    ARM_DOF,
    JOINT_NAMES,
    env_meta,
    robot_state,
    validate_actions,
    validate_gripper,
    validate_joint_delta,
    validate_joint_target,
)
from robots.so101.runtime_config import load_runtime_config
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.serialization import to_numpy_tree

#: ``SO101Env._get_observation()["state"]`` keys; sorted, they give the
#: ``RealWorldEnv`` state order of five joints followed by the gripper.
_RAW_STATE_KEYS = frozenset({"arm_joint_position", "gripper_position"})


class SO101EnvFacade(BaseEnvFacade):
    """Validate SO-101 ``env.*`` requests and forward them to the worker."""

    _PASSTHROUGH = (
        "get_env_meta",
        "reset",
        "get_robot_state",
        "get_observation",
        "get_camera_meta",
        "get_raw_frames",
        "go_to_rest",
    )

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self._joint_limits: tuple[np.ndarray, np.ndarray] | None = None
        super().__init__()

    def _limits(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The model limits, cached once; a read failure leaves them unknown."""
        if self._joint_limits is None:
            try:
                state = self._backend.get_robot_state()
            except Exception:  # noqa: BLE001 - the worker validates as a fallback
                return None
            limits = state.get("joint_limits") if isinstance(state, dict) else None
            if isinstance(limits, dict):
                self._joint_limits = (
                    np.asarray(limits["low"], dtype=np.float64),
                    np.asarray(limits["high"], dtype=np.float64),
                )
        return self._joint_limits

    def _register_rpc(self) -> None:
        for name in self._PASSTHROUGH:
            self._rpc[f"env.{name}"] = getattr(self._backend, name)
        self._rpc["env.move_joint_delta"] = self.move_joint_delta
        self._rpc["env.goto_joints"] = self.goto_joints
        self._rpc["env.set_gripper"] = self.set_gripper
        self._rpc["env.chunk_step"] = self.chunk_step
        # Robot-state reads share the servo bus with motion, so only reads that
        # do not touch hardware may run concurrently. Cached frame reads only
        # inspect the capture thread's latest tuple, so they stay available
        # while a motion holds the exclusive dispatch lock.
        self._readonly_methods.update({"env.get_env_meta", "env.get_camera_meta"})
        self._lockfree_methods.add("env.get_raw_frames")

    def move_joint_delta(self, delta: Any) -> dict[str, Any]:
        """Move the arm joints by a bounded relative amount in radians."""
        return self._backend.move_joint_delta(validate_joint_delta(delta))

    def goto_joints(self, qpos: Any, *, gripper: Any = None) -> dict[str, Any]:
        """Move to absolute joint targets, keeping the gripper unless given."""
        target = validate_joint_target(qpos)
        limits = self._limits()
        if limits is not None:
            low, high = limits
            outside = (target < low) | (target > high)
            if outside.any():
                names = [JOINT_NAMES[index] for index in np.flatnonzero(outside)]
                return {
                    "ok": False,
                    "refused": (
                        f"SO-101 joint target {target.tolist()} is outside the "
                        f"model limits [{low.tolist()}, {high.tolist()}] for {names}"
                    ),
                    "robot_state": self._backend.get_robot_state(),
                }
        opening = None if gripper is None else validate_gripper(gripper)
        return self._backend.goto_joints(target, gripper=opening)

    def set_gripper(self, position: Any) -> dict[str, Any]:
        """Hold the joints and move the gripper to an opening in ``0..1``."""
        return self._backend.set_gripper(validate_gripper(position))

    def chunk_step(
        self, actions: Any, *, return_all_frames: bool = False
    ) -> dict[str, Any]:
        """Execute an absolute ``[N, 6]`` action chunk."""
        return self._backend.chunk_step(
            validate_actions(actions), return_all_frames=bool(return_all_frames)
        )


class _RayBackend:
    """Turn RLinf Ray method handles into a synchronous facade backend."""

    def __init__(self, worker: Any) -> None:
        self.worker = worker

    def __getattr__(self, name: str) -> Callable[..., Any]:
        remote_method = getattr(self.worker, name)

        def invoke(*args: Any, **kwargs: Any) -> Any:
            return remote_method(*args, **kwargs).wait()[0]

        return invoke


def _cached_frames(cameras: Any, *, max_age: float) -> dict[str, np.ndarray]:
    """Return each camera's cached frame, skipping stale ones.

    Reaching into ``_latest_frame`` is deliberate: the public ``get_frame``
    drains the frame queue and reopens a camera that looks stalled, both of
    which disturb the capture thread the control loop depends on.
    """
    frames: dict[str, np.ndarray] = {}
    now = time.monotonic()
    for camera in cameras:
        cached = getattr(camera, "_latest_frame", None)
        if cached is None:
            continue
        captured_at, frame = cached
        if now - captured_at > max_age:
            continue
        frames[camera.name] = np.asarray(frame, dtype=np.uint8).copy()
    return frames


def _create_worker_class() -> type:
    """Build the Worker subclass only inside the RLinf server environment."""
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.scheduler import Worker

    class SO101EnvWorker(Worker):
        """Ray worker that owns the physical SO-101 arm and its cameras.

        ``SO101Env`` offers no public read-only observation or trajectory
        command, so the worker uses its ``_get_observation`` and its arm part's
        ``move_to_pose``, the same smooth, speed-limited path RLinf resets with.
        Every private access goes through ``_raw_env``, ``_arm`` and
        ``_raw_observation``, which check the structure this worker relies on.
        """

        def __init__(self, cfg: Any, controller_config: dict[str, Any]) -> None:
            super().__init__()
            self.cfg = cfg
            self.controller = dict(controller_config)
            self.env = RealWorldEnv(
                cfg.env.eval,
                num_envs=1,
                seed_offset=0,
                total_num_processes=1,
                worker_info=self.worker_info,
            )
            config = self._raw_env().config
            self.joint_limit_low = np.asarray(config.joint_limit_low, dtype=np.float64)
            self.joint_limit_high = np.asarray(
                config.joint_limit_high, dtype=np.float64
            )
            self.rest_joints = np.asarray(config.reset_joint_qpos, dtype=np.float64)
            self.max_velocity = float(config.reset_joint_speed)
            self.main_image_key = str(cfg.env.eval.main_image_key)
            # Relative moves and holds start from the last commanded target, not
            # the measured position, which settles short under gravity load.
            self._commanded: np.ndarray | None = None
            # Last good observation, returned with an error flag when a camera
            # read fails so the worker survives instead of taking the server
            # down through RLinf's fatal worker-exception path.
            self._last_observation: dict[str, Any] | None = None

        def get_env_meta(self) -> dict[str, Any]:
            return env_meta()

        def close_env(self) -> None:
            """Park the arm, then release it; closing disables servo torque."""
            try:
                self._raw_env().go_to_rest()
            except Exception as exc:  # noqa: BLE001 - release the hardware anyway
                self.log_warning(f"SO-101 could not park before release: {exc!r}")
            finally:
                self.env.close()

        def _raw_env(self) -> Any:
            return self.env.env.envs[0].unwrapped

        def _arm(self) -> Any:
            arm = getattr(self._raw_env(), "_arm", None)
            if arm is None:
                raise RuntimeError(
                    "SO-101 primitives need the hardware arm part; RLinf's "
                    "SO101Env has no '_arm' (dummy mode or an RLinf API change)"
                )
            return arm

        def _raw_observation(self) -> dict[str, Any]:
            """Return ``SO101Env._get_observation()`` after checking its layout."""
            raw = self._raw_env()._get_observation()
            state = raw.get("state")
            if not isinstance(state, dict) or set(state) != _RAW_STATE_KEYS:
                raise RuntimeError(
                    f"RLinf SO-101 state keys changed: expected "
                    f"{sorted(_RAW_STATE_KEYS)}, got "
                    f"{None if not isinstance(state, dict) else sorted(state)}"
                )
            frames = raw.get("frames")
            if not isinstance(frames, dict) or self.main_image_key not in frames:
                found = sorted(frames) if isinstance(frames, dict) else None
                raise RuntimeError(
                    f"SO-101 observation has no main camera {self.main_image_key!r}; "
                    f"got frames {found}"
                )
            return raw

        @staticmethod
        def _strip_batch(value: Any) -> Any:
            array = to_numpy_tree(value)
            if isinstance(array, np.ndarray) and array.ndim > 0 and array.shape[0] == 1:
                return array[0]
            if isinstance(array, list) and len(array) == 1:
                return array[0]
            return array

        def _strip_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
            return {key: self._strip_batch(value) for key, value in observation.items()}

        def _read_observation(self) -> dict[str, Any]:
            """Read joints and frames without commanding the arm.

            The keys and state order match ``RealWorldEnv._wrap_obs``.
            """
            raw = self._raw_observation()
            state = raw["state"]
            frames = raw["frames"]
            states = np.concatenate(
                [np.asarray(state[key], dtype=np.float32) for key in sorted(state)]
            )
            if states.shape != (ACTION_DIM,):
                raise RuntimeError(
                    f"SO-101 state must have shape ({ACTION_DIM},), got {states.shape}"
                )
            observation: dict[str, Any] = {
                "states": states,
                "main_images": np.asarray(frames[self.main_image_key]),
                "task_descriptions": str(self._raw_env().task_description),
            }
            extras = [
                np.asarray(frames[name])
                for name in sorted(frames)
                if name != self.main_image_key
            ]
            if extras:
                observation["extra_view_images"] = np.stack(extras)
            return observation

        def _bus_states(self) -> np.ndarray:
            """Read the six joint and gripper values from the servo bus only."""
            state = self._arm().get_state()
            return np.concatenate(
                [
                    np.asarray(state.arm_joint_position, dtype=np.float64),
                    np.asarray(state.gripper_position, dtype=np.float64).reshape(1),
                ]
            )

        def get_observation(self) -> dict[str, Any]:
            try:
                observation = self._read_observation()
            except Exception as exc:
                self.log_warning(f"SO-101 observation failed: {exc!r}")
                if self._last_observation is None:
                    return {"error": f"camera/observation failure: {exc!r}"}
                return {
                    **self._last_observation,
                    "error": f"camera/observation failure: {exc!r}",
                }
            self._last_observation = observation
            return observation

        def get_robot_state(self) -> dict[str, Any]:
            # The limits this worker enforces come from the RLinf model, and
            # they are narrower than the URDF's, so the tools need them to
            # avoid sending a target that is refused here.
            try:
                states = self._bus_states()
            except Exception as exc:
                self.log_warning(f"SO-101 robot state failed: {exc!r}")
                return {"ok": False, "error": f"SO-101 robot state failed: {exc!r}"}
            return {
                **robot_state(states),
                "commanded_joint_position": (
                    None if self._commanded is None else self._commanded.tolist()
                ),
                "joint_limits": {
                    "low": self.joint_limit_low.tolist(),
                    "high": self.joint_limit_high.tolist(),
                },
            }

        def get_camera_meta(self) -> dict[str, Any]:
            try:
                frames = self._raw_env().observation_space["frames"]
                return {
                    "main_camera": self.main_image_key,
                    "depth": False,
                    "cameras": {
                        name: {
                            "height": int(space.shape[0]),
                            "width": int(space.shape[1]),
                        }
                        for name, space in frames.spaces.items()
                    },
                }
            except Exception as exc:
                self.log_warning(f"SO-101 camera metadata failed: {exc!r}")
                return {"error": f"SO-101 camera metadata failed: {exc!r}"}

        def get_raw_frames(self) -> dict[str, np.ndarray]:
            """Return each camera's latest native-resolution BGR frame.

            Preview only; the policy and planner use ``get_observation``. It
            reads the capture thread's cache and never calls ``get_frame``:
            that consumes queued frames the control loop also reads, and on a
            miss it reopens the device, which stops the capture thread and takes
            the whole environment down with it.
            """
            try:
                from rlinf.robotics.parts.cameras import BaseCamera

                robot = self._raw_env().robot
                if robot is None:
                    return {}
                return _cached_frames(
                    robot.parts_of_type(BaseCamera).values(),
                    max_age=float(self._raw_env().config.camera_max_age),
                )
            except Exception as exc:
                self.log_warning(f"SO-101 raw frame read failed: {exc!r}")
                return {}

        def reset(self) -> dict[str, Any]:
            try:
                observation, _info = self.env.reset()
                stripped = self._strip_observation(observation)
            except Exception as exc:
                self.log_warning(f"SO-101 reset failed: {exc!r}")
                return {"error": f"SO-101 reset failed: {exc!r}"}
            self._commanded = self.rest_joints.copy()
            self._last_observation = stripped
            return stripped

        def go_to_rest(self) -> dict[str, Any]:
            self._commanded = None
            try:
                self._raw_env().go_to_rest()
            except Exception as exc:
                self.log_warning(f"SO-101 go_to_rest failed: {exc!r}")
                return {"ok": False, "refused": f"SO-101 go_to_rest failed: {exc}"}
            self._commanded = self.rest_joints.copy()
            try:
                states = self._bus_states()
            except Exception as exc:
                self.log_warning(f"SO-101 state read after go_to_rest failed: {exc!r}")
                return {
                    "ok": False,
                    "refused": (
                        f"SO-101 parked the arm but could not read its state: {exc}"
                    ),
                }
            return {"ok": True, "robot_state": robot_state(states)}

        def _held_joints(self) -> np.ndarray:
            if self._commanded is not None:
                return self._commanded.copy()
            return self._bus_states()[:ARM_DOF]

        def _move(self, joints: np.ndarray, gripper: float) -> dict[str, Any]:
            """Move all six servos along one speed-limited trajectory.

            Only the servo bus is read afterwards; the toolkit records the
            camera snapshot the planner sees once the tool returns.
            """
            try:
                gripper_travel = abs(
                    float(gripper) - float(self._bus_states()[ARM_DOF])
                )
            except Exception as exc:
                self.log_warning(f"SO-101 state read before move failed: {exc!r}")
                return {
                    "ok": False,
                    "refused": f"SO-101 state read before move failed: {exc!r}",
                    "target_joint_position": np.asarray(joints).tolist(),
                    "target_gripper_position": float(gripper),
                }
            duration = max(
                float(self.controller["min_duration_s"]),
                gripper_travel * float(self.controller["gripper_full_travel_s"]),
            )
            # A failed trajectory leaves the arm somewhere between the old and
            # new targets, so later holds start from the measured joints.
            self._commanded = None
            try:
                self._arm().move_to_pose(
                    np.append(joints, gripper),
                    duration=duration,
                    max_velocity=self.max_velocity,
                )
            except Exception as exc:
                # A servo failure is a refused move, not a reason to kill the
                # server before it can park and release the arm.
                self._commanded = None
                self.log_warning(f"SO-101 servo move failed: {exc!r}")
                return {
                    "ok": False,
                    "refused": f"SO-101 servo move failed: {exc}",
                    "target_joint_position": np.asarray(joints).tolist(),
                    "target_gripper_position": float(gripper),
                }
            self._commanded = np.asarray(joints, dtype=np.float64).copy()
            try:
                states = self._bus_states()
            except Exception as exc:
                self.log_warning(f"SO-101 state read after move failed: {exc!r}")
                return {
                    "ok": False,
                    "refused": f"SO-101 state read after move failed: {exc!r}",
                    "target_joint_position": np.asarray(joints).tolist(),
                    "target_gripper_position": float(gripper),
                }
            joint_error = float(np.max(np.abs(states[:ARM_DOF] - joints)))
            gripper_error = abs(float(states[ARM_DOF]) - gripper)
            return {
                "ok": joint_error <= float(self.controller["joint_tolerance_rad"]),
                "gripper_reached": gripper_error
                <= float(self.controller["gripper_tolerance"]),
                "target_joint_position": np.asarray(joints).tolist(),
                "target_gripper_position": float(gripper),
                "joint_error_rad": joint_error,
                "robot_state": robot_state(states),
            }

        def move_joint_delta(self, delta: np.ndarray) -> dict[str, Any]:
            try:
                requested = self._held_joints() + np.asarray(delta, dtype=np.float64)
                target = np.clip(requested, self.joint_limit_low, self.joint_limit_high)
                result = self._move(target, float(self._bus_states()[ARM_DOF]))
            except Exception as exc:
                self.log_warning(f"SO-101 move_joint_delta failed: {exc!r}")
                return {
                    "ok": False,
                    "refused": f"SO-101 move_joint_delta failed: {exc!r}",
                }
            result["requested_delta_rad"] = np.asarray(delta).tolist()
            result["clipped_to_joint_limits"] = bool(not np.allclose(requested, target))
            return result

        def goto_joints(
            self, qpos: np.ndarray, *, gripper: float | None = None
        ) -> dict[str, Any]:
            target = np.asarray(qpos, dtype=np.float64)
            outside = (target < self.joint_limit_low) | (target > self.joint_limit_high)
            if outside.any():
                names = [JOINT_NAMES[index] for index in np.flatnonzero(outside)]
                return {
                    "ok": False,
                    "refused": (
                        f"SO-101 joint target {target.tolist()} is outside the joint "
                        f"limits [{self.joint_limit_low.tolist()}, "
                        f"{self.joint_limit_high.tolist()}] for {names}"
                    ),
                }
            try:
                if gripper is None:
                    gripper = float(self._bus_states()[ARM_DOF])
                return self._move(target, float(gripper))
            except Exception as exc:
                self.log_warning(f"SO-101 goto_joints failed: {exc!r}")
                return {"ok": False, "refused": f"SO-101 goto_joints failed: {exc!r}"}

        def set_gripper(self, position: float) -> dict[str, Any]:
            try:
                return self._move(self._held_joints(), float(position))
            except Exception as exc:
                self.log_warning(f"SO-101 set_gripper failed: {exc!r}")
                return {"ok": False, "refused": f"SO-101 set_gripper failed: {exc!r}"}

        def chunk_step(
            self, actions: np.ndarray, *, return_all_frames: bool = False
        ) -> dict[str, Any]:
            """Step through the actions; RLinf clips joints to their limits.

            Stops early when RLinf reports the episode as terminated or
            truncated, which the RPent config normally disables.
            """
            observations = []
            terminated = False
            truncated = False
            last = None
            self._commanded = None
            resetted = False
            try:
                for action in np.asarray(actions, dtype=np.float32):
                    try:
                        observation, _reward, term, trunc, _info = self.env.step(
                            action[None, :], auto_reset=False
                        )
                    except ResetNeeded:
                        # The worker was rebuilt after a failure and the gym env
                        # wants a reset before it steps again. Without this every
                        # later call fails and the whole run is lost.
                        if resetted:
                            raise
                        self.env.reset()
                        resetted = True
                        observation, _reward, term, trunc, _info = self.env.step(
                            action[None, :], auto_reset=False
                        )
                    stripped = self._strip_observation(observation)
                    observations.append(stripped)
                    self._last_observation = stripped
                    last = np.asarray(action[:ARM_DOF], dtype=np.float64)
                    terminated = bool(np.asarray(to_numpy_tree(term)).any())
                    truncated = bool(np.asarray(to_numpy_tree(trunc)).any())
                    if terminated or truncated:
                        break
            except Exception as exc:
                # A camera or step failure must not kill the worker: RLinf
                # treats a worker exception as fatal and skips close_env,
                # leaving the arm unparked. Return the last frame with an
                # error the client reports without losing its progress.
                self.log_warning(f"SO-101 chunk step failed: {exc!r}")
                return {
                    "observation": observations[-1] if observations else {},
                    "steps_executed": len(observations),
                    "terminated": False,
                    "truncated": False,
                    "error": f"SO-101 step failed: {exc!r}",
                }
            if last is not None:
                self._commanded = np.clip(
                    last, self.joint_limit_low, self.joint_limit_high
                )
            return {
                "observation": observations if return_all_frames else observations[-1],
                "steps_executed": len(observations),
                "terminated": terminated,
                "truncated": truncated,
            }

    return SO101EnvWorker


def _launch_worker(
    cfg: Any,
    controller_config: dict[str, Any],
    *,
    create_worker_class: Callable[[], Any],
) -> Any:
    from rlinf.scheduler import Cluster, ComponentPlacement

    worker_class = create_worker_class()
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ComponentPlacement(cfg, cluster).get_strategy("env")
    worker = worker_class.create_group(cfg, controller_config).launch(
        cluster=cluster,
        name="SO101RPentEnvGroup",
        placement_strategy=placement,
    )
    worker.get_env_meta().wait()
    return worker


def select_ray_cluster(address: str | None) -> None:
    """Point Ray at ``address``, or pin it to a local cluster.

    RLinf's ``Cluster`` calls ``ray.init(address="auto")``, and Ray's "auto"
    discovery also scans running processes for a GCS server.  When containers
    share this PID namespace, the scan finds the cluster running inside a
    container and reports its gnet0 address
    (for example ``10.244.0.4:6379``).  The host cannot route to that address,
    and ``ray.init`` then retries the GCS connection forever instead of raising,
    so RLinf's fallback to a local cluster never runs.  ``RAY_ADDRESS=local``
    is Ray's supported way to skip that discovery; this server always runs next
    to the serial port and cameras, so a local cluster is what it needs.
    """
    if address:
        os.environ["RAY_ADDRESS"] = address
        return
    os.environ["RAY_ADDRESS"] = "local"
    os.environ.pop("RAY_AUTH_MODE", None)
    os.environ.setdefault("RAY_TMPDIR", "/tmp/ray_rpent")


def main(
    *,
    create_worker_class: Callable[[], Any],
    load_runtime_config: Callable[..., Any],
    facade_class: type[SO101EnvFacade] = SO101EnvFacade,
) -> int:
    """Launch the RLinf worker and serve the SO-101 RPC protocol."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["http", "socket"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--robot-config", default=None)
    parser.add_argument("--task-description", required=True)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument(
        "--ray-address",
        default=None,
        help=(
            "Ray cluster to join, for example 127.0.0.1:6380. Omit to run on a "
            "local single-node cluster; an inherited RAY_ADDRESS is ignored."
        ),
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved RLinf config and exit without launching.",
    )
    args = parser.parse_args()

    select_ray_cluster(args.ray_address)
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
    try:
        facade = facade_class(_RayBackend(worker))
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
