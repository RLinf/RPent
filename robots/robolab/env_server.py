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

"""Expose RLinf's RoboLab environment through RPent's single-env RPC."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rpent.components.env.action_spec import (  # noqa: E402
    box_action_spec,
    validate_action,
)
from rpent.components.env.facade import BaseEnvFacade  # noqa: E402
from rpent.utils.logging import get_logger, init_output_dir  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402
from rpent.utils.serialization import to_numpy_tree  # noqa: E402


def make_env(
    task: str,
    seed: int,
    device: str,
    output_dir: str,
    *,
    max_episode_steps: int | None = None,
) -> Any:
    """Create one RoboLab actor, optionally with the Lento adapters."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "auto_reset": False,
            "ignore_terminations": False,
            "max_episode_steps": None,
            "video_cfg": {"save_video": False},
            "seed": seed,
            "init_params": {
                "task": task,
                "device": device,
                "output_dir": output_dir,
                "renderer": "realtime",
                "kit_args": (
                    "--/renderer/multiGpu/enabled=false "
                    "--/renderer/multiGpu/autoEnable=false "
                    # Let the actor return its close RPC before Ray reaps it.
                    "--/app/fastShutdown=false"
                ),
                "enable_subtask": True,
            },
        }
    )
    if max_episode_steps is not None:
        if max_episode_steps < 1:
            raise ValueError("--max-episode-steps must be positive")
        cfg.init_params.native_step_limit = max_episode_steps
        from robots.robolab.lento.rlinf_env import AdaptedRoboLabEnv as RoboLabEnv
    else:
        from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv
    env = RoboLabEnv(
        cfg=cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )
    if max_episode_steps is not None and env.max_episode_length != max_episode_steps:
        env.close()
        raise RuntimeError(
            f"Expected {max_episode_steps} native RoboLab steps, found "
            f"{env.max_episode_length}. Check that RLinf still creates RoboLab "
            "through create_env."
        )
    return env


class RoboLabEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """Serialize state checks and actions against a single RoboLab actor."""

    def __init__(self, env: Any, meta: dict[str, Any]):
        self.env = env
        self.meta = meta
        super().__init__()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.get_status"] = self.get_status
        self._readonly_methods.add("env.get_status")

        if "max_episode_steps" in self.meta:
            readers = {
                "env.task_status": self.task_status,
                "env.sensor_snapshot": self.sensor_snapshot,
                "env.motion_state": self.motion_state,
                "env.solve_ik": self.solve_ik,
            }
            self._rpc.update(readers)
            self._readonly_methods.update(readers)
            self._rpc["env.apply_joint_target"] = self.apply_joint_target

    def sensor_snapshot(self) -> dict:
        """Capture the actor's current RGB-D frames and measured pose."""
        return self.env.call_adapter("sensors", "capture")

    def motion_state(self) -> dict:
        """Read the native control state at the current step."""
        return self.env.call_adapter("motion", "state")

    def solve_ik(self, **request: Any) -> dict:
        """Check freshness and solve IK in one actor call."""
        return self.env.call_adapter("motion", "solve", request)

    def task_status(self) -> dict:
        """Read the verdict and its episode identity at the same boundary."""
        state = self.motion_state()
        return {
            **state["task_status"],
            "episode_id": state["episode_id"],
            "control_steps": state["control_steps"],
        }

    def apply_joint_target(self, action: Any, *, expected_state_id: str) -> dict:
        """Serialize state comparison and execution on the simulator thread."""
        # This entire method is serialized by MainThreadServeMixin, including
        # the freshness check and the existing official environment step.
        state = self.motion_state()
        status = state["task_status"]
        reason = (
            "episode_ended"
            if status["terminated"] or status["truncated"]
            else "stale_state"
            if state["state_id"] != expected_state_id
            else None
        )
        if reason is not None:
            return {
                "accepted": False,
                "reason": reason,
                "executed_steps": 0,
                "state": state,
            }
        self.step(action)
        after = self.motion_state()
        if (
            after["episode_id"] != state["episode_id"]
            or after["control_steps"] != state["control_steps"] + 1
        ):
            raise RuntimeError(
                "native step acknowledgement does not match the requested episode/step"
            )
        return {
            "accepted": True,
            "executed_steps": 1,
            "state": after,
        }

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.meta)

    def get_action_spec(self) -> dict[str, dict[str, Any]]:
        return {
            "default": box_action_spec(
                self.env.action_bounds["low"],
                self.env.action_bounds["high"],
                "DROID joint positions: seven arm joints followed by the gripper command.",
            )
        }

    @staticmethod
    def _observation(raw: dict[str, Any]) -> dict[str, Any]:
        return {key: value[0] for key, value in to_numpy_tree(raw).items()}

    def reset(self) -> dict[str, Any]:
        obs, _ = self.env.reset()
        return self._observation(obs)

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict]:
        status = self.get_status()
        if status["terminated"] or status["truncated"]:
            raise RuntimeError("RoboLab episode has ended")
        validated = validate_action(action, self.get_action_spec()["default"])
        obs, reward, terminated, truncated, _ = self.env.step(validated[None])
        return (
            self._observation(obs),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            self.get_status(),
        )

    def chunk_step(
        self, actions: Any, *, return_all_frames: bool = False
    ) -> tuple[Any, float, bool, bool, dict]:
        array = np.asarray(actions, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 8 or not len(array):
            raise ValueError("RoboLab actions must have shape [steps, 8]")
        frames = []
        result = None
        for action in array:
            result = self.step(action)
            if return_all_frames:
                frames.append(result[0])
            if result[2] or result[3]:
                break
        assert result is not None
        return (frames if return_all_frames else result[0], *result[1:])

    def get_status(self) -> dict[str, Any]:
        return self.env.get_status()[0]

    def get_task_language(self) -> str:
        return self.env.task_descriptions[0]

    def render_camera(self, camera_name: str) -> np.ndarray:
        return self.env.render_camera(camera_name)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        return self.env.get_camera_meta(camera_name)

    def close(self) -> None:
        self.env.close()


def main() -> None:
    """Serve one RoboLab actor and shut down only a locally owned Ray runtime."""
    parser = argparse.ArgumentParser(description="RoboLab RPent environment server")
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument("--lento-extensions", action="store_true")
    parser.add_argument("--max-episode-steps", type=int, default=6000)
    args = parser.parse_args()
    init_output_dir(args.output_dir)
    if args.lento_extensions:
        # A standalone server must also expose the adapter modules to the Ray actor.
        root = str(Path(__file__).resolve().parents[2])
        paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if root not in paths:
            os.environ["PYTHONPATH"] = os.pathsep.join([root, *filter(None, paths)])

    import ray

    with ExitStack() as stack:
        if not ray.is_initialized():
            # Ray's Unix socket paths must fit the platform length limit.
            tmp = stack.enter_context(
                TemporaryDirectory(prefix="rpent_ray_", dir="/tmp")
            )
            stack.callback(ray.shutdown)
            ray.init(
                address="local",
                num_cpus=1,
                include_dashboard=False,
                logging_level="ERROR",
                _temp_dir=tmp,
            )
        env = make_env(
            args.task,
            args.seed,
            args.device,
            args.output_dir,
            max_episode_steps=args.max_episode_steps if args.lento_extensions else None,
        )
        stack.callback(env.close)
        meta = {"task": args.task, "seed": args.seed}
        if args.lento_extensions:
            meta["max_episode_steps"] = args.max_episode_steps
            get_logger("robolab").info(
                "RoboLab native step limit %d", env.max_episode_length
            )
        facade = RoboLabEnvFacade(env, meta)
        facade.serve(
            transport="http",
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )


if __name__ == "__main__":
    main()
