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

"""Extend the RLinf RoboLab actor with read-only DROID control queries."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv, _actor_environment
from rlinf.envs.sim.robolab.robolab_process import RoboLabProcess

from .joint_control import RoboLabJointControl
from .tcp_calibration import UncalibratedAssetError


class _MotionProcess(RoboLabProcess.__ray_actor_class__):
    """Run measurement and IK beside the articulation owned by Isaac Lab."""

    def _init_env(self, settings: dict) -> None:
        super()._init_env(settings)
        self.episode_id = None
        try:
            self.motion = RoboLabJointControl(self.env)
        except UncalibratedAssetError as exc:
            self.logger.warning("Disabling DROID pose control: %s", exc)
            self.motion = None

    def ready(self) -> dict:
        """Advertise pose control only after verifying the loaded asset."""
        return {**super().ready(), "supports_droid_motion": self.motion is not None}

    def reset(self, seed: int | None = None, env_ids: list[int] | None = None) -> dict:
        """Identify the single active episode independently of its step count."""
        obs = super().reset(seed=seed, env_ids=env_ids)
        self.episode_id = uuid4().hex
        return obs

    def _context(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "control_steps": int(self.steps[0]),
            "task_status": self.get_status()[0],
        }

    def motion_state(self) -> dict:
        """Read pose and native task status on the actor thread."""
        return self.motion.state(context=self._context())

    def solve_ik(
        self, xyz: list, quaternion_xyzw: list, expected_state_id: str
    ) -> dict:
        """Check the source state and solve without advancing simulation."""
        return self.motion.solve(
            xyz=xyz,
            quaternion_xyzw=quaternion_xyzw,
            expected_state_id=expected_state_id,
            context=self._context(),
        )


# Same actor options as RLinf's RoboLabProcess.
_MotionActor = ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)(_MotionProcess)


class DroidRoboLabEnv(RoboLabEnv):
    """Use RLinf's native step and lifecycle with a motion-aware Ray actor."""

    def _start_process(self, robolab_dir: Path, settings: dict) -> None:
        env_vars = _actor_environment(settings)
        # A standalone server may have put the RPent checkout only on sys.path.
        root = str(Path(__file__).resolve().parents[2])
        env_vars["PYTHONPATH"] = os.pathsep.join(
            filter(None, (root, os.environ.get("PYTHONPATH")))
        )
        self._process = _MotionActor.options(
            name=f"RoboLabProcess-{uuid4().hex}",
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={"env_vars": env_vars},
        ).remote(str(robolab_dir), settings)
        try:
            metadata = ray.get(self._process.ready.remote(), timeout=1800)
            self.task_descriptions = metadata["task_descriptions"]
            self.max_episode_length = metadata["max_episode_length"]
            self.action_bounds = metadata["action_bounds"]
            self.supports_droid_motion = metadata["supports_droid_motion"]
        except BaseException:
            self._kill_process()
            self._closed = True
            raise

    def motion_state(self) -> dict:
        """Read the active DROID state from the simulator."""
        return ray.get(self._process.motion_state.remote())

    def solve_ik(
        self, xyz: list, quaternion_xyzw: list, expected_state_id: str
    ) -> dict:
        """Solve a world TCP setpoint against the specified actor state."""
        return ray.get(
            self._process.solve_ik.remote(xyz, quaternion_xyzw, expected_state_id)
        )
