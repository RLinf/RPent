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

"""RLinf RoboLab environment whose Ray actor also hosts the RPent adapters."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import numpy as np
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv, _actor_environment
from rlinf.envs.sim.robolab.robolab_process import RoboLabProcess

from .joint_control import RoboLabJointControl, native_episode_length_s
from .sensors import RoboLabSensors


class _AdaptedProcess(RoboLabProcess.__ray_actor_class__):
    """RLinf's RoboLab actor with native RGB-D cameras, a step limit and adapters.

    Relies on Ray's ``__ray_actor_class__``, RLinf's private ``_init_env``
    importing ``create_env`` at call time, its ``_reset_selected`` method and
    its per-slot ``steps`` counter.
    """

    def _init_env(self, settings: dict) -> None:
        import robolab.core.environments.runtime as runtime
        from robolab.core.environments.config import parse_env_cfg

        create_env = runtime.create_env

        def create_configured(task: str, **options: Any) -> Any:
            # Same defaults create_env uses when it parses a task name itself.
            cfg = parse_env_cfg(
                task,
                device=options["device"],
                seed=options["seed"],
                num_envs=options["num_envs"],
                env_spacing=None,
                eye=None,
                lookat=None,
                use_fabric=True,
            )
            RoboLabSensors.configure(cfg)
            cfg.episode_length_s = native_episode_length_s(
                settings["native_step_limit"], cfg.sim.dt * cfg.decimation
            )
            return create_env(cfg, **options)

        # Cameras must be configured before the scene exists, and RLinf passes
        # only the task name, so wrap the factory while the parent builds it.
        runtime.create_env = create_configured
        try:
            super()._init_env(settings)
        finally:
            runtime.create_env = create_env
        self.adapters = {
            "sensors": RoboLabSensors(self.env),
            "motion": RoboLabJointControl(self.env),
        }
        self.session_id = uuid4().hex
        self.slot_episodes = np.full(self.num_envs, -1, dtype=np.int64)

    def reset(self, seed: int | None = None, env_ids: list[int] | None = None) -> dict:
        """Start a new episode identity for every reset slot."""
        obs = super().reset(seed=seed, env_ids=env_ids)
        if env_ids is None:
            self.slot_episodes += 1
        return obs

    def _reset_selected(self, env_ids: list[int]):
        obs = super()._reset_selected(env_ids)
        self.slot_episodes[env_ids] += 1
        return obs

    def call_adapter(
        self, name: str, method: str, kwargs: dict[str, Any] | None = None
    ) -> Any:
        """Run a public adapter method with slot 0's episode identity and status."""
        if method.startswith("_"):
            raise ValueError(f"Expected a public adapter method, found {method!r}")
        episode = int(self.slot_episodes[0])
        context = {
            "episode_id": f"{self.session_id}:0:{episode}" if episode >= 0 else None,
            "control_steps": int(self.steps[0]),
            "task_status": self.get_status()[0],
        }
        return getattr(self.adapters[name], method)(context=context, **(kwargs or {}))


# Same actor options as RLinf's RoboLabProcess.
_AdaptedActor = ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)(_AdaptedProcess)


class AdaptedRoboLabEnv(RoboLabEnv):
    """RLinf ``RoboLabEnv`` that starts the adapted actor.

    Set ``cfg.init_params.native_step_limit``. Relies on RLinf's private
    ``_start_process`` hook, ``_actor_environment``, ``_kill_process``,
    ``_closed`` and ``_process``.
    """

    def _start_process(self, robolab_dir, settings: dict) -> None:
        env_vars = _actor_environment(settings)
        self._process = _AdaptedActor.options(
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
        except BaseException:
            self._kill_process()
            self._closed = True
            raise

    def call_adapter(
        self, name: str, method: str, kwargs: dict[str, Any] | None = None
    ) -> Any:
        """Call an adapter method inside the actor."""
        return ray.get(self._process.call_adapter.remote(name, method, kwargs))
