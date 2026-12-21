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

"""RPC server wrapping a single-env LIBERO environment."""

from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from rpent.components.env.action_spec import box_action_spec
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.logging import get_logger
from rpent.utils.serialization import to_numpy_tree

# MuJoCo env vars must be set BEFORE importing anything that touches MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
assert "mujoco" not in sys.modules, (
    "mujoco must not be imported before MUJOCO_GL/PYOPENGL_PLATFORM are set"
)

logger = get_logger("libero_env_server")

os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")

# torch and LiberoEnv are only imported at call time (after --cuda-device
# sets CUDA_VISIBLE_DEVICES in main()); LiberoEnv transitively imports torch.
if TYPE_CHECKING:
    import torch  # noqa: F401  (transitive dep of LiberoEnv; type-check only)
    from rlinf.envs.sim.libero.libero_env import LiberoEnv


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------


def build_env_cfg(
    *,
    task_suite_name: str = "libero_spatial",
    specific_reset_id: int | None = 0,
    seed: int = 0,
    max_episode_steps: int = 10000,
) -> Any:
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "env_type": "libero",
            "task_suite_name": task_suite_name,
            "auto_reset": False,
            "ignore_terminations": False,
            "max_steps_per_rollout_epoch": max_episode_steps,
            "max_episode_steps": max_episode_steps,
            "use_rel_reward": False,
            "use_step_penalty": False,
            "reward_coef": 1.0,
            "reset_gripper_open": True,
            "is_eval": True,
            "seed": seed,
            "group_size": 1,
            "use_fixed_reset_state_ids": True,
            "use_ordered_reset_state_ids": True,
            "specific_reset_id": specific_reset_id,
            "video_cfg": {
                "save_video": True,
                "info_on_video": True,
                "video_base_dir": "/tmp/primitive_videos",
            },
            "init_params": {
                "camera_heights": 256,
                "camera_widths": 256,
                # Render depth too, so we can back-project pixels to world
                # from depth + camera calibration
                "camera_depths": True,
                "horizon": max_episode_steps,
                # RLinf counts policy steps after reset settling and owns truncation.
                # LIBERO replaces robosuite's done flag with task success.
                "ignore_done": True,
                **(
                    {"robots": [os.environ["LIBERO_ROBOT_BASE"]]}
                    if os.environ.get("LIBERO_ROBOT_BASE")
                    else {}
                ),
            },
        }
    )
    return cfg


@lru_cache(maxsize=16)
def _task_count(suite_name: str) -> int:
    from rlinf.envs.sim.libero.utils import get_benchmark_overridden

    return get_benchmark_overridden(suite_name)().get_num_tasks()


def check_task_id(suite_name: str, task_id: int) -> None:
    """Check the native suite before replacing a cached worker."""
    n_tasks = _task_count(suite_name)
    if not 0 <= task_id < n_tasks:
        raise ValueError(
            f"task_id must be in [0, {n_tasks}) for suite {suite_name!r}; got {task_id}"
        )


def make_env(
    task_id: int,
    seed: int,
    suite_name: str = "libero_spatial",
    max_episode_steps: int = 10000,
    *,
    control_state: bool = False,
    fast_render_size: int | None = None,
) -> LiberoEnv:
    """Build a single-env LiberoEnv pinned to ``task_id`` / ``seed``."""
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    check_task_id(suite_name, task_id)

    class TaskLiberoEnv(LiberoEnv):
        def update_reset_state_ids(self) -> None:
            # Use the selected variant's counts before the first reset and on reseed.
            counts = self.trial_id_bins
            trials = counts[task_id]
            if not trials:
                raise ValueError(
                    f"Suite {suite_name!r}, task {task_id} has no initial states"
                )
            self.specific_reset_id = sum(counts[:task_id]) + self.cfg.seed % trials
            self.cfg.specific_reset_id = self.specific_reset_id
            super().update_reset_state_ids()

    cfg = build_env_cfg(
        task_suite_name=suite_name,
        specific_reset_id=None,
        seed=seed,
        max_episode_steps=max_episode_steps,
    )
    env_type = TaskLiberoEnv
    if control_state:
        from components.sim.libero.calibration import wrap_factory

        # A grasp servo consumes only the measured pose. Cameras remain
        # available through render_camera, on explicit observation requests.
        cfg.init_params.update(
            use_camera_obs=False, camera_depths=False, hard_reset=False
        )

        class ControlledLiberoEnv(TaskLiberoEnv):
            def get_env_fns(self):
                return [
                    wrap_factory(factory, fast_render_size)
                    for factory in super().get_env_fns()
                ]

            def render_camera(
                self, camera_name="agentview", height=1024, width=1024, depth=False
            ):
                # Route through the control wrapper in the single RLinf worker.
                return self.env.render(
                    camera_name=camera_name, width=width, height=height, depth=depth
                )[0]

            def _wrap_obs(self, obs_list: list[dict]) -> dict:
                return {"control_state": [obs["control_state"] for obs in obs_list]}

        env_type = ControlledLiberoEnv
    return env_type(
        cfg=cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None
    )


# ---------------------------------------------------------------------------
# Facade implementing the robots.libero.env_client protocol
# ---------------------------------------------------------------------------


class LiberoEnvFacade(BaseEnvFacade):
    """Implements :class:`robots.libero.env_client.LiberoEnvClient`
    over :class:`rlinf.envs.sim.libero.libero_env.LiberoEnv`.

    All return values are converted to CPU numpy so the agent process
    (which does not import torch) can consume them after the pickle round
    trip.
    """

    def __init__(self, env: LiberoEnv, *, meta: dict):
        self._env = env
        self._env_idx = 0
        self._closed = False
        # Identifies what task/seed this server was launched with — the
        # client compares against its own expected values at construction
        # and refuses to talk to a stale or mis-configured server.
        self._meta = dict(meta)
        super().__init__()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc.update(
            {
                "env.raw_obs": self.raw_obs,
                "env.render_camera": self.render_camera,
                "env.get_camera_meta": self.get_camera_meta,
                "env.get_task_language": self.get_task_language,
            }
        )
        self._readonly_methods.add("env.get_task_language")

    # ---- shape helpers ----

    def _strip(self, v):
        """Drop the leading env dim. ``v`` is either a batched numpy array
        (shape ``[B, ...]``), a length-B list (e.g. ``task_descriptions``),
        or ``None`` (optional images). LiberoEnv runs ``num_envs=1`` so
        index ``self._env_idx`` is always present."""
        if v is None:
            return None
        return v[self._env_idx]

    def _strip_obs(self, obs: dict) -> dict:
        """Strip the leading env dim from every value of a LIBERO obs dict."""
        return {k: self._strip(v) for k, v in obs.items()}

    def _expand_action(self, action) -> np.ndarray:
        """Inject the env dim onto a single-env action shaped ``[action_dim]``."""
        return np.asarray(action)[None]

    def _expand_chunk(self, actions) -> np.ndarray:
        """Inject the env dim onto a single-env chunk shaped
        ``[chunk_size, action_dim]``."""
        return np.asarray(actions)[None]

    # ---- gym-like surface ----

    def reset(self):
        obs, info = self._env.reset()
        obs = self._strip_obs(to_numpy_tree(obs))
        return obs, to_numpy_tree(info)

    def step(self, action):
        obs, rew, term, trunc, info = self._env.step(self._expand_action(action))
        obs = self._strip_obs(to_numpy_tree(obs))
        term = self._strip(to_numpy_tree(term))
        trunc = self._strip(to_numpy_tree(trunc))
        return (
            obs,
            self._strip(to_numpy_tree(rew)),
            term,
            trunc,
            to_numpy_tree(info),
        )

    def chunk_step(self, actions, *, return_all_frames: bool = False):
        """Run a full action chunk in one RPC. ``actions`` shape
        ``[chunk_size, action_dim]`` (single env).

        Returns the 5-positional tuple
        ``(obs_or_list, reward, terminated, truncated, info)``. ``obs`` is
        ``list[Obs]`` when ``return_all_frames=True`` (full per-step
        trajectory), or just the final ``Obs`` dict when False (default).
        ``terminated`` / ``truncated`` carry shape ``[chunk_size]`` after
        the leading env dim is stripped — the agent reduces across the
        chunk itself.
        """
        obs_list, rew, term, trunc, info = self._env.chunk_step(
            self._expand_chunk(actions)
        )
        obs_list = [self._strip_obs(to_numpy_tree(o)) for o in obs_list]
        term = self._strip(to_numpy_tree(term))
        trunc = self._strip(to_numpy_tree(trunc))
        obs_field = obs_list if return_all_frames else obs_list[-1]
        return (
            obs_field,
            self._strip(to_numpy_tree(rew)),
            term,
            trunc,
            to_numpy_tree(info),
        )

    def raw_obs(self) -> dict:
        return to_numpy_tree(self._env.current_raw_obs[self._env_idx])

    def get_action_spec(self) -> dict:
        """Describe the active single-arm OSC layout and native input bounds."""
        worker = self._env.env.workers[self._env_idx]
        low, high = worker.env_call(
            "__getattribute__", args=["action_spec"], target="robosuite"
        )
        robot_config = worker.env_call(
            "__getattribute__", args=["robot_configs"], target="robosuite"
        )[0]
        # Standard LIBERO uses a composite controller; LIBERO-plus uses
        # robosuite 1.4's single arm controller configuration.
        if "composite_controller_config" in robot_config:
            arm = robot_config["composite_controller_config"]["body_parts"]["right"]
            frame = arm.get("input_ref_frame", "base")
            mode = arm.get("input_type", "delta")
        else:
            arm = robot_config["controller_config"]
            frame = "world"
            mode = "delta" if arm.get("control_delta", True) else "absolute"
        impedance = arm.get("impedance_mode", "fixed")
        if impedance not in {"fixed", "variable_kp", "variable"}:
            raise ValueError(f"unsupported LIBERO impedance_mode: {impedance!r}")
        segments: list[dict[str, Any]] = []
        cursor = 0
        if impedance == "variable":
            segments.append(
                {
                    "name": "damping_ratios",
                    "kind": "gains",
                    "start": cursor,
                    "end": cursor + 6,
                }
            )
            cursor += 6
        if impedance in {"variable", "variable_kp"}:
            segments.append(
                {
                    "name": "stiffness_gains",
                    "kind": "gains",
                    "start": cursor,
                    "end": cursor + 6,
                }
            )
            cursor += 6
        arm_segment: dict[str, Any] = {
            "name": "arm",
            "kind": "pose",
            "start": cursor,
            "end": cursor + 6,
            "axes": ["x", "y", "z", "rx", "ry", "rz"],
            "frame": frame,
            "control_mode": mode,
            "rotation": "axis_angle",
            "units": {"position": "m", "rotation": "rad"},
        }
        if mode == "delta":
            arm_segment["input_min"] = arm["input_min"]
            arm_segment["input_max"] = arm["input_max"]
            arm_segment["output_min"] = arm["output_min"]
            arm_segment["output_max"] = arm["output_max"]
        segments.append(arm_segment)
        cursor += 6
        segments.append(
            {
                "name": "gripper",
                "kind": "gripper",
                "start": cursor,
                "end": cursor + 1,
                "open": -1,
                "close": 1,
                "hold": 0,
            }
        )
        return {
            "default": box_action_spec(
                low,
                high,
                controller=arm["type"],
                segments=segments,
            )
        }

    def select_seed(self, seed: int) -> None:
        """Pin the trial. RLinf reset calls _reconfigure, which seeds the worker."""
        self._env.seed = self._env.cfg.seed = seed
        self._env.update_reset_state_ids()
        self._meta["seed"] = seed

    @property
    def trial_id(self) -> int:
        """Return the actual initial state selected by the benchmark."""
        return int(self._env.trial_ids[self._env_idx])

    def get_env_meta(self) -> dict:
        """Return the meta info this server was launched with."""
        return dict(self._meta)

    def close(self) -> None:
        """Release the server-owned LIBERO environment once."""
        if self._closed:
            return
        self._env.env.close()
        self._closed = True

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ):
        return to_numpy_tree(
            self._env.render_camera(
                camera_name=camera_name,
                height=height,
                width=width,
                depth=depth,
            )
        )

    def get_camera_meta(
        self,
        camera_name: str = "agentview",
        height: int = 256,
        width: int = 256,
    ) -> dict | None:
        return to_numpy_tree(
            self._env.get_camera_meta(
                camera_name=camera_name, height=height, width=width
            )
        )

    def get_task_language(self) -> str | None:
        return self._env.task_descriptions[self._env_idx]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transport", choices=["socket", "http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--suite", type=str, default="libero_spatial")
    p.add_argument("--task", type=int, default=9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-episode-steps", type=int, default=10000)
    p.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    p.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device to pin MuJoCo EGL rendering and the torch "
        "default device to (physical CUDA ordinal).",
    )
    args = p.parse_args()

    if args.cuda_device is not None:
        # Deliberately do NOT set CUDA_VISIBLE_DEVICES. robosuite (imported
        # transitively via libero) asserts at import time that
        # ``MUJOCO_EGL_DEVICE_ID in CUDA_VISIBLE_DEVICES`` (substring check),
        # which assumes the EGL index equals the CUDA ordinal and crashes on
        # multi-GPU boxes where the EGL order differs. That assertion is gated
        # on ``CUDA_VISIBLE_DEVICES != ""``, so leaving it unset skips it in
        # both this process and the multiprocessing-spawned render workers
        # (which inherit the env). Pin the two backends directly instead:
        #   - MuJoCo render device <- MUJOCO_EGL_DEVICE_ID (configure_egl_device)
        #   - torch default device  <- torch.cuda.set_device(N)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None:
            logger.warning(
                "CUDA_VISIBLE_DEVICES=%s is set; clearing it and pinning via "
                "MUJOCO_EGL_DEVICE_ID + torch.cuda.set_device(--cuda-device=%s) "
                "instead (robosuite's CVD assertion is incompatible with EGL<->CUDA mapping)",
                prev,
                args.cuda_device,
            )
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(args.cuda_device)
        import torch

        torch.cuda.set_device(args.cuda_device)

    raw_env = make_env(
        args.task,
        args.seed,
        suite_name=args.suite,
        max_episode_steps=args.max_episode_steps,
    )
    facade = LiberoEnvFacade(
        raw_env,
        meta={
            "suite": args.suite,
            "task": args.task,
            "seed": args.seed,
            "max_episode_steps": args.max_episode_steps,
        },
    )
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
