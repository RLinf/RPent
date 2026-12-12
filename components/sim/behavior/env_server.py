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

"""Serve RLinf BEHAVIOR environment slices over RPent RPC."""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser
from collections.abc import Sequence
from contextlib import ExitStack
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.config import get_rlinf_repo_path
from rpent.utils.serialization import to_numpy_tree

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv


def env_config_meta(cfg: DictConfig) -> dict[str, str | int]:
    """Identify a shared environment independently of host paths and instance IDs."""
    return {
        "env_type": cfg.env_type,
        "task": cfg.omni_config.task.activity_name,
        "task_id": int(cfg.omni_config.task.activity_definition_id),
        "seed": int(cfg.seed),
        "total_num_envs": int(cfg.total_num_envs),
    }


class BehaviorEnvFacade(BaseEnvFacade):
    """Expose shared RLinf environment slots through the RPent Env RPC contract."""

    def __init__(self, envs: list[BehaviorEnv], *, env_meta: dict[str, Any]) -> None:
        self._envs = envs
        self._ended = [True] * len(envs)
        self._env_meta = env_meta
        super().__init__()

    def get_env_meta(self) -> dict[str, str | int]:
        """Return the configuration identity used by the client."""
        return self._env_meta

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.get_scene_state"] = self.get_scene_state
        self._rpc["env.solve_tcp_ik"] = solve_tcp_ik
        self._readonly_methods.add("env.solve_tcp_ik")

    def get_scene_state(self, *, slot: int = 0):
        """Return a snapshot from the actor that owns this slot."""
        return to_numpy_tree(self._get_env(slot).get_scene_state(0))

    def _get_env(self, slot: int) -> BehaviorEnv:
        if not 0 <= slot < len(self._envs):
            raise ValueError(f"Unknown BEHAVIOR slot {slot}.")
        return self._envs[slot]

    def reset(
        self, *, slot: int = 0, instance_id: int | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return RLinf's batched observation and native info as NumPy data."""
        env = self._get_env(slot)
        self._ended[slot] = True
        kwargs = {} if instance_id is None else {"instance_ids": [instance_id]}
        obs, info = to_numpy_tree(env.reset(**kwargs))
        self._ended[slot] = False
        return obs, info

    def chunk_step(
        self, actions: list, *, return_all_frames: bool = False, slot: int = 0
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit the action block once and return its final observation."""
        if return_all_frames:
            raise ValueError(
                "BEHAVIOR RPC returns the final frame of each action block."
            )
        env = self._get_env(slot)
        if self._ended[slot]:
            raise RuntimeError("Reset before submitting an action block.")
        actions = np.asarray(actions)
        if (
            actions.ndim != 2
            or not actions.shape[0]
            or actions.shape[1] != 23
            or actions.dtype.kind not in "fiu"
            or not np.isfinite(actions).all()
        ):
            raise ValueError("BEHAVIOR requires finite T x 23 actions.")

        # Require reset if the simulator call or response processing fails.
        self._ended[slot] = True
        frames, rewards, terms, truncs, infos = env.chunk_step(actions[None])
        if not frames or frames[-1] is None:
            raise RuntimeError("RLinf returned no final observation.")
        # RLinf returns one reward per applied control, including a clipped final block.
        info = {**infos[-1], "executed_actions": np.array([rewards.shape[1]])}
        obs, info = to_numpy_tree((frames[-1], info))
        terminated, truncated = bool(terms.any()), bool(truncs.any())
        reward = float(rewards.sum())
        self._ended[slot] = terminated or truncated
        return obs, reward, terminated, truncated, info

    def get_task_language(self, *, slot: int = 0) -> str:
        """Read the current task instruction from RLinf."""
        return self._get_env(slot).task_description


# Both R1Pro USD gripper-to-EEF fixed joints have this translation and a
# 180-degree rotation about Y. The observation already reports this EEF/TCP.
_IK_LOCK = Lock()
_GRIP_TO_TCP_POS = np.array([0.0, 0.0, -0.06])
_GRIP_TO_TCP_ROT = Rotation.from_quat([0.0, 1.0, 0.0, 0.0])


def solve_tcp_ik(
    state: np.ndarray,
    arm: str,
    base_pose_world: Sequence[float] | np.ndarray,
    xyz_world: Sequence[float] | np.ndarray,
    rpy_world_deg: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray | None, float | None]:
    """Solve the URDF gripper pose corresponding to a world-frame TCP pose."""
    from curobo.types.math import Pose

    world_to_base = Rotation.from_quat(base_pose_world[3:]).inv()
    tcp = Rotation.from_euler("xyz", rpy_world_deg, degrees=True)
    grip_rot = world_to_base * tcp * _GRIP_TO_TCP_ROT.inv()
    tcp_pos = world_to_base.apply(np.asarray(xyz_world) - base_pose_world[:3])
    grip_pos = tcp_pos - grip_rot.apply(_GRIP_TO_TCP_POS)
    # The cached solver reuses GPU buffers across read-only candidate queries.
    with _IK_LOCK:
        solver = _arm_solver(
            arm,
            tuple(map(float, state[53:57])),
            os.getenv("OMNIGIBSON_DATA_PATH", "../../datasets"),
        )
        device = solver.tensor_args.to_device
        q = device(state[3:10] if arm == "left" else state[28:35]).reshape(1, 7)
        # cuRobo reads WXYZ; OmniGibson and SciPy use XYZW.
        goal = Pose(
            position=device(grip_pos).reshape(1, 3),
            quaternion=device(grip_rot.as_quat()[[3, 0, 1, 2]]).reshape(1, 4),
        )
        result = solver.solve_single(goal, retract_config=q, seed_config=q.unsqueeze(0))
        if result.success.item():
            return result.solution[0, 0].detach().cpu().numpy(), None
        residual = result.position_error.item()
        return None, residual if np.isfinite(residual) else None


@lru_cache(maxsize=2)
def _arm_solver(arm: str, trunk: tuple[float, ...], data_root: str):
    """Reuse the locked-trunk IK model across candidates in the same observation."""
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

    data_path = Path(data_root).expanduser()
    if not data_path.is_absolute():
        sdk = find_spec("omnigibson")
        if sdk is None or sdk.origin is None:
            raise ValueError("Set OMNIGIBSON_DATA_PATH to an absolute dataset path.")
        data_path = Path(sdk.origin).resolve().parent / data_path
    kinematics = {
        "urdf_path": str(
            data_path / "omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
        ),
        "base_link": "base_link",
        "ee_link": f"{arm}_gripper_link",
        "lock_joints": {f"torso_joint{i}": q for i, q in enumerate(trunk, 1)},
    }
    config = IKSolverConfig.load_from_robot_config(
        {"kinematics": kinematics},
        num_seeds=8,
        self_collision_check=False,
        use_cuda_graph=False,
    )
    return IKSolver(config)


def _evaluation_env(
    path: Path, instance_id: int | None, single_env: bool, resolve_limits: bool
) -> DictConfig:
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    # RLinf's evaluation YAML imports both its env and model from this directory.
    config_subdir = "examples/embodiment/config"
    config_dir = path.parent.parent.parent / config_subdir
    if not config_dir.is_dir():
        config_dir = get_rlinf_repo_path() / config_subdir
    search_path = json.dumps(f"file://{config_dir}", ensure_ascii=False)
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        evaluation = compose(
            config_name=path.stem, overrides=[f"hydra.searchpath=[{search_path}]"]
        )
    cfg = OmegaConf.create(OmegaConf.to_container(evaluation.env.eval, resolve=True))
    if single_env:
        cfg.total_num_envs = 1
        cfg.num_env_subprocess = 1
    if instance_id is not None:
        scene = cfg.omni_config.scene
        task = cfg.omni_config.task
        task.activity_instance_id = instance_id
        if not task.get("activity_instance_dir") and cfg.env_type == "behavior2026":
            prefix = f"{scene.scene_model}_task_{task.activity_name}"
            task.activity_instance_dir = (
                "${oc.env:OMNIGIBSON_DATA_PATH}/2026-challenge-task-instances/scene_test/public/"
                f"{scene.scene_model}/json/{prefix}_instances"
            )
            if not scene.get("scene_instance"):
                scene.scene_instance = (
                    f"{prefix}_{task.activity_definition_id}_0_template"
                )
    if resolve_limits and cfg.env_type == "behavior2026":
        from rlinf.envs.sim.behavior.utils import resolve_step_limits

        resolve_step_limits(cfg, evaluation.rollout.model.num_action_chunks)
    return cfg


def build_config(
    path: Path,
    *,
    instance_id: int | None = None,
    single_env: bool = True,
    resolve_limits: bool = False,
) -> DictConfig:
    """Load a standalone environment or compose an RLinf evaluation preset."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(path)
    if "defaults" in cfg and "env" in cfg:
        cfg = _evaluation_env(path.resolve(), instance_id, single_env, resolve_limits)
    if cfg.get("env_type") != "behavior2026":
        raise ValueError(
            f"Set env_type to behavior2026 for BEHAVIOR 3.9.4, got {cfg.get('env_type')!r}."
        )
    if cfg.get("total_num_envs", 0) < 1:
        raise ValueError("Expected a positive total_num_envs.")
    if cfg.get("auto_reset", False):
        raise ValueError("BEHAVIOR evaluation requires auto_reset: false.")
    processes = cfg.get("num_env_subprocess", 1)
    if processes < 1 or cfg.total_num_envs % processes:
        raise ValueError("total_num_envs must be divisible by num_env_subprocess.")
    if (
        cfg.total_num_envs > 1
        and cfg.get("enable_offload")
        and not cfg.get("enable_init_offload", True)
    ):
        raise ValueError(
            "Shared BEHAVIOR slots must allocate the simulator at startup."
        )
    return cfg


def main() -> None:
    """Run the Env RPC service and release the simulator on shutdown."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", type=Path, required=True)
    parser.add_argument("--instance-id", type=int)
    parser.add_argument(
        "--single-env",
        action="store_true",
        help="Use one slot from an RLinf evaluation preset.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    path = args.env_config.expanduser().resolve()
    cfg = build_config(
        path,
        instance_id=args.instance_id,
        single_env=args.single_env,
        resolve_limits=True,
    )

    import ray
    from rlinf.envs import get_env_cls

    env_cls = get_env_cls(cfg.env_type, cfg)
    ray.init(
        address="local",
        num_cpus=max(2, cfg.get("num_env_subprocess", 1)),
        include_dashboard=False,
    )
    with ExitStack() as cleanup:
        cleanup.callback(ray.shutdown)
        envs = []
        for _ in range(cfg.total_num_envs):
            env = env_cls(
                cfg=cfg,
                num_envs=1,
                seed_offset=0,
                total_num_processes=1,
                worker_info=SimpleNamespace(group_world_size=1),
            )
            cleanup.callback(env.close)
            envs.append(env)
        BehaviorEnvFacade(envs, env_meta=env_config_meta(cfg)).serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )


if __name__ == "__main__":
    main()
