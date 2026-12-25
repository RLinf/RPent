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

"""Per-GPU shared CuRobo motion-planning RPC server for RoboTwin workers.

Run one server per GPU so all RoboTwin worker subprocesses assigned to that GPU
share a single warmed set of ``MotionGen`` instances (~2 GiB total VRAM) while
each worker stays SAPIEN/Vulkan-only with zero PyTorch CUDA context::

    python -m robots.robotwin.curobo_server \
        --transport http --host 127.0.0.1 --port 28530 --cuda-device 0 \
        --assets-path /path/to/assets/robotwin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcFacade

logger = get_logger("curobo_server")


def canonical_json_hash(obj: Any) -> str:
    """Return a deterministic SHA-256 digest for nested dict/list/scalar configs."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def to_plain_json(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and tuples into JSON-safe values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_plain_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain_json(v) for v in obj]
    return obj


@dataclass
class _CachedMotionGen:
    planner_key: str
    robot_config: dict[str, Any]
    interpolation_dt: float
    num_trajopt_seeds: int
    motion_gen: Any
    active_world_hash: str
    init_solver_dts: dict[str, tuple[float, float, float, float]] | None = None
    init_smooth_weights: list[tuple[Any, Any]] | None = None
    motion_gen_batch: Any = None
    batch_init_solver_dts: dict[str, tuple[float, float, float, float]] | None = None
    batch_init_smooth_weights: list[tuple[Any, Any]] | None = None


def _capture_motion_gen_reset_state(
    mg: Any,
) -> tuple[dict[str, tuple[float, float, float, float]], list[tuple[Any, Any]]]:
    """Snapshot initial solver dt params & bound_cost smooth_weight tensors."""
    dts: dict[str, tuple[float, float, float, float]] = {}
    smooth_weights: list[tuple[Any, Any]] = []
    for name in (
        "trajopt_solver",
        "finetune_trajopt_solver",
        "js_trajopt_solver",
        "finetune_js_trajopt_solver",
    ):
        sub = getattr(mg, name, None)
        if sub is None:
            continue
        try:
            dt_params = sub.solver.rollout_fn.model_cfg.dt_traj_params
            dts[name] = (
                float(sub.solver_dt),
                float(dt_params.base_dt),
                float(dt_params.max_dt),
                float(dt_params.base_ratio),
            )
        except Exception:
            pass
        get_rollouts = getattr(sub, "get_all_rollout_instances", None)
        if callable(get_rollouts):
            for rollout in get_rollouts():
                for attr in ("bound_cost", "bound_constraint"):
                    bc = getattr(rollout, attr, None)
                    sw = getattr(bc, "smooth_weight", None)
                    if sw is not None and hasattr(sw, "clone") and hasattr(sw, "copy_"):
                        smooth_weights.append((sw, sw.clone()))
    return dts, smooth_weights


def _reset_motion_gen_stateless(
    mg: Any,
    init_dts: dict[str, tuple[float, float, float, float]] | None,
    init_smooth_weights: list[tuple[Any, Any]] | None,
) -> None:
    """Reset MotionGen seeds, solver dt, and smooth weights for worker-isolated planning."""
    mg.reset(reset_seed=True)
    ik_solver = getattr(mg, "ik_solver", None)
    ik_inner = getattr(ik_solver, "solver", None)
    if ik_inner is not None and hasattr(ik_inner, "reset_seed"):
        ik_inner.reset_seed()
    if init_dts:
        for name, params in init_dts.items():
            sub = getattr(mg, name, None)
            if sub is not None and hasattr(sub, "update_solver_dt"):
                sub.update_solver_dt(*params)
    if init_smooth_weights:
        for dst, orig in init_smooth_weights:
            dst.copy_(orig)


class CuroboFacade(RpcFacade):
    """Thread-safe RPC facade owning cached CuRobo ``MotionGen`` instances on 1 GPU.

    All CUDA graph / ``MotionGen`` operations execute under ``self._lock`` with:
    1. Exact per-request ``world_config`` synchronization via ``update_world``
       whenever the caller's ``world_hash`` differs from the cached world.
    2. Exact upstream ``motion_gen.reset(reset_seed=True)`` before every plan call
       so multi-worker interleaving produces bit-identical trajectories.
    """

    def __init__(
        self,
        *,
        cuda_device: int | None = None,
        planner_factory: Any = None,
    ) -> None:
        super().__init__()
        self._cuda_device = cuda_device
        self._planner_factory = planner_factory
        self._lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._planners: dict[str, _CachedMotionGen] = {}
        self._metrics: dict[str, Any] = {
            "requests": 0,
            "errors": 0,
            "world_updates": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "lock_wait_seconds": 0.0,
            "plan_seconds": 0.0,
        }
        self._torch: Any = None
        self._curobo_pose_cls: Any = None
        self._joint_state_cls: Any = None
        self._world_config_cls: Any = None
        self._motion_gen_cls: Any = None
        self._motion_gen_cfg_cls: Any = None
        self._plan_cfg_cls: Any = None
        self._pose_cost_metric_cls: Any = None
        if planner_factory is None:
            self._init_curobo()
        self._register_rpc()

    def _init_curobo(self) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from curobo.geom.types import WorldConfig
        from curobo.types.math import Pose as CuroboPose
        from curobo.types.robot import JointState
        from curobo.util import logger as curobo_logger
        from curobo.wrap.reacher.motion_gen import (
            MotionGen,
            MotionGenConfig,
            MotionGenPlanConfig,
            PoseCostMetric,
        )

        curobo_logger.setup_logger(level="error", logger_name="'curobo")
        if not torch.cuda.is_available():
            raise RuntimeError("shared CuRobo server requires a CUDA-capable GPU")
        torch.cuda.set_device(0)
        self._torch = torch
        self._curobo_pose_cls = CuroboPose
        self._joint_state_cls = JointState
        self._world_config_cls = WorldConfig
        self._motion_gen_cls = MotionGen
        self._motion_gen_cfg_cls = MotionGenConfig
        self._plan_cfg_cls = MotionGenPlanConfig
        self._pose_cost_metric_cls = PoseCostMetric

    def _register_rpc(self) -> None:
        self._rpc["curobo.ensure_planner"] = self.ensure_planner
        self._rpc["curobo.plan_path"] = self.plan_path
        self._rpc["curobo.plan_batch"] = self.plan_batch
        self._rpc["curobo.stats"] = self.stats
        self._readonly_methods.update(
            {
                "curobo.ensure_planner",
                "curobo.plan_path",
                "curobo.plan_batch",
                "curobo.stats",
            }
        )

    def health(self) -> dict[str, Any]:
        with self._metrics_lock:
            stats = dict(self._metrics)
        return {
            "ok": True,
            "ready": True,
            "cuda_device": self._cuda_device,
            "cached_planners": len(self._planners),
            "stats": stats,
        }

    def stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            return {
                **self._metrics,
                "cached_planners": len(self._planners),
                "cuda_device": self._cuda_device,
            }

    def _build_motion_gen(
        self,
        robot_config: dict[str, Any],
        world_config: dict[str, Any],
        *,
        interpolation_dt: float = 1.0 / 250.0,
        num_trajopt_seeds: int = 1,
        num_graph_seeds: int | None = None,
        warmup_batch: int | None = None,
    ) -> Any:
        if self._planner_factory is not None:
            return self._planner_factory(
                robot_config=robot_config,
                world_config=world_config,
                interpolation_dt=interpolation_dt,
                num_trajopt_seeds=num_trajopt_seeds,
                num_graph_seeds=num_graph_seeds,
                warmup_batch=warmup_batch,
            )
        kwargs: dict[str, Any] = {
            "interpolation_dt": float(interpolation_dt),
            "num_trajopt_seeds": int(num_trajopt_seeds),
            "collision_cache": {"obb": 32, "mesh": 16},
        }
        if num_graph_seeds is not None:
            kwargs["num_graph_seeds"] = int(num_graph_seeds)
        mg_cfg = self._motion_gen_cfg_cls.load_from_robot_config(
            robot_config,
            world_config,
            **kwargs,
        )
        mg = self._motion_gen_cls(mg_cfg)
        if warmup_batch is not None:
            mg.warmup(batch=int(warmup_batch))
        else:
            mg.warmup()
        return mg

    def _get_or_create_entry_locked(
        self,
        *,
        planner_key: str,
        robot_config: dict[str, Any] | None,
        world_config: dict[str, Any],
        world_hash: str,
        interpolation_dt: float = 1.0 / 250.0,
        num_trajopt_seeds: int = 1,
    ) -> _CachedMotionGen:
        entry = self._planners.get(planner_key)
        if entry is not None:
            with self._metrics_lock:
                self._metrics["cache_hits"] += 1
            return entry
        if robot_config is None:
            raise KeyError(
                f"Unknown planner_key={planner_key!r}; resend with robot_config"
            )
        with self._metrics_lock:
            self._metrics["cache_misses"] += 1
        t0 = time.perf_counter()
        mg = self._build_motion_gen(
            robot_config,
            world_config,
            interpolation_dt=interpolation_dt,
            num_trajopt_seeds=num_trajopt_seeds,
        )
        init_dts, init_sw = (
            _capture_motion_gen_reset_state(mg)
            if self._planner_factory is None
            else (None, None)
        )
        logger.info(
            "Warmed shared MotionGen key=%s on cuda_device=%s in %.2fs (cached=%d)",
            planner_key[:12],
            self._cuda_device,
            time.perf_counter() - t0,
            len(self._planners) + 1,
        )
        entry = _CachedMotionGen(
            planner_key=planner_key,
            robot_config=robot_config,
            interpolation_dt=float(interpolation_dt),
            num_trajopt_seeds=int(num_trajopt_seeds),
            motion_gen=mg,
            active_world_hash=world_hash,
            init_solver_dts=init_dts,
            init_smooth_weights=init_sw,
        )
        self._planners[planner_key] = entry
        return entry

    def _sync_world_locked(
        self,
        entry: _CachedMotionGen,
        world_config: dict[str, Any],
        world_hash: str,
        *,
        for_batch: bool = False,
    ) -> None:
        if entry.active_world_hash == world_hash:
            return
        world = (
            self._world_config_cls.from_dict(world_config)
            if self._world_config_cls is not None
            else world_config
        )
        entry.motion_gen.update_world(world)
        if entry.motion_gen_batch is not None:
            entry.motion_gen_batch.update_world(world)
        entry.active_world_hash = world_hash
        with self._metrics_lock:
            self._metrics["world_updates"] += 1

    def ensure_planner(
        self,
        *,
        planner_key: str,
        robot_config: dict[str, Any],
        world_config: dict[str, Any],
        world_hash: str | None = None,
        interpolation_dt: float = 1.0 / 250.0,
        num_trajopt_seeds: int = 1,
    ) -> dict[str, Any]:
        resolved_whash = world_hash or canonical_json_hash(world_config)
        t_wait0 = time.perf_counter()
        with self._lock:
            wait_s = time.perf_counter() - t_wait0
            entry = self._get_or_create_entry_locked(
                planner_key=planner_key,
                robot_config=robot_config,
                world_config=world_config,
                world_hash=resolved_whash,
                interpolation_dt=interpolation_dt,
                num_trajopt_seeds=num_trajopt_seeds,
            )
            with self._metrics_lock:
                self._metrics["lock_wait_seconds"] += wait_s
        return {
            "ok": True,
            "planner_key": entry.planner_key,
            "cached_planners": len(self._planners),
        }

    def plan_path(
        self,
        *,
        planner_key: str,
        world_config: dict[str, Any],
        world_hash: str | None = None,
        active_joints_name: list[str],
        joint_angles: list[float],
        goal_pose_list: list[float],
        constraint_pose: list[float] | None = None,
        robot_config: dict[str, Any] | None = None,
        interpolation_dt: float = 1.0 / 250.0,
        num_trajopt_seeds: int = 1,
    ) -> dict[str, Any]:
        resolved_whash = world_hash or canonical_json_hash(world_config)
        t_wait0 = time.perf_counter()
        with self._lock:
            wait_s = time.perf_counter() - t_wait0
            t_plan0 = time.perf_counter()
            try:
                entry = self._get_or_create_entry_locked(
                    planner_key=planner_key,
                    robot_config=robot_config,
                    world_config=world_config,
                    world_hash=resolved_whash,
                    interpolation_dt=interpolation_dt,
                    num_trajopt_seeds=num_trajopt_seeds,
                )
                self._sync_world_locked(entry, world_config, resolved_whash)

                if self._planner_factory is not None:
                    # Unit-test path using injected fake MotionGen
                    entry.motion_gen.reset(reset_seed=True)
                    result = entry.motion_gen.plan_single(
                        joint_angles, goal_pose_list, constraint_pose
                    )
                else:
                    torch = self._torch
                    goal_pose = self._curobo_pose_cls.from_list(list(goal_pose_list))
                    start_state = self._joint_state_cls.from_position(
                        torch.tensor(joint_angles).cuda().reshape(1, -1),
                        joint_names=active_joints_name,
                    )
                    plan_config = self._plan_cfg_cls(max_attempts=10)
                    if constraint_pose is not None:
                        pose_cost_metric = self._pose_cost_metric_cls(
                            hold_partial_pose=True,
                            hold_vec_weight=entry.motion_gen.tensor_args.to_device(
                                constraint_pose
                            ),
                        )
                        plan_config.pose_cost_metric = pose_cost_metric
                    _reset_motion_gen_stateless(
                        entry.motion_gen,
                        entry.init_solver_dts,
                        entry.init_smooth_weights,
                    )
                    result = entry.motion_gen.plan_single(
                        start_state, goal_pose, plan_config
                    )

                res_result: dict[str, Any] = {}
                if not bool(result.success.item()):
                    res_result["status"] = "Fail"
                else:
                    res_result["status"] = "Success"
                    res_result["position"] = np.array(
                        result.interpolated_plan.position.to("cpu")
                    )
                    res_result["velocity"] = np.array(
                        result.interpolated_plan.velocity.to("cpu")
                    )
                return res_result
            except Exception:
                with self._metrics_lock:
                    self._metrics["errors"] += 1
                raise
            finally:
                plan_s = time.perf_counter() - t_plan0
                with self._metrics_lock:
                    self._metrics["requests"] += 1
                    self._metrics["lock_wait_seconds"] += wait_s
                    self._metrics["plan_seconds"] += plan_s

    def plan_batch(
        self,
        *,
        planner_key: str,
        world_config: dict[str, Any],
        world_hash: str | None = None,
        active_joints_name: list[str],
        joint_angles: list[float],
        goal_poses_list: list[list[float]],
        constraint_pose: list[float] | None = None,
        robot_config: dict[str, Any] | None = None,
        interpolation_dt: float = 1.0 / 250.0,
        num_trajopt_seeds: int = 1,
        warmup_batch: int = 10,
    ) -> dict[str, Any]:
        resolved_whash = world_hash or canonical_json_hash(world_config)
        t_wait0 = time.perf_counter()
        with self._lock:
            wait_s = time.perf_counter() - t_wait0
            t_plan0 = time.perf_counter()
            try:
                entry = self._get_or_create_entry_locked(
                    planner_key=planner_key,
                    robot_config=robot_config,
                    world_config=world_config,
                    world_hash=resolved_whash,
                    interpolation_dt=interpolation_dt,
                    num_trajopt_seeds=num_trajopt_seeds,
                )
                if entry.motion_gen_batch is None:
                    entry.motion_gen_batch = self._build_motion_gen(
                        entry.robot_config,
                        world_config,
                        interpolation_dt=entry.interpolation_dt,
                        num_trajopt_seeds=entry.num_trajopt_seeds,
                        num_graph_seeds=1,
                        warmup_batch=max(int(warmup_batch), len(goal_poses_list)),
                    )
                self._sync_world_locked(
                    entry, world_config, resolved_whash, for_batch=True
                )

                if self._planner_factory is not None:
                    entry.motion_gen.reset(reset_seed=True)
                    result = entry.motion_gen_batch.plan_batch(
                        joint_angles, goal_poses_list, constraint_pose
                    )
                else:
                    torch = self._torch
                    num_poses = len(goal_poses_list)
                    poses_cuda = torch.tensor(
                        goal_poses_list, dtype=torch.float32
                    ).cuda()
                    goal_poses = self._curobo_pose_cls(
                        poses_cuda[:, :3], poses_cuda[:, 3:]
                    )
                    ja_cuda = (
                        torch.tensor(joint_angles, dtype=torch.float32)
                        .cuda()
                        .reshape(1, -1)
                    )
                    ja_cuda = torch.cat([ja_cuda] * num_poses, dim=0)
                    start_states = self._joint_state_cls.from_position(
                        ja_cuda, joint_names=active_joints_name
                    )
                    plan_config = self._plan_cfg_cls(max_attempts=10)
                    if constraint_pose is not None:
                        pose_cost_metric = self._pose_cost_metric_cls(
                            hold_partial_pose=True,
                            hold_vec_weight=entry.motion_gen.tensor_args.to_device(
                                constraint_pose
                            ),
                        )
                        plan_config.pose_cost_metric = pose_cost_metric
                    entry.motion_gen.reset(reset_seed=True)
                    result = entry.motion_gen_batch.plan_batch(
                        start_states, goal_poses, plan_config
                    )

                success_list = [bool(s) for s in result.success.cpu().numpy()]
                status_list = ["Success" if s else "Failure" for s in success_list]
                res_result: dict[str, Any] = {"status": status_list}
                if any(success_list):
                    res_result["position"] = np.array(
                        result.interpolated_plan.position.to("cpu")
                    )
                    res_result["velocity"] = np.array(
                        result.interpolated_plan.velocity.to("cpu")
                    )
                return res_result
            except Exception:
                with self._metrics_lock:
                    self._metrics["errors"] += 1
                raise
            finally:
                plan_s = time.perf_counter() - t_plan0
                with self._metrics_lock:
                    self._metrics["requests"] += 1
                    self._metrics["lock_wait_seconds"] += wait_s
                    self._metrics["plan_seconds"] += plan_s


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RPent per-GPU shared CuRobo motion planning server"
    )
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28530)
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU index exposed via CUDA_VISIBLE_DEVICES before importing torch.",
    )
    parser.add_argument(
        "--assets-path",
        default=None,
        help="Optional RoboTwin assets root (exported to ROBOTWIN_ASSETS_PATH).",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="Watch stdin pipe and exit when parent dies.",
    )
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.cuda_device is not None:
        target = str(args.cuda_device)
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if prev is not None and prev != target:
            logging.warning(
                "CUDA_VISIBLE_DEVICES=%s is already set; overriding with --cuda-device=%s",
                prev,
                args.cuda_device,
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = target
    if args.assets_path:
        os.environ["ROBOTWIN_ASSETS_PATH"] = str(args.assets_path)
        os.environ["ROBOTWIN_ASSETS_ROOT"] = str(args.assets_path)
    facade = CuroboFacade(cuda_device=args.cuda_device)
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
