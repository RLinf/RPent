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

"""Async warm GPU worker pool manager with Layer 1 NVML VRAM admission & OOM self-healing."""

from __future__ import annotations

import asyncio
import math
import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from robots.rl.envs.registry import DEFAULT_VRAM_POLICY_GB, get_env_spec
from robots.rl.pool.isaac_pear import (
    APPS_PER_MPS_DAEMON,
    MPSDaemon,
    build_no_inotify,
    ensure_isaac_cache_template,
    find_nvidia_vulkan_icd,
    find_venv_nvrtc,
    prepare_isaac_worker_cache,
    query_gpu_uuids,
    resolve_isaac_cache_root,
    venv_has_isaaclab,
    venv_has_isaacsim,
)
from robots.rl.pool.vram import (
    SimPoolCapacityError,
    _GpuVramMonitor,
    _PendingVramTracker,
    _VramReservation,
    is_oom_or_crash_error,
)
from robots.rl.pool.worker import (
    DEFAULT_PORT_BASE,
    DEFAULT_PORT_STRIDE,
    DEFAULT_REWARD_TIMEOUT_S,
    WorkerInfrastructureError,
    _async_recv,
    _async_send,
    require_reward_endpoint,
)
from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")

# Kept as module alias for backwards compatibility with callers/tests.
_DEFAULT_VRAM_POLICY_GB = DEFAULT_VRAM_POLICY_GB


def _is_transport_disconnect(exc: BaseException) -> bool:
    """Return True for socket/pipe disconnect errors, never for Python 3.11+ TimeoutError (OSError subclass)."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    return isinstance(exc, (ConnectionError, EOFError, OSError))


@dataclass(eq=False)
class _WorkerHandle:
    worker_id: int
    gpu: int | None
    proc: subprocess.Popen | None = None
    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    episodes: int = 0
    busy: bool = False
    alive: bool = True
    replaced: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    scratch_dir: Path | None = None
    isaac_cache_dir: Path | None = None
    retained_case: str | None = None
    active_case: str | None = None
    slot: int | None = None
    _cleanup_task: asyncio.Task[None] | None = None
    slots_capacity: int = 1
    active_sessions: set[str] = field(default_factory=set)
    pending_opens: int = 0
    pending_closes: int = 0
    needs_recycle: bool = False
    active_task_key: str | None = None
    last_task_key: str | None = None

    @property
    def busy_slots(self) -> int:
        return len(self.active_sessions) + self.pending_opens + self.pending_closes

    def free_slots(self) -> int:
        return max(0, self.slots_capacity - self.busy_slots)

    async def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            if not self.alive:
                raise EOFError(f"Worker {self.worker_id} is offline")
            self.busy = True
            try:
                await _async_send(self.writer, payload)
                reply = await _async_recv(self.reader)
            except BaseException as exc:
                if _is_transport_disconnect(exc) or self.proc.poll() is not None:
                    self.alive = False
                raise
            finally:
                self.busy = False
        if not reply.get("ok"):
            if reply.get("infrastructure_error") is not None:
                raise WorkerInfrastructureError(reply["infrastructure_error"])
            raise RuntimeError(reply.get("error", "worker error"))
        return reply["result"]


def _task_affinity_key(environment: str, task: dict[str, Any] | None) -> str | None:
    if not isinstance(task, dict):
        return None
    if environment == "libero":
        suite = task.get("suite")
        tid = task.get("task")
        ltype = task.get("libero_type")
        if suite is not None and tid is not None:
            return f"libero:{ltype or 'default'}:{suite}:{tid}"
    if environment == "robolab":
        tname = task.get("task_name") or task.get("task")
        shoulder = str(task.get("shoulder_camera") or "")
        rand_shoulder = bool(task.get("randomize_shoulder_camera")) or (
            os.environ.get("RPENT_ROBOLAB_RANDOMIZE_SHOULDER", "").strip().lower()
            in {"1", "true", "yes"}
        )
        if tname:
            if shoulder == "random" or (not shoulder and rand_shoulder):
                import hashlib

                seed = int(task.get("seed", 0))
                digest = hashlib.sha256(f"{tname}:{seed}".encode()).digest()
                shoulder = (
                    "over_shoulder_right_camera"
                    if (digest[0] & 1)
                    else "over_shoulder_left_camera"
                )
            return f"robolab:{tname}:{shoulder}"
    if environment == "robodojo":
        tname = task.get("task_name") or task.get("task")
        if tname:
            env_cfg_type = task.get("env_cfg_type", "arx_x5")
            layout = task.get("layout", 0)
            seed = task.get("seed", 0)
            rand = bool(task.get("random", False))
            return f"robodojo:{tname}:{env_cfg_type}:{layout}:{seed}:{int(rand)}"
    if environment == "robotwin":
        tname = task.get("task_name") or task.get("task")
        tcfg = task.get("task_config", "demo_randomized")
        if tname:
            return f"robotwin:{tname}:{tcfg}"
    if environment == "robouniverse":
        case = task.get("case") or task.get("task_name") or task.get("task")
        if case:
            return f"robouniverse:{case}"
    tname = task.get("task_name") or task.get("task")
    if tname:
        return f"{environment}:{tname}"
    return None


def _robolab_case_key(task: dict[str, Any] | None) -> str | None:
    """Resolve the active ``robolab:<task>:<shoulder>`` stage identity for warm reuse."""
    if not isinstance(task, dict):
        return None
    tname = task.get("task_name") or task.get("task")
    if not tname:
        return None
    from robots.robolab.episode_server import resolve_robolab_shoulder_camera

    resolved = resolve_robolab_shoulder_camera(
        str(tname),
        int(task.get("seed", 0)),
        shoulder_camera=task.get("shoulder_camera"),
        randomize_shoulder_camera=bool(task.get("randomize_shoulder_camera", False)),
    )
    return f"robolab:{tname}:{resolved}"


class SimPoolManager:
    """Manages N persistent warm GPU workers and active RL episode sessions."""

    def __init__(
        self,
        *,
        environment: str,
        gpus: list[int],
        num_workers: int,
        sim_python: str,
        sam3_endpoint: str | None,
        sam3_timeout_s: float = 120.0,
        curobo_endpoints: str | dict[int, str] | None = None,
        assets_path: str | None = None,
        libero_type: str | None = None,
        max_episodes_per_worker: int = 30,
        sleepable: bool = False,
        max_concurrent_spawns: int = 16,
        max_concurrent_opens: int | None = None,
        max_workers_per_case: int | None = None,
        log_dir: Path | None = None,
        min_free_vram_gb: float | None = None,
        open_est_vram_gb: float | None = None,
        open_vram_wait_timeout_s: float = 15.0,
        open_oom_retries: int = 3,
        open_oom_backoff_s: float = 3.0,
        vram_cache_ttl_s: float = 1.0,
        vram_provider: Callable[[], dict[int, float]] | None = None,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
        multi_slot_close_timeout_s: float = 600.0,
        open_rpc_timeout_s: float | None = None,
        execute_rpc_timeout_s: float | None = None,
        port_base: int = DEFAULT_PORT_BASE,
        port_stride: int = DEFAULT_PORT_STRIDE,
        reward_endpoint: str | None = None,
        reward_timeout_s: float = DEFAULT_REWARD_TIMEOUT_S,
    ) -> None:
        self.environment = environment
        self._spec = get_env_spec(environment)
        self.gpus = gpus
        self.num_workers = num_workers
        self.sim_python = sim_python
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.curobo_default_endpoint: str | None = None
        self.curobo_endpoints_by_gpu: dict[int, str] = {}
        if isinstance(curobo_endpoints, dict):
            for k, v in curobo_endpoints.items():
                if v:
                    self.curobo_endpoints_by_gpu[int(k)] = str(v).strip()
        elif isinstance(curobo_endpoints, str) and curobo_endpoints.strip():
            raw = curobo_endpoints.strip()
            if "=" in raw:
                for entry in raw.split(","):
                    entry = entry.strip()
                    if not entry:
                        continue
                    gk, gv = entry.split("=", 1)
                    self.curobo_endpoints_by_gpu[int(gk.strip())] = gv.strip()
            else:
                self.curobo_default_endpoint = raw
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.max_episodes_per_worker = max_episodes_per_worker
        self.sleepable = sleepable
        self.max_concurrent_spawns = max_concurrent_spawns
        if max_concurrent_opens is None:
            env_max_opens = os.environ.get("RPENT_MAX_CONCURRENT_OPENS")
            max_concurrent_opens = (
                int(env_max_opens) if env_max_opens not in (None, "") else None
            )
        self.max_concurrent_opens = max_concurrent_opens
        if max_workers_per_case is None:
            env_max_case = os.environ.get("RPENT_MAX_WORKERS_PER_CASE")
            if env_max_case not in (None, ""):
                max_workers_per_case = int(env_max_case)
            elif self.environment == "robouniverse":
                max_workers_per_case = 2
            elif self.environment == "robolab" and int(slots_per_worker) <= 1:
                max_workers_per_case = 4
            else:
                max_workers_per_case = 0
        self.max_workers_per_case = max(0, int(max_workers_per_case))
        self.log_dir = log_dir
        resolved_quality = (
            (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
            .strip()
            .lower()
        )
        if resolved_quality not in ("high", "fast"):
            raise ValueError(
                f"Invalid render_quality={resolved_quality!r}; expected 'high' or 'fast'"
            )
        self.render_quality = resolved_quality
        self.slots_per_worker = max(1, int(slots_per_worker))
        self.multi_slot_close_timeout_s = max(0.01, float(multi_slot_close_timeout_s))
        if open_rpc_timeout_s is None:
            env_open_rpc = os.environ.get("RPENT_OPEN_RPC_TIMEOUT_S")
            open_rpc_timeout_s = (
                float(env_open_rpc) if env_open_rpc not in (None, "") else 600.0
            )
        if execute_rpc_timeout_s is None:
            env_exec_rpc = os.environ.get("RPENT_EXECUTE_RPC_TIMEOUT_S")
            execute_rpc_timeout_s = (
                float(env_exec_rpc) if env_exec_rpc not in (None, "") else 300.0
            )
        self.open_rpc_timeout_s = max(0.0, float(open_rpc_timeout_s))
        self.execute_rpc_timeout_s = max(0.0, float(execute_rpc_timeout_s))
        self.port_base = port_base
        self.port_stride = port_stride
        self.reward_endpoint = reward_endpoint
        self.reward_timeout_s = reward_timeout_s
        if self.environment == "robopaint":
            if self.slots_per_worker > 1:
                raise ValueError("RoboPaint requires slots_per_worker == 1")
            if not (
                1024 <= port_base
                and port_stride > 0
                and port_base + num_workers * port_stride <= 65536
            ):
                raise ValueError(
                    "RoboPaint port_base, port_stride and workers must define valid, disjoint port ranges"
                )
            if not (math.isfinite(reward_timeout_s) and reward_timeout_s > 0):
                raise ValueError(
                    "RoboPaint reward_timeout_s must be positive and finite"
                )

        default_min_gb, default_est_gb = self._spec.default_vram_policy_gb
        if min_free_vram_gb is None:
            env_min = os.environ.get("RPENT_MIN_FREE_VRAM_GB")
            min_free_vram_gb = (
                float(env_min) if env_min not in (None, "") else default_min_gb
            )
        if open_est_vram_gb is None:
            env_est = os.environ.get("RPENT_OPEN_EST_VRAM_GB")
            open_est_vram_gb = (
                float(env_est) if env_est not in (None, "") else default_est_gb
            )
        self.min_free_vram_mb = max(0.0, float(min_free_vram_gb)) * 1024.0
        self.open_est_vram_mb = max(0.0, float(open_est_vram_gb)) * 1024.0
        self.open_vram_wait_timeout_s = max(0.0, float(open_vram_wait_timeout_s))
        self.open_oom_retries = max(0, int(open_oom_retries))
        self.open_oom_backoff_s = max(0.0, float(open_oom_backoff_s))
        self._vram_monitor = _GpuVramMonitor(
            cache_ttl_s=vram_cache_ttl_s, provider=vram_provider
        )
        self._pending_vram = _PendingVramTracker()
        self._oom_retries = 0
        self._oom_failures = 0
        self._vram_waits = 0

        self._sock_dir = Path(tempfile.mkdtemp(prefix=f"rpent-{environment}-pool-"))
        self._sock_path = self._sock_dir / "pool.sock"
        self._server: asyncio.AbstractServer | None = None
        self._ready_waiters: dict[
            int, asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]]
        ] = {}
        self._idle: asyncio.Queue[_WorkerHandle] = asyncio.Queue()
        self._cohort_workers: set[_WorkerHandle] = set()
        self._slot_notify = asyncio.Event()
        self._active_case_workers: dict[str, set[_WorkerHandle]] = {}
        self._case_waiters: dict[str, int] = {}
        self._case_notify: dict[str, asyncio.Event] = {}
        self._sessions: dict[str, _WorkerHandle] = {}
        self._session_cohorts: dict[str, str | None] = {}
        self._session_record_artifacts: dict[str, bool] = {}
        self._workers: set[_WorkerHandle] = set()
        self._bg_close_tasks: set[asyncio.Task[Any]] = set()
        self._free_slots = set(range(num_workers))
        self._quarantined_workers: set[int] = set()
        self._pending_cleanups: set[asyncio.Task[None]] = set()
        self._pending_spawns: set[asyncio.Task[_WorkerHandle]] = set()
        self._cleanup_sem = asyncio.Semaphore(16)
        self._next_worker_id = 0
        self._shutting_down = False
        self._sleeping = False
        self._sleep_generation = 0
        self._lifecycle_lock = asyncio.Lock()
        self._mps_daemons: dict[tuple[int, int], MPSDaemon] = {}
        self._gpu_spawn_seq: dict[int, int] = {}
        self._no_inotify_so: Path | None = None
        self._isaac_template_dir: Path | None = None
        self._isaac_workers_dir: Path = (
            resolve_isaac_cache_root() / "workers" / self._sock_dir.name
        )
        self._spawn_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrent_spawns)
            if max_concurrent_spawns > 0
            else None
        )
        per_gpu_spawn_cap = int(
            os.environ.get(
                "RPENT_MAX_CONCURRENT_SPAWNS_PER_GPU",
                "1"
                if self.environment in {"robolab", "robodojo", "robouniverse"}
                else "0",
            )
        )
        self._per_gpu_spawn_cap = max(0, per_gpu_spawn_cap)
        self._gpu_spawn_sems: dict[int, asyncio.Semaphore] = (
            {int(g): asyncio.Semaphore(self._per_gpu_spawn_cap) for g in set(self.gpus)}
            if self._per_gpu_spawn_cap > 0 and self.gpus
            else {}
        )
        self._quarantined_gpus: set[int] = set()
        self._gpu_consec_spawn_fails: dict[int, int] = {}
        self._inflight_spawns_by_gpu: dict[int, int] = {}
        self._open_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(self.max_concurrent_opens)
            if self.max_concurrent_opens is not None and self.max_concurrent_opens > 0
            else None
        )

    def _effective_isaac_python(self) -> str:
        if self.environment == "robouniverse":
            return os.environ.get("ROBOUNIVERSE_SIM_PYTHON") or self.sim_python
        return self.sim_python

    def _uses_isaac_mps(self) -> bool:
        return (
            self.environment in {"robolab", "robodojo", "robouniverse"}
            and bool(self.gpus)
            and os.environ.get("RPENT_DISABLE_ISAAC_MPS", "").strip().lower()
            not in {"1", "true", "yes"}
        )

    def _uses_isaac_cache_template(self) -> bool:
        isaac_py = self._effective_isaac_python()
        return (
            self.environment in {"robolab", "robodojo", "robouniverse"}
            and bool(self.gpus)
            and shutil.which("nvidia-smi") is not None
            and (venv_has_isaaclab(isaac_py) or venv_has_isaacsim(isaac_py))
            and os.environ.get("RPENT_DISABLE_ISAAC_CACHE_TEMPLATE", "").strip().lower()
            not in {"1", "true", "yes"}
        )

    async def _ensure_isaac_host_resources(self) -> None:
        if self.environment not in {"robolab", "robodojo", "robouniverse"}:
            return
        if self._no_inotify_so is None:
            self._no_inotify_so = await asyncio.to_thread(
                build_no_inotify, self._sock_dir / "libno_inotify.so"
            )
        if self._isaac_template_dir is None and self._uses_isaac_cache_template():
            last_tmpl_exc: Exception | None = None
            cand_gpus = list(dict.fromkeys(self.gpus))
            for idx, tmpl_gpu in enumerate(cand_gpus):
                try:
                    self._isaac_template_dir = await asyncio.to_thread(
                        ensure_isaac_cache_template,
                        environment=self.environment,
                        sim_python=self._effective_isaac_python(),
                        gpu=tmpl_gpu,
                        assets_path=self.assets_path,
                        no_inotify_so=self._no_inotify_so,
                        log_dir=self.log_dir,
                    )
                    break
                except Exception as exc:
                    last_tmpl_exc = exc
                    if idx + 1 < len(cand_gpus):
                        self._quarantined_gpus.add(tmpl_gpu)
                        logger.warning(
                            "SimPoolManager(%s) cache template warmup failed on GPU %d (%s); "
                            "quarantining GPU %d and retrying on GPU %d",
                            self.environment,
                            tmpl_gpu,
                            exc,
                            tmpl_gpu,
                            cand_gpus[idx + 1],
                        )
                    else:
                        raise last_tmpl_exc
        if not self._uses_isaac_mps() or self._mps_daemons:
            return
        uuids = await asyncio.to_thread(query_gpu_uuids)
        if not uuids:
            return
        unique_gpus = list(dict.fromkeys(self.gpus))
        eff_gpu_count = max(1, len(unique_gpus) - 1) if len(unique_gpus) > 1 else 1
        per_gpu = max(1, math.ceil(self.num_workers / eff_gpu_count))
        shards_per_gpu = max(1, math.ceil(per_gpu / APPS_PER_MPS_DAEMON))
        log_root = self.log_dir if self.log_dir is not None else self._sock_dir
        daemons_to_start: list[tuple[tuple[int, int], MPSDaemon]] = []
        for gpu in unique_gpus:
            gpu_uuid = uuids.get(gpu)
            if not gpu_uuid:
                continue
            for shard in range(shards_per_gpu):
                daemon = MPSDaemon(
                    gpu=gpu,
                    gpu_uuid=gpu_uuid,
                    pipe_dir=self._sock_dir / "mps" / f"gpu{gpu}_{shard}",
                    log_path=log_root / f"{self.environment}_mps_gpu{gpu}_{shard}.log",
                )
                daemons_to_start.append(((gpu, shard), daemon))
        if daemons_to_start:
            try:
                await asyncio.gather(*(d.start() for _, d in daemons_to_start))
            except BaseException:
                for _, d in daemons_to_start:
                    d.stop()
                raise
            for key, d in daemons_to_start:
                self._mps_daemons[key] = d
            logger.info(
                "SimPoolManager(%s) started %d CUDA MPS daemon(s) on GPUs %s",
                self.environment,
                len(self._mps_daemons),
                unique_gpus,
            )

    async def _stop_isaac_mps_daemons(self) -> None:
        if not self._mps_daemons:
            return
        daemons = list(self._mps_daemons.values())
        self._mps_daemons.clear()
        self._gpu_spawn_seq.clear()
        await asyncio.to_thread(lambda: [d.stop() for d in daemons])

    @property
    def _pending_open_vram_mb(self) -> dict[int, float]:
        return self._pending_vram.snapshot_mb()

    async def start(self) -> None:
        if self.environment == "robopaint":
            self.reward_endpoint = require_reward_endpoint(self.reward_endpoint)
        await self._ensure_isaac_host_resources()
        if self._sock_path.exists():
            self._sock_path.unlink()
        self._server = await asyncio.start_unix_server(
            self._on_worker_connect, path=str(self._sock_path)
        )
        await asyncio.gather(
            *(
                self._spawn_worker(self.gpus[i % len(self.gpus)] if self.gpus else None)
                for i in range(self.num_workers)
            )
        )
        logger.info(
            "SimPoolManager(%s) ready: %d warm workers on GPUs %s",
            self.environment,
            len(self._workers),
            self.gpus,
        )

    async def _on_worker_connect(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            ready = await asyncio.wait_for(_async_recv(reader), timeout=180.0)
        except Exception:
            writer.close()
            return
        wid = ready.get("worker_id") if ready.get("ready") else None
        waiter = self._ready_waiters.pop(wid, None)
        if waiter is None or waiter.done():
            writer.close()
            return
        waiter.set_result((reader, writer))

    async def _spawn_worker(
        self,
        gpu: int | None,
        *,
        max_attempts: int = 3,
        enqueue_idle: bool = True,
    ) -> _WorkerHandle:
        task = asyncio.create_task(
            self._spawn_with_retries(gpu, max_attempts, enqueue_idle=enqueue_idle)
        )
        self._pending_spawns.add(task)
        task.add_done_callback(self._pending_spawns.discard)
        return await task

    def _select_healthy_gpu(self, preferred_gpu: int | None) -> int | None:
        if preferred_gpu is None or not self.gpus:
            return preferred_gpu
        if preferred_gpu not in self._quarantined_gpus:
            return preferred_gpu
        healthy = [
            g for g in dict.fromkeys(self.gpus) if g not in self._quarantined_gpus
        ]
        if not healthy:
            return preferred_gpu
        active_counts: dict[int, int] = dict.fromkeys(healthy, 0)
        for w in self._workers:
            if w.gpu in active_counts:
                active_counts[w.gpu] += 1
        for g in healthy:
            active_counts[g] += self._inflight_spawns_by_gpu.get(g, 0)
        return min(healthy, key=lambda g: active_counts[g])

    async def _spawn_with_retries(
        self,
        gpu: int | None,
        max_attempts: int,
        *,
        enqueue_idle: bool = True,
    ) -> _WorkerHandle:
        last_exc: Exception | None = None
        attempt = 0
        failover_bonus = 0
        while attempt < max_attempts + failover_bonus:
            attempt += 1
            target_gpu = self._select_healthy_gpu(gpu)
            gpu_sem = (
                self._gpu_spawn_sems.get(target_gpu) if target_gpu is not None else None
            )
            if target_gpu is not None:
                self._inflight_spawns_by_gpu[target_gpu] = (
                    self._inflight_spawns_by_gpu.get(target_gpu, 0) + 1
                )
            try:
                async with AsyncExitStack() as stack:
                    if gpu_sem is not None:
                        await stack.enter_async_context(gpu_sem)
                    if self._spawn_sem is not None:
                        await stack.enter_async_context(self._spawn_sem)
                    # Re-check after waiting on gpu_sem in case a sibling coroutine just quarantined target_gpu
                    if target_gpu is not None and target_gpu in self._quarantined_gpus:
                        new_gpu = self._select_healthy_gpu(target_gpu)
                        if new_gpu != target_gpu:
                            failover_bonus = min(failover_bonus + 1, 3)
                            continue
                    handle = await self._spawn_worker_impl(
                        target_gpu, enqueue_idle=enqueue_idle
                    )
                    if target_gpu is not None:
                        self._gpu_consec_spawn_fails[target_gpu] = 0
                    return handle
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if self._shutting_down or self._sleeping:
                    raise
                if target_gpu is not None:
                    fails = self._gpu_consec_spawn_fails.get(target_gpu, 0) + 1
                    self._gpu_consec_spawn_fails[target_gpu] = fails
                    other_healthy = [
                        g
                        for g in dict.fromkeys(self.gpus)
                        if g != target_gpu and g not in self._quarantined_gpus
                    ]
                    if (
                        target_gpu not in self._quarantined_gpus
                        and fails >= 2
                        and other_healthy
                    ):
                        self._quarantined_gpus.add(target_gpu)
                        failover_bonus = max(failover_bonus, attempt)
                        logger.warning(
                            "SimPoolManager(%s) quarantining unhealthy GPU %d after %d consecutive "
                            "spawn failures (%s); failing over onto healthy GPUs %s",
                            self.environment,
                            target_gpu,
                            fails,
                            exc,
                            other_healthy,
                        )
                if attempt >= max_attempts + failover_bonus:
                    raise
                logger.warning(
                    "SimPoolManager(%s) worker spawn on GPU %s failed (attempt %d/%d): %s; retrying",
                    self.environment,
                    target_gpu,
                    attempt,
                    max_attempts + failover_bonus,
                    exc,
                )
                await self._sleep_cancellable(1.0)
            finally:
                if target_gpu is not None:
                    self._inflight_spawns_by_gpu[target_gpu] = max(
                        0, self._inflight_spawns_by_gpu.get(target_gpu, 1) - 1
                    )
        assert last_exc is not None
        raise last_exc

    async def _spawn_worker_impl(
        self, gpu: int | None, *, enqueue_idle: bool = True
    ) -> _WorkerHandle:
        if self._sleeping or self._shutting_down:
            raise asyncio.CancelledError(
                "SimPoolManager entered sleep/shutdown during spawn"
            )
        wid = self._next_worker_id
        self._next_worker_id += 1
        scratch_dir = (
            self._sock_dir / f"worker-{wid}"
            if self._spec.backend_cls.needs_scratch_dir
            else None
        )
        slot = None
        if self.environment == "robopaint":
            if not self._free_slots:
                raise RuntimeError("No verified free RoboPaint worker slot")
            slot = min(self._free_slots)
            self._free_slots.remove(slot)
        handle = _WorkerHandle(
            wid,
            gpu,
            scratch_dir=scratch_dir,
            slot=slot,
            slots_capacity=self.slots_per_worker,
        )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = (
            loop.create_future()
        )
        self._ready_waiters[wid] = waiter

        cmd = [
            self.sim_python,
            "-m",
            "robots.rl.pool.worker",
            "--env",
            self.environment,
            "--socket",
            str(self._sock_path),
            "--worker-id",
            str(wid),
            "--sam3-timeout-s",
            str(self.sam3_timeout_s),
            "--render-quality",
            self.render_quality,
            "--slots-per-worker",
            str(self.slots_per_worker),
        ]
        if gpu is not None:
            cmd.extend(["--gpu", str(gpu)])
        if self.sam3_endpoint:
            cmd.extend(["--sam3-endpoint", self.sam3_endpoint])
        curobo_url = (
            self.curobo_endpoints_by_gpu.get(gpu) if gpu is not None else None
        ) or self.curobo_default_endpoint
        if curobo_url:
            cmd.extend(["--curobo-endpoint", curobo_url])
        if self.assets_path:
            cmd.extend(["--assets-path", self.assets_path])
        if self.libero_type:
            cmd.extend(["--libero-type", self.libero_type])
        if slot is not None:
            cmd.extend(
                [
                    "--port-base",
                    str(self.port_base),
                    "--port-slot",
                    str(slot),
                    "--port-stride",
                    str(self.port_stride),
                    "--reward-timeout-s",
                    str(self.reward_timeout_s),
                ]
            )
            if self.reward_endpoint:
                cmd.extend(["--reward-endpoint", self.reward_endpoint])

        env = os.environ.copy()
        env.setdefault("MALLOC_ARENA_MAX", "2")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env["RPENT_RENDER_QUALITY"] = self.render_quality
        if curobo_url:
            env["RPENT_CUROBO_ENDPOINT"] = curobo_url
        if self.environment in {"robolab", "robodojo", "robouniverse"}:
            env.pop("OV_CACHE_DIR", None)
            env.pop("DISPLAY", None)
            env["OMP_NUM_THREADS"] = "4"
            vk_icd = find_nvidia_vulkan_icd()
            if vk_icd:
                env["VK_ICD_FILENAMES"] = vk_icd
            isaac_cache_dir = self._isaac_workers_dir / f"worker-{wid}"
            handle.isaac_cache_dir = isaac_cache_dir
            if self._isaac_template_dir is not None:
                cache_env = await asyncio.to_thread(
                    prepare_isaac_worker_cache,
                    self._isaac_template_dir,
                    isaac_cache_dir,
                )
                env.update(cache_env)
            else:
                xdg_rt = Path("/tmp/xdg-runtime")
                try:
                    xdg_rt.mkdir(mode=0o700, parents=True, exist_ok=True)
                    env.setdefault("XDG_RUNTIME_DIR", str(xdg_rt))
                except OSError:
                    pass
            if gpu is not None and self._mps_daemons:
                shards = [s for (g, s) in sorted(self._mps_daemons) if g == gpu]
                if shards:
                    seq = self._gpu_spawn_seq.get(gpu, 0)
                    self._gpu_spawn_seq[gpu] = seq + 1
                    shard = shards[(seq // APPS_PER_MPS_DAEMON) % len(shards)]
                    self._mps_daemons[(gpu, shard)].apply_worker_env(env)
            preloads: list[str] = []
            nvrtc = find_venv_nvrtc(self._effective_isaac_python())
            if nvrtc:
                preloads.append(nvrtc)
            if self._no_inotify_so is not None and self._no_inotify_so.is_file():
                preloads.append(str(self._no_inotify_so))
            if preloads:
                prev_preload = env.get("LD_PRELOAD", "").strip()
                if prev_preload:
                    preloads.append(prev_preload)
                env["LD_PRELOAD"] = ":".join(preloads)

        try:
            if scratch_dir is not None:
                scratch_dir.mkdir(mode=0o700)
            if self.log_dir is None:
                handle.proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            else:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with (self.log_dir / f"{self.environment}_worker_{wid}.log").open(
                    "ab"
                ) as log_fh:
                    handle.proc = subprocess.Popen(
                        cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
            ready_timeout_s = float(
                os.environ.get("RPENT_WORKER_READY_TIMEOUT_S", "600.0")
            )
            deadline = loop.time() + ready_timeout_s
            while not waiter.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError(
                        f"{self.environment} worker {wid} on GPU {gpu} timed out waiting for ready"
                    )
                rc = handle.proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        f"{self.environment} worker {wid} on GPU {gpu} exited early with code {rc}"
                    )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(waiter), timeout=min(0.5, remaining)
                    )
                except asyncio.TimeoutError:
                    continue
            handle.reader, handle.writer = waiter.result()
            if self._sleeping or self._shutting_down:
                raise asyncio.CancelledError(
                    "SimPoolManager entered sleep/shutdown during spawn"
                )
        except BaseException:
            self._ready_waiters.pop(wid, None)
            if waiter.done() and not waiter.cancelled():
                handle.reader, handle.writer = waiter.result()
            await asyncio.shield(self._retire_worker(handle))
            raise
        self._workers.add(handle)
        if enqueue_idle:
            self._idle.put_nowait(handle)
            self._slot_notify.set()
        return handle

    def _notify_case(self, case: str | None) -> None:
        if not case:
            return
        ev = self._case_notify.get(case)
        if ev is not None:
            ev.set()

    def _active_case_count(self, case: str | None) -> int:
        if not case:
            return 0
        holders = self._active_case_workers.get(case)
        if not holders:
            return 0
        stale = [
            w
            for w in holders
            if w.replaced
            or not w.alive
            or (w.proc is not None and w.proc.poll() is not None)
        ]
        for w in stale:
            holders.discard(w)
            if getattr(w, "active_case", None) == case:
                w.active_case = None
        if not holders:
            self._active_case_workers.pop(case, None)
            return 0
        return len(holders)

    def _claim_worker_case(self, worker: _WorkerHandle, case: str | None) -> None:
        self._release_worker_case(worker, notify=False)
        if not case:
            return
        worker.active_case = case
        self._active_case_workers.setdefault(case, set()).add(worker)

    def _release_worker_case(
        self, worker: _WorkerHandle, *, notify: bool = True
    ) -> str | None:
        prev = getattr(worker, "active_case", None)
        worker.active_case = None
        if prev:
            holders = self._active_case_workers.get(prev)
            if holders is not None:
                holders.discard(worker)
                if not holders:
                    self._active_case_workers.pop(prev, None)
            if notify:
                self._notify_case(prev)
        if notify and getattr(worker, "retained_case", None):
            self._notify_case(worker.retained_case)
        return prev

    def _retire_worker(self, handle: _WorkerHandle) -> asyncio.Task[None]:
        if handle._cleanup_task is not None:
            return handle._cleanup_task
        handle.replaced = True
        handle.alive = False
        self._workers.discard(handle)
        self._cohort_workers.discard(handle)
        for orphan_sid in handle.active_sessions:
            self._sessions.pop(orphan_sid, None)
            self._session_cohorts.pop(orphan_sid, None)
            self._session_record_artifacts.pop(orphan_sid, None)
        handle.active_sessions.clear()
        handle.pending_opens = 0
        handle.pending_closes = 0
        self._release_worker_case(handle, notify=True)
        self._slot_notify.set()
        if handle.writer is not None:
            try:
                handle.writer.close()
            except OSError as exc:
                logger.warning(
                    "Failed to close %s worker %d stream: %s",
                    self.environment,
                    handle.worker_id,
                    exc,
                )
        task = asyncio.create_task(self._finish_cleanup(handle))
        handle._cleanup_task = task
        self._pending_cleanups.add(task)
        task.add_done_callback(self._pending_cleanups.discard)
        return task

    def _cleanup_worker_process(self, handle: _WorkerHandle) -> None:
        if handle.proc is not None and handle.proc.poll() is None:
            pid = getattr(handle.proc, "pid", None)
            wait_fn = getattr(handle.proc, "wait", None)
            # Send SIGTERM first so IsaacSim/Carbonite can release POSIX named
            # semaphores (/dev/shm/sem.carbonite-sharedmemory) before SIGKILL.
            try:
                if isinstance(pid, int) and pid > 0 and os.name == "posix":
                    try:
                        os.killpg(pid, signal.SIGTERM)
                    except OSError:
                        handle.proc.terminate()
                else:
                    handle.proc.terminate()
            except ProcessLookupError:
                pass
            reaped_on_term = False
            if callable(wait_fn):
                try:
                    wait_fn(timeout=3.0)
                    reaped_on_term = True
                except Exception:
                    reaped_on_term = False
            if not reaped_on_term and handle.proc.poll() is None:
                try:
                    if isinstance(pid, int) and pid > 0 and os.name == "posix":
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except OSError:
                            handle.proc.kill()
                    else:
                        handle.proc.kill()
                except ProcessLookupError:
                    pass
                if callable(wait_fn):
                    try:
                        wait_fn(timeout=15)
                    except Exception:
                        pass
        if handle.slot is not None:
            from robots.rl.envs.robopaint import cleanup_killed_worker

            assert handle.scratch_dir is not None
            cleanup_killed_worker(
                handle.scratch_dir,
                port_base=self.port_base,
                port_slot=handle.slot,
                port_stride=self.port_stride,
            )
        elif handle.scratch_dir is not None and handle.scratch_dir.exists():
            shutil.rmtree(handle.scratch_dir)
        if handle.isaac_cache_dir is not None and handle.isaac_cache_dir.exists():
            shutil.rmtree(handle.isaac_cache_dir, ignore_errors=True)

    async def _finish_cleanup(self, handle: _WorkerHandle) -> None:
        try:
            async with self._cleanup_sem:
                await asyncio.to_thread(self._cleanup_worker_process, handle)
        except Exception:
            self._quarantined_workers.add(handle.worker_id)
            logger.exception(
                "Failed to verify %s worker %d cleanup (slot %s)",
                self.environment,
                handle.worker_id,
                handle.slot,
            )
        else:
            if handle.slot is not None:
                self._free_slots.add(handle.slot)

    async def _replace_worker(self, handle: _WorkerHandle) -> None:
        first = handle._cleanup_task is None
        generation = self._sleep_generation
        await asyncio.shield(self._retire_worker(handle))
        if (
            first
            and handle.worker_id not in self._quarantined_workers
            and generation == self._sleep_generation
            and not self._shutting_down
            and not self._sleeping
        ):
            try:
                await self._spawn_worker(handle.gpu)
            except Exception:
                logger.exception(
                    "Failed to respawn %s worker on GPU %s",
                    self.environment,
                    handle.gpu,
                )

    async def _sleep_cancellable(self, delay_s: float, is_disconnected=None) -> None:
        if delay_s <= 0:
            return
        deadline = time.monotonic() + delay_s
        while True:
            if self._sleeping or self._shutting_down:
                raise asyncio.CancelledError("SimPoolManager entered sleep/shutdown")
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError("Client disconnected during retry backoff")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.25, remaining))

    def _effective_task_slot_cap(self, task: dict[str, Any] | None) -> int:
        cap = self.slots_per_worker
        if (
            cap > 1
            and self.environment == "robodojo"
            and isinstance(task, dict)
            and str(task.get("task_name") or task.get("task") or "").endswith("_random")
        ):
            cap = min(cap, 5)
        return cap

    def _find_matching_cohort_worker(
        self, task_key: str | None, avoid: set[int]
    ) -> _WorkerHandle | None:
        if self.slots_per_worker <= 1 or task_key is None:
            return None
        candidates: list[_WorkerHandle] = []
        for w in list(self._cohort_workers):
            if (
                w.replaced
                or not w.alive
                or getattr(w, "needs_recycle", False)
                or w.proc.poll() is not None
            ):
                if w.replaced or not w.alive or w.proc.poll() is not None:
                    self._cohort_workers.discard(w)
                continue
            if w.active_task_key == task_key and w.free_slots() > 0:
                candidates.append(w)
        if not candidates:
            return None
        # Prefer workers not on avoid GPUs, then fullest cohort first to pack GRPO groups tightly.
        return max(
            candidates,
            key=lambda w: (
                0 if (w.gpu is not None and w.gpu in avoid) else 1,
                w.busy_slots,
            ),
        )

    async def _acquire_idle_worker(
        self,
        is_disconnected=None,
        *,
        avoid_gpus: set[int] | None = None,
        task_key: str | None = None,
        task_slot_cap: int | None = None,
        acquire_timeout_s: float | None = None,
        preferred_case: str | None = None,
    ) -> tuple[_WorkerHandle, _VramReservation | None]:
        """Acquire a live worker preferring matching active cohorts, warm task affinity, then free VRAM.

        Applies pre-open VRAM admission gating with NVML FIFO-drain reservation
        reconciliation when ``min_free_vram_mb > 0`` and GPU telemetry is available.
        """
        acquire_start = time.monotonic()
        vram_wait_start: float | None = None
        last_wait_log = 0.0
        avoid = avoid_gpus or set()

        def matches_case(w: _WorkerHandle) -> bool:
            return preferred_case is not None and w.retained_case == preferred_case

        want_vram = bool(self.gpus) and (
            self.min_free_vram_mb > 0.0 or len(set(self.gpus)) > 1
        )
        effective_cap = (
            min(self.slots_per_worker, int(task_slot_cap))
            if task_slot_cap is not None
            else self.slots_per_worker
        )

        while True:
            if self._sleeping:
                raise RuntimeError("SimPoolManager is sleeping; call /pool/wake first")
            if self._shutting_down:
                raise asyncio.CancelledError("SimPoolManager is shutting down")
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError(
                    "Client disconnected before acquiring worker"
                )

            # Priority 3 (highest): pack into an already-loaded multi-slot Cohort worker for same task!
            cohort_match = self._find_matching_cohort_worker(task_key, avoid)
            if cohort_match is not None:
                cohort_match.pending_opens += 1
                return cohort_match, None

            # Enforce per-case active worker cap (e.g. max_workers_per_case=2 for RoboUniverse)
            # BEFORE draining idle workers so remaining idle workers stay completely free to serve
            # other cases concurrently without head-of-line blocking!
            if (
                preferred_case is not None
                and self.max_workers_per_case > 0
                and self._active_case_count(preferred_case) >= self.max_workers_per_case
            ):
                if acquire_timeout_s is not None:
                    elapsed = time.monotonic() - acquire_start
                    if elapsed >= acquire_timeout_s:
                        raise SimPoolCapacityError(
                            f"SimPoolManager({self.environment}) per-case cap busy: "
                            f"{preferred_case!r} at max_workers_per_case={self.max_workers_per_case} "
                            f"after {elapsed:.1f}s"
                        )
                    wait_s = min(0.5, max(0.05, acquire_timeout_s - elapsed))
                else:
                    wait_s = 0.5
                ev = self._case_notify.setdefault(preferred_case, asyncio.Event())
                ev.clear()
                if self._active_case_count(preferred_case) < self.max_workers_per_case:
                    continue
                self._case_waiters[preferred_case] = (
                    self._case_waiters.get(preferred_case, 0) + 1
                )
                try:
                    await asyncio.wait_for(ev.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    pass
                finally:
                    rem = self._case_waiters.get(preferred_case, 1) - 1
                    if rem <= 0:
                        self._case_waiters.pop(preferred_case, None)
                    else:
                        self._case_waiters[preferred_case] = rem
                continue

            if self._idle.empty():
                self._slot_notify.clear()
                cohort_match = self._find_matching_cohort_worker(task_key, avoid)
                if cohort_match is not None:
                    cohort_match.pending_opens += 1
                    return cohort_match, None
                if self.slots_per_worker > 1 or (
                    preferred_case is not None and self.max_workers_per_case > 0
                ):
                    if acquire_timeout_s is not None:
                        elapsed = time.monotonic() - acquire_start
                        if elapsed >= acquire_timeout_s:
                            raise SimPoolCapacityError(
                                f"SimPoolManager({self.environment}) cohort busy: "
                                f"no idle worker or matching cohort for {task_key!r} "
                                f"after {elapsed:.1f}s"
                            )
                        wait_s = min(0.5, max(0.05, acquire_timeout_s - elapsed))
                    else:
                        wait_s = 0.5
                    if preferred_case is not None:
                        self._case_waiters[preferred_case] = (
                            self._case_waiters.get(preferred_case, 0) + 1
                        )
                    try:
                        await asyncio.wait_for(self._slot_notify.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        pass
                    finally:
                        if preferred_case is not None:
                            rem = self._case_waiters.get(preferred_case, 1) - 1
                            if rem <= 0:
                                self._case_waiters.pop(preferred_case, None)
                            else:
                                self._case_waiters[preferred_case] = rem
                    continue
                try:
                    first = await asyncio.wait_for(self._idle.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if not first.alive or first.proc.poll() is not None:
                    asyncio.create_task(self._replace_worker(first))
                    continue
                self._idle.put_nowait(first)

            free_mib = await self._vram_monitor.get_free_mib() if want_vram else {}

            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError(
                    "Client disconnected upon acquiring worker"
                )

            # Re-check per-case cap after awaiting VRAM telemetry (no yield after this point).
            if (
                preferred_case is not None
                and self.max_workers_per_case > 0
                and self._active_case_count(preferred_case) >= self.max_workers_per_case
            ):
                continue

            # Re-check matching cohort after awaiting VRAM telemetry (no yield after this point).
            cohort_match = self._find_matching_cohort_worker(task_key, avoid)
            if cohort_match is not None:
                cohort_match.pending_opens += 1
                return cohort_match, None

            # Atomically inspect all currently idle workers without yielding.
            live_candidates: list[_WorkerHandle] = []
            while not self._idle.empty():
                cand = self._idle.get_nowait()
                if not cand.alive or cand.proc.poll() is not None:
                    asyncio.create_task(self._replace_worker(cand))
                else:
                    live_candidates.append(cand)

            if not live_candidates:
                continue

            def _reserved_for_waiting_peer_case(w: _WorkerHandle) -> bool:
                rc = w.retained_case
                if not rc or rc == preferred_case:
                    return False
                if self._case_waiters.get(rc, 0) <= 0:
                    return False
                if self.max_workers_per_case <= 0:
                    return True
                return self._active_case_count(rc) < self.max_workers_per_case

            non_peer_reserved = [
                w for w in live_candidates if not _reserved_for_waiting_peer_case(w)
            ]
            if not non_peer_reserved:
                for cand in live_candidates:
                    self._idle.put_nowait(cand)
                await asyncio.sleep(0.01)
                continue

            has_gpu_telemetry = bool(free_mib) and any(
                w.gpu is not None and w.gpu in free_mib for w in live_candidates
            )

            def _affinity_bonus(w: _WorkerHandle) -> int:
                return (
                    1 if (task_key is not None and w.last_task_key == task_key) else 0
                )

            if has_gpu_telemetry:
                self._pending_vram.reconcile(free_mib)

                def _eff_free(w: _WorkerHandle) -> float:
                    if w.gpu is None or w.gpu not in free_mib:
                        return float("inf")
                    return free_mib[w.gpu] - self._pending_vram.pending_for_gpu(w.gpu)

                if self.min_free_vram_mb > 0.0:
                    eligible = [
                        w
                        for w in non_peer_reserved
                        if matches_case(w)
                        or w.gpu is None
                        or w.gpu not in free_mib
                        or _eff_free(w) >= self.min_free_vram_mb
                    ]
                else:
                    eligible = non_peer_reserved

                if not eligible:
                    cached = next(
                        (w for w in non_peer_reserved if w.retained_case), None
                    )
                    if cached is not None:
                        for cand in live_candidates:
                            if cand is not cached:
                                self._idle.put_nowait(cand)
                        if self.environment == "robolab" and isinstance(
                            cached.proc, subprocess.Popen
                        ):
                            replace_task = asyncio.create_task(
                                self._replace_worker(cached)
                            )
                            await asyncio.shield(replace_task)
                            self._vram_monitor.invalidate()
                            continue
                        try:
                            await asyncio.wait_for(
                                cached.rpc({"op": "evict_idle"}), timeout=30.0
                            )
                        except asyncio.CancelledError:
                            asyncio.create_task(self._replace_worker(cached))
                            raise
                        except Exception:
                            asyncio.create_task(self._replace_worker(cached))
                        else:
                            cached.retained_case = None
                            self._idle.put_nowait(cached)
                        self._vram_monitor.invalidate()
                        continue
                    dirty = (
                        max(
                            (
                                w
                                for w in live_candidates
                                if w.episodes > 0
                                and w.gpu is not None
                                and w.gpu in free_mib
                                and free_mib[w.gpu] < self.min_free_vram_mb
                            ),
                            key=lambda w: w.episodes,
                            default=None,
                        )
                        if self.environment in {"robolab", "robodojo", "robouniverse"}
                        else None
                    )
                    if dirty is not None:
                        for cand in live_candidates:
                            if cand is not dirty:
                                self._idle.put_nowait(cand)
                        logger.info(
                            "SimPoolManager(%s) recycling idle worker %d (episodes=%d) on GPU %s to reclaim VRAM (free=%.0f MiB < %.0f MiB)",
                            self.environment,
                            dirty.worker_id,
                            dirty.episodes,
                            dirty.gpu,
                            free_mib[dirty.gpu],
                            self.min_free_vram_mb,
                        )
                        asyncio.create_task(self._replace_worker(dirty))
                        self._vram_monitor.invalidate()
                        await self._sleep_cancellable(0.5, is_disconnected)
                        continue
                    idle_gpus = sorted(
                        {w.gpu for w in live_candidates if w.gpu is not None}
                    )
                    for cand in live_candidates:
                        self._idle.put_nowait(cand)
                    now = time.monotonic()
                    if vram_wait_start is None:
                        vram_wait_start = now
                        self._vram_waits += 1
                    waited = now - vram_wait_start
                    if waited >= self.open_vram_wait_timeout_s:
                        eff_snap = {
                            g: round(
                                free_mib[g] - self._pending_vram.pending_for_gpu(g), 0
                            )
                            for g in sorted(free_mib)
                        }
                        raw_snap = {g: round(free_mib[g], 0) for g in sorted(free_mib)}
                        raise SimPoolCapacityError(
                            f"SimPoolManager({self.environment}) timed out after {waited:.1f}s "
                            f"waiting for >= {self.min_free_vram_mb / 1024.0:.1f} GiB free VRAM "
                            f"(idle_gpus={idle_gpus}, effective_free_mib={eff_snap}, raw_free_mib={raw_snap})"
                        )
                    if now - last_wait_log >= 5.0:
                        last_wait_log = now
                        logger.warning(
                            "SimPoolManager(%s) delaying open (waited %.1fs/%.1fs): "
                            "all idle GPUs %s below %.1f GiB effective free VRAM",
                            self.environment,
                            waited,
                            self.open_vram_wait_timeout_s,
                            idle_gpus,
                            self.min_free_vram_mb / 1024.0,
                        )
                    self._vram_monitor.invalidate()
                    await self._sleep_cancellable(0.5, is_disconnected)
                    continue

                chosen = max(
                    eligible,
                    key=lambda w: (
                        matches_case(w),
                        1 if not w.retained_case else 0,
                        0 if (w.gpu is not None and w.gpu in avoid) else 1,
                        _affinity_bonus(w),
                        _eff_free(w),
                    ),
                )
            else:
                chosen = max(
                    non_peer_reserved,
                    key=lambda w: (
                        matches_case(w),
                        1 if not w.retained_case else 0,
                        0 if (w.gpu is not None and w.gpu in avoid) else 1,
                        _affinity_bonus(w),
                    ),
                )

            for cand in live_candidates:
                if cand is not chosen:
                    self._idle.put_nowait(cand)

            chosen.slots_capacity = max(1, effective_cap)
            chosen.active_task_key = task_key
            chosen.pending_opens += 1
            self._claim_worker_case(chosen, preferred_case)
            if chosen.slots_capacity > 1:
                self._cohort_workers.add(chosen)

            reserve_token: _VramReservation | None = None
            # Only reserve open VRAM when loading a fresh/different task (warm same-task hits reuse VRAM).
            is_warm_same_task = matches_case(chosen) or (
                task_key is not None and chosen.last_task_key == task_key
            )
            if (
                chosen.gpu is not None
                and self.open_est_vram_mb > 0.0
                and not is_warm_same_task
            ):
                reserve_token = self._pending_vram.reserve(
                    chosen.gpu, self.open_est_vram_mb, free_mib
                )
            return chosen, reserve_token

    def _episode_limit(self) -> int:
        return (
            self.max_episodes_per_worker * self.slots_per_worker
            if self.max_episodes_per_worker > 0
            else 0
        )

    def _release_worker_if_drained(
        self, worker: _WorkerHandle, *, at_limit: bool = False
    ) -> bool:
        """Return ``True`` if the worker was recycled instead of returned to idle."""
        if worker.busy_slots > 0:
            self._slot_notify.set()
            return False
        self._cohort_workers.discard(worker)
        if worker.active_task_key is not None:
            worker.last_task_key = worker.active_task_key
            worker.active_task_key = None
        worker.slots_capacity = self.slots_per_worker
        ep_limit = self._episode_limit()
        reached_limit = at_limit or (0 < ep_limit <= worker.episodes)
        if (
            reached_limit
            or getattr(worker, "needs_recycle", False)
            or worker.replaced
            or not worker.alive
            or worker.proc.poll() is not None
        ):
            self._release_worker_case(worker, notify=True)
            asyncio.create_task(self._replace_worker(worker))
            self._slot_notify.set()
            return True
        self._idle.put_nowait(worker)
        self._release_worker_case(worker, notify=True)
        self._slot_notify.set()
        return False

    async def open_session(
        self,
        req: dict[str, Any],
        *,
        is_disconnected=None,
        acquire_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if self._sleeping:
            raise RuntimeError("SimPoolManager is sleeping; call /pool/wake first")
        avoid_gpus: set[int] = set()
        task = req.get("task") or {}
        record_artifacts = bool(req.get("record_artifacts", False))
        if (
            self.environment == "robouniverse"
            and not record_artifacts
            and isinstance(task, dict)
            and task.get("case")
            and task.get("reuse_runtime") is None
            and self.max_workers_per_case > 0
        ):
            task = {**task, "reuse_runtime": True}
            req = {**req, "task": task}
        task_key = _task_affinity_key(self.environment, task)
        task_slot_cap = self._effective_task_slot_cap(task)
        preferred_case: str | None = None
        if isinstance(task, dict) and not record_artifacts:
            if task.get("reuse_runtime") is True:
                preferred_case = task.get("case")
            elif self.environment == "robolab" and self.slots_per_worker == 1:
                preferred_case = _robolab_case_key(task)
        allow_robolab_scene_switch = os.environ.get(
            "RPENT_ROBOLAB_ALLOW_SCENE_SWITCH", ""
        ).strip().lower() in {"1", "true", "yes"}
        for attempt in range(self.open_oom_retries + 1):
            worker: _WorkerHandle | None = None
            sid = uuid4().hex
            cohort_id = req.get("cohort_id")
            closed_cleanly = False
            rpc_dispatched = False
            try:
                async with (
                    self._open_sem if self._open_sem is not None else nullcontext()
                ):
                    worker, reserve_token = await self._acquire_idle_worker(
                        is_disconnected,
                        avoid_gpus=avoid_gpus,
                        task_key=task_key,
                        task_slot_cap=task_slot_cap,
                        acquire_timeout_s=acquire_timeout_s,
                        preferred_case=preferred_case,
                    )
                    reserved_gpu = worker.gpu
                    self._sessions[sid] = worker
                    self._session_cohorts[sid] = cohort_id
                    self._session_record_artifacts[sid] = record_artifacts
                    try:
                        if is_disconnected is not None and await is_disconnected():
                            raise asyncio.CancelledError(
                                "Client disconnected before open RPC"
                            )
                        if (
                            self.environment == "robolab"
                            and not allow_robolab_scene_switch
                            and isinstance(worker.proc, subprocess.Popen)
                            and worker.retained_case is not None
                            and preferred_case is not None
                            and worker.retained_case != preferred_case
                        ):
                            # Omniverse Kit's C++ RTX MaterialPool accumulates +0.8~1.4 GiB
                            # across cross-task new_stage() transitions inside one process.
                            # Hold an in-flight case reservation across retire + spawn so
                            # max_workers_per_case stays strictly enforced while respawning.
                            old_worker = worker
                            target_gpu = old_worker.gpu
                            old_slots_cap = old_worker.slots_capacity
                            self._sessions.pop(sid, None)
                            self._session_cohorts.pop(sid, None)
                            self._session_record_artifacts.pop(sid, None)
                            case_placeholder = _WorkerHandle(-1, target_gpu)
                            self._claim_worker_case(case_placeholder, preferred_case)
                            self._release_worker_case(old_worker, notify=False)
                            cleanup_task = self._retire_worker(old_worker)
                            worker = None
                            try:
                                await asyncio.shield(cleanup_task)
                                fresh_worker = await self._spawn_worker(
                                    target_gpu, enqueue_idle=False
                                )
                            except BaseException:
                                self._release_worker_case(case_placeholder, notify=True)
                                if not self._shutting_down and not self._sleeping:
                                    asyncio.create_task(self._spawn_worker(target_gpu))
                                raise
                            self._claim_worker_case(fresh_worker, preferred_case)
                            self._release_worker_case(case_placeholder, notify=False)
                            fresh_worker.slots_capacity = old_slots_cap
                            fresh_worker.active_task_key = task_key
                            fresh_worker.pending_opens = 1
                            worker = fresh_worker
                            reserved_gpu = fresh_worker.gpu
                            self._sessions[sid] = worker
                            self._session_cohorts[sid] = cohort_id
                            self._session_record_artifacts[sid] = record_artifacts
                        open_payload = {"op": "open", "session_id": sid, **req}
                        if (
                            preferred_case is not None
                            and worker.retained_case == preferred_case
                        ):
                            open_payload["require_reuse"] = True
                        worker.retained_case = None
                        rpc_dispatched = True
                        if self.open_rpc_timeout_s > 0.0:
                            try:
                                result = await asyncio.wait_for(
                                    worker.rpc(open_payload),
                                    timeout=self.open_rpc_timeout_s,
                                )
                            except (TimeoutError, asyncio.TimeoutError) as timeout_exc:
                                if getattr(worker, "slots_capacity", 1) <= 1:
                                    worker.alive = False
                                raise RuntimeError(
                                    f"Worker {worker.worker_id} open RPC timed out after "
                                    f"{self.open_rpc_timeout_s:.1f}s on GPU {worker.gpu}"
                                ) from timeout_exc
                        else:
                            result = await worker.rpc(open_payload)
                    finally:
                        self._pending_vram.release(reserved_gpu, reserve_token)
                worker.pending_opens = max(0, worker.pending_opens - 1)
                eff_slots = result.get("effective_slots")
                if (
                    isinstance(eff_slots, int)
                    and eff_slots >= 1
                    and self.slots_per_worker > 1
                ):
                    worker.slots_capacity = min(self.slots_per_worker, eff_slots)
                if sid not in self._sessions or worker.replaced:
                    closed_cleanly = True
                    self._release_worker_if_drained(worker)
                    raise asyncio.CancelledError("Session closed during open")
                worker.active_sessions.add(sid)
                if is_disconnected is not None and await is_disconnected():
                    await self.close_session(sid)
                    closed_cleanly = True
                    raise asyncio.CancelledError("Client disconnected during open")
                return {"session_id": sid, **result}
            except asyncio.CancelledError:
                if worker is None:
                    raise
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._session_record_artifacts.pop(sid, None)
                if not closed_cleanly:
                    worker.pending_opens = max(0, worker.pending_opens - 1)
                    worker.active_sessions.discard(sid)
                    if not worker.replaced:
                        if rpc_dispatched and worker.slots_capacity <= 1:
                            asyncio.create_task(self._replace_worker(worker))
                        else:
                            self._release_worker_if_drained(worker)
                raise
            except Exception as exc:
                if worker is None:
                    raise
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._session_record_artifacts.pop(sid, None)
                worker.pending_opens = max(0, worker.pending_opens - 1)
                worker.active_sessions.discard(sid)
                if not isinstance(
                    exc, WorkerInfrastructureError
                ) and is_oom_or_crash_error(exc, worker):
                    asyncio.create_task(self._replace_worker(worker))
                    self._vram_monitor.invalidate()
                    if worker.gpu is not None:
                        avoid_gpus.add(worker.gpu)
                    if attempt < self.open_oom_retries:
                        self._oom_retries += 1
                        delay = (
                            min(self.open_oom_backoff_s * (2**attempt), 30.0)
                            * random.uniform(0.8, 1.2)
                            if self.open_oom_backoff_s > 0.0
                            else 0.0
                        )
                        logger.warning(
                            "SimPoolManager(%s) open hit OOM/crash on GPU %s "
                            "(attempt %d/%d); recycling worker and retrying in %.1fs: %s",
                            self.environment,
                            worker.gpu,
                            attempt + 1,
                            self.open_oom_retries + 1,
                            delay,
                            exc,
                        )
                        await self._sleep_cancellable(delay, is_disconnected)
                        continue
                    self._oom_failures += 1
                    raise SimPoolCapacityError(
                        f"SimPoolManager({self.environment}) open failed after "
                        f"{self.open_oom_retries + 1} attempts due to GPU OOM/crash: {exc}"
                    ) from exc

                if not worker.replaced and worker.alive and worker.proc.poll() is None:
                    cap = getattr(worker, "slots_capacity", 1)
                    is_multi_slot = isinstance(cap, int) and cap > 1
                    err_low = str(exc).lower()
                    if any(
                        tok in err_low
                        for tok in (
                            "scene initialization failed",
                            "cannot switch",
                            "cohort worker full",
                            "zero norm quaternion",
                            "not perpendicular",
                        )
                    ):
                        worker.needs_recycle = True
                    try:
                        receipt = await asyncio.wait_for(
                            worker.rpc({"op": "close", "session_id": sid}),
                            timeout=(
                                self.multi_slot_close_timeout_s
                                if is_multi_slot
                                else 30.0
                            ),
                        )
                        if isinstance(receipt, dict):
                            worker.retained_case = receipt.get("retained_case")
                        self._release_worker_if_drained(worker)
                    except Exception as close_exc:
                        if (
                            not is_multi_slot
                            or worker.replaced
                            or not worker.alive
                            or worker.proc.poll() is not None
                            or _is_transport_disconnect(close_exc)
                        ):
                            asyncio.create_task(self._replace_worker(worker))
                        else:
                            worker.needs_recycle = True
                            self._release_worker_if_drained(worker)
                else:
                    asyncio.create_task(self._replace_worker(worker))
                raise
        raise AssertionError("unreachable")

    async def _dispatch_session_rpc(self, sid: str, payload: dict[str, Any]) -> Any:
        worker = self._sessions.get(sid)
        if worker is None:
            raise KeyError(f"Unknown session {sid}")
        try:
            if self.execute_rpc_timeout_s > 0.0:
                try:
                    result = await asyncio.wait_for(
                        worker.rpc(payload),
                        timeout=self.execute_rpc_timeout_s,
                    )
                except (TimeoutError, asyncio.TimeoutError) as timeout_exc:
                    if getattr(worker, "slots_capacity", 1) <= 1:
                        worker.alive = False
                    raise RuntimeError(
                        f"Worker {worker.worker_id} execute RPC timed out after "
                        f"{self.execute_rpc_timeout_s:.1f}s on GPU {worker.gpu}"
                    ) from timeout_exc
            else:
                result = await worker.rpc(payload)
            if sid not in self._sessions:
                raise asyncio.CancelledError("Session closed during execute")
            return result
        except asyncio.CancelledError:
            if self._sessions.pop(sid, None) is not None:
                self._session_cohorts.pop(sid, None)
                self._session_record_artifacts.pop(sid, None)
                cap = getattr(worker, "slots_capacity", 1)
                is_multi_slot = isinstance(cap, int) and cap > 1
                if is_multi_slot and worker.alive and worker.proc.poll() is None:
                    # Never kill live multi-slot sibling cohort peers on single-slot cancel.
                    active_sessions = getattr(worker, "active_sessions", None)
                    if isinstance(active_sessions, set):
                        active_sessions.discard(sid)
                    worker.pending_closes += 1
                    task = asyncio.create_task(
                        self._close_multi_slot_bg(worker, sid, at_limit=False)
                    )
                    self._bg_close_tasks.add(task)
                    task.add_done_callback(self._bg_close_tasks.discard)
                else:
                    worker.alive = False
                    asyncio.create_task(self._replace_worker(worker))
            raise
        except Exception as exc:
            if sid not in self._sessions:
                raise asyncio.CancelledError("Session closed during execute") from exc
            if isinstance(exc, WorkerInfrastructureError):
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._session_record_artifacts.pop(sid, None)
                worker.alive = False
                asyncio.create_task(self._replace_worker(worker))
                raise
            if is_oom_or_crash_error(exc, worker):
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._session_record_artifacts.pop(sid, None)
                worker.active_sessions.discard(sid)
                self._oom_failures += 1
                self._vram_monitor.invalidate()
                asyncio.create_task(self._replace_worker(worker))
                raise SimPoolCapacityError(
                    f"SimPoolManager({self.environment}) worker OOM/crash during "
                    f"execute on GPU {worker.gpu}: {exc}"
                ) from exc
            raise

    async def execute(
        self, sid: str, name: str, arguments: dict[str, Any], *, finalize: bool = False
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "execute",
            "session_id": sid,
            "name": name,
            "arguments": arguments,
        }
        if finalize:
            payload["finalize"] = True
        return await self._dispatch_session_rpc(sid, payload)

    async def execute_batch(
        self, sid: str, calls: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "op": "execute_batch",
            "session_id": sid,
            "calls": calls,
        }
        return await self._dispatch_session_rpc(sid, payload)

    async def close_cohort(self, cohort_id: str) -> dict[str, Any]:
        sids = [
            sid for sid, cid in list(self._session_cohorts.items()) if cid == cohort_id
        ]
        if sids:
            await asyncio.gather(
                *(self.close_session(sid) for sid in sids), return_exceptions=True
            )
        return {"cohort_id": cohort_id, "closed": len(sids)}

    async def _close_multi_slot_bg(
        self, worker: _WorkerHandle, sid: str, *, at_limit: bool
    ) -> None:
        """Drain a multi-slot session close in the background without killing live cohort peers."""
        max_attempts = 3
        try:
            for attempt in range(1, max_attempts + 1):
                if (
                    worker.replaced
                    or not worker.alive
                    or worker.proc.poll() is not None
                ):
                    if not worker.replaced:
                        asyncio.create_task(self._replace_worker(worker))
                    return
                try:
                    await asyncio.wait_for(
                        worker.rpc({"op": "close", "session_id": sid}),
                        timeout=self.multi_slot_close_timeout_s,
                    )
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    is_dead = (
                        worker.replaced
                        or not worker.alive
                        or worker.proc.poll() is not None
                        or _is_transport_disconnect(exc)
                    )
                    if is_dead:
                        logger.warning(
                            "SimPoolManager(%s) multi-slot worker %d (GPU %s) died during "
                            "background close of %s: %r; replacing",
                            self.environment,
                            worker.worker_id,
                            worker.gpu,
                            sid,
                            exc,
                        )
                        if not worker.replaced:
                            asyncio.create_task(self._replace_worker(worker))
                        return
                    is_timeout = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                    if is_timeout and attempt < max_attempts and not self._sleeping:
                        logger.warning(
                            "SimPoolManager(%s) multi-slot worker %d (GPU %s) background close "
                            "of %s timed out waiting for lock (attempt %d/%d); retrying without killing live cohort",
                            self.environment,
                            worker.worker_id,
                            worker.gpu,
                            sid,
                            attempt,
                            max_attempts,
                        )
                        continue
                    # Never kill live cohort peers, but mark worker for safe post-drain
                    # recycle so an unclosed subprocess slot cannot block a later scene switch.
                    worker.needs_recycle = True
                    logger.warning(
                        "SimPoolManager(%s) multi-slot worker %d (GPU %s) background close "
                        "of %s timed out/errored while process alive (%r); keeping live cohort worker "
                        "and scheduling post-drain recycle",
                        self.environment,
                        worker.worker_id,
                        worker.gpu,
                        sid,
                        exc,
                    )
                    return
        finally:
            worker.pending_closes = max(0, worker.pending_closes - 1)
            if not worker.replaced and worker.alive and worker.proc.poll() is None:
                self._release_worker_if_drained(worker, at_limit=at_limit)
            else:
                self._slot_notify.set()

    async def close_session(self, sid: str) -> dict[str, Any]:
        self._session_cohorts.pop(sid, None)
        self._session_record_artifacts.pop(sid, False)
        worker = self._sessions.pop(sid, None)
        if worker is None:
            return {"closed": False, "already_closed": True}
        active_sessions = getattr(worker, "active_sessions", None)
        if isinstance(active_sessions, set):
            active_sessions.discard(sid)
        worker.episodes += 1
        # For multi-slot Cohort workers, max_episodes_per_worker scales by slots_per_worker
        # (e.g., 30 cohorts = 240 episodes before recycling an IsaacSim process).
        episode_limit = self._episode_limit()
        at_limit = 0 < episode_limit <= worker.episodes
        cap = getattr(worker, "slots_capacity", 1)
        is_multi_slot = isinstance(cap, int) and cap > 1
        unavailable = (
            not worker.alive
            or worker.proc.poll() is not None
            or (not is_multi_slot and worker.busy)
        )
        if worker.replaced or unavailable:
            worker.alive = False
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}
        if is_multi_slot:
            # Enqueue slot cleanup in the background and return 200 immediately so
            # early-finishing episodes never block clients on worker.lock or kill
            # healthy cohort peers via short HTTP/lock timeouts.
            worker.pending_closes += 1
            task = asyncio.create_task(
                self._close_multi_slot_bg(worker, sid, at_limit=at_limit)
            )
            self._bg_close_tasks.add(task)
            task.add_done_callback(self._bg_close_tasks.discard)
            return {"closed": True, "recycled": False, "queued": True}
        try:
            receipt = await asyncio.wait_for(worker.rpc({"op": "close"}), timeout=30.0)
            if isinstance(receipt, dict):
                worker.retained_case = receipt.get("retained_case")
            recycled = self._release_worker_if_drained(worker, at_limit=at_limit)
            return {"closed": True, "recycled": recycled}
        except asyncio.CancelledError:
            asyncio.create_task(self._replace_worker(worker))
            raise
        except Exception:
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}

    async def close_all_sessions(self) -> dict[str, Any]:
        """Close all currently open sessions (e.g. orphan sessions after a client crash/stop)."""
        session_ids = list(self._sessions)
        results = (
            await asyncio.gather(
                *(self.close_session(sid) for sid in session_ids),
                return_exceptions=True,
            )
            if session_ids
            else []
        )
        if self._bg_close_tasks:
            await asyncio.gather(*list(self._bg_close_tasks), return_exceptions=True)
        await self._wait_pending_cleanups()
        self._cohort_workers.clear()
        closed = sum(1 for r in results if isinstance(r, dict) and r.get("closed"))
        h = self.health()
        return {
            "closed": closed,
            "active_sessions": h["active_sessions"],
            "workers_idle": h["workers_idle"],
            "workers_total": h["workers_total"],
        }

    async def _drain_workers(self) -> None:
        self._sessions.clear()
        self._session_cohorts.clear()
        self._session_record_artifacts.clear()
        self._cohort_workers.clear()
        self._active_case_workers.clear()
        while not self._idle.empty():
            self._idle.get_nowait()
        for worker in list(self._workers):
            self._retire_worker(worker)
        spawns = list(self._pending_spawns)
        for spawn in spawns:
            spawn.cancel()
        if spawns:
            # A cancelled spawn may register a worker cleanup before it exits.
            await asyncio.gather(*spawns, return_exceptions=True)
        await self._wait_pending_cleanups()

    async def _wait_pending_cleanups(self) -> None:
        while self._pending_cleanups:
            await asyncio.gather(
                *(asyncio.shield(task) for task in tuple(self._pending_cleanups))
            )

    def _check_quarantined_workers(self) -> None:
        if self._quarantined_workers:
            raise RuntimeError(
                f"Unable to verify cleanup of {self.environment} workers "
                f"{sorted(self._quarantined_workers)}; their resources are quarantined"
            )

    async def sleep(self) -> dict[str, Any]:
        """Release all GPU workers on sleepable collocated nodes before training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            self._sleeping = True
            self._sleep_generation += 1
            if self._sessions and self.environment != "robopaint":
                await asyncio.gather(
                    *(self.close_session(sid) for sid in list(self._sessions)),
                    return_exceptions=True,
                )
            for bg_task in list(self._bg_close_tasks):
                bg_task.cancel()
            if self._bg_close_tasks:
                await asyncio.gather(
                    *list(self._bg_close_tasks), return_exceptions=True
                )
            self._bg_close_tasks.clear()
            await self._drain_workers()
            await self._stop_isaac_mps_daemons()
            self._check_quarantined_workers()
            logger.info(
                "SimPoolManager(%s) asleep: 0 GPU workers resident", self.environment
            )
            return self.health()

    async def wake(self) -> dict[str, Any]:
        """Respawn warm GPU workers on sleepable collocated nodes after training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            if self._pending_spawns:
                await asyncio.gather(
                    *(asyncio.shield(task) for task in tuple(self._pending_spawns)),
                    return_exceptions=True,
                )
            await self._wait_pending_cleanups()
            self._check_quarantined_workers()
            if not self._sleeping and len(self._workers) >= self.num_workers:
                return self.health()
            self._sleeping = False
            await self._ensure_isaac_host_resources()
            needed = max(0, self.num_workers - len(self._workers))
            if needed:
                await asyncio.gather(
                    *(
                        self._spawn_worker(
                            self.gpus[i % len(self.gpus)] if self.gpus else None
                        )
                        for i in range(needed)
                    )
                )
            logger.info(
                "SimPoolManager(%s) awake: %d/%d warm workers ready",
                self.environment,
                len(self._workers),
                self.num_workers,
            )
            return self.health()

    def health(self) -> dict[str, Any]:
        if self.slots_per_worker > 1:
            workers_target = self.num_workers * self.slots_per_worker
            live = [w for w in self._workers if w.alive and not w.replaced]
            workers_total = sum(w.slots_capacity for w in live)
            workers_idle = sum(w.free_slots() for w in live)
        else:
            workers_target = self.num_workers
            workers_total = len(self._workers)
            workers_idle = self._idle.qsize()
        return {
            "ok": True,
            "environment": self.environment,
            "workers_target": workers_target,
            "workers_total": workers_total,
            "workers_idle": workers_idle,
            "processes_total": len(self._workers),
            "slots_per_worker": self.slots_per_worker,
            "max_workers_per_case": self.max_workers_per_case,
            "render_quality": self.render_quality,
            "active_sessions": len(self._sessions),
            "sleepable": self.sleepable,
            "sleeping": self._sleeping,
            "vram_waits": self._vram_waits,
            "oom_retries": self._oom_retries,
            "oom_failures": self._oom_failures,
        }

    async def shutdown(self) -> None:
        self._shutting_down = True
        for bg_task in list(self._bg_close_tasks):
            bg_task.cancel()
        if self._bg_close_tasks:
            await asyncio.gather(*list(self._bg_close_tasks), return_exceptions=True)
        self._bg_close_tasks.clear()
        self._vram_monitor.shutdown()
        await self._drain_workers()
        await self._stop_isaac_mps_daemons()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if self._sock_path.exists():
            self._sock_path.unlink(missing_ok=True)
        if not self._quarantined_workers:
            await asyncio.to_thread(shutil.rmtree, self._sock_dir, ignore_errors=True)
            if self._isaac_workers_dir.exists():
                await asyncio.to_thread(
                    shutil.rmtree, self._isaac_workers_dir, ignore_errors=True
                )
