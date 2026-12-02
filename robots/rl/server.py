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

"""Warm GPU simulator worker pool HTTP service (LIBERO/RoboTwin/RoboCasa/RoboDojo).

Each worker is a persistent subprocess pinned to one GPU with the simulator
runtime already imported. Episodes open/execute/close directly in-process over
a private Unix domain socket (length-prefixed pickle), avoiding cold starts,
extra env_server IPC hops, and disk artifact serialization during RL rollouts.
Execute responses stream raw PNG bytes via binary framing when clients send
``Accept: application/vnd.rpent.execute+octet-stream``, eliminating Base64
encode/decode overhead across IPC.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import gc
import json
import os
import pickle
import random
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

httpx: Any = None
uvicorn: Any = None
FastAPI: Any = None
HTTPException: Any = None
Request: Any = None
Response: Any = None
OpenRequest: Any = None
ExecuteRequest: Any = None
_LIBC_MALLOC_TRIM: Any = None
_LIBC_CHECKED = False


def _malloc_trim() -> None:
    """Return freed glibc heap pages back to the OS kernel (best effort)."""
    global _LIBC_MALLOC_TRIM, _LIBC_CHECKED
    if not _LIBC_CHECKED:
        _LIBC_CHECKED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            _LIBC_MALLOC_TRIM = libc.malloc_trim
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


def _ensure_web_deps() -> None:
    """Import FastAPI/Uvicorn/HTTPX only in serve/router processes, never in workers."""
    global httpx, uvicorn, FastAPI, HTTPException, Request, Response
    global OpenRequest, ExecuteRequest
    if FastAPI is not None:
        return
    import httpx as _httpx
    import uvicorn as _uvicorn
    from fastapi import (
        FastAPI as _FastAPI,
        HTTPException as _HTTPException,
        Request as _Request,
        Response as _Response,
    )
    from pydantic import BaseModel as _BaseModel

    class _OpenRequest(_BaseModel):
        task: dict[str, Any]
        cohort_id: str | None = None
        max_episode_steps: int = 10000
        image_size: int = 1024
        max_actions_per_call: int = 3
        reasoning: bool = True
        record_artifacts: bool = False
        output_dir: str | None = None

    class _ExecuteRequest(_BaseModel):
        name: str
        arguments: dict[str, Any] = {}

    httpx = _httpx
    uvicorn = _uvicorn
    FastAPI = _FastAPI
    HTTPException = _HTTPException
    Request = _Request
    Response = _Response
    OpenRequest = _OpenRequest
    ExecuteRequest = _ExecuteRequest

from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")

BINARY_EXECUTE_MEDIA_TYPE = "application/vnd.rpent.execute+octet-stream"


# ---------------------------------------------------------------------------
# Binary HTTP framing for /sessions/{sid}/execute (zero Base64)
# ---------------------------------------------------------------------------


def pack_execute_response(meta: dict[str, Any], images: Sequence[bytes]) -> bytes:
    """Pack execute metadata JSON + raw PNG byte payloads without Base64."""
    meta_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    parts = [
        struct.pack("!I", len(meta_bytes)),
        meta_bytes,
        struct.pack("!I", len(images)),
    ]
    for img in images:
        parts.append(struct.pack("!I", len(img)))
        parts.append(img)
    return b"".join(parts)


def unpack_execute_response(payload: bytes) -> tuple[dict[str, Any], list[bytes]]:
    """Unpack binary execute payload into ``(meta_dict, raw_png_images)``."""
    mv = memoryview(payload)
    if len(mv) < 8:
        raise ValueError("Truncated binary execute response")
    (meta_len,) = struct.unpack_from("!I", mv, 0)
    pos = 4 + meta_len
    meta = json.loads(bytes(mv[4:pos]).decode("utf-8"))
    (n_images,) = struct.unpack_from("!I", mv, pos)
    pos += 4
    images: list[bytes] = []
    for _ in range(n_images):
        (img_len,) = struct.unpack_from("!I", mv, pos)
        pos += 4
        images.append(bytes(mv[pos : pos + img_len]))
        pos += img_len
    return meta, images


# ---------------------------------------------------------------------------
# Length-prefixed binary framing over Unix domain socket
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = conn.recv(n - len(chunks))
        if not part:
            raise EOFError("worker socket closed")
        chunks.extend(part)
    return bytes(chunks)


def _send_msg(conn: socket.socket, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(data)) + data)


def _recv_msg(conn: socket.socket) -> Any:
    (size,) = struct.unpack("!I", _recv_exact(conn, 4))
    return pickle.loads(_recv_exact(conn, size))


async def _async_send(writer: asyncio.StreamWriter, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    writer.write(struct.pack("!I", len(data)) + data)
    await writer.drain()


async def _async_recv(reader: asyncio.StreamReader) -> Any:
    header = await reader.readexactly(4)
    (size,) = struct.unpack("!I", header)
    body = await reader.readexactly(size)
    return pickle.loads(body)


# ---------------------------------------------------------------------------
# Persistent GPU simulator worker subprocess
# ---------------------------------------------------------------------------


def _configure_worker_gpu(environment: str, gpu: int | None) -> None:
    if gpu is None:
        return
    if environment in {"libero", "robocasa", "metaworld"}:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def _preload_simulator(environment: str, assets_path: str | None) -> None:
    """Import heavy simulator libraries once so episode opens stay warm."""
    if environment == "libero":
        os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import mujoco  # noqa: F401

        from robots.rl.envs import libero  # noqa: F401
    elif environment == "metaworld":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import metaworld  # noqa: F401
        import mujoco  # noqa: F401

        import robots.rl.envs.metaworld  # noqa: F401
    elif environment == "robotwin":
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        if assets_path:
            os.environ["ROBOTWIN_ASSETS_PATH"] = assets_path
            os.environ["ROBOTWIN_ASSETS_ROOT"] = assets_path
        from robots.robotwin import env_server  # noqa: F401
    elif environment == "robodojo":
        if assets_path:
            os.environ["ROBODOJO_ASSETS_ROOT"] = assets_path


class _WorkerSessionHost:
    """Owns one active simulator scene + RLToolkit inside a worker process."""

    def __init__(
        self,
        environment: str,
        sam3_endpoint: str | None,
        sam3_timeout_s: float,
        assets_path: str | None,
        libero_type: str | None,
        gpu: int | None,
    ) -> None:
        self.environment = environment
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.gpu = gpu
        self._sam3 = None
        self._env = None
        self._daemon = None
        self._toolkit = None
        self._robolab_runtime = None
        self._cached_libero = None

    def start(self, *, scratch_dir: Path | None = None) -> None:
        """Start any runtime owned for the lifetime of this worker."""
        if self.environment == "robolab":
            from robots.robolab.episode_server import RoboLabEpisodeRuntime

            self._robolab_runtime = RoboLabEpisodeRuntime(
                cuda_device=self.gpu, scratch_dir=scratch_dir
            )

    def _get_sam3(self):
        if self._sam3 is None and self.sam3_endpoint:
            from rpent.robots.components.sam3_client import Sam3Client
            from rpent.utils.rpc import make_rpc_client

            self._sam3 = Sam3Client(
                make_rpc_client(self.sam3_endpoint), timeout_s=self.sam3_timeout_s
            )
        return self._sam3

    def _build_env(
        self,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ):
        env_name = self.environment
        if env_name == "metaworld":
            from robots.rl.envs.metaworld import LocalMetaWorldEnv

            seed = int(
                task.get("seed", task.get("task_index", task.get("init_state_id", 0)))
            )
            return LocalMetaWorldEnv(
                task_name=str(task["task_name"]),
                index=seed,
                max_episode_steps=max_episode_steps,
                task_language=task.get("task_language"),
            )
        if env_name == "libero":
            from robots.rl.envs.libero import LocalLiberoEnv

            suite = str(task["suite"])
            task_id = int(task["task"])
            seed = int(task["seed"])
            ltype = task.get("libero_type") or self.libero_type
            want_key = LocalLiberoEnv.resolve_cache_key(
                suite=suite,
                task=task_id,
                seed=seed,
                libero_type=ltype,
                record_artifacts=record_artifacts,
            )
            if (
                self._cached_libero is not None
                and getattr(self._cached_libero, "cache_key", None) == want_key
            ):
                self._cached_libero.reset_episode(
                    seed=seed, max_episode_steps=max_episode_steps
                )
                return self._cached_libero
            if self._cached_libero is not None:
                try:
                    self._cached_libero.close()
                finally:
                    self._cached_libero = None
                gc.collect()
                _malloc_trim()
            env = LocalLiberoEnv(
                suite=suite,
                task=task_id,
                seed=seed,
                libero_type=ltype,
                max_episode_steps=max_episode_steps,
                record_artifacts=record_artifacts,
            )
            self._cached_libero = env
            return env
        if env_name == "robotwin":
            from robots.rl.envs.robotwin import LocalRoboTwinEnv

            assets = str(task.get("assets_path") or self.assets_path or "")
            if not assets:
                raise ValueError("RoboTwin worker requires --assets-path")
            return LocalRoboTwinEnv(
                task_name=str(task["task_name"]),
                task_config=str(task.get("task_config", "demo_randomized")),
                seed=int(task["seed"]),
                assets_path=assets,
                max_episode_steps=max_episode_steps,
                record_artifacts=record_artifacts,
            )
        if env_name == "robocasa":
            return self._spawn_remote_env(
                "robots/robocasa/env_server.py",
                [
                    "--task-name",
                    str(task["task_name"]),
                    "--split",
                    str(task.get("split", "target")),
                    "--seed",
                    str(int(task["seed"])),
                    "--camera-h",
                    "1024",
                    "--camera-w",
                    "1024",
                ],
                lambda rpc: __import__(
                    "robots.robocasa.env_client", fromlist=["RoboCasaEnvClient"]
                ).RoboCasaEnvClient(rpc),
            )
        if env_name == "robodojo":
            task_name = str(task["task_name"])
            layout = int(task.get("layout", 0))
            seed = int(task["seed"])
            env_cfg_type = str(task.get("env_cfg_type", "arx_x5"))
            assets = task.get("assets_path") or self.assets_path
            if assets:
                os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets)
            source_root = (
                task.get("source_root")
                or task.get("robodojo_source_root")
                or os.environ.get("ROBODOJO_SOURCE_ROOT")
            )
            script_args = [
                "--task",
                task_name,
                "--layout",
                str(layout),
                "--seed",
                str(seed),
                "--env-cfg-type",
                env_cfg_type,
                "--max-episode-steps",
                str(max_episode_steps),
                "--mode",
                "eval-fair",
                "--episode-protocol",
                "--headless",
                "--enable_cameras",
            ]
            if source_root:
                script_args.extend(["--source-root", str(source_root)])
            expected_meta = {
                "action_protocol_version": 1,
                "task": task_name,
                "layout": layout,
                "seed": seed,
                "env_cfg_type": env_cfg_type,
                "device_id": int(self.gpu) if self.gpu is not None else 0,
                "num_envs": 1,
                "max_episode_steps": max_episode_steps,
                "random": False,
                "episode_protocol": True,
                "mode": "eval-fair",
            }
            return self._spawn_remote_env(
                "robots/robodojo/env_server.py",
                script_args,
                lambda rpc: __import__(
                    "robots.robodojo.env_client", fromlist=["RoboDojoEnvClient"]
                ).RoboDojoEnvClient(
                    rpc,
                    expected_meta=expected_meta,
                    record_vpp2_history=False,
                ),
            )
        if env_name == "robolab":
            assert self._robolab_runtime is not None
            return self._robolab_runtime.open_episode(
                task=str(task["task_name"]),
                seed=int(task["seed"]),
                max_episode_steps=max_episode_steps,
                save_dir=Path(output_dir) / "native"
                if record_artifacts and output_dir
                else None,
            )
        raise ValueError(f"Unsupported simulator: {env_name}")

    def _spawn_remote_env(self, script: str, script_args: list[str], client_factory):
        from rpent.utils.config import get_repo_root
        from rpent.utils.daemon import ProcessDaemon
        from rpent.utils.rpc import make_rpc_client, wait_for_endpoint, wait_for_ready

        log_file = Path(tempfile.mkstemp(prefix="rpent-env-", suffix=".log")[1])
        cuda = ["--cuda-device", str(self.gpu)] if self.gpu is not None else []
        daemon = ProcessDaemon(
            name=f"{self.environment}_env",
            cmd=[
                sys.executable,
                str(get_repo_root() / script),
                *script_args,
                "--transport",
                "http",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--parent-watch",
                *cuda,
            ],
            log_path=str(log_file),
        )
        daemon.start()
        try:
            endpoint = wait_for_endpoint(daemon, timeout_s=300.0)
            rpc = make_rpc_client(endpoint)
            wait_for_ready(rpc, timeout_s=60.0)
            self._daemon = daemon
            return client_factory(rpc)
        except BaseException:
            daemon.stop()
            raise

    def open(self, req: dict[str, Any]) -> dict[str, Any]:
        self.close()
        from robots.rl.toolkit import RLToolkit, openai_tool_schemas, render_prompts

        task = dict(req["task"])
        max_episode_steps = int(req.get("max_episode_steps", 10000))
        max_actions = int(req.get("max_actions_per_call", 3))
        image_size = int(req.get("image_size", 1024))
        reasoning = bool(req.get("reasoning", True))
        record_artifacts = bool(req.get("record_artifacts", False))
        output_dir = req.get("output_dir")
        from rpent.utils.logging import init_output_dir

        init_output_dir(
            (output_dir if record_artifacts else None) or tempfile.gettempdir()
        )

        env = self._build_env(
            task,
            max_episode_steps,
            record_artifacts=record_artifacts,
            output_dir=output_dir,
        )
        self._env = env
        runtime_kwargs: dict[str, Any] = {
            "env": env,
            "sam3_client": self._get_sam3(),
            "max_episode_steps": max_episode_steps,
        }
        toolkit = RLToolkit(
            runtime_kwargs=runtime_kwargs,
            environment=self.environment,
            output_dir=output_dir,
            record_artifacts=record_artifacts,
            image_size=image_size,
            max_actions_per_call=max_actions,
            reasoning=reasoning,
        )
        self._toolkit = toolkit
        sys_prompt, usr_msg = render_prompts(
            self.environment, reasoning=reasoning, max_actions_per_call=max_actions
        )
        init_obs = toolkit.initial_observation()
        init_state_id = task.get("init_state_id")
        if init_state_id is None and self.environment == "robolab":
            init_state_id = int(task["seed"])
        if init_state_id is None and self.environment == "robodojo":
            init_state_id = int(task.get("layout", task.get("seed", 0)))
        if init_state_id is None and hasattr(env, "last_info"):
            init_state_id = env.last_info.get("init_state_id", task.get("seed"))
        return {
            "environment": self.environment,
            "system_prompt": sys_prompt,
            "user_message": usr_msg,
            "tools": openai_tool_schemas(toolkit.list_tools()),
            "initial_observation": init_obs.to_text(),
            "init_state_id": init_state_id,
            "done": toolkit.completion_result() is not None,
            "success": bool(toolkit.solved()),
            "truncated": bool(toolkit.truncated),
        }

    def execute(self, req: dict[str, Any]) -> dict[str, Any]:
        if self._toolkit is None:
            raise RuntimeError("No active session in worker")
        result = self._toolkit.execute_tool(req["name"], req["arguments"])
        return {
            "text": result.to_text(),
            "images": [bytes(img) for img in result.images],
            "done": self._toolkit.completion_result() is not None,
            "success": bool(self._toolkit.solved()),
            "truncated": bool(self._toolkit.truncated),
            "infrastructure_error": self._toolkit.infrastructure_error,
            "sam3_service_errors": list(self._toolkit.sam3_service_errors),
        }

    def close(self) -> dict[str, Any]:
        try:
            if self._toolkit is not None:
                self._toolkit.close()
        finally:
            self._toolkit = None
            if self._robolab_runtime is not None:
                self._env = None
                self._robolab_runtime.close_episode()
        if self._env is not None:
            if self._env is self._cached_libero:
                self._env = None
            else:
                try:
                    self._env.close()
                finally:
                    self._env = None
        if self._daemon is not None:
            try:
                self._daemon.stop()
            finally:
                self._daemon = None
        gc.collect()
        _malloc_trim()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_initialized():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass
        return {"closed": True}

    def shutdown(self) -> None:
        """Close the session and release process-owned simulators."""
        try:
            self.close()
        finally:
            if self._cached_libero is not None:
                try:
                    self._cached_libero.close()
                finally:
                    self._cached_libero = None
            if self._robolab_runtime is not None:
                self._robolab_runtime.close()


def _run_worker(args: argparse.Namespace) -> None:
    _configure_worker_gpu(args.env, args.gpu)
    _preload_simulator(args.env, args.assets_path)
    host = _WorkerSessionHost(
        environment=args.env,
        sam3_endpoint=args.sam3_endpoint,
        sam3_timeout_s=args.sam3_timeout_s,
        assets_path=args.assets_path,
        libero_type=args.libero_type,
        gpu=args.gpu,
    )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        host.start(scratch_dir=Path(args.socket).parent / f"worker-{args.worker_id}")
        sock.connect(args.socket)
        _send_msg(
            sock,
            {"ready": True, "worker_id": args.worker_id, "pid": os.getpid()},
        )
        while True:
            try:
                cmd = _recv_msg(sock)
            except EOFError:
                break
            op = cmd.get("op")
            if op == "shutdown":
                host.close()
                _send_msg(sock, {"ok": True, "result": {"shutdown": True}})
                break
            try:
                if op == "open":
                    result = host.open(cmd)
                elif op == "execute":
                    result = host.execute(cmd)
                elif op == "close":
                    result = host.close()
                else:
                    raise ValueError(f"Unknown worker op: {op}")
                _send_msg(sock, {"ok": True, "result": result})
            except Exception as exc:
                _send_msg(
                    sock,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                )
    finally:
        try:
            host.shutdown()
        finally:
            sock.close()


# ---------------------------------------------------------------------------
# Async Warm Pool Manager + FastAPI App
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class _WorkerHandle:
    worker_id: int
    gpu: int | None
    proc: subprocess.Popen
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    episodes: int = 0
    busy: bool = False
    alive: bool = True
    replaced: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    scratch_dir: Path | None = None
    last_task_key: Any = None

    async def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            self.busy = True
            try:
                await _async_send(self.writer, payload)
                reply = await _async_recv(self.reader)
            except BaseException:
                self.alive = False
                raise
            finally:
                self.busy = False
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "worker error"))
        return reply["result"]

    def kill(self) -> None:
        self.alive = False
        try:
            self.writer.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                pid = getattr(self.proc, "pid", None)
                if isinstance(pid, int) and pid > 0:
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        self.proc.kill()
                else:
                    self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        if self.scratch_dir is not None:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)


class SimPoolCapacityError(RuntimeError):
    """Retryable GPU VRAM capacity or worker OOM/crash error (maps to HTTP 503)."""


_OOM_ERROR_TOKENS = (
    "out of memory",
    "outofmemoryerror",
    "cublas_status_alloc_failed",
    "vk_error_out_of_device_memory",
    "out_of_device_memory",
    "cannot allocate memory",
    "cuda error: out of memory",
    "alloc_failed",
    "worker crashed",
    "exited early",
)

# Default per-environment pre-open GPU VRAM guardrails:
# (min_free_vram_gb required before admitting an open, estimated_vram_gb reserved while open runs)
_DEFAULT_VRAM_POLICY_GB: dict[str, tuple[float, float]] = {
    "robotwin": (5.0, 2.0),
    "libero": (2.0, 0.8),
    "robolab": (6.0, 3.0),
    "robodojo": (6.0, 3.0),
    "metaworld": (0.0, 0.0),
    "robocasa": (0.0, 0.0),
}


def is_oom_or_crash_error(
    exc: BaseException, worker: _WorkerHandle | None = None
) -> bool:
    """Return True when an exception reflects GPU OOM or a dead worker process."""
    if worker is not None and (not worker.alive or worker.proc.poll() is not None):
        return True
    if isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _OOM_ERROR_TOKENS)


def _is_retryable_open_http_error(status_code: int, detail: str) -> bool:
    """Return True if a backend /sessions/open HTTP error warrants cross-host failover."""
    if status_code in (502, 503, 504):
        return True
    if status_code == 500:
        low = detail.lower()
        return any(tok in low for tok in _OOM_ERROR_TOKENS)
    return False


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _GpuVramMonitor:
    """Lightweight cached per-GPU free-VRAM reader (ctypes NVML with nvidia-smi fallback).

    Never imports torch or initializes a CUDA context in the pool manager process.
    """

    def __init__(
        self,
        *,
        cache_ttl_s: float = 1.0,
        provider: Callable[[], dict[int, float]] | None = None,
    ) -> None:
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._provider = provider
        self._cache: dict[int, float] = {}
        self._cache_ts: float = 0.0
        self._lock = asyncio.Lock()
        self._nvml: Any = None
        self._nvml_ready = False
        self._nvml_failed = False

    def invalidate(self) -> None:
        self._cache_ts = 0.0

    def _init_nvml(self) -> bool:
        if self._nvml_ready:
            return True
        if self._nvml_failed:
            return False
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() != 0:
                self._nvml_failed = True
                return False
            self._nvml = lib
            self._nvml_ready = True
            return True
        except Exception:
            self._nvml_failed = True
            return False

    def _query_nvml_sync(self) -> dict[int, float]:
        if not self._init_nvml():
            return {}
        lib = self._nvml
        cnt = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) != 0:
            return {}
        raw: dict[int, float] = {}
        for idx in range(cnt.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle)) != 0:
                continue
            mem = _NvmlMemory()
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                continue
            raw[idx] = float(mem.free) / (1024.0 * 1024.0)
        return self._remap_visible(raw)

    def _query_nvidia_smi_sync(self) -> dict[int, float]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0:
                return {}
            raw: dict[int, float] = {}
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    raw[int(parts[0])] = float(parts[1])
            return self._remap_visible(raw)
        except Exception:
            return {}

    @staticmethod
    def _remap_visible(raw: dict[int, float]) -> dict[int, float]:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not vis:
            return raw
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if all(p.isdigit() for p in parts):
            return {
                logical: raw[int(phys)]
                for logical, phys in enumerate(parts)
                if int(phys) in raw
            }
        return raw

    def _query_sync(self) -> dict[int, float]:
        if self._provider is not None:
            return dict(self._provider())
        res = self._query_nvml_sync()
        if res:
            return res
        return self._query_nvidia_smi_sync()

    async def get_free_mib(self, *, force: bool = False) -> dict[int, float]:
        now = time.monotonic()
        if not force and self._cache_ts > 0.0 and (now - self._cache_ts) < self.cache_ttl_s:
            return dict(self._cache)
        async with self._lock:
            now = time.monotonic()
            if not force and self._cache_ts > 0.0 and (now - self._cache_ts) < self.cache_ttl_s:
                return dict(self._cache)
            if self._provider is not None:
                data = dict(self._provider())
            else:
                data = await asyncio.to_thread(self._query_sync)
            self._cache = data
            self._cache_ts = time.monotonic()
            return dict(data)

    def shutdown(self) -> None:
        if self._nvml_ready and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_ready = False
            self._nvml = None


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
        assets_path: str | None = None,
        libero_type: str | None = None,
        max_episodes_per_worker: int = 30,
        sleepable: bool = False,
        max_concurrent_spawns: int = 16,
        log_dir: Path | None = None,
        min_free_vram_gb: float | None = None,
        open_est_vram_gb: float | None = None,
        open_vram_wait_timeout_s: float = 15.0,
        open_oom_retries: int = 3,
        open_oom_backoff_s: float = 3.0,
        vram_cache_ttl_s: float = 1.0,
        vram_provider: Callable[[], dict[int, float]] | None = None,
    ) -> None:
        self.environment = environment
        self.gpus = gpus
        self.num_workers = num_workers
        self.sim_python = sim_python
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.max_episodes_per_worker = max_episodes_per_worker
        self.sleepable = sleepable
        self.max_concurrent_spawns = max_concurrent_spawns
        self.log_dir = log_dir
        default_min_gb, default_est_gb = _DEFAULT_VRAM_POLICY_GB.get(
            environment, (0.0, 0.0)
        )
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
        self._pending_opens: dict[int, list[list[float]]] = {}
        self._pending_ref_free_mb: dict[int, float] = {}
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
        self._sessions: dict[str, _WorkerHandle] = {}
        self._session_cohorts: dict[str, str | None] = {}
        self._workers: set[_WorkerHandle] = set()
        self._next_worker_id = 0
        self._shutting_down = False
        self._sleeping = False
        self._lifecycle_lock = asyncio.Lock()
        self._spawn_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrent_spawns)
            if max_concurrent_spawns > 0
            else None
        )

    async def start(self) -> None:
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
        self, gpu: int | None, *, max_attempts: int = 3
    ) -> _WorkerHandle:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._spawn_sem is not None:
                    async with self._spawn_sem:
                        return await self._spawn_worker_impl(gpu)
                return await self._spawn_worker_impl(gpu)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts or self._shutting_down or self._sleeping:
                    raise
                logger.warning(
                    "SimPoolManager(%s) worker spawn on GPU %s failed (attempt %d/%d): %s; retrying",
                    self.environment,
                    gpu,
                    attempt,
                    max_attempts,
                    exc,
                )
                await asyncio.sleep(1.0)
        assert last_exc is not None
        raise last_exc

    async def _spawn_worker_impl(self, gpu: int | None) -> _WorkerHandle:
        wid = self._next_worker_id
        self._next_worker_id += 1
        scratch_dir = (
            self._sock_dir / f"worker-{wid}" if self.environment == "robolab" else None
        )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = (
            loop.create_future()
        )
        self._ready_waiters[wid] = waiter

        cmd = [
            self.sim_python,
            "-m",
            "robots.rl.server",
            "worker",
            "--env",
            self.environment,
            "--socket",
            str(self._sock_path),
            "--worker-id",
            str(wid),
            "--sam3-timeout-s",
            str(self.sam3_timeout_s),
        ]
        if gpu is not None:
            cmd.extend(["--gpu", str(gpu)])
        if self.sam3_endpoint:
            cmd.extend(["--sam3-endpoint", self.sam3_endpoint])
        if self.assets_path:
            cmd.extend(["--assets-path", self.assets_path])
        if self.libero_type:
            cmd.extend(["--libero-type", self.libero_type])

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MALLOC_ARENA_MAX", "2")

        log_fh = subprocess.DEVNULL
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_fh = (self.log_dir / f"{self.environment}_worker_{wid}.log").open("ab")

        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        if log_fh is not subprocess.DEVNULL:
            log_fh.close()

        try:
            deadline = loop.time() + 240.0
            while not waiter.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError(
                        f"{self.environment} worker {wid} on GPU {gpu} timed out waiting for ready"
                    )
                rc = proc.poll()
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
            reader, writer = waiter.result()
            if self._sleeping or self._shutting_down:
                writer.close()
                raise asyncio.CancelledError(
                    "SimPoolManager entered sleep/shutdown during spawn"
                )
        except BaseException:
            self._ready_waiters.pop(wid, None)
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            finally:
                if scratch_dir is not None:
                    shutil.rmtree(scratch_dir, ignore_errors=True)
            raise
        handle = _WorkerHandle(wid, gpu, proc, reader, writer, scratch_dir=scratch_dir)
        self._workers.add(handle)
        await self._idle.put(handle)
        return handle

    async def _replace_worker(self, handle: _WorkerHandle) -> None:
        if handle.replaced:
            return
        handle.replaced = True
        self._workers.discard(handle)
        handle.kill()
        if not self._shutting_down and not self._sleeping:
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

    def _extract_task_key(self, req: dict[str, Any]) -> Any:
        task = req.get("task")
        if not isinstance(task, dict):
            return None
        if self.environment == "libero" and "suite" in task and "task" in task:
            return ("libero", str(task["suite"]), int(task["task"]))
        return None

    async def _acquire_idle_worker(
        self,
        is_disconnected=None,
        *,
        avoid_gpus: set[int] | None = None,
        task_key: Any = None,
    ) -> tuple[_WorkerHandle, list[float] | None]:
        """Acquire a live idle worker preferring the GPU with the most free VRAM.

        Applies pre-open VRAM admission gating (with in-flight open reservation)
        when ``min_free_vram_mb > 0`` and GPU telemetry is available.
        """
        vram_wait_start: float | None = None
        last_wait_log = 0.0
        avoid = avoid_gpus or set()
        want_vram = bool(self.gpus) and (
            self.min_free_vram_mb > 0.0 or len(set(self.gpus)) > 1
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

            if self._idle.empty():
                try:
                    first = await asyncio.wait_for(self._idle.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if not first.alive or first.proc.poll() is not None:
                    asyncio.create_task(self._replace_worker(first))
                    continue
                self._idle.put_nowait(first)

            free_mib = (
                await self._vram_monitor.get_free_mib()
                if want_vram
                else {}
            )

            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError(
                    "Client disconnected upon acquiring worker"
                )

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

            chosen: _WorkerHandle | None = None
            has_gpu_telemetry = bool(free_mib) and any(
                w.gpu is not None and w.gpu in free_mib for w in live_candidates
            )

            if has_gpu_telemetry:
                self._reconcile_pending_vram(free_mib)

                def _eff_free(w: _WorkerHandle) -> float:
                    if w.gpu is None or w.gpu not in free_mib:
                        return float("inf")
                    return free_mib[w.gpu] - self._pending_vram_for_gpu(w.gpu)

                if self.min_free_vram_mb > 0.0:
                    eligible = [
                        w
                        for w in live_candidates
                        if w.gpu is None
                        or w.gpu not in free_mib
                        or _eff_free(w) >= self.min_free_vram_mb
                    ]
                else:
                    eligible = live_candidates

                if not eligible:
                    idle_gpus = sorted({w.gpu for w in live_candidates if w.gpu is not None})
                    for cand in live_candidates:
                        self._idle.put_nowait(cand)
                    now = time.monotonic()
                    if vram_wait_start is None:
                        vram_wait_start = now
                        self._vram_waits += 1
                    waited = now - vram_wait_start
                    if waited >= self.open_vram_wait_timeout_s:
                        eff_snap = {
                            g: round(free_mib[g] - self._pending_vram_for_gpu(g), 0)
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

                # Prefer GPUs not in avoid_gpus, then warm task-affinity matches,
                # then highest effective free VRAM.
                chosen = max(
                    eligible,
                    key=lambda w: (
                        0 if (w.gpu is not None and w.gpu in avoid) else 1,
                        1 if (task_key is not None and w.last_task_key == task_key) else 0,
                        _eff_free(w),
                    ),
                )
            else:
                non_avoid = [
                    w for w in live_candidates if w.gpu is None or w.gpu not in avoid
                ]
                pool = non_avoid if non_avoid else live_candidates
                matched = (
                    [w for w in pool if w.last_task_key == task_key]
                    if task_key is not None
                    else []
                )
                chosen = matched[0] if matched else pool[0]

            for cand in live_candidates:
                if cand is not chosen:
                    self._idle.put_nowait(cand)

            reserve_token: list[float] | None = None
            if chosen.gpu is not None and self.open_est_vram_mb > 0.0:
                reserve_token = [self.open_est_vram_mb]
                self._pending_opens.setdefault(chosen.gpu, []).append(reserve_token)
                if chosen.gpu in free_mib:
                    self._pending_ref_free_mb[chosen.gpu] = free_mib[chosen.gpu]
            return chosen, reserve_token

    @property
    def _pending_open_vram_mb(self) -> dict[int, float]:
        return {
            gpu: total
            for gpu, tokens in self._pending_opens.items()
            if (total := sum(t[0] for t in tokens)) > 1e-6
        }

    def _pending_vram_for_gpu(self, gpu: int) -> float:
        tokens = self._pending_opens.get(gpu)
        if not tokens:
            return 0.0
        return sum(t[0] for t in tokens)

    def _reconcile_pending_vram(self, free_mib: dict[int, float]) -> None:
        """Drain in-flight VRAM reservations as actual NVML free VRAM drops.

        Prevents double-counting once an opening worker has already allocated
        its GPU memory (which NVML ``free_mib`` already reflects).
        """
        for gpu, tokens in list(self._pending_opens.items()):
            if not tokens or gpu not in free_mib:
                continue
            cur_free = free_mib[gpu]
            ref_free = self._pending_ref_free_mb.get(gpu)
            if ref_free is not None:
                materialized_drop = max(0.0, ref_free - cur_free)
                if materialized_drop > 0.0:
                    remaining_drop = materialized_drop
                    for token in tokens:
                        if remaining_drop <= 0.0:
                            break
                        absorbed = min(token[0], remaining_drop)
                        token[0] -= absorbed
                        remaining_drop -= absorbed
            self._pending_ref_free_mb[gpu] = cur_free

    def _release_open_vram_reservation(
        self, gpu: int | None, reserve_token: list[float] | None
    ) -> None:
        if gpu is None or reserve_token is None:
            return
        tokens = self._pending_opens.get(gpu)
        if not tokens:
            return
        try:
            tokens.remove(reserve_token)
        except ValueError:
            pass
        if not tokens:
            self._pending_opens.pop(gpu, None)
            self._pending_ref_free_mb.pop(gpu, None)

    async def open_session(
        self, req: dict[str, Any], *, is_disconnected=None
    ) -> dict[str, Any]:
        if self._sleeping:
            raise RuntimeError("SimPoolManager is sleeping; call /pool/wake first")
        task_key = self._extract_task_key(req)
        avoid_gpus: set[int] = set()
        for attempt in range(self.open_oom_retries + 1):
            worker, reserve_token = await self._acquire_idle_worker(
                is_disconnected, avoid_gpus=avoid_gpus, task_key=task_key
            )
            sid = uuid4().hex
            cohort_id = req.get("cohort_id")
            self._sessions[sid] = worker
            self._session_cohorts[sid] = cohort_id
            try:
                try:
                    result = await worker.rpc({"op": "open", **req})
                finally:
                    self._release_open_vram_reservation(worker.gpu, reserve_token)
                if sid not in self._sessions or worker.replaced:
                    raise asyncio.CancelledError("Session closed during open")
                if is_disconnected is not None and await is_disconnected():
                    await self.close_session(sid)
                    raise asyncio.CancelledError("Client disconnected during open")
                if task_key is not None:
                    worker.last_task_key = task_key
                return {"session_id": sid, **result}
            except asyncio.CancelledError:
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                asyncio.create_task(self._replace_worker(worker))
                raise
            except Exception as exc:
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                if is_oom_or_crash_error(exc, worker):
                    # Immediately kill + respawn OOM/crashed worker to free GPU memory.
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
                    try:
                        await worker.rpc({"op": "close"})
                        if not worker.replaced and worker.alive:
                            await self._idle.put(worker)
                    except Exception:
                        asyncio.create_task(self._replace_worker(worker))
                else:
                    asyncio.create_task(self._replace_worker(worker))
                raise
        raise AssertionError("unreachable")

    async def execute(
        self, sid: str, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        worker = self._sessions.get(sid)
        if worker is None:
            raise KeyError(f"Unknown session {sid}")
        try:
            return await worker.rpc(
                {"op": "execute", "name": name, "arguments": arguments}
            )
        except Exception as exc:
            if is_oom_or_crash_error(exc, worker):
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._oom_failures += 1
                self._vram_monitor.invalidate()
                asyncio.create_task(self._replace_worker(worker))
                raise SimPoolCapacityError(
                    f"SimPoolManager({self.environment}) worker OOM/crash during "
                    f"execute on GPU {worker.gpu}: {exc}"
                ) from exc
            raise

    async def close_cohort(self, cohort_id: str) -> dict[str, Any]:
        sids = [
            sid for sid, cid in list(self._session_cohorts.items()) if cid == cohort_id
        ]
        if sids:
            await asyncio.gather(
                *(self.close_session(sid) for sid in sids), return_exceptions=True
            )
        return {"cohort_id": cohort_id, "closed": len(sids)}

    async def close_session(self, sid: str) -> dict[str, Any]:
        self._session_cohorts.pop(sid, None)
        worker = self._sessions.pop(sid, None)
        if worker is None:
            return {"closed": False, "already_closed": True}
        worker.episodes += 1
        at_limit = 0 < self.max_episodes_per_worker <= worker.episodes
        unavailable = not worker.alive or worker.busy or worker.proc.poll() is not None
        if (
            worker.replaced
            or unavailable
            or (at_limit and self.environment != "robolab")
        ):
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}
        try:
            # A healthy RoboLab worker finalizes its native recorder and
            # episode artifacts before the application is recycled.
            await asyncio.wait_for(worker.rpc({"op": "close"}), timeout=30.0)
            if at_limit:
                asyncio.create_task(self._replace_worker(worker))
                return {"closed": True, "recycled": True}
            if not worker.replaced and worker.alive:
                await self._idle.put(worker)
            return {"closed": True, "recycled": False}
        except Exception:
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}

    async def sleep(self) -> dict[str, Any]:
        """Release all GPU workers on sleepable collocated nodes before training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            self._sleeping = True
            if self._sessions:
                await asyncio.gather(
                    *(self.close_session(sid) for sid in list(self._sessions)),
                    return_exceptions=True,
                )
            while not self._idle.empty():
                try:
                    self._idle.get_nowait()
                except asyncio.QueueEmpty:
                    break
            for worker in list(self._workers):
                worker.replaced = True
                worker.kill()
            self._workers.clear()
            self._sessions.clear()
            self._session_cohorts.clear()
            logger.info(
                "SimPoolManager(%s) asleep: 0 GPU workers resident", self.environment
            )
            return self.health()

    async def wake(self) -> dict[str, Any]:
        """Respawn warm GPU workers on sleepable collocated nodes after training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            if not self._sleeping and len(self._workers) >= self.num_workers:
                return self.health()
            self._sleeping = False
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
        return {
            "ok": True,
            "environment": self.environment,
            "workers_target": self.num_workers,
            "workers_total": len(self._workers),
            "workers_idle": self._idle.qsize(),
            "active_sessions": len(self._sessions),
            "sleepable": self.sleepable,
            "sleeping": self._sleeping,
            "vram_waits": self._vram_waits,
            "oom_retries": self._oom_retries,
            "oom_failures": self._oom_failures,
        }

    async def shutdown(self) -> None:
        self._shutting_down = True
        self._vram_monitor.shutdown()
        for worker in list(self._workers):
            worker.kill()
        self._workers.clear()
        self._sessions.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if self._sock_path.exists():
            self._sock_path.unlink(missing_ok=True)
        try:
            self._sock_dir.rmdir()
        except OSError:
            pass


def create_app(manager: SimPoolManager) -> FastAPI:
    _ensure_web_deps()
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await manager.start()
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(title=f"RPent SimPool ({manager.environment})", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return manager.health()

    @app.post("/sessions/open")
    async def open_session(req: OpenRequest, request: Request):
        try:
            return await manager.open_session(
                req.model_dump(), is_disconnected=request.is_disconnected
            )
        except asyncio.CancelledError:
            raise HTTPException(status_code=499, detail="Client disconnected")
        except SimPoolCapacityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/cohorts/{cohort_id}/close")
    async def close_cohort(cohort_id: str):
        return await manager.close_cohort(cohort_id)

    @app.post("/sessions/{session_id}/execute")
    async def execute(session_id: str, req: ExecuteRequest, request: Request):
        try:
            result = await manager.execute(session_id, req.name, req.arguments)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SimPoolCapacityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        images: list[bytes] = result.pop("images", [])
        accept = request.headers.get("accept", "")
        if BINARY_EXECUTE_MEDIA_TYPE in accept or "application/octet-stream" in accept:
            return Response(
                content=pack_execute_response(result, images),
                media_type=BINARY_EXECUTE_MEDIA_TYPE,
            )
        result["images_b64"] = [base64.b64encode(img).decode("ascii") for img in images]
        return result

    @app.post("/sessions/{session_id}/close")
    async def close_session(session_id: str):
        return await manager.close_session(session_id)

    @app.post("/pool/sleep")
    async def pool_sleep():
        return await manager.sleep()

    @app.post("/pool/wake")
    async def pool_wake():
        return await manager.wake()

    return app


# ---------------------------------------------------------------------------
# Multi-Node Async SimPoolRouter (Zero-Base64 Binary Passthrough)
# ---------------------------------------------------------------------------


_IDEMPOTENT_EXECUTE_TOOLS = frozenset(
    {"view_env", "view_env_state", "segment", "back_project"}
)


def _extract_execute_tool_name(raw_body: bytes) -> str | None:
    try:
        payload = json.loads(raw_body)
    except Exception:
        return None
    if isinstance(payload, dict):
        name = payload.get("name")
        if isinstance(name, str):
            return name
    return None


class SimPoolRouter:
    """Load-balance sessions across multiple remote SimPoolManager HTTP backends."""

    def __init__(
        self,
        *,
        environment: str,
        backends: Sequence[str],
        request_timeout_s: float = 1800.0,
        failover_cooldown_s: float = 10.0,
    ) -> None:
        _ensure_web_deps()
        if not backends:
            raise ValueError("SimPoolRouter requires at least one backend URL")
        self.environment = environment
        self.backends = [url.rstrip("/") for url in backends]
        self.request_timeout_s = request_timeout_s
        self.failover_cooldown_s = max(0.0, float(failover_cooldown_s))
        self._client: Any = None
        self._client_timeout = httpx.Timeout(
            connect=30.0, read=self.request_timeout_s, write=120.0, pool=60.0
        )
        self._capacity: dict[str, int] = dict.fromkeys(self.backends, 1)
        self._reserved: dict[str, int] = dict.fromkeys(self.backends, 0)
        self._cooldown_until: dict[str, float] = dict.fromkeys(self.backends, 0.0)
        self._failovers = 0
        self._stale_conn_retries = 0
        self._sessions: dict[str, tuple[str, str | None]] = {}

    async def start(self) -> None:
        # keepalive_expiry=10s (<< server timeout_keep_alive=900s) guarantees the
        # client gracefully closes idle sockets before the server, preventing
        # half-dead CLOSE-WAIT / RemoteProtocolError races across step pauses.
        self._client = httpx.AsyncClient(
            timeout=self._client_timeout,
            limits=httpx.Limits(
                max_connections=1024,
                max_keepalive_connections=256,
                keepalive_expiry=10.0,
            ),
            trust_env=False,
        )

    async def _post_fresh(
        self,
        url: str,
        *,
        json_body: Any = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=timeout if timeout is not None else self._client_timeout,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=0),
            trust_env=False,
        ) as fresh:
            if content is not None:
                return await fresh.post(url, content=content, headers=headers)
            return await fresh.post(url, json=json_body, headers=headers)
        await self._refresh_capacities()
        logger.info(
            "SimPoolRouter(%s) ready across %d backends: total_target=%d (%s)",
            self.environment,
            len(self.backends),
            sum(self._capacity.values()),
            self._capacity,
        )

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _refresh_capacities(self) -> list[dict[str, Any]]:
        assert self._client is not None

        async def _probe(url: str) -> dict[str, Any]:
            try:
                resp = await self._client.get(f"{url}/health", timeout=15.0)
                resp.raise_for_status()
                data = resp.json()
                target = int(data.get("workers_target", data.get("workers_total", 0)))
                if target > 0:
                    self._capacity[url] = target
                return {"url": url, **data}
            except Exception as exc:
                return {
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        return list(await asyncio.gather(*(_probe(url) for url in self.backends)))

    async def health(self) -> dict[str, Any]:
        rows = await self._refresh_capacities()
        ok = all(bool(r.get("ok")) for r in rows)
        return {
            "ok": ok,
            "environment": self.environment,
            "workers_target": sum(int(r.get("workers_target", 0)) for r in rows),
            "workers_total": sum(int(r.get("workers_total", 0)) for r in rows),
            "workers_idle": sum(int(r.get("workers_idle", 0)) for r in rows),
            "active_sessions": sum(int(r.get("active_sessions", 0)) for r in rows),
            "sleepable": any(bool(r.get("sleepable")) for r in rows),
            "sleeping": any(bool(r.get("sleeping")) for r in rows),
            "failovers": self._failovers,
            "stale_conn_retries": self._stale_conn_retries,
            "backends": rows,
        }

    def _pick_backend(self, exclude: set[str] | None = None) -> str:
        now = time.monotonic()
        candidates = (
            [u for u in self.backends if u not in exclude]
            if exclude
            else self.backends
        )

        def _key(url: str) -> tuple[int, int, float, int]:
            in_cooldown = 1 if now < self._cooldown_until.get(url, 0.0) else 0
            cap = max(self._capacity.get(url, 1), 1)
            res = self._reserved.get(url, 0)
            full = 1 if res >= cap else 0
            return (in_cooldown, full, res / cap, res)

        return min(candidates, key=_key)

    async def open_session(
        self, payload: dict[str, Any], *, is_disconnected=None
    ) -> dict[str, Any]:
        assert self._client is not None
        tried: set[str] = set()
        last_exc: HTTPException | None = None

        while len(tried) < len(self.backends):
            backend = self._pick_backend(exclude=tried)
            tried.add(backend)
            self._reserved[backend] += 1
            async def _open_with_stale_retry() -> httpx.Response:
                try:
                    return await self._client.post(
                        f"{backend}/sessions/open", json=payload
                    )
                except httpx.RemoteProtocolError as exc:
                    self._stale_conn_retries += 1
                    logger.warning(
                        "SimPoolRouter(%s) stale keepalive on open to %s (%s); "
                        "retrying once on a fresh connection",
                        self.environment,
                        backend,
                        exc,
                    )
                    return await self._post_fresh(
                        f"{backend}/sessions/open", json_body=payload
                    )

            pending = asyncio.create_task(_open_with_stale_retry())
            failover_reason: str | None = None
            try:
                try:
                    while is_disconnected is not None and not pending.done():
                        await asyncio.wait({pending}, timeout=0.25)
                        if (
                            not pending.done()
                            and await is_disconnected()
                            and not pending.done()
                        ):
                            raise HTTPException(499, "Client disconnected during open")
                    resp = await pending
                except httpx.TransportError as exc:
                    logger.warning(
                        "SimPoolRouter(%s) transport error opening session on %s: %s",
                        self.environment,
                        backend,
                        exc,
                    )
                    last_exc = HTTPException(
                        status_code=503,
                        detail=f"Backend {backend} transport error on open: {exc}",
                    )
                    failover_reason = f"transport error: {exc}"
                else:
                    if resp.status_code >= 400:
                        if _is_retryable_open_http_error(resp.status_code, resp.text):
                            last_exc = HTTPException(
                                status_code=resp.status_code, detail=resp.text
                            )
                            failover_reason = f"HTTP {resp.status_code}"
                        else:
                            raise HTTPException(
                                status_code=resp.status_code, detail=resp.text
                            )
                    else:
                        data = resp.json()
                        sid = str(data["session_id"])
                        if is_disconnected is not None and await is_disconnected():
                            await self._client.post(
                                f"{backend}/sessions/{sid}/close", json={}
                            )
                            raise HTTPException(499, "Client disconnected during open")
                        self._sessions[sid] = (backend, payload.get("cohort_id"))
                        return data
            except BaseException:
                self._reserved[backend] = max(0, self._reserved[backend] - 1)
                raise
            finally:
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

            # Retryable backend failure: release reservation, cool down backend, failover.
            self._reserved[backend] = max(0, self._reserved[backend] - 1)
            if self.failover_cooldown_s > 0.0:
                self._cooldown_until[backend] = (
                    time.monotonic() + self.failover_cooldown_s
                )
            if len(tried) < len(self.backends):
                self._failovers += 1
                logger.warning(
                    "SimPoolRouter(%s) failing over open from %s (%s) to another backend",
                    self.environment,
                    backend,
                    failover_reason,
                )
                continue
            assert last_exc is not None
            raise last_exc

        assert last_exc is not None
        raise last_exc

    async def execute(
        self, session_id: str, raw_body: bytes, accept: str
    ) -> tuple[int, bytes, str]:
        assert self._client is not None
        entry = self._sessions.get(session_id)
        if entry is None:
            raise KeyError(f"Unknown session {session_id}")
        backend, _ = entry
        headers = {"Content-Type": "application/json"}
        if accept:
            headers["Accept"] = accept
        try:
            try:
                resp = await self._client.post(
                    f"{backend}/sessions/{session_id}/execute",
                    content=raw_body,
                    headers=headers,
                )
            except httpx.RemoteProtocolError as exc:
                tool_name = _extract_execute_tool_name(raw_body)
                if tool_name not in _IDEMPOTENT_EXECUTE_TOOLS:
                    raise
                self._stale_conn_retries += 1
                logger.warning(
                    "SimPoolRouter(%s) stale keepalive executing %s on %s (%s); "
                    "retrying once on a fresh connection",
                    self.environment,
                    tool_name,
                    backend,
                    exc,
                )
                resp = await self._post_fresh(
                    f"{backend}/sessions/{session_id}/execute",
                    content=raw_body,
                    headers=headers,
                )
        except httpx.TransportError as exc:
            logger.warning(
                "SimPoolRouter(%s) transport error executing session %s on %s: %s",
                self.environment,
                session_id,
                backend,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Backend {backend} transport error on execute: {exc}",
            ) from exc
        media_type = resp.headers.get("content-type", "application/json")
        return resp.status_code, resp.content, media_type

    async def close_session(self, session_id: str) -> dict[str, Any]:
        assert self._client is not None
        entry = self._sessions.pop(session_id, None)
        if entry is None:
            return {"closed": False, "already_closed": True}
        backend, _ = entry
        self._reserved[backend] = max(0, self._reserved[backend] - 1)
        try:
            try:
                resp = await self._client.post(
                    f"{backend}/sessions/{session_id}/close", json={}, timeout=60.0
                )
            except httpx.RemoteProtocolError as exc:
                self._stale_conn_retries += 1
                logger.warning(
                    "SimPoolRouter(%s) stale keepalive closing session %s on %s (%s); "
                    "retrying once on a fresh connection",
                    self.environment,
                    session_id,
                    backend,
                    exc,
                )
                resp = await self._post_fresh(
                    f"{backend}/sessions/{session_id}/close",
                    json_body={},
                    timeout=60.0,
                )
        except httpx.TransportError as exc:
            logger.warning(
                "SimPoolRouter(%s) transport error closing session %s on %s: %s",
                self.environment,
                session_id,
                backend,
                exc,
            )
            raise HTTPException(
                status_code=503,
                detail=f"Backend {backend} transport error on close: {exc}",
            ) from exc
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        return resp.json()

    async def close_cohort(self, cohort_id: str) -> dict[str, Any]:
        assert self._client is not None
        for sid, (backend, cid) in list(self._sessions.items()):
            if cid == cohort_id:
                self._sessions.pop(sid, None)
                self._reserved[backend] = max(0, self._reserved[backend] - 1)

        async def _close(url: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{url}/cohorts/{cohort_id}/close", json={}, timeout=60.0
            )
            resp.raise_for_status()
            return resp.json()

        results = await asyncio.gather(
            *(_close(url) for url in self.backends), return_exceptions=True
        )
        closed = sum(int(r.get("closed", 0)) for r in results if isinstance(r, dict))
        return {"cohort_id": cohort_id, "closed": closed}

    async def lifecycle(self, action: str) -> dict[str, Any]:
        assert self._client is not None
        assert action in ("sleep", "wake")
        timeout_s = 600.0 if action == "wake" else 120.0
        if action == "sleep":
            self._sessions.clear()
            for url in self.backends:
                self._reserved[url] = 0

        async def _call(url: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{url}/pool/{action}", json={}, timeout=timeout_s
            )
            resp.raise_for_status()
            return {"url": url, **resp.json()}

        rows = list(await asyncio.gather(*(_call(url) for url in self.backends)))
        for row in rows:
            target = int(row.get("workers_target", 0))
            if target > 0:
                self._capacity[row["url"]] = target
        return {
            "ok": all(bool(r.get("ok")) for r in rows),
            "action": action,
            "environment": self.environment,
            "workers_target": sum(int(r.get("workers_target", 0)) for r in rows),
            "workers_total": sum(int(r.get("workers_total", 0)) for r in rows),
            "workers_idle": sum(int(r.get("workers_idle", 0)) for r in rows),
            "active_sessions": sum(int(r.get("active_sessions", 0)) for r in rows),
            "sleeping": any(bool(r.get("sleeping")) for r in rows),
            "backends": rows,
        }


def create_router_app(router: SimPoolRouter) -> FastAPI:
    _ensure_web_deps()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await router.start()
        try:
            yield
        finally:
            await router.shutdown()

    app = FastAPI(
        title=f"RPent SimPoolRouter ({router.environment})", lifespan=lifespan
    )

    @app.get("/health")
    async def health():
        return await router.health()

    @app.post("/sessions/open")
    async def open_session(req: OpenRequest, request: Request):
        return await router.open_session(
            req.model_dump(), is_disconnected=request.is_disconnected
        )

    @app.post("/cohorts/{cohort_id}/close")
    async def close_cohort(cohort_id: str):
        return await router.close_cohort(cohort_id)

    @app.post("/sessions/{session_id}/execute")
    async def execute(session_id: str, request: Request):
        raw_body = await request.body()
        accept = request.headers.get("accept", "")
        try:
            status_code, content, media_type = await router.execute(
                session_id, raw_body, accept
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content=content, status_code=status_code, media_type=media_type)

    @app.post("/sessions/{session_id}/close")
    async def close_session(session_id: str):
        return await router.close_session(session_id)

    @app.post("/pool/sleep")
    async def pool_sleep():
        return await router.lifecycle("sleep")

    @app.post("/pool/wake")
    async def pool_wake():
        return await router.lifecycle("wake")

    return app


def _raise_nofile_limit(target: int = 1048576) -> None:
    """Raise soft RLIMIT_NOFILE up to ``min(target, hard)`` for high-concurrency pools."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


def main() -> None:
    _raise_nofile_limit()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_serve = sub.add_parser("serve", help="Run the HTTP warm worker pool server")
    p_serve.add_argument(
        "--env",
        choices=("libero", "robotwin", "robocasa", "robodojo", "metaworld", "robolab"),
        required=True,
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, required=True)
    p_serve.add_argument("--gpus", type=int, nargs="*", default=[])
    p_serve.add_argument("--workers", type=int, default=4)
    p_serve.add_argument("--sim-python", default=sys.executable)
    p_serve.add_argument("--sam3-endpoint", default=None)
    p_serve.add_argument("--sam3-timeout-s", type=float, default=120.0)
    p_serve.add_argument("--assets-path", default=None)
    p_serve.add_argument("--libero-type", default=None)
    p_serve.add_argument("--max-episodes-per-worker", type=int, default=30)
    p_serve.add_argument("--sleepable", action="store_true")
    p_serve.add_argument("--max-concurrent-spawns", type=int, default=16)
    p_serve.add_argument("--min-free-vram-gb", type=float, default=None)
    p_serve.add_argument("--open-est-vram-gb", type=float, default=None)
    p_serve.add_argument("--open-vram-wait-timeout-s", type=float, default=15.0)
    p_serve.add_argument("--open-oom-retries", type=int, default=3)
    p_serve.add_argument("--open-oom-backoff-s", type=float, default=3.0)
    p_serve.add_argument("--log-dir", type=Path, default=None)

    p_router = sub.add_parser(
        "router", help="Run a multi-host SimPoolRouter over remote SimPoolManagers"
    )
    p_router.add_argument(
        "--env",
        choices=("libero", "robotwin", "robocasa", "robodojo", "metaworld", "robolab"),
        required=True,
    )
    p_router.add_argument("--host", default="127.0.0.1")
    p_router.add_argument("--port", type=int, required=True)
    p_router.add_argument("--backends", nargs="+", required=True)
    p_router.add_argument("--request-timeout-s", type=float, default=1800.0)
    p_router.add_argument("--failover-cooldown-s", type=float, default=10.0)

    p_worker = sub.add_parser("worker", help="Internal persistent GPU worker process")
    p_worker.add_argument(
        "--env",
        choices=("libero", "robotwin", "robocasa", "robodojo", "metaworld", "robolab"),
        required=True,
    )
    p_worker.add_argument("--socket", required=True)
    p_worker.add_argument("--worker-id", type=int, default=0)
    p_worker.add_argument("--gpu", type=int, default=None)
    p_worker.add_argument("--sam3-endpoint", default=None)
    p_worker.add_argument("--sam3-timeout-s", type=float, default=120.0)
    p_worker.add_argument("--assets-path", default=None)
    p_worker.add_argument("--libero-type", default=None)

    args = parser.parse_args()
    if args.mode == "worker":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        _run_worker(args)
        return
    _ensure_web_deps()
    if args.mode == "router":
        router = SimPoolRouter(
            environment=args.env,
            backends=args.backends,
            request_timeout_s=args.request_timeout_s,
            failover_cooldown_s=args.failover_cooldown_s,
        )
        app = create_router_app(router)
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level="warning",
            backlog=2048,
            timeout_keep_alive=900,
        )
        return

    if args.env == "robolab":
        from robots.robolab.access import require_isaac_eula

        require_isaac_eula()

    manager = SimPoolManager(
        environment=args.env,
        gpus=args.gpus,
        num_workers=args.workers,
        sim_python=args.sim_python,
        sam3_endpoint=args.sam3_endpoint,
        sam3_timeout_s=args.sam3_timeout_s,
        assets_path=args.assets_path,
        libero_type=args.libero_type,
        max_episodes_per_worker=args.max_episodes_per_worker,
        sleepable=args.sleepable,
        max_concurrent_spawns=args.max_concurrent_spawns,
        min_free_vram_gb=args.min_free_vram_gb,
        open_est_vram_gb=args.open_est_vram_gb,
        open_vram_wait_timeout_s=args.open_vram_wait_timeout_s,
        open_oom_retries=args.open_oom_retries,
        open_oom_backoff_s=args.open_oom_backoff_s,
        log_dir=args.log_dir,
    )
    app = create_app(manager)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        backlog=2048,
        timeout_keep_alive=900,
    )


if __name__ == "__main__":
    main()
