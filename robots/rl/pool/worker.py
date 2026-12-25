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

"""Unix-socket worker subprocess host and binary pickle IPC framing.

Can be invoked directly as ``python -m robots.rl.pool.worker`` without importing
FastAPI, Starlette, httpx, or uvicorn inside simulator worker processes.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import gc
import hashlib
import json
import os
import pickle
import resource
import signal
import socket
import struct
import sys
import tempfile
import traceback
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from robots.rl.envs.registry import all_env_names, get_env_spec
from robots.rl.pool.isaac_pear import configure_cuda_visible_devices, presize_fd_table
from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")
DEFAULT_PORT_BASE = 29000
DEFAULT_PORT_STRIDE = 16
DEFAULT_REWARD_TIMEOUT_S = 20.0


class WorkerInfrastructureError(RuntimeError):
    """A worker RPC failure whose retry classification must survive HTTP transport."""

    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(detail["message"])
        self.detail = detail
        self.retryable = detail["retryable"]


def require_reward_endpoint(endpoint: str | None) -> str:
    """Validate the HTTP base URL required by production RoboPaint workers."""
    if not endpoint or not (url := endpoint.strip()):
        raise ValueError(
            "RoboPaint requires --reward-endpoint for native terminal scoring"
        )
    try:
        parsed = urlsplit(url)
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("port must be in [1, 65535]")
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("expected an HTTP(S) base URL without a query or fragment")
    except ValueError as exc:
        raise ValueError(f"Invalid RoboPaint --reward-endpoint: {exc}") from exc
    return url


_LIBC: Any = None


def _malloc_trim() -> None:
    """Return freed glibc heap pages back to the OS on Linux hosts."""
    global _LIBC
    if sys.platform != "linux":
        return
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def _empty_cuda_cache_if_loaded() -> None:
    """Release cached PyTorch CUDA blocks ONLY if torch is already imported & initialized."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_initialized():
            cuda.empty_cache()
    except Exception:
        pass


def _sim2real_seed_for_request(
    environment: str, task: dict[str, Any], req: dict[str, Any] | None = None
) -> int:
    """Derive a deterministic GRPO-group-consistent Sim2Real seed for a session request."""
    seed_fields: dict[str, Any] = {
        "env": environment,
        "task": task.get("task_name", task.get("task")),
        "case": task.get("case"),
        "suite": task.get("suite"),
        "libero_type": task.get("libero_type"),
        "layout": task.get("layout"),
        "seed": task.get("seed", task.get("init_state_id", 0)),
    }
    if req is not None and req.get("sim2real_group_seed") is not None:
        seed_fields["group_seed"] = req.get("sim2real_group_seed")
    seed_payload = json.dumps(seed_fields, sort_keys=True, default=str)
    return int.from_bytes(
        hashlib.sha256(seed_payload.encode("utf-8")).digest()[:4], "little"
    )


def _raise_nofile_limit(target: int = 1048576) -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


def _apply_worker_cpu_affinity(worker_id: int) -> None:
    """Optionally pin this worker to a slice of host CPUs via RPENT_WORKER_CPU_CORES.

    Restricting visible CPUs via sched_setaffinity before simulator import stops
    IsaacSim / oneTBB / PhysX from spawning dozens of spin-wait threads per worker
    on high-core hosts (e.g. 168-core nodes running 40+ IsaacSim workers).
    """
    raw = os.environ.get("RPENT_WORKER_CPU_CORES", "").strip()
    if not raw or not hasattr(os, "sched_setaffinity"):
        return
    try:
        cores_per_worker = int(raw)
        if cores_per_worker <= 0:
            return
        avail = sorted(os.sched_getaffinity(0))
        if not avail or cores_per_worker >= len(avail):
            return
        offset = int(os.environ.get("RPENT_WORKER_CPU_OFFSET", "0").strip() or "0")
        start = (offset + max(0, worker_id) * cores_per_worker) % len(avail)
        chosen = {avail[(start + i) % len(avail)] for i in range(cores_per_worker)}
        os.sched_setaffinity(0, chosen)
    except (OSError, ValueError):
        pass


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
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(body)) + body)


def _recv_msg(conn: socket.socket) -> Any:
    (size,) = struct.unpack("!I", _recv_exact(conn, 4))
    return pickle.loads(_recv_exact(conn, size))


async def _async_send(writer: asyncio.StreamWriter, obj: Any) -> None:
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    writer.write(struct.pack("!I", len(body)) + body)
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
    spec = get_env_spec(environment)
    if spec.gpu_mode == "egl":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(gpu)
    else:
        configure_cuda_visible_devices(gpu)
        if environment == "robopaint" and (
            displays := os.getenv("ROBOPAINT_GPU_DISPLAYS")
        ):
            os.environ["DISPLAY"] = json.loads(displays)[str(gpu)]


def _preload_simulator(environment: str, assets_path: str | None) -> None:
    """Import heavy simulator libraries once so episode opens stay warm."""
    get_env_spec(environment).backend_cls().preload(assets_path)


@dataclass
class _ActiveSlot:
    session_id: str
    slot_id: int
    env: Any
    toolkit: Any


class _WorkerSessionHost:
    """Owns one or more active simulator scenes + RLToolkits inside a worker process.

    When ``slots_per_worker == 1`` (default), keeps backwards-compatible ``self._env``
    and ``self._toolkit`` references. When ``slots_per_worker > 1`` (IsaacSim Cohort
    workers), multiplexes up to ``slots_per_worker`` concurrent sessions by
    ``session_id`` on the worker's main thread.
    """

    def __init__(
        self,
        environment: str,
        sam3_endpoint: str | None,
        sam3_timeout_s: float,
        assets_path: str | None,
        libero_type: str | None,
        gpu: int | None,
        *,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
        port_base: int = DEFAULT_PORT_BASE,
        port_slot: int = 0,
        port_stride: int = DEFAULT_PORT_STRIDE,
        reward_endpoint: str | None = None,
        reward_timeout_s: float = DEFAULT_REWARD_TIMEOUT_S,
    ) -> None:
        self.environment = environment
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.gpu = gpu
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
        self.port_base = port_base
        self.port_slot = port_slot
        self.port_stride = port_stride
        self.reward_endpoint = reward_endpoint
        self.reward_timeout_s = reward_timeout_s
        self._spec = get_env_spec(environment)
        self._backend = self._spec.backend_cls()
        self._sam3 = None
        self._env = None
        self._daemon = None
        self._daemon_log_path: Path | None = None
        self._toolkit = None
        self._robolab_runtime = None
        self._robodojo_runtime = None
        self._sessions: dict[str, _ActiveSlot] = {}
        # Ensure template substitution (get_output_dir()) works without creating
        # per-episode run.log file descriptors when record_artifacts=False.
        import rpent.utils.logging as _rpent_logging

        if _rpent_logging._output_dir is None:
            _rpent_logging._output_dir = Path(tempfile.gettempdir())
        self._task_context: dict[str, str] = {}

    def start(self, *, scratch_dir: Path | None = None) -> None:
        """Start any runtime owned for the lifetime of this worker."""
        self._backend.start(self, scratch_dir=scratch_dir)

    def _get_sam3(self):
        if self._sam3 is None and self.sam3_endpoint:
            from components.models.sam3.client import Sam3Client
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
        session_id: str | None = None,
    ):
        open_fn = self._backend.open_episode
        if session_id is not None and getattr(
            self._backend, "supports_multi_slot", False
        ):
            return open_fn(
                self,
                task,
                max_episode_steps,
                record_artifacts=record_artifacts,
                output_dir=output_dir,
                session_id=session_id,
            )
        return open_fn(
            self,
            task,
            max_episode_steps,
            record_artifacts=record_artifacts,
            output_dir=output_dir,
        )

    def _spawn_remote_env(self, script: str, script_args: list[str], client_factory):
        from rpent.utils.config import get_repo_root
        from rpent.utils.daemon import ProcessDaemon
        from rpent.utils.rpc import make_rpc_client, wait_for_endpoint, wait_for_ready

        fd, log_path_str = tempfile.mkstemp(prefix="rpent-env-", suffix=".log")
        os.close(fd)
        log_file = Path(log_path_str)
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
            timeout_s = float(os.getenv("RPENT_BENCHMARK_STARTUP_TIMEOUT_S", "300"))
            endpoint = wait_for_endpoint(daemon, timeout_s=timeout_s)
            rpc = make_rpc_client(endpoint)
            wait_for_ready(rpc, timeout_s=60.0)
            self._daemon = daemon
            self._daemon_log_path = log_file
            return client_factory(rpc)
        except BaseException:
            daemon.stop()
            try:
                log_file.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def open(self, req: dict[str, Any]) -> dict[str, Any]:
        sid = str(req.get("session_id") or "default")
        multi_slot = self.slots_per_worker > 1 and getattr(
            self._backend, "supports_multi_slot", False
        )
        if not multi_slot:
            self.close()
        elif sid in self._sessions:
            self.close(session_id=sid)

        from robots.rl.toolkit import (
            RLToolkit,
            _action_limit,
            openai_tool_schemas,
            render_prompts,
        )

        task = dict(req["task"])
        task["_require_reuse"] = req.get("require_reuse") is True
        self._task_context = {
            key: str(task[key])
            for key in ("task_name", "dataset_version")
            if key in task
        }
        max_episode_steps = int(req.get("max_episode_steps", 10000))
        max_actions = _action_limit(self.environment, req.get("max_actions_per_call"))
        raw_image_size = req.get("image_size")
        image_size = None if raw_image_size is None else int(raw_image_size)
        reasoning = bool(req.get("reasoning", True))
        include_jaw_mm = bool(req.get("include_jaw_mm", False))
        record_artifacts = bool(req.get("record_artifacts", False))
        output_dir = req.get("output_dir")
        if self.environment == "robopaint" or (record_artifacts and output_dir):
            from rpent.utils.logging import init_output_dir

            init_output_dir(
                output_dir or tempfile.gettempdir(),
                file_log=self.environment != "robopaint",
            )

        env = self._build_env(
            task,
            max_episode_steps,
            record_artifacts=record_artifacts,
            output_dir=output_dir,
            session_id=sid if multi_slot else None,
        )
        if not multi_slot:
            self._env = env
        runtime_kwargs: dict[str, Any] = {
            "env": env,
            "sam3_client": None
            if self.environment == "robopaint"
            else self._get_sam3(),
            "max_episode_steps": max_episode_steps,
            **self._backend.toolkit_options(task),
        }

        sim2real_seed = _sim2real_seed_for_request(self.environment, task, req)
        try:
            toolkit = RLToolkit(
                runtime_kwargs=runtime_kwargs,
                environment=self.environment,
                output_dir=output_dir,
                record_artifacts=record_artifacts,
                image_size=image_size,
                native_image_size=bool(req.get("native_image_size", False)),
                max_actions_per_call=max_actions,
                reasoning=reasoning,
                include_jaw_mm=include_jaw_mm,
                sim2real=req.get("sim2real"),
                sim2real_seed=sim2real_seed,
            )
            slot_id = int(getattr(env, "slot_id", 0))
            if multi_slot:
                self._sessions[sid] = _ActiveSlot(
                    session_id=sid, slot_id=slot_id, env=env, toolkit=toolkit
                )
            else:
                self._toolkit = toolkit
            primitives = toolkit._primitives
            has_gripper = bool(
                getattr(primitives, "tool_capabilities", {}).get("gripper", True)
            )
            effective_jaw_mm = include_jaw_mm and has_gripper
            toolkit.include_jaw_mm = effective_jaw_mm
            include_orientation_cheatsheet = (
                self._spec.action_kind != "position_only"
                and has_gripper
                and not getattr(primitives, "native_joint_actions", False)
            )
            sys_prompt, usr_msg = render_prompts(
                self.environment,
                reasoning=reasoning,
                max_actions_per_call=max_actions,
                max_parallel_read_calls=int(req.get("max_parallel_read_calls", 1)),
                include_jaw_mm=effective_jaw_mm,
                include_orientation_cheatsheet=include_orientation_cheatsheet,
                max_steps_per_attempt=env.max_steps_per_attempt
                if self.environment == "robopaint"
                else 96,
                native_joint_actions=primitives.native_joint_actions,
                **primitives.episode_options(),
            )
            init_obs = toolkit.initial_observation()
            init_state_id = self._backend.extract_init_state_id(task, env)
        except BaseException:
            if multi_slot:
                self._sessions.pop(sid, None)
                close_slot = getattr(self._backend, "close_slot", None)
                if callable(close_slot):
                    try:
                        close_slot(self, sid)
                    except Exception:
                        pass
            raise

        effective_slots = int(
            getattr(
                env,
                "effective_slots",
                self.slots_per_worker if multi_slot else 1,
            )
        )
        result = {
            "environment": self.environment,
            "system_prompt": sys_prompt,
            "user_message": usr_msg,
            "tools": openai_tool_schemas(toolkit.list_tools()),
            "initial_observation": init_obs.to_text(),
            "image_cameras": [
                str(item["camera"]) for item in init_obs.data.get("images", [])
            ],
            "images": [bytes(img) for img in init_obs.images],
            "init_state_id": init_state_id,
            "effective_slots": effective_slots,
            "done": toolkit.completion_result() is not None,
            "success": bool(toolkit.solved()),
            "truncated": bool(toolkit.truncated),
            "progress_score": toolkit.progress(),
        }
        if self._spec.finalize_on_exit:
            result["finalize_on_exit"] = True
        return result

    def _resolve_toolkit(self, sid: Any) -> Any:
        if self._sessions and sid is not None:
            slot = self._sessions.get(str(sid))
            if slot is None:
                raise RuntimeError(f"No active session {sid!r} in worker")
            toolkit = slot.toolkit
        else:
            toolkit = self._toolkit
        if toolkit is None:
            raise RuntimeError("No active session in worker")
        return toolkit

    def _package_tool_receipt(self, toolkit: Any, result: Any) -> dict[str, Any]:
        infrastructure_error = toolkit.infrastructure_error
        done = toolkit.completion_result() is not None
        terminal = {}
        if self.environment == "robopaint":
            if infrastructure_error is not None:
                raise WorkerInfrastructureError(infrastructure_error)
            done = self._env.episode_ended
            if done:
                terminal = self._env.terminal_result or {}
                if not terminal or "reward" not in terminal:
                    raise WorkerInfrastructureError(
                        {
                            "kind": "unity_settle_incomplete",
                            "message": (
                                "RoboPaint episode ended without a settled terminal_result "
                                "(likely interrupted Unity teardown or export)"
                            ),
                            "retryable": True,
                        }
                    )
        return {
            **terminal,
            "text": result.to_text(),
            "images": [bytes(img) for img in result.images],
            "done": done,
            "success": bool(toolkit.solved()),
            "truncated": bool(toolkit.truncated),
            "progress_score": toolkit.progress(),
            "infrastructure_error": infrastructure_error,
            "sam3_service_errors": list(toolkit.sam3_service_errors),
        }

    def execute(self, req: dict[str, Any]) -> dict[str, Any]:
        toolkit = self._resolve_toolkit(req.get("session_id"))
        if req.get("finalize"):
            if (
                not self._spec.finalize_on_exit
                or req["name"] != "finish"
                or req["arguments"]
            ):
                raise ValueError(
                    "Evaluator finalization requires a supported session and finish with no arguments"
                )
            result = toolkit.finalize_episode()
        else:
            result = toolkit.execute_tool(req["name"], req["arguments"])
        return self._package_tool_receipt(toolkit, result)

    def execute_batch(self, req: dict[str, Any]) -> list[dict[str, Any]]:
        toolkit = self._resolve_toolkit(req.get("session_id"))
        raw_calls = req.get("calls") or []
        if not raw_calls:
            return []
        if any(c.get("finalize") for c in raw_calls):
            raise ValueError("Batch execution does not allow finalize=True")
        calls = [(str(c["name"]), dict(c.get("arguments") or {})) for c in raw_calls]
        if len(calls) > 1 and all(
            name in {"segment", "back_project"} for name, _ in calls
        ):
            results = toolkit.execute_readonly_batch(calls)
        else:
            results = [toolkit.execute_tool(name, args) for name, args in calls]
        return [self._package_tool_receipt(toolkit, res) for res in results]

    def _close_env(self) -> None:
        env, self._env = self._env, None
        if env is None or self._backend.owns_cached_env(self, env):
            return
        try:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception as exc:
            if self.environment == "robopaint":
                raise
            logger.warning("Ignoring env.close() error during worker cleanup: %r", exc)

    def close(self, *, session_id: str | None = None) -> dict[str, Any]:
        """Finalize artifacts and release all session-owned resources."""
        multi_slot = self.slots_per_worker > 1 and getattr(
            self._backend, "supports_multi_slot", False
        )
        if session_id is not None and (multi_slot or session_id in self._sessions):
            slot = self._sessions.pop(session_id, None)
            if slot is None:
                # Never fall through to whole-worker teardown when closing an
                # already-cleaned-up or failed-open session_id on a multi-slot cohort.
                return {"closed": False, "active_slots": len(self._sessions)}
            try:
                slot.toolkit.close()
            finally:
                close_slot = getattr(self._backend, "close_slot", None)
                if callable(close_slot):
                    close_slot(self, session_id)
                elif getattr(slot.env, "close", None) is not None:
                    try:
                        slot.env.close()
                    except Exception as exc:
                        logger.warning(
                            "Ignoring slot env.close() error during cleanup: %r", exc
                        )
            if not self._sessions:
                gc.collect()
                _empty_cuda_cache_if_loaded()
                _malloc_trim()
            return {"closed": True, "active_slots": len(self._sessions)}

        # Close all multi-slot sessions if closing whole worker
        if self._sessions:
            for sid in list(self._sessions):
                self.close(session_id=sid)

        with ExitStack() as resources:
            daemon_log, self._daemon_log_path = self._daemon_log_path, None
            if daemon_log is not None:

                def remove_daemon_log() -> None:
                    try:
                        Path(daemon_log).unlink(missing_ok=True)
                    except OSError:
                        pass

                resources.callback(remove_daemon_log)
            if self._daemon is not None:
                resources.callback(self._daemon.stop)
                self._daemon = None
            resources.callback(self._close_env)
            resources.callback(self._backend.close_episode, self)
            toolkit, self._toolkit = self._toolkit, None
            if toolkit is not None:
                toolkit.close()
        gc.collect()
        _empty_cuda_cache_if_loaded()
        _malloc_trim()
        result: dict[str, Any] = {"closed": True}
        if case := getattr(self._backend, "retained_case", None):
            result["retained_case"] = case
        return result

    def evict_idle(self) -> dict[str, Any]:
        """Release cached simulator memory for an idle worker."""
        if self._sessions or self._toolkit is not None or self._env is not None:
            raise RuntimeError("Only an idle worker can evict its runtime")
        self._backend.evict_idle()
        return {"evicted": True}

    def shutdown(self) -> None:
        """Close the session and release process-owned simulators."""
        try:
            self.close()
        finally:
            self._backend.shutdown(self)


def _run_worker(args: argparse.Namespace) -> None:
    _configure_worker_gpu(args.env, args.gpu)
    render_quality = getattr(args, "render_quality", None)
    if render_quality:
        os.environ["RPENT_RENDER_QUALITY"] = str(render_quality)
    curobo_endpoint = getattr(args, "curobo_endpoint", None)
    if curobo_endpoint:
        os.environ["RPENT_CUROBO_ENDPOINT"] = str(curobo_endpoint)
    _preload_simulator(args.env, args.assets_path)
    host = _WorkerSessionHost(
        environment=args.env,
        sam3_endpoint=args.sam3_endpoint,
        sam3_timeout_s=args.sam3_timeout_s,
        assets_path=args.assets_path,
        libero_type=args.libero_type,
        gpu=args.gpu,
        render_quality=render_quality,
        slots_per_worker=int(getattr(args, "slots_per_worker", 1) or 1),
        port_base=args.port_base,
        port_slot=args.port_slot,
        port_stride=args.port_stride,
        reward_endpoint=args.reward_endpoint,
        reward_timeout_s=args.reward_timeout_s,
    )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        host.start(scratch_dir=Path(args.socket).parent / f"worker-{args.worker_id}")
        sock.connect(args.socket)
        _send_msg(
            sock,
            {
                "ready": True,
                "worker_id": args.worker_id,
                "pid": os.getpid(),
                "slots_per_worker": host.slots_per_worker,
                "render_quality": host.render_quality,
            },
        )
        while True:
            try:
                cmd = _recv_msg(sock)
            except EOFError:
                break
            op = cmd.get("op")
            req_id = cmd.get("req_id")
            if op == "shutdown":
                host.close()
                reply: dict[str, Any] = {"ok": True, "result": {"shutdown": True}}
                if req_id is not None:
                    reply["req_id"] = req_id
                _send_msg(sock, reply)
                break
            try:
                if op == "open":
                    result = host.open(cmd)
                elif op == "execute":
                    result = host.execute(cmd)
                elif op == "execute_batch":
                    result = host.execute_batch(cmd)
                elif op == "close":
                    result = host.close(session_id=cmd.get("session_id"))
                elif op == "evict_idle":
                    result = host.evict_idle()
                else:
                    raise ValueError(f"Unknown worker op: {op}")
                reply = {"ok": True, "result": result}
                if req_id is not None:
                    reply["req_id"] = req_id
                _send_msg(sock, reply)
            except Exception as exc:
                detail = None
                if isinstance(exc, WorkerInfrastructureError):
                    detail = exc.detail
                elif args.env == "robopaint":
                    from robots.rl.envs.robopaint import RoboPaintError

                    if isinstance(exc, RoboPaintError):
                        detail = exc.as_dict()
                    elif op == "open" and isinstance(exc, ValueError):
                        detail = {
                            "kind": "env_setup",
                            "message": str(exc),
                            "retryable": False,
                        }
                if detail is not None:
                    _send_msg(
                        sock,
                        {
                            "ok": False,
                            "infrastructure_error": {
                                **host._task_context,
                                **detail,
                            },
                            **({"req_id": req_id} if req_id is not None else {}),
                        },
                    )
                    continue
                err_reply: dict[str, Any] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                if req_id is not None:
                    err_reply["req_id"] = req_id
                _send_msg(sock, err_reply)
    finally:
        try:
            host.shutdown()
        finally:
            sock.close()


def _build_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lightweight RPent GPU simulator worker subprocess"
    )
    parser.add_argument("--env", choices=all_env_names(), required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--sam3-endpoint", default=None)
    parser.add_argument("--sam3-timeout-s", type=float, default=120.0)
    parser.add_argument("--curobo-endpoint", default=None)
    parser.add_argument("--assets-path", default=None)
    parser.add_argument("--libero-type", default=None)
    parser.add_argument(
        "--render-quality",
        choices=("high", "fast"),
        default=None,
    )
    parser.add_argument("--slots-per-worker", type=int, default=1)
    parser.add_argument("--port-slot", type=int, default=0)
    parser.add_argument(
        "--port-base",
        type=int,
        default=DEFAULT_PORT_BASE,
        help="Start of the RoboPaint Unity port ranges",
    )
    parser.add_argument(
        "--port-stride",
        type=int,
        default=DEFAULT_PORT_STRIDE,
        help="Number of Unity ports reserved per RoboPaint worker",
    )
    parser.add_argument(
        "--reward-endpoint", default=None, help="RoboPaint reward service URL"
    )
    parser.add_argument(
        "--reward-timeout-s", type=float, default=DEFAULT_REWARD_TIMEOUT_S
    )
    return parser


def main() -> None:
    _raise_nofile_limit()
    presize_fd_table()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    parser = _build_worker_parser()
    args = parser.parse_args()
    _apply_worker_cpu_affinity(args.worker_id)
    if args.env == "robopaint":
        try:
            args.reward_endpoint = require_reward_endpoint(args.reward_endpoint)
        except ValueError as exc:
            parser.error(str(exc))
    _run_worker(args)


if __name__ == "__main__":
    main()
