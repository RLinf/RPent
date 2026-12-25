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

"""Warm HTTP simulator pool server CLI and backwards-compatible facade.

Usage:
  python -m robots.rl.pool.server serve \\
    --env libero --host 127.0.0.1 --port 28551 \\
    --gpus 4 5 6 7 --workers 8 \\
    --sim-python /path/to/libero/bin/python \\
    --sam3-endpoint http://127.0.0.1:28510
"""

from __future__ import annotations

import argparse
import resource
import signal
import sys
from pathlib import Path

from robots.rl.envs.registry import all_env_names, get_env_spec
from robots.rl.pool import (  # noqa: F401 - backwards-compatible re-exports
    _OOM_ERROR_TOKENS,
    ExecuteRequest,
    OpenRequest,
    SimPoolCapacityError,
    SimPoolManager,
    SimPoolRouter,
    _async_recv,
    _async_send,
    _configure_worker_gpu,
    _encode_image_response,
    _GpuVramMonitor,
    _is_retryable_open_http_error,
    _PendingVramTracker,
    _preload_simulator,
    _recv_exact,
    _recv_msg,
    _run_worker,
    _send_msg,
    _VramReservation,
    _wants_binary,
    _WorkerHandle,
    _WorkerSessionHost,
    create_app,
    create_router_app,
    is_oom_or_crash_error,
)
from robots.rl.pool.isaac_pear import presize_fd_table
from robots.rl.pool.manager import _DEFAULT_VRAM_POLICY_GB  # noqa: F401
from robots.rl.pool.worker import (
    DEFAULT_PORT_BASE,
    DEFAULT_PORT_STRIDE,
    DEFAULT_REWARD_TIMEOUT_S,
    require_reward_endpoint,
)
from robots.rl.protocol.wire import (  # noqa: F401
    BINARY_EXECUTE_MEDIA_TYPE,
    pack_execute_response,
    peek_execute_meta,
    unpack_execute_response,
)


def _raise_nofile_limit(target: int = 1048576) -> None:
    """Raise soft RLIMIT_NOFILE up to ``min(target, hard)`` for high-concurrency pools."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


def _add_robopaint_worker_options(parser: argparse.ArgumentParser) -> None:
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


def main() -> None:
    _raise_nofile_limit()
    presize_fd_table()
    environments = all_env_names()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_serve = sub.add_parser("serve", help="Run the HTTP warm worker pool server")
    p_serve.add_argument("--env", choices=environments, required=True)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, required=True)
    p_serve.add_argument("--gpus", type=int, nargs="*", default=[])
    p_serve.add_argument("--workers", type=int, default=4)
    p_serve.add_argument("--sim-python", default=sys.executable)
    p_serve.add_argument("--sam3-endpoint", default=None)
    p_serve.add_argument("--sam3-timeout-s", type=float, default=120.0)
    p_serve.add_argument(
        "--curobo-endpoints",
        default=None,
        help="Optional RoboTwin shared CuRobo endpoint URL or comma-separated gpu=url map.",
    )
    p_serve.add_argument("--assets-path", default=None)
    p_serve.add_argument("--libero-type", default=None)
    p_serve.add_argument("--max-episodes-per-worker", type=int, default=30)
    p_serve.add_argument("--sleepable", action="store_true")
    p_serve.add_argument("--max-concurrent-spawns", type=int, default=16)
    p_serve.add_argument("--max-concurrent-opens", type=int, default=None)
    p_serve.add_argument("--max-workers-per-case", type=int, default=None)
    p_serve.add_argument("--min-free-vram-gb", type=float, default=None)
    p_serve.add_argument("--open-est-vram-gb", type=float, default=None)
    p_serve.add_argument("--open-vram-wait-timeout-s", type=float, default=15.0)
    p_serve.add_argument("--open-oom-retries", type=int, default=3)
    p_serve.add_argument("--open-oom-backoff-s", type=float, default=3.0)
    p_serve.add_argument("--execute-rpc-timeout-s", type=float, default=None)
    p_serve.add_argument("--render-quality", choices=("high", "fast"), default=None)
    p_serve.add_argument("--slots-per-worker", type=int, default=1)
    p_serve.add_argument("--log-dir", type=Path, default=None)
    _add_robopaint_worker_options(p_serve)

    p_router = sub.add_parser(
        "router", help="Run a multi-host SimPoolRouter over remote SimPoolManagers"
    )
    p_router.add_argument("--env", choices=environments, required=True)
    p_router.add_argument("--host", default="127.0.0.1")
    p_router.add_argument("--port", type=int, required=True)
    p_router.add_argument("--backends", nargs="+", required=True)
    p_router.add_argument("--request-timeout-s", type=float, default=1800.0)
    p_router.add_argument("--failover-cooldown-s", type=float, default=10.0)

    p_worker = sub.add_parser("worker", help="Internal persistent GPU worker process")
    p_worker.add_argument("--env", choices=environments, required=True)
    p_worker.add_argument("--socket", required=True)
    p_worker.add_argument("--worker-id", type=int, default=0)
    p_worker.add_argument("--gpu", type=int, default=None)
    p_worker.add_argument("--sam3-endpoint", default=None)
    p_worker.add_argument("--sam3-timeout-s", type=float, default=120.0)
    p_worker.add_argument("--curobo-endpoint", default=None)
    p_worker.add_argument("--assets-path", default=None)
    p_worker.add_argument("--libero-type", default=None)
    p_worker.add_argument("--render-quality", choices=("high", "fast"), default=None)
    p_worker.add_argument("--slots-per-worker", type=int, default=1)
    p_worker.add_argument("--port-slot", type=int, default=0)
    _add_robopaint_worker_options(p_worker)

    args = parser.parse_args()
    if args.env == "robopaint" and args.mode != "router":
        try:
            args.reward_endpoint = require_reward_endpoint(args.reward_endpoint)
        except ValueError as exc:
            parser.error(str(exc))
    if args.mode == "worker":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        _run_worker(args)
        return
    import uvicorn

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
            timeout_keep_alive=300,
        )
        return

    spec = get_env_spec(args.env)
    if spec.pre_serve_check is not None:
        spec.pre_serve_check()

    manager = SimPoolManager(
        environment=args.env,
        gpus=args.gpus,
        num_workers=args.workers,
        sim_python=args.sim_python,
        sam3_endpoint=args.sam3_endpoint,
        sam3_timeout_s=args.sam3_timeout_s,
        curobo_endpoints=args.curobo_endpoints,
        assets_path=args.assets_path,
        libero_type=args.libero_type,
        max_episodes_per_worker=args.max_episodes_per_worker,
        sleepable=args.sleepable,
        max_concurrent_spawns=args.max_concurrent_spawns,
        max_concurrent_opens=args.max_concurrent_opens,
        max_workers_per_case=args.max_workers_per_case,
        min_free_vram_gb=args.min_free_vram_gb,
        open_est_vram_gb=args.open_est_vram_gb,
        open_vram_wait_timeout_s=args.open_vram_wait_timeout_s,
        open_oom_retries=args.open_oom_retries,
        open_oom_backoff_s=args.open_oom_backoff_s,
        execute_rpc_timeout_s=args.execute_rpc_timeout_s,
        render_quality=args.render_quality,
        slots_per_worker=args.slots_per_worker,
        log_dir=args.log_dir,
        port_base=args.port_base,
        port_stride=args.port_stride,
        reward_endpoint=args.reward_endpoint,
        reward_timeout_s=args.reward_timeout_s,
    )
    app = create_app(manager)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        backlog=2048,
        timeout_keep_alive=300,
    )


if __name__ == "__main__":
    main()
