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

"""Multi-GPU / multi-node warm simulator pool manager, router, and FastAPI server."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # http_app
    "ExecuteRequest": ("robots.rl.pool.http_app", "ExecuteRequest"),
    "OpenRequest": ("robots.rl.pool.http_app", "OpenRequest"),
    "_encode_image_response": (
        "robots.rl.pool.http_app",
        "_encode_image_response",
    ),
    "_wants_binary": ("robots.rl.pool.http_app", "_wants_binary"),
    "create_app": ("robots.rl.pool.http_app", "create_app"),
    "create_router_app": (
        "robots.rl.pool.http_app",
        "create_router_app",
    ),
    # manager
    "SimPoolManager": ("robots.rl.pool.manager", "SimPoolManager"),
    "_WorkerHandle": ("robots.rl.pool.manager", "_WorkerHandle"),
    "_DEFAULT_VRAM_POLICY_GB": (
        "robots.rl.pool.manager",
        "_DEFAULT_VRAM_POLICY_GB",
    ),
    # router
    "SimPoolRouter": ("robots.rl.pool.router", "SimPoolRouter"),
    # vram
    "_OOM_ERROR_TOKENS": ("robots.rl.pool.vram", "_OOM_ERROR_TOKENS"),
    "SimPoolCapacityError": (
        "robots.rl.pool.vram",
        "SimPoolCapacityError",
    ),
    "_GpuVramMonitor": ("robots.rl.pool.vram", "_GpuVramMonitor"),
    "_is_retryable_open_http_error": (
        "robots.rl.pool.vram",
        "_is_retryable_open_http_error",
    ),
    "_PendingVramTracker": (
        "robots.rl.pool.vram",
        "_PendingVramTracker",
    ),
    "_VramReservation": ("robots.rl.pool.vram", "_VramReservation"),
    "is_oom_or_crash_error": (
        "robots.rl.pool.vram",
        "is_oom_or_crash_error",
    ),
    # RPent worker runtime re-exports for compatibility
    "_async_recv": ("robots.rl.pool.worker", "_async_recv"),
    "_async_send": ("robots.rl.pool.worker", "_async_send"),
    "_configure_worker_gpu": ("robots.rl.pool.worker", "_configure_worker_gpu"),
    "_preload_simulator": ("robots.rl.pool.worker", "_preload_simulator"),
    "_recv_exact": ("robots.rl.pool.worker", "_recv_exact"),
    "_recv_msg": ("robots.rl.pool.worker", "_recv_msg"),
    "_run_worker": ("robots.rl.pool.worker", "_run_worker"),
    "_send_msg": ("robots.rl.pool.worker", "_send_msg"),
    "_WorkerSessionHost": ("robots.rl.pool.worker", "_WorkerSessionHost"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val
