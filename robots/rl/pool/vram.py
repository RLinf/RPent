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

"""Layer 1 NVML GPU VRAM telemetry, FIFO-reconciled reservations, and OOM detection."""

from __future__ import annotations

import asyncio
import ctypes
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class SimPoolCapacityError(RuntimeError):
    """Retryable GPU VRAM capacity or worker OOM/crash error (maps to HTTP 503)."""


_OOM_ERROR_TOKENS = (
    "retained simulator process exited before reuse",
    "out of memory",
    "outofmemoryerror",
    "cublas_status_alloc_failed",
    "vk_error_out_of_device_memory",
    "out_of_device_memory",
    "errordevicelost",
    "devicelosterror",
    "vk_error_device_lost",
    "device lost",
    "cuda error: device-side",
    "cannot allocate memory",
    "cuda error: out of memory",
    "alloc_failed",
    "worker crashed",
    "exited early",
    "scene initialization failed",
    "zero norm quaternions",
    "eef pose must be finite",
    "quaternion must be finite",
    "scene diverged",
    "physics diverged on initial state",
    "unstableerror",
    "all scene unstable",
    "physxbrokenerror",
    "rpc timed out",
)


def is_oom_or_crash_error(exc: BaseException, worker: Any = None) -> bool:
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


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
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
        entries: list[tuple[int, float, bool]] = []
        has_util_fn = hasattr(lib, "nvmlDeviceGetUtilizationRates")
        for idx in range(cnt.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(handle)) != 0:
                continue
            mem = _NvmlMemory()
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                continue
            util_ok = True
            if has_util_fn:
                util = _NvmlUtilization()
                util_ok = (
                    lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0
                )
            entries.append((idx, float(mem.free) / (1024.0 * 1024.0), util_ok))
        if any(u for _, _, u in entries) and not all(u for _, _, u in entries):
            raw = {
                cuda_ord: free_mib
                for cuda_ord, (_, free_mib, _) in enumerate(e for e in entries if e[2])
            }
        else:
            raw = {idx: free_mib for idx, free_mib, _ in entries}
        return self._remap_visible(raw)

    def _query_nvidia_smi_sync(self) -> dict[int, float]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0:
                return {}
            entries: list[tuple[int, float, bool]] = []
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdecimal():
                    util_str = parts[2] if len(parts) >= 3 else "0"
                    util_ok = util_str.replace(".", "", 1).isdecimal()
                    entries.append((int(parts[0]), float(parts[1]), util_ok))
            if any(u for _, _, u in entries) and not all(u for _, _, u in entries):
                raw = {
                    cuda_ord: free_mib
                    for cuda_ord, (_, free_mib, _) in enumerate(
                        e for e in entries if e[2]
                    )
                }
            else:
                raw = {idx: free_mib for idx, free_mib, _ in entries}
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
        if (
            not force
            and self._cache_ts > 0.0
            and (now - self._cache_ts) < self.cache_ttl_s
        ):
            return dict(self._cache)
        async with self._lock:
            now = time.monotonic()
            if (
                not force
                and self._cache_ts > 0.0
                and (now - self._cache_ts) < self.cache_ttl_s
            ):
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


@dataclass(eq=False)
class _VramReservation:
    """Identity-compared in-flight open VRAM reservation token.

    Using ``eq=False`` ensures releasing a specific concurrent open removes that
    exact token by object identity rather than accidentally removing an earlier
    FIFO token with an equal numeric ``remaining_mb``.
    """

    remaining_mb: float


class _PendingVramTracker:
    """Track in-flight ``open`` VRAM reservations with NVML FIFO-drain reconciliation.

    Prevents double-counting once an opening worker has already materialized its
    GPU allocation in NVML ``free_mib`` while still gating concurrent cold opens
    before their allocations register.
    """

    def __init__(self) -> None:
        self._pending: dict[int, list[_VramReservation]] = {}
        self._ref_free_mb: dict[int, float] = {}

    def reserve(
        self, gpu: int, amount_mb: float, free_mib: dict[int, float]
    ) -> _VramReservation:
        token = _VramReservation(remaining_mb=amount_mb)
        self._pending.setdefault(gpu, []).append(token)
        if gpu in free_mib:
            self._ref_free_mb[gpu] = free_mib[gpu]
        return token

    def pending_for_gpu(self, gpu: int) -> float:
        tokens = self._pending.get(gpu)
        if not tokens:
            return 0.0
        return sum(t.remaining_mb for t in tokens)

    def snapshot_mb(self) -> dict[int, float]:
        return {
            gpu: total
            for gpu, tokens in self._pending.items()
            if (total := sum(t.remaining_mb for t in tokens)) > 1e-6
        }

    def reconcile(self, free_mib: dict[int, float]) -> None:
        """Drain in-flight reservations FIFO as actual NVML free VRAM drops."""
        for gpu, tokens in list(self._pending.items()):
            if not tokens or gpu not in free_mib:
                continue
            cur_free = free_mib[gpu]
            ref_free = self._ref_free_mb.get(gpu)
            if ref_free is not None:
                materialized_drop = max(0.0, ref_free - cur_free)
                if materialized_drop > 0.0:
                    remaining_drop = materialized_drop
                    for token in tokens:
                        if remaining_drop <= 0.0:
                            break
                        absorbed = min(token.remaining_mb, remaining_drop)
                        token.remaining_mb -= absorbed
                        remaining_drop -= absorbed
            self._ref_free_mb[gpu] = cur_free

    def release(self, gpu: int | None, token: _VramReservation | None) -> None:
        if gpu is None or token is None:
            return
        tokens = self._pending.get(gpu)
        if not tokens:
            return
        for idx, candidate in enumerate(tokens):
            if candidate is token:
                del tokens[idx]
                break
        if not tokens:
            self._pending.pop(gpu, None)
            self._ref_free_mb.pop(gpu, None)
