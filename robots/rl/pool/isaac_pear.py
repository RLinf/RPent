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

"""PEAR-inspired IsaacSim runtime hardening (FDTable, Kit flags, OpenEXR, inotify, MPS, portable caches).

Ported cleanly from MIT Han Lab PEAR (https://github.com/mit-han-lab/pear) to eliminate:
- Linux 5.15 ``expand_files`` / ``wait_rcu_gp`` RCU grace-period stalls (``presize_fd_table``)
- Kit's 16 kHz rogue ``present`` thread spin (``present/enabled=false``)
- 384-thread static OpenEXR 3.2 pools (``shrink_openexr_pools``)
- Kernel ``inotify`` instance exhaustion (``no_inotify.c`` + ``fsWatcherEnabled=false``)
- Shared ``rtx.psodb`` / shader cache corruption & 4-min recompiles (pre-warmed template +
  per-worker ``--portable --portable-root`` isolated caches in ``/dev/shm``)
- Lavapipe LLVM CPU Vulkan ICD probing (``VK_ICD_FILENAMES=nvidia_icd.json``)
- Async RTX OptiX denoiser ``cudaDeviceSynchronize`` colliding with cuRobo CUDA graph capture
- Multi-process CUDA context time-slicing via per-GPU ``MPSDaemon``
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import fcntl
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")

FD_TABLE_TARGET_SIZE = 16384
APPS_PER_MPS_DAEMON = 16

OPENEXR_LIBRARIES = ("libcarb.imaging.plugin.so", "_omni_replicator_exrwriter.so")
OPENEXR_SET_THREAD_COUNT_SYMBOL = "_ZN7Imf_3_220setGlobalThreadCountEi"

ISAAC_KIT_CACHE_DIR_NAME = "kit"
ISAAC_XDG_RUNTIME_DIR_NAME = "xdg_runtime"
ISAAC_WORKER_CACHE_VARS: dict[str, str] = {
    "HOME": "home",
    "XDG_CACHE_HOME": "xdg_cache",
    "CUDA_CACHE_PATH": "cuda",
    "__GL_SHADER_DISK_CACHE_PATH": "glcache",
    "OPTIX_CACHE_PATH": "optix",
}
VULKAN_NVIDIA_ICD_PATHS: tuple[Path, ...] = (
    Path("/etc/vulkan/icd.d/nvidia_icd.json"),
    Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
)

DENOISER_CREATED_TOKEN = b"Creating Optix"
DENOISER_FAILED_TOKEN = b"Failed to initialize OptixDenoiserContext"
PEAR_DENOISER_KIT_FLAGS: tuple[str, ...] = (
    "--/log/level=warn",
    "--/log/outputStreamLevel=info",
    "--/log/channels/rtx.optixdenoising.plugin=info",
)

PEAR_ISAAC_KIT_FLAGS: tuple[str, ...] = (
    # IsaacLab's headless .kit misspells omni.renderer.core instead of
    # omni.kit.renderer.core, leaving Kit's present thread spinning at ~16 kHz
    # (15,926/s hrtimer_nanosleep per worker). Turning it off drops idle context
    # switches from ~16,000/s to ~0.3/s.
    "--/exts/omni.kit.renderer.core/present/enabled=false",
    # Between RL turns the worker's main thread awaits socket RPC outside Kit's
    # update loop; disable Kit's 120 s hang detector (which otherwise spawns zenity).
    "--/app/hangDetector/enabled=false",
    # Keep crash reports off the network and disable Breakpad's crash log writer
    # (which allocates inside signal handlers after heap corruption and deadlocks).
    "--/crashreporter/url=",
    "--/structuredLog/enable=false",
    "--/crashreporter/log=false",
    # Extensions ship locally inside the venv; disable online registry & fsWatcher.
    "--/app/extensions/registryEnabled=false",
    "--/app/extensions/fsWatcherEnabled=false",
    # Surface exceptions thrown inside Kit tasks instead of hanging callers forever.
    "--/plugins/carb.tasking.plugin/suppressTaskException=false",
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/app/livestream/enabled=false",
)

_CRASH_SIGNALS = (signal.SIGSEGV, signal.SIGABRT)


def presize_fd_table(target_size: int = FD_TABLE_TARGET_SIZE) -> None:
    """Grow the kernel file-descriptor table while the process is single-threaded.

    On Linux, growing ``fdtable`` inside a multi-threaded process triggers
    ``expand_files -> expand_fdtable -> synchronize_rcu()`` (``wait_rcu_gp``).
    Calling ``os.dup2(devnull_fd, last_fd, inheritable=False)`` at single-threaded
    startup allocates the full descriptor table immediately with zero RCU waits,
    and ``FD_CLOEXEC`` preserves the table capacity across ``fork()`` + ``exec()``.
    """
    if os.name != "posix":
        return
    try:
        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft_limit == resource.RLIM_INFINITY:
            cap = target_size
        else:
            cap = min(int(target_size), int(soft_limit))
        last_fd = cap - 1
        if last_fd <= 2:
            return
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            if fd < last_fd:
                os.dup2(fd, last_fd, inheritable=False)
        finally:
            os.close(fd)
    except OSError:
        pass


def configure_cuda_visible_devices(gpu: int | None) -> None:
    """Set ``CUDA_VISIBLE_DEVICES`` unless CUDA MPS already bound a GPU UUID."""
    if gpu is None:
        return
    existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY") and existing:
        return
    if existing.startswith(("GPU-", "MIG-")):
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def find_nvidia_vulkan_icd(
    candidates: tuple[Path, ...] = VULKAN_NVIDIA_ICD_PATHS,
) -> str | None:
    """Return the NVIDIA Vulkan ICD manifest path so Kit skips Lavapipe/CPU ICDs."""
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def find_venv_nvrtc(sim_python: str) -> str | None:
    """Locate ``libnvrtc.so.12`` inside ``sim_python``'s virtual environment."""
    py_path = Path(sim_python).absolute()
    if len(py_path.parents) < 2:
        return None
    venv_root = py_path.parents[1]
    matches = sorted(
        venv_root.glob(
            "lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
        )
    )
    return str(matches[0]) if matches else None


def venv_has_isaaclab(sim_python: str) -> bool:
    """Return True when ``sim_python`` belongs to an IsaacLab virtual environment."""
    py_path = Path(sim_python).absolute()
    if not py_path.is_file() or len(py_path.parents) < 2:
        return False
    venv_root = py_path.parents[1]
    return any(venv_root.glob("lib/python3*/site-packages/isaaclab*"))


def venv_has_isaacsim(sim_python: str) -> bool:
    """Return True when ``sim_python`` belongs to a standalone IsaacSim virtual environment."""
    py_path = Path(sim_python).absolute()
    if not py_path.is_file() or len(py_path.parents) < 2:
        return False
    venv_root = py_path.parents[1]
    return any(venv_root.glob("lib/python3*/site-packages/isaacsim*")) or any(
        venv_root.glob("lib/python3*/site-packages/omni*")
    )


def _infer_shm_workspace_root() -> Path | None:
    """Infer an active ``/dev/shm/<workspace>`` root from env vars without hardcoded names."""
    shm_env = os.environ.get("RPENT_SHM_ROOT", "").strip()
    if shm_env:
        cand = Path(shm_env)
        if cand.is_dir():
            return cand
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        entry = entry.strip()
        if entry.startswith("/dev/shm/"):
            parts = Path(entry).parts
            if len(parts) >= 4:
                cand = Path(*parts[:4])
                if cand.is_dir():
                    return cand
    return None


def resolve_isaac_cache_root() -> Path:
    """Choose a fast RAM-backed root directory for IsaacSim templates and worker caches."""
    explicit = os.environ.get("RPENT_ISAAC_CACHE_ROOT", "").strip()
    if explicit:
        return Path(explicit)
    ws_root = _infer_shm_workspace_root()
    if ws_root is not None:
        return ws_root / "isaac_caches"
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm / "rpent_isaac_caches"
    return Path(tempfile.gettempdir()) / "rpent_isaac_caches"


def shrink_openexr_pools(num_threads: int = 2) -> int:
    """Shrink static OpenEXR 3.2 thread pools in loaded Kit libraries to ``num_threads``."""
    maps_path = Path("/proc/self/maps")
    if sys.platform != "linux" or not maps_path.is_file():
        return 0
    try:
        lines = maps_path.read_text(errors="ignore").splitlines()
    except OSError:
        return 0
    paths = sorted(
        {
            parts[-1]
            for line in lines
            if (parts := line.split()) and parts[-1].endswith(OPENEXR_LIBRARIES)
        }
    )
    shrunk = 0
    for lib_path in paths:
        try:
            lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOLOAD)
            setter = getattr(lib, OPENEXR_SET_THREAD_COUNT_SYMBOL, None)
            if setter is not None:
                setter(int(num_threads))
                shrunk += 1
        except Exception as exc:
            logger.debug("Failed to shrink OpenEXR pool in %s: %s", lib_path, exc)
    return shrunk


def wait_for_optix_denoiser(app: Any = None, timeout_s: float = 120.0) -> None:
    """Wait until RTX's background OptiX denoiser finishes creating its context.

    RTX creates its OptiX denoiser asynchronously on a worker thread after Kit starts
    and calls ``cudaDeviceSynchronize()``, which breaks cuRobo's CUDA graph capture if
    an episode opens before denoiser initialization finishes (PEAR ``KitRuntime``).
    """
    log_path: Path | None = None
    if sys.platform == "linux":
        try:
            target = Path(os.readlink("/proc/self/fd/2"))
            if target.is_file():
                log_path = target
        except OSError:
            log_path = None
    if log_path is None:
        if app is not None and hasattr(app, "update"):
            try:
                app.update()
            except Exception:
                pass
        return
    deadline = time.monotonic() + float(timeout_s)
    while True:
        try:
            data = log_path.read_bytes()
        except OSError:
            data = b""
        if DENOISER_CREATED_TOKEN in data:
            return
        if DENOISER_FAILED_TOKEN in data:
            raise RuntimeError(
                f"RTX OptiX denoiser failed to initialize; see {log_path}"
            )
        if time.monotonic() >= deadline:
            logger.warning(
                "Timed out after %.1fs waiting for %r in %s; continuing",
                timeout_s,
                DENOISER_CREATED_TOKEN,
                log_path,
            )
            return
        time.sleep(0.1)


def launch_isaac_app(
    launcher_cls: Any,
    *args: Any,
    wait_denoiser: bool = False,
    denoiser_timeout_s: float = 120.0,
    **kwargs: Any,
) -> Any:
    """Invoke IsaacLab ``AppLauncher`` preserving crash signals and shrinking OpenEXR pools."""
    orig_signal = signal.signal

    def _keep_crash_signals(signum: Any, handler: Any) -> Any:
        if signum in _CRASH_SIGNALS:
            return signal.getsignal(signum)
        return orig_signal(signum, handler)

    signal.signal = _keep_crash_signals  # type: ignore[assignment]
    try:
        launcher = launcher_cls(*args, **kwargs)
    finally:
        signal.signal = orig_signal  # type: ignore[assignment]
    shrink_openexr_pools()
    if wait_denoiser:
        wait_for_optix_denoiser(launcher.app, timeout_s=denoiser_timeout_s)
    return launcher.app


_OMNIVERSE_S3_PREFIXES: tuple[str, ...] = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/",
    "http://omniverse-content-production.s3-us-west-2.amazonaws.com/",
    "https://omniverse-content-production.s3.us-west-2.amazonaws.com/",
    "http://omniverse-content-production.s3.us-west-2.amazonaws.com/",
    "https://omniverse-content-staging.s3.us-west-2.amazonaws.com/",
    "https://omniverse-content-staging.s3-us-west-2.amazonaws.com/",
)


def _write_worker_omniverse_toml(home_dir: Path) -> str | None:
    """Populate ``<home>/.nvidia-omniverse/config/omniverse.toml`` for local Nucleus assets."""
    explicit_nucleus = os.environ.get("RPENT_ISAAC_NUCLEUS_DIR", "").strip()
    ws_root = _infer_shm_workspace_root()
    shm_nucleus = (
        Path(explicit_nucleus)
        if explicit_nucleus
        else (ws_root / "assets" / "isaac_nucleus" if ws_root is not None else None)
    )
    host_toml = Path.home() / ".nvidia-omniverse" / "config" / "omniverse.toml"
    cfg_dir = home_dir / ".nvidia-omniverse" / "config"
    if shm_nucleus is not None and shm_nucleus.is_dir():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        local_uri = f"file://{shm_nucleus}/"
        lines = ["[aliases]"] + [
            f'"{prefix}" = "{local_uri}"' for prefix in _OMNIVERSE_S3_PREFIXES
        ]
        (cfg_dir / "omniverse.toml").write_text("\n".join(lines) + "\n")
        return str(cfg_dir)
    if host_toml.is_file():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(host_toml, cfg_dir / "omniverse.toml")
        return str(cfg_dir)
    existing_cfg = cfg_dir / "omniverse.toml"
    if existing_cfg.is_file():
        return str(cfg_dir)
    return None


def prepare_isaac_worker_cache(
    template_dir: Path | None,
    worker_cache_dir: Path,
) -> dict[str, str]:
    """Create an isolated per-worker copy of the warmed Kit/shader/OptiX caches."""
    shutil.rmtree(worker_cache_dir, ignore_errors=True)
    if template_dir is not None and template_dir.is_dir():
        shutil.copytree(
            template_dir,
            worker_cache_dir,
            symlinks=True,
            ignore=shutil.ignore_patterns(".ready", ISAAC_XDG_RUNTIME_DIR_NAME),
        )
    else:
        worker_cache_dir.mkdir(parents=True, exist_ok=True)
    (worker_cache_dir / ISAAC_KIT_CACHE_DIR_NAME).mkdir(parents=True, exist_ok=True)
    for sub in ISAAC_WORKER_CACHE_VARS.values():
        (worker_cache_dir / sub).mkdir(parents=True, exist_ok=True)
    tex_cache = worker_cache_dir / "xdg_cache" / "ov" / "texturecache"
    if tex_cache.is_symlink() and not tex_cache.exists():
        try:
            raw_target = Path(os.readlink(tex_cache))
            resolved_target = (
                raw_target
                if raw_target.is_absolute()
                else (tex_cache.parent / raw_target).resolve()
            )
            resolved_target.mkdir(parents=True, exist_ok=True)
        except OSError:
            tex_cache.unlink(missing_ok=True)
            tex_cache.mkdir(parents=True, exist_ok=True)
    xdg_rt = worker_cache_dir / ISAAC_XDG_RUNTIME_DIR_NAME
    xdg_rt.mkdir(mode=0o700, parents=True, exist_ok=True)

    env_overrides = {
        var: str(worker_cache_dir / sub) for var, sub in ISAAC_WORKER_CACHE_VARS.items()
    }
    omni_cfg = _write_worker_omniverse_toml(worker_cache_dir / "home")
    if omni_cfg is not None:
        env_overrides["OMNI_CONFIG_PATH"] = omni_cfg
    env_overrides["XDG_RUNTIME_DIR"] = str(xdg_rt)
    env_overrides["RPENT_ISAAC_PORTABLE_ROOT"] = str(
        worker_cache_dir / ISAAC_KIT_CACHE_DIR_NAME
    )
    return env_overrides


def ensure_isaac_cache_template(
    *,
    environment: str,
    sim_python: str,
    gpu: int,
    assets_path: str | None = None,
    no_inotify_so: Path | None = None,
    log_dir: Path | None = None,
    timeout_s: float = 1200.0,
) -> Path:
    """Populate a single-process warmed Kit/PSO/shader template once per host in ``/dev/shm``."""
    cache_root = resolve_isaac_cache_root()
    templates_dir = cache_root / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    template_dir = templates_dir / environment
    lock_path = templates_dir / f"{environment}.lock"

    with lock_path.open("w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        ready_marker = template_dir / ".ready"
        if (
            ready_marker.is_file()
            and (template_dir / ISAAC_KIT_CACHE_DIR_NAME).is_dir()
        ):
            logger.info(
                "Reusing warmed PEAR Isaac cache template for %s at %s",
                environment,
                template_dir,
            )
            return template_dir

        shutil.rmtree(template_dir, ignore_errors=True)
        env_overrides = prepare_isaac_worker_cache(None, template_dir)

        host_tex_cache = Path("/root/.cache/ov/texturecache")
        tex_target = (
            host_tex_cache
            if host_tex_cache.is_dir()
            else (cache_root / "shared_texturecache")
        )
        try:
            tex_target.mkdir(parents=True, exist_ok=True)
            ov_dir = template_dir / "xdg_cache" / "ov"
            ov_dir.mkdir(parents=True, exist_ok=True)
            tex_link = ov_dir / "texturecache"
            if not tex_link.exists() and not tex_link.is_symlink():
                tex_link.symlink_to(tex_target)
        except OSError:
            pass

        env = os.environ.copy()
        for k in (
            "OV_CACHE_DIR",
            "DISPLAY",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
            "PXR_WORK_THREAD_LIMIT",
        ):
            env.pop(k, None)
        env.update(env_overrides)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMNI_KIT_ACCEPT_EULA"] = "Y"
        env["ACCEPT_EULA"] = "Y"
        env["OMP_NUM_THREADS"] = "16"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        vk_icd = find_nvidia_vulkan_icd()
        if vk_icd:
            env["VK_ICD_FILENAMES"] = vk_icd

        preloads: list[str] = []
        nvrtc = find_venv_nvrtc(sim_python)
        if nvrtc:
            preloads.append(nvrtc)
        if no_inotify_so is not None and no_inotify_so.is_file():
            preloads.append(str(no_inotify_so))
        if preloads:
            prev = env.get("LD_PRELOAD", "").strip()
            if prev:
                preloads.append(prev)
            env["LD_PRELOAD"] = ":".join(preloads)

        repo_root = str(Path(__file__).resolve().parents[3])
        prev_py = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{repo_root}:{prev_py}" if prev_py else repo_root

        cmd = [
            sim_python,
            "-u",
            "-m",
            "robots.rl.pool.isaac_pear",
            "--warmup-env",
            environment,
            "--gpu",
            str(gpu),
        ]
        if assets_path:
            cmd.extend(["--assets-path", str(assets_path)])

        warmup_log = (
            log_dir if log_dir is not None else templates_dir
        ) / f"{environment}_cache_warmup.log"
        warmup_log.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Warming PEAR Isaac cache template for %s on GPU %d -> %s (log=%s)",
            environment,
            gpu,
            template_dir,
            warmup_log,
        )
        t0 = time.monotonic()
        with warmup_log.open("wb") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=10.0)
                raise RuntimeError(
                    f"PEAR Isaac cache warm-up timed out after {timeout_s:.0f}s for {environment}; "
                    f"see {warmup_log}"
                ) from exc

        shutil.rmtree(template_dir / ISAAC_XDG_RUNTIME_DIR_NAME, ignore_errors=True)
        done_marker = template_dir / ".warmup_scene_done"
        if rc != 0 and not done_marker.is_file():
            raise RuntimeError(
                f"PEAR Isaac cache warm-up failed for {environment} (rc={rc}); see {warmup_log}"
            )
        done_marker.unlink(missing_ok=True)
        ready_marker.write_text(f"ok elapsed_s={time.monotonic() - t0:.1f}\n")
        logger.info(
            "Warmed PEAR Isaac cache template for %s in %.1fs (%s)",
            environment,
            time.monotonic() - t0,
            template_dir,
        )
        return template_dir


def build_no_inotify(output_path: Path) -> Path | None:
    """Compile ``no_inotify.c`` into ``output_path`` on Linux hosts when ``gcc`` exists."""
    if sys.platform != "linux":
        return None
    gcc = shutil.which("gcc")
    src = Path(__file__).with_name("no_inotify.c")
    if not gcc or not src.is_file():
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [gcc, "-O2", "-fPIC", "-shared", str(src), "-ldl", "-o", str(output_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
        )
        return output_path
    except Exception as exc:
        logger.warning(
            "Could not compile libno_inotify.so (%s); continuing without it", exc
        )
        return None


def query_gpu_uuids() -> dict[int, str]:
    """Return ``{cuda_gpu_ordinal: gpu_uuid}`` from ``nvidia-smi``, skipping faulted GPUs."""
    if (
        shutil.which("nvidia-cuda-mps-control") is None
        or shutil.which("nvidia-smi") is None
    ):
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10.0,
        )
    except Exception:
        return {}
    rows: list[tuple[int, str, bool]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        idx_str, uuid_str = parts[0], parts[1]
        util_str = parts[2] if len(parts) >= 3 else "0"
        if idx_str.isdecimal() and uuid_str.startswith(("GPU-", "MIG-")):
            util_ok = util_str.replace(".", "", 1).isdecimal()
            rows.append((int(idx_str), uuid_str, util_ok))
    if any(u for _, _, u in rows) and not all(u for _, _, u in rows):
        raw = {
            cuda_ord: uuid_str
            for cuda_ord, (_, uuid_str, _) in enumerate(r for r in rows if r[2])
        }
    else:
        raw = {idx: uuid_str for idx, uuid_str, _ in rows}
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if all(p.isdigit() for p in parts):
            return {
                logical: raw[int(phys)]
                for logical, phys in enumerate(parts)
                if int(phys) in raw
            }
    return raw


def _set_pdeathsig_term() -> None:
    """Ask Linux to deliver ``SIGTERM`` if the spawning parent thread/process dies."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


class MPSDaemon:
    """Per-GPU CUDA MPS control daemon scoped to an isolated ``CUDA_MPS_PIPE_DIRECTORY``."""

    START_TIMEOUT_S = 30.0

    def __init__(
        self, *, gpu: int, gpu_uuid: str, pipe_dir: Path, log_path: Path
    ) -> None:
        self.gpu = int(gpu)
        self.gpu_uuid = str(gpu_uuid)
        self.pipe_dir = pipe_dir
        self.log_path = log_path
        self.proc: subprocess.Popen[bytes] | None = None

    async def start(self) -> None:
        shutil.rmtree(self.pipe_dir, ignore_errors=True)
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        mps_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": self.gpu_uuid,
            "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": str(self.pipe_dir),
        }
        with self.log_path.open("ab") as log_fh:
            self.proc = subprocess.Popen(
                ["nvidia-cuda-mps-control", "-f"],
                env=mps_env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=_set_pdeathsig_term if sys.platform == "linux" else None,
            )
        control_sock = self.pipe_dir / "control"
        deadline = time.monotonic() + self.START_TIMEOUT_S
        while not control_sock.exists():
            if self.proc.poll() is not None or time.monotonic() >= deadline:
                self.stop()
                raise RuntimeError(
                    f"CUDA MPS daemon for GPU {self.gpu} ({self.gpu_uuid}) failed to start; "
                    f"see {self.log_path}"
                )
            await asyncio.sleep(0.1)

    def apply_worker_env(self, env: dict[str, str]) -> None:
        """Bind a worker subprocess environment to this GPU's MPS daemon."""
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_uuid
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self.pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(self.pipe_dir)

    def stop(self) -> None:
        """Gracefully quit the MPS control daemon and clean up its socket directory."""
        if (self.pipe_dir / "control").exists():
            try:
                subprocess.run(
                    ["nvidia-cuda-mps-control"],
                    input=b"quit\n",
                    env={
                        **os.environ,
                        "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir),
                        "CUDA_MPS_LOG_DIRECTORY": str(self.pipe_dir),
                    },
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
            except Exception:
                pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
        self.proc = None
        shutil.rmtree(self.pipe_dir, ignore_errors=True)


def _run_warmup_cli() -> None:
    presize_fd_table()
    parser = argparse.ArgumentParser(
        description="Warm PEAR portable IsaacSim cache template"
    )
    parser.add_argument(
        "--warmup-env", choices=("robolab", "robodojo", "robouniverse"), required=True
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--assets-path", default=None)
    args = parser.parse_args()

    portable_root = Path(os.environ["RPENT_ISAAC_PORTABLE_ROOT"])
    template_dir = portable_root.parent
    with tempfile.TemporaryDirectory(prefix=f"rpent-{args.warmup_env}-warmup-") as tmp:
        scratch = Path(tmp)
        if args.warmup_env == "robolab":
            from robots.robolab.episode_server import RoboLabEpisodeRuntime

            rt = RoboLabEpisodeRuntime(
                cuda_device=args.gpu,
                scratch_dir=scratch,
                render_quality="fast",
                slots_per_worker=1,
            )
            rt.open_episode(
                task=os.environ.get("RPENT_ROBOLAB_WARMUP_TASK", "AnimalsInBinTask"),
                seed=0,
                max_episode_steps=200,
                save_dir=None,
                session_id="warmup",
            )
            rt.flush_render_if_dirty()
            rt.close_slot("warmup")
            (template_dir / ".warmup_scene_done").write_text("ok\n")
            rt.close()
        elif args.warmup_env == "robouniverse":
            from isaacsim import SimulationApp

            from robots.rl.robouniverse.runtime import _FAST_KIT_FLAGS

            app = SimulationApp(
                {
                    "headless": True,
                    "multi_gpu": False,
                    "active_gpu": int(args.gpu),
                    "physics_gpu": 0,
                    "fast_shutdown": True,
                    "width": 64,
                    "height": 64,
                    "window_width": 64,
                    "window_height": 64,
                    "anti_aliasing": 3,
                    "denoiser": False,
                    "samples_per_pixel_per_frame": 1,
                    "max_bounces": 1,
                    "max_specular_transmission_bounces": 2,
                    "max_volume_bounces": 0,
                    "enable_crashreporter": False,
                    "disable_viewport_updates": True,
                    "limit_cpu_threads": 4,
                    "extra_args": [
                        "--portable-root",
                        str(portable_root),
                        *PEAR_ISAAC_KIT_FLAGS,
                        *_FAST_KIT_FLAGS,
                        "--/physics/updateToUsd=true",
                    ],
                }
            )
            shrink_openexr_pools(2)
            for _ in range(3):
                app.update()
            (template_dir / ".warmup_scene_done").write_text("ok\n")
            app.close()
        else:
            from robots.rl.envs.robodojo_runtime import RoboDojoEpisodeRuntime

            rt_dj = RoboDojoEpisodeRuntime(
                cuda_device=args.gpu,
                scratch_dir=scratch,
                assets_path=args.assets_path,
                render_quality="fast",
                slots_per_worker=1,
            )
            rt_dj.open_episode(
                task_name=os.environ.get("RPENT_ROBODOJO_WARMUP_TASK", "align_blocks"),
                layout=0,
                seed=0,
                env_cfg_type="arx_x5",
                session_id="warmup",
            )
            rt_dj.flush_render_if_dirty()
            rt_dj.close_slot("warmup")
            (template_dir / ".warmup_scene_done").write_text("ok\n")
            rt_dj.close()


if __name__ == "__main__":
    _run_warmup_cli()
