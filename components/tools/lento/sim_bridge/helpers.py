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

"""Simulator virtualenv resolution, environment isolation, and readiness helpers."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from rpent.utils.logging import get_logger

logger = get_logger(__name__)

_ENV_VENV_NAMES = {
    "metaworld": "metaworld",
    "maniskill": "maniskill",
    "robopaint": "robopaint",
    "robodojo": "robodojo",
    "robouniverse": "robolab",
}


def resolve_external_sim_repo(explicit: str = "") -> str:
    """Resolve the external simulator checkout path containing ``robots.rl``."""
    repo = (explicit or os.environ.get("RPENT_EXTERNAL_SIM_REPO", "")).strip()
    return repo


def resolve_sim_python(
    env_name: str,
    *,
    shm_root: str | None = None,
    envs_root: str | None = None,
) -> str:
    """Resolve the isolated Python interpreter for ``env_name``."""
    override_key = f"RPENT_{env_name.upper()}_PYTHON"
    if os.environ.get(override_key):
        return os.environ[override_key]

    venv_name = _ENV_VENV_NAMES.get(env_name, env_name)
    shm = Path(shm_root or os.environ.get("RPENT_SHM_ROOT", "/dev/shm/rpent_eval"))
    shm_py = shm / "envs" / venv_name / "bin" / "python"
    if shm_py.exists():
        return str(shm_py)

    fallback_root = Path(envs_root or os.environ.get("RPENT_ENVS_ROOT", ".venvs"))
    fallback_py = fallback_root / venv_name / "bin" / "python"
    if fallback_py.exists():
        return str(fallback_py)
    return sys.executable


def _find_venv_nvrtc(sim_python: str) -> str | None:
    vroot = Path(sim_python).resolve().parent.parent
    for pat in (
        "lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
        "lib/python*/site-packages/isaacsim/extscache/*/libnvrtc.so.12",
    ):
        hits = sorted(vroot.glob(pat))
        if hits:
            return str(hits[0])
    return None


def sim_env_vars(
    env_name: str,
    gpu: int,
    *,
    worker_tag: str = "w0",
    external_sim_repo: str = "",
) -> dict[str, str]:
    """Build isolated subprocess environment variables for a simulator worker."""
    env = os.environ.copy()
    for key in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        env.pop(key, None)

    shm = Path(os.environ.get("RPENT_SHM_ROOT", "/dev/shm/rpent_eval"))
    assets_fallback = Path(os.environ.get("RPENT_ASSETS_ROOT", str(shm / "assets")))
    ext_repo = resolve_external_sim_repo(external_sim_repo)
    if ext_repo:
        env["RPENT_EXTERNAL_SIM_REPO"] = ext_repo

    env.update(
        {
            "LD_LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "MALLOC_ARENA_MAX": "2",
            "RPENT_RENDER_QUALITY": "fast",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )

    if env_name == "metaworld":
        env.update({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
    elif env_name == "maniskill":
        ms_dir = (
            shm / "assets/maniskill"
            if (shm / "assets/maniskill").exists()
            else assets_fallback / "maniskill"
        )
        env.update(
            {
                "MS_ASSET_DIR": str(ms_dir),
                "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
                "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl",
            }
        )
    elif env_name == "robopaint":
        rp_root = (
            shm / "assets/robopaint"
            if (shm / "assets/robopaint").exists()
            else assets_fallback / "robopaint"
        )
        agent_bin = rp_root / "runtime/AgentArk.x86_64"
        if not agent_bin.exists():
            agent_bin = rp_root / "runtime/Linux/AgentArk.x86_64"
        tmp_rp = Path(os.environ.get("RPENT_ROBOPAINT_TMPDIR", "/tmp/rpent_robopaint"))
        tmp_rp.mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "ROBOPAINT_DATASET_ROOT": env.get(
                    "ROBOPAINT_DATASET_ROOT",
                    str(rp_root / "robopaint-test-ood-30-v1"),
                ),
                "AGENTARK_ENV_PATH": env.get("AGENTARK_ENV_PATH", str(agent_bin)),
                "TMPDIR": str(tmp_rp),
                "ROBOPAINT_GPU_DISPLAYS": json.dumps({str(gpu): f":{100 + gpu}"}),
            }
        )
    elif env_name in {"robodojo", "robouniverse"}:
        env.pop("OV_CACHE_DIR", None)
        env.pop("DISPLAY", None)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMP_NUM_THREADS"] = "4"
        env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
        env["RPENT_SHM_ROOT"] = str(shm)
        env["RPENT_ISAAC_CACHE_ROOT"] = str(shm / "isaac_caches")
        sim_py = resolve_sim_python(env_name)

        pear_file = (
            Path(ext_repo) / "robots/rl/pool/isaac_pear.py" if ext_repo else None
        )
        if pear_file is not None and pear_file.is_file():
            try:
                mod_name = "_rpent_isaac_pear_direct"
                ip_mod = sys.modules.get(mod_name)
                if ip_mod is None:
                    spec = importlib.util.spec_from_file_location(
                        mod_name, str(pear_file)
                    )
                    if spec is not None and spec.loader is not None:
                        ip_mod = importlib.util.module_from_spec(spec)
                        sys.modules[mod_name] = ip_mod
                        spec.loader.exec_module(ip_mod)
                if ip_mod is not None:
                    tmpl_name = "robodojo" if env_name == "robodojo" else "robolab"
                    tmpl_dir = shm / "isaac_caches/templates" / tmpl_name
                    if tmpl_dir.is_dir():
                        w_cache = (
                            shm
                            / "isaac_caches/workers"
                            / f"bridge_{env_name}_g{gpu}_{worker_tag}_{os.getpid()}"
                        )
                        env.update(ip_mod.prepare_isaac_worker_cache(tmpl_dir, w_cache))
                    preloads: list[str] = []
                    nvrtc = ip_mod.find_venv_nvrtc(sim_py) or _find_venv_nvrtc(sim_py)
                    if nvrtc:
                        preloads.append(nvrtc)
                    no_ino = ip_mod.build_no_inotify(
                        Path("/tmp/rpent_bridge_libno_inotify.so")
                    )
                    if no_ino and Path(no_ino).is_file():
                        preloads.append(str(no_ino))
                    if preloads:
                        prev = env.get("LD_PRELOAD", "").strip()
                        if prev:
                            preloads.append(prev)
                        env["LD_PRELOAD"] = ":".join(preloads)
            except Exception as exc:
                logger.warning("isaac_pear cache setup skipped: %s", exc)

        nuc = (
            shm / "assets/isaac_nucleus/Assets/Isaac/5.0"
            if (shm / "assets/isaac_nucleus").exists()
            else assets_fallback / "isaac_nucleus/Assets/Isaac/5.0"
        )
        kit_args = (
            "--/renderer/shadercache/driverDiskCache/sizeInMB=16000 "
            "--/rtx/verifyDriverVersion/enabled=false "
            "--/app/extensions/registryEnabled=false "
            f"--/persistent/isaac/asset_root/default={nuc} "
            f"--/persistent/isaac/asset_root/cloud={nuc} "
            f"--/persistent/isaac/asset_root/nvidia={nuc}"
        )
        if env_name == "robodojo":
            rd_root = (
                shm / "assets/robodojo"
                if (shm / "assets/robodojo").exists()
                else assets_fallback / "robodojo"
            )
            env.update(
                {
                    "OMNI_KIT_ACCEPT_EULA": "Y",
                    "ACCEPT_EULA": "Y",
                    "PRIVACY_CONSENT": "Y",
                    "RPENT_WORKER_READY_TIMEOUT_S": "600",
                    "ROBODOJO_ASSETS_ROOT": str(rd_root),
                    "ROBODOJO_MESH_STORE_DIR": str(
                        shm / "isaac_caches/robodojo_mesh_store"
                    ),
                    "RPENT_ISAAC_KIT_ARGS": kit_args,
                }
            )
        else:
            ru_root = (
                shm / "assets/robouniverse"
                if (shm / "assets/robouniverse").exists()
                else assets_fallback / "robouniverse"
            )
            env.update(
                {
                    "OMNI_KIT_ACCEPT_EULA": "YES",
                    "ACCEPT_EULA": "Y",
                    "PRIVACY_CONSENT": "Y",
                    "RPENT_RENDER_QUALITY": "fast",
                    "RPENT_WORKER_READY_TIMEOUT_S": "600",
                    "RPENT_EXECUTE_RPC_TIMEOUT_S": "1800",
                    "RPENT_ROBOUNIVERSE_GRADING_TIMEOUT_S": "1800",
                    "ROBOUNIVERSE_DATA_ROOT": str(ru_root / "data"),
                    "ROBOUNIVERSE_RLINF_ROOT": str(ru_root / "rlinf-1935"),
                    "ROBOUNIVERSE_SIM_PYTHON": sim_py,
                    "RPENT_ROBOUNIVERSE_ASSET_CACHE": str(ru_root / "assets"),
                    "RPENT_ISAAC_KIT_ARGS": kit_args,
                }
            )
    return env


def wait_http(url: str, timeout_s: float = 180.0) -> None:
    """Poll an HTTP health URL until status 200 or ``timeout_s`` expires."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for {url}")


def wait_sock(path: str, timeout_s: float = 600.0) -> None:
    """Poll until a Unix-domain socket file exists or ``timeout_s`` expires."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(path):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for socket {path}")
