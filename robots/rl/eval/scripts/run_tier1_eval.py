#!/usr/bin/env python3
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

"""Single-node 4+4 9-environment simulation evaluation orchestrator.

Default GPU layout on an 8-GPU node:
- SGLang TP=4 on GPUs 4,5,6,7 (`--sglang-gpus 4,5,6,7`)
- One SimPool at a time on GPUs 0,1,2,3 (`--sim-gpus 0,1,2,3`), with strict physical GPU isolation:
  * Isaac Sim environments (robolab, robodojo, robouniverse) run pure Isaac on sim_gpus[0..2]
    and pure SAM3 on sim_gpus[3] (never co-located with Xorg or SAM3).
  * RoboPaint runs Unity workers on sim_gpus[3] via headless Xorg :{100 + sim_gpus[3]} and
    DINOv2+SigLIP robopaint_reward on sim_gpus[2] (zero Xorg on Isaac GPUs sim_gpus[0..2]).
  * Non-Isaac headless EGL/Vulkan environments (libero, liberopro, metaworld, maniskill, robotwin)
    use all 4 sim_gpus[0..3].
- Adjacent environments sharing a `pool_group` (libero -> liberopro) reuse the same warm SimPool.
- Drives `robots.rl.eval.rollout` with exact RUA-R1 unified 128K TTS evaluation defaults:
  T=0.6, top_p=0.90, top_k=20, context_window=131072, compaction_max_tokens=115000, keep=10/4/4,
  max_turns=100, max_episode_steps=25000, max_parallel_read_calls=1, max_output_retries=1,
  `--save-trajectory`, `--resume`, and automatic infra-retry sweeps until completion.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = EVAL_ROOT / "benchmarks" / "tier1"
CONFIG_DIR = EVAL_ROOT / "configs"
SCRIPTS_DIR = EVAL_ROOT / "scripts"

STAGE = Path(os.environ.get("RPENT_EVAL_STAGE", "/dev/shm/rpent_eval"))
SGLANG_VENV_PY = Path(os.environ.get("RPENT_SGLANG_PYTHON", sys.executable))
SERVE_HOST_PY = Path(
    os.environ.get("RPENT_SERVE_PYTHON", "/opt/venv/reason/bin/python")
)
DEFAULT_TOKENIZER_ENV = os.environ.get("RPENT_EVAL_TOKENIZER", "")
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("RPENT_EVAL_OUTPUT_ROOT", "./eval_runs"))

ENV_SPECS: dict[str, dict[str, Any]] = {
    "libero": {
        "benchmark": "libero_200.jsonl",
        "config": "simpool_liberopro.yaml",
        "pool_group": "libero",
        "sim_key": "libero",
        "port": 28561,
        "concurrency": 16,
        "max_turns": 100,
        "expected": 200,
        "min_valid": 200,
        "health_urls": ["http://127.0.0.1:28561/health"],
        "is_isaac": False,
    },
    "liberopro": {
        "benchmark": "liberopro_780.jsonl",
        "config": "simpool_liberopro.yaml",
        "pool_group": "libero",
        "sim_key": "libero",
        "port": 28561,
        "concurrency": 16,
        "max_turns": 100,
        "expected": 780,
        "min_valid": 780,
        "health_urls": ["http://127.0.0.1:28561/health"],
        "is_isaac": False,
    },
    "metaworld": {
        "benchmark": "metaworld_275.jsonl",
        "config": "simpool_metaworld.yaml",
        "pool_group": "metaworld",
        "sim_key": "metaworld",
        "port": 28565,
        "concurrency": 14,
        "max_turns": 100,
        "expected": 275,
        "min_valid": 275,
        "health_urls": ["http://127.0.0.1:28565/health"],
        "is_isaac": False,
    },
    "maniskill": {
        "benchmark": "maniskill_220.jsonl",
        "config": "simpool_maniskill.yaml",
        "pool_group": "maniskill",
        "sim_key": "maniskill",
        "port": 28567,
        "concurrency": 14,
        "max_turns": 100,
        "expected": 220,
        "min_valid": 220,
        "health_urls": ["http://127.0.0.1:28567/health"],
        "is_isaac": False,
    },
    "robopaint": {
        "benchmark": "robopaint_30.jsonl",
        "config": "simpool_robopaint.yaml",
        "pool_group": "robopaint",
        "sim_key": "robopaint",
        "port": 28566,
        "concurrency": 16,
        "max_turns": 100,
        "expected": 30,
        "min_valid": 30,
        "health_urls": [
            "http://127.0.0.1:28569/health",
            "http://127.0.0.1:28566/health",
        ],
        "is_isaac": False,
    },
    "robotwin": {
        "benchmark": "robotwin_250.jsonl",
        "config": "simpool_robotwin.yaml",
        "pool_group": "robotwin",
        "sim_key": "robotwin",
        "port": 28562,
        "concurrency": 14,
        "max_turns": 100,
        "expected": 250,
        "min_valid": 249,
        "health_urls": ["http://127.0.0.1:28562/health"],
        "is_isaac": False,
    },
    "robolab": {
        "benchmark": "robolab_240.jsonl",
        "config": "simpool_robolab.yaml",
        "pool_group": "robolab",
        "sim_key": "robolab",
        "port": 28564,
        "concurrency": 16,
        "max_turns": 100,
        "expected": 240,
        "min_valid": 240,
        "health_urls": ["http://127.0.0.1:28564/health"],
        "is_isaac": True,
    },
    "robodojo": {
        "benchmark": "robodojo_270.jsonl",
        "config": "simpool_robodojo.yaml",
        "pool_group": "robodojo",
        "sim_key": "robodojo",
        "port": 28563,
        "concurrency": 18,
        "max_turns": 100,
        "expected": 270,
        "min_valid": 270,
        "health_urls": ["http://127.0.0.1:28563/health"],
        "is_isaac": True,
    },
    "robouniverse": {
        "benchmark": "robouniverse_200.jsonl",
        "config": "simpool_robouniverse.yaml",
        "pool_group": "robouniverse",
        "sim_key": "robouniverse",
        "port": 28568,
        "concurrency": 18,
        "max_turns": 100,
        "expected": 200,
        "min_valid": 200,
        "health_urls": ["http://127.0.0.1:28568/health"],
        "is_isaac": True,
    },
}

DEFAULT_ENV_ORDER = (
    "libero",
    "liberopro",
    "metaworld",
    "maniskill",
    "robopaint",
    "robotwin",
    "robolab",
    "robodojo",
    "robouniverse",
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [sim_eval] {msg}", flush=True)


def parse_gpu_list(raw: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if len(vals) != 4 or len(set(vals)) != 4:
        raise ValueError(f"Expected 4 distinct GPU indices, got {raw!r}")
    return vals


def remap_simpool_config(
    cfg: dict[str, Any], sim_gpus: tuple[int, ...]
) -> dict[str, Any]:
    """Remap logical GPU slots 0..3 in a simpool YAML to physical ``sim_gpus``."""
    out = copy.deepcopy(cfg)
    if sim_gpus == (0, 1, 2, 3):
        return out

    def _remap(gpu_list: list[int] | None) -> list[int] | None:
        if gpu_list is None:
            return None
        mapped: list[int] = []
        for g in gpu_list:
            gi = int(g)
            if 0 <= gi < len(sim_gpus):
                mapped.append(int(sim_gpus[gi]))
            else:
                mapped.append(gi)
        return mapped

    for sec in ("sam3", "curobo", "robopaint_reward"):
        if isinstance(out.get(sec), dict) and "gpus" in out[sec]:
            out[sec]["gpus"] = _remap(out[sec]["gpus"])
    sims = out.get("simulators")
    if isinstance(sims, dict):
        for sim_cfg in sims.values():
            if isinstance(sim_cfg, dict) and "gpus" in sim_cfg:
                sim_cfg["gpus"] = _remap(sim_cfg["gpus"])
    return out


def http_get_json(url: str, timeout: float = 5.0) -> tuple[bool, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = resp.read().decode("utf-8", errors="ignore")
            try:
                return True, json.loads(body)
            except json.JSONDecodeError:
                return True, body
    except Exception as exc:
        return False, str(exc)


def wait_http_ok(
    urls: list[str],
    timeout_s: float = 1800.0,
    label: str = "service",
    pid_file: Path | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        if pid_file is not None and pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                raise RuntimeError(
                    f"{label} process exited prematurely before becoming ready!"
                )
        results = {}
        all_ok = True
        for u in urls:
            ok, payload = http_get_json(u, timeout=5.0)
            if ok and isinstance(payload, dict) and payload.get("ok") is False:
                ok = False
            results[u] = (ok, payload)
            if not ok:
                all_ok = False
        if all_ok:
            log(f"READY ({label}): {urls}")
            return
        now = time.monotonic()
        if now - last_log >= 20.0:
            pending = {u: str(p)[:120] for u, (ok, p) in results.items() if not ok}
            log(f"Waiting for {label}... pending={pending}")
            last_log = now
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for {label}: {urls}")


def get_gpu_mem_mib(gpus: tuple[int, ...] = (0, 1, 2, 3)) -> dict[int, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    res: dict[int, int] = {}
    for line in out.strip().splitlines():
        idx_s, mem_s = [x.strip() for x in line.split(",")]
        idx = int(idx_s)
        if idx in gpus:
            res[idx] = int(mem_s)
    return res


def _kill_matching_processes(patterns: list[str], sig: int) -> None:
    """Safely signal processes whose cmdline contains any pattern without killing self."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    except Exception:
        return
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid):
            continue
        cmdline = parts[1]
        if any(pat in cmdline for pat in patterns):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass


def teardown_simpool(
    pid_file: Path | None = None,
    *,
    sim_gpus: tuple[int, ...] = (0, 1, 2, 3),
) -> None:
    """Cleanly stop serve.py and all simulator / perception / reward / MPS workers on ``sim_gpus``.

    Never touches SGLang running on ``sglang_gpus``.
    """
    log(f"Tearing down SimPool on GPUs {list(sim_gpus)} (preserving SGLang)...")
    if pid_file is not None and pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(4.0)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)

    stage_str = str(STAGE)
    patterns = [
        f"{stage_str}/repos/RPent/robots/rl/deploy/serve.py",
        f"{stage_str}/envs/sam3/bin/python",
        f"{stage_str}/envs/libero/bin/python",
        f"{stage_str}/envs/metaworld/bin/python",
        f"{stage_str}/envs/maniskill/bin/python",
        f"{stage_str}/envs/robopaint/bin/python",
        f"{stage_str}/envs/robopaint-reward/bin/python",
        f"{stage_str}/envs/robotwin/bin/python",
        f"{stage_str}/envs/robolab/bin/python",
        f"{stage_str}/envs/robodojo/bin/python",
        "robots.rl.pool.worker",
        "robots.rl.pool.server",
        "curobo_server",
        "sam3_server",
        "robopaint_reward_server",
        "AgentArk.x86_64",
    ]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        _kill_matching_processes(patterns, sig)
        time.sleep(2.5)

    # Stop any CUDA MPS daemons on sim_gpus only
    for g in sim_gpus:
        mps_pipe = Path(f"/tmp/nvidia-mps-gpu{g}")
        if mps_pipe.exists():
            env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(mps_pipe)}
            subprocess.run(
                ["nvidia-cuda-mps-control"],
                input="quit\n",
                text=True,
                env=env,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    _kill_matching_processes(["nvidia-cuda-mps"], signal.SIGKILL)

    # Clear stale Isaac / Carbonite POSIX semaphores
    subprocess.run(
        "rm -f /dev/shm/sem.carbonite-* /dev/shm/carbonite-* /dev/shm/carb-RStringInternals-* 2>/dev/null || true",
        shell=True,
        check=False,
    )

    for _ in range(15):
        mem = get_gpu_mem_mib(sim_gpus)
        if all(v < 500 for v in mem.values()):
            log(f"Sim GPUs {list(sim_gpus)} clean: {mem} MiB")
            return
        time.sleep(2.0)
    log(
        f"[WARN] Residual VRAM on Sim GPUs {list(sim_gpus)} after teardown: "
        f"{get_gpu_mem_mib(sim_gpus)} MiB"
    )


def stop_sglang(port: int, *, sglang_gpus: tuple[int, ...] = (4, 5, 6, 7)) -> None:
    pid_file = STAGE / "pids" / f"sglang_{port}.pid"
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(5.0)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        _kill_matching_processes(["sglang.launch_server", "sglang::"], sig)
        time.sleep(3.0)
    log(
        f"SGLang GPUs {list(sglang_gpus)} after stop: {get_gpu_mem_mib(sglang_gpus)} MiB"
    )


def ensure_sglang(
    *,
    model_path: Path,
    served_name: str,
    port: int,
    use_mtp: str,
    draft_model_path: str,
    sglang_python: Path,
    sglang_gpus: tuple[int, ...] = (4, 5, 6, 7),
    context_window: int = 131072,
    restart: bool = False,
) -> None:
    models_url = f"http://127.0.0.1:{port}/v1/models"
    ok, payload = http_get_json(models_url, timeout=3.0)
    if ok and not restart:
        ids = (
            [m.get("id") for m in (payload.get("data") or [])]
            if isinstance(payload, dict)
            else []
        )
        if served_name in ids:
            log(f"Reusing already-running SGLang on :{port} serving {served_name}")
            return
        log(f"SGLang on :{port} serves {ids} != {served_name}; restarting...")
        stop_sglang(port, sglang_gpus=sglang_gpus)
    elif restart:
        stop_sglang(port, sglang_gpus=sglang_gpus)

    log_file = STAGE / "logs" / f"sglang_{served_name}_{port}.log"
    pid_file = STAGE / "pids" / f"sglang_{port}.pid"
    attempts = [use_mtp]
    if use_mtp == "auto":
        attempts.append("off")
    last_exc: Exception | None = None
    for idx, mtp_mode in enumerate(attempts):
        if idx > 0:
            log(
                f"[WARN] SGLang failed with USE_MTP={attempts[idx - 1]}; "
                f"retrying cleanly with USE_MTP={mtp_mode}..."
            )
            stop_sglang(port, sglang_gpus=sglang_gpus)
        env = dict(os.environ)
        env["SGLANG_GPUS"] = ",".join(str(g) for g in sglang_gpus)
        env["CONTEXT_LENGTH"] = str(context_window)
        env["USE_MTP"] = mtp_mode
        env["DRAFT_MODEL_PATH"] = draft_model_path
        env.setdefault("SGLANG_PYTHON_BIN", str(sglang_python))
        subprocess.run(
            [
                "bash",
                str(SCRIPTS_DIR / "start_sglang_tp4.sh"),
                str(model_path),
                served_name,
                str(port),
                str(log_file),
                str(pid_file),
            ],
            env=env,
            check=True,
        )
        try:
            wait_http_ok(
                [models_url],
                timeout_s=900.0,
                label=f"SGLang({served_name},mtp={mtp_mode})",
                pid_file=pid_file,
            )
            return
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _materialize_simpool_config(
    env_name: str,
    config_dir: Path,
    sim_gpus: tuple[int, ...],
) -> tuple[Path, int | None]:
    import yaml  # type: ignore[import-untyped]

    spec = ENV_SPECS[env_name]
    src_path = config_dir / spec["config"]
    if not src_path.is_file():
        src_path = CONFIG_DIR / spec["config"]
    raw_text = src_path.read_text(encoding="utf-8")
    had_placeholder = "${RPENT_EVAL_STAGE}" in raw_text
    data = yaml.safe_load(raw_text.replace("${RPENT_EVAL_STAGE}", str(STAGE))) or {}
    remapped = remap_simpool_config(data, sim_gpus)

    # Allow explicit override of RoboPaint OOD dataset root via env var
    if env_name == "robopaint":
        rp_root = os.environ.get("ROBOPAINT_EVAL_DATASET_ROOT")
        if rp_root:
            sim_env = (
                remapped.setdefault("simulators", {})
                .setdefault("robopaint", {})
                .setdefault("env", {})
            )
            sim_env["ROBOPAINT_DATASET_ROOT"] = rp_root

    sim_cfg = (remapped.get("simulators") or {}).get(str(spec["sim_key"])) or {}
    cfg_workers = (
        int(sim_cfg["workers"]) if sim_cfg.get("workers") is not None else None
    )

    if (
        not had_placeholder
        and sim_gpus == (0, 1, 2, 3)
        and not (
            env_name == "robopaint" and os.environ.get("ROBOPAINT_EVAL_DATASET_ROOT")
        )
    ):
        return src_path, cfg_workers

    cfg_out_dir = STAGE / "configs"
    cfg_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg_out_dir / f"active_{spec['pool_group']}.yaml"
    out_path.write_text(yaml.safe_dump(remapped, sort_keys=False), encoding="utf-8")
    return out_path, cfg_workers


def start_simpool(
    env_name: str,
    *,
    config_dir: Path = CONFIG_DIR,
    sim_gpus: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[Path, int | None]:
    spec = ENV_SPECS[env_name]
    cfg_path, cfg_workers = _materialize_simpool_config(env_name, config_dir, sim_gpus)

    log_dir = STAGE / "logs"
    pid_dir = STAGE / "pids"
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_dir.mkdir(parents=True, exist_ok=True)
    if env_name == "robopaint":
        (STAGE / "tmp_robopaint").mkdir(parents=True, exist_ok=True)
        xorg_display = 100 + sim_gpus[3]
        xorg_sock = Path(f"/tmp/.X11-unix/X{xorg_display}")
        if not xorg_sock.exists():
            log(
                f"[WARN] Expected headless Xorg socket {xorg_sock} (DISPLAY=:{xorg_display}) "
                f"for RoboPaint on GPU {sim_gpus[3]} not found; start Xorg before RoboPaint!"
            )

    log_file = log_dir / f"serve_{spec['pool_group']}.log"
    pid_file = pid_dir / f"serve_{spec['pool_group']}.pid"

    env = dict(os.environ)
    for k in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = f"{STAGE / 'repos' / 'RLinf'}:{STAGE / 'repos' / 'RPent'}"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64"

    cmd = [
        str(SERVE_HOST_PY),
        "-u",
        str(STAGE / "repos" / "RPent" / "robots" / "rl" / "deploy" / "serve.py"),
        "--config",
        str(cfg_path),
    ]
    fh = log_file.open("wb")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    fh.close()
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    log(
        f"Started SimPool [{spec['pool_group']}] (for {env_name}) PID={proc.pid} "
        f"sim_gpus={list(sim_gpus)} config={cfg_path} workers={cfg_workers} log={log_file}"
    )
    wait_http_ok(
        spec["health_urls"],
        timeout_s=1800.0,
        label=f"SimPool({spec['pool_group']})",
        pid_file=pid_file,
    )
    log(
        f"SimPool [{spec['pool_group']}] VRAM on {list(sim_gpus)}: {get_gpu_mem_mib(sim_gpus)} MiB"
    )
    return pid_file, cfg_workers


def count_completed(out_dir: Path, limit: int | None = None) -> int:
    """Count finished episodes without letting an excluded case replace a valid one."""
    ep_root = out_dir / "episodes"
    if not ep_root.is_dir():
        return 0
    completed = {p.parent.name for p in ep_root.glob("*/trajectory.json")}
    if limit is None:
        specs = json.loads((BENCH_DIR / "manifest.json").read_text())["benchmarks"]
        spec = specs.get(out_dir.name, {})
        excluded = set(spec.get("known_upstream_invalid", []))
        if excluded:
            with (BENCH_DIR / spec["file"]).open() as tasks:
                valid = {json.loads(line)["query_id"] for line in tasks} - excluded
            completed.intersection_update(f"{qid}__r0" for qid in valid)
    return len(completed)


def run_rollout_env(
    *,
    env_name: str,
    model_url: str,
    model_name: str,
    output_dir: Path,
    tokenizer_dir: Path,
    sglang_python: Path,
    concurrency_override: int | None = None,
    worker_cap: int | None = None,
    seed: int | None = None,
    limit: int | None = None,
    context_window: int = 131072,
    compaction_max_tokens: int = 115000,
    keep_messages: int = 10,
    keep_recent_images: int = 4,
    keep_recent_thinking: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.90,
    top_k: int = 20,
    robopaint_max_actions_per_call: int = 4,
    max_episode_steps: int = 25000,
    max_parallel_read_calls: int = 1,
    max_sweeps: int = 4,
) -> int:
    spec = ENV_SPECS[env_name]
    bench_jsonl = BENCH_DIR / spec["benchmark"]
    assert bench_jsonl.is_file(), f"Missing benchmark file: {bench_jsonl}"
    target = limit if limit is not None else int(spec["expected"])
    min_valid = limit if limit is not None else int(spec.get("min_valid", target))
    concurrency = (
        concurrency_override
        if concurrency_override is not None
        else int(spec["concurrency"])
    )
    if worker_cap is not None and worker_cap > 0:
        concurrency = min(concurrency, worker_cap)
    if limit is not None:
        concurrency = min(concurrency, limit)
    max_turns = int(spec["max_turns"])

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "rollout.log"

    venv_root = sglang_python.parent.parent
    nv_lib_dirs: list[str] = []
    for nv_root in sorted(venv_root.glob("lib/python*/site-packages/nvidia")):
        nv_lib_dirs.extend(str(p) for p in sorted(nv_root.glob("*/lib")))
    nv_libs = ":".join(nv_lib_dirs)
    env = dict(os.environ)
    for k in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    rpent_root = Path(os.environ.get("RPENT_ROOT", str(STAGE / "repos" / "RPent")))
    env["PYTHONPATH"] = str(rpent_root)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if nv_libs:
        env["LD_LIBRARY_PATH"] = f"{nv_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(
            ":"
        )

    for sweep in range(1, max_sweeps + 1):
        done_before = count_completed(output_dir, limit)
        if done_before >= min_valid:
            log(
                f"[{env_name}] Already complete ({done_before}/{target}, min_valid={min_valid}); skipping rollout."
            )
            return done_before

        cmd = [
            str(sglang_python),
            "-u",
            "-m",
            "robots.rl.eval.rollout",
            "--model-url",
            model_url,
            "--model-name",
            model_name,
            "--provider",
            "sglang",
            "--sim-url",
            f"http://127.0.0.1:{spec['port']}",
            "--tasks-jsonl",
            str(bench_jsonl),
            "--output-dir",
            str(output_dir),
            "--concurrency",
            str(concurrency),
            "--max-turns",
            str(max_turns),
            "--max-episode-steps",
            str(max_episode_steps),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
            "--top-k",
            str(top_k),
            "--max-tokens",
            "8192",
            "--context-window",
            str(context_window),
            "--max-actions-per-call",
            str(robopaint_max_actions_per_call if env_name == "robopaint" else 4),
            "--max-parallel-read-calls",
            str(max_parallel_read_calls),
            "--max-output-retries",
            "1",
            "--context-management",
            "dynamic",
            "--compaction-max-tokens",
            str(compaction_max_tokens),
            "--keep-messages",
            str(keep_messages),
            "--keep-recent-images",
            str(keep_recent_images),
            "--keep-recent-thinking",
            str(keep_recent_thinking),
            "--preserve-opening-images",
            "--compaction-tokenizer",
            str(tokenizer_dir),
            "--thinking",
            "--include-jaw-mm",
            "--save-trajectory",
            "--resume",
            "--request-timeout-s",
            "1800" if env_name == "robouniverse" else "900",
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        log(
            f"[{env_name}] Sweep {sweep}/{max_sweeps}: {done_before}/{target} done, "
            f"concurrency={concurrency}, max_turns={max_turns}, log={log_path}"
        )
        t0 = time.monotonic()
        with log_path.open("ab") as fh:
            fh.write(
                f"\n=== SWEEP {sweep} started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode()
            )
            fh.flush()
            rc = subprocess.run(
                cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False
            ).returncode
        dt = time.monotonic() - t0
        done_after = count_completed(output_dir, limit)
        log(
            f"[{env_name}] Sweep {sweep} exited rc={rc} in {dt:.1f}s -> "
            f"{done_after}/{target} completed"
        )
        if done_after >= min_valid:
            return done_after
        if done_after == done_before and sweep >= 2:
            log(f"[WARN] [{env_name}] No progress on sweep {sweep}; stopping retries.")
            return done_after
        time.sleep(5.0)
    return count_completed(output_dir, limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-tag",
        required=True,
        help="Output directory tag (e.g. qwen3.8_27b_base, stage1_step65, stage2_step200)",
    )
    parser.add_argument(
        "--model-path", type=Path, required=True, help="HF model checkpoint directory"
    )
    parser.add_argument(
        "--served-name",
        default=None,
        help="SGLang served model name (defaults to --model-tag)",
    )
    parser.add_argument("--sglang-port", type=int, default=30000)
    parser.add_argument(
        "--sglang-gpus",
        default=os.environ.get("SGLANG_GPUS", "4,5,6,7"),
        help="4 comma-separated GPU indices for SGLang TP=4 (default: 4,5,6,7)",
    )
    parser.add_argument(
        "--sim-gpus",
        default=os.environ.get("SIM_GPUS", "0,1,2,3"),
        help="4 comma-separated healthy GPU indices for SimPools [isaac0,isaac1,isaac2,sam3/xorg] (default: 0,1,2,3)",
    )
    parser.add_argument("--use-mtp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--draft-model-path",
        default=os.environ.get("DRAFT_MODEL_PATH", DEFAULT_TOKENIZER_ENV),
        help="Optional draft model path for NEXTN MTP when checkpoint has mtp_num_hidden_layers=0",
    )
    parser.add_argument("--restart-sglang", action="store_true")
    parser.add_argument(
        "--envs", nargs="+", default=list(DEFAULT_ENV_ORDER), choices=DEFAULT_ENV_ORDER
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(DEFAULT_TOKENIZER_ENV) if DEFAULT_TOKENIZER_ENV else None,
        help="HF tokenizer dir for exact compaction & summary token splitting (defaults to --model-path)",
    )
    parser.add_argument(
        "--sglang-python",
        type=Path,
        default=SGLANG_VENV_PY,
        help="Python executable with SGLang / transformers installed",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Directory containing simpool_<env>.yaml overrides (defaults to robots/rl/eval/configs)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional sampling seed forwarded to rollout.py",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-env episode limit (e.g. 2 for smoke)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None, help="Optional concurrency override"
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=131072,
        help="SGLang & rollout context window (default: 131072)",
    )
    parser.add_argument(
        "--compaction-max-tokens",
        type=int,
        default=115000,
        help="Dynamic compaction token threshold (default: 115000)",
    )
    parser.add_argument(
        "--keep-messages",
        type=int,
        default=10,
        help="Dynamic compaction keep_messages forwarded to rollout.py (default: 10)",
    )
    parser.add_argument(
        "--keep-recent-images",
        type=int,
        default=4,
        help="Dynamic compaction keep_recent_images forwarded to rollout.py (default: 4)",
    )
    parser.add_argument(
        "--keep-recent-thinking",
        type=int,
        default=4,
        help="Dynamic compaction keep_recent_thinking forwarded to rollout.py (default: 4)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature forwarded to rollout.py (default: 0.6)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.90,
        help="Sampling top_p forwarded to rollout.py (default: 0.90)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Sampling top_k forwarded to rollout.py (default: 20)",
    )
    parser.add_argument(
        "--robopaint-max-actions-per-call",
        type=int,
        choices=(4, 16),
        default=4,
        help=(
            "RoboPaint waypoints per call in Table 2 (16 for Stage 1, "
            "4 for the base model and Stage 2). Other benchmarks use 4."
        ),
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=25000,
        help="Simulator step cap forwarded to rollout.py (default: 25000)",
    )
    parser.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=1,
        help="Max parallel readonly calls per turn forwarded to rollout.py (default: 1)",
    )
    parser.add_argument(
        "--keep-simpool",
        action="store_true",
        help="Do not tear down last SimPool on exit",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    sglang_gpus = parse_gpu_list(args.sglang_gpus)
    sim_gpus = parse_gpu_list(args.sim_gpus)
    if set(sglang_gpus) & set(sim_gpus):
        raise ValueError(
            f"--sglang-gpus {sglang_gpus} and --sim-gpus {sim_gpus} must be disjoint!"
        )

    tokenizer_dir = args.tokenizer if args.tokenizer is not None else args.model_path
    draft_model_path = args.draft_model_path or str(tokenizer_dir)
    served_name = args.served_name or args.model_tag
    model_url = f"http://127.0.0.1:{args.sglang_port}/v1"
    run_root = args.output_root / args.model_tag
    run_root.mkdir(parents=True, exist_ok=True)

    log(
        f"=== Sim Eval Start: model={args.model_tag} ({args.model_path}) "
        f"sglang_gpus={list(sglang_gpus)} sim_gpus={list(sim_gpus)} "
        f"envs={args.envs} limit={args.limit} ==="
    )
    ensure_sglang(
        model_path=args.model_path,
        served_name=served_name,
        port=args.sglang_port,
        use_mtp=args.use_mtp,
        draft_model_path=draft_model_path,
        sglang_python=args.sglang_python,
        sglang_gpus=sglang_gpus,
        context_window=args.context_window,
        restart=args.restart_sglang,
    )

    active_pool_group: str | None = None
    active_pid_file: Path | None = None
    active_workers: int | None = None

    try:
        for idx, env_name in enumerate(args.envs):
            spec = ENV_SPECS[env_name]
            out_dir = run_root / env_name
            target = args.limit if args.limit is not None else int(spec["expected"])
            min_valid = (
                args.limit
                if args.limit is not None
                else int(spec.get("min_valid", target))
            )
            completed = count_completed(out_dir, args.limit)
            if completed >= min_valid:
                log(
                    f"[{env_name}] Already complete ({completed}/{target}); "
                    f"skipping SimPool startup."
                )
                continue

            pool_group = str(spec["pool_group"])
            if active_pool_group != pool_group:
                if active_pool_group is not None or active_pid_file is not None:
                    teardown_simpool(active_pid_file, sim_gpus=sim_gpus)
                else:
                    teardown_simpool(sim_gpus=sim_gpus)
                active_pid_file, active_workers = start_simpool(
                    env_name, config_dir=args.config_dir, sim_gpus=sim_gpus
                )
                active_pool_group = pool_group
            else:
                log(f"[{env_name}] Reusing already-running SimPool [{pool_group}].")

            done = run_rollout_env(
                env_name=env_name,
                model_url=model_url,
                model_name=served_name,
                output_dir=out_dir,
                tokenizer_dir=tokenizer_dir,
                sglang_python=args.sglang_python,
                concurrency_override=args.concurrency,
                worker_cap=active_workers,
                seed=args.seed,
                limit=args.limit,
                context_window=args.context_window,
                compaction_max_tokens=args.compaction_max_tokens,
                keep_messages=args.keep_messages,
                keep_recent_images=args.keep_recent_images,
                keep_recent_thinking=args.keep_recent_thinking,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                robopaint_max_actions_per_call=args.robopaint_max_actions_per_call,
                max_episode_steps=args.max_episode_steps,
                max_parallel_read_calls=args.max_parallel_read_calls,
            )
            log(f"[{env_name}] Recorded {done}/{target} episodes")
            sum_cmd = [
                str(args.sglang_python),
                str(SCRIPTS_DIR / "summarize_eval.py"),
                "--runs",
                f"{args.model_tag}={run_root}",
                "--envs",
                env_name,
                "--tokenizer",
                str(tokenizer_dir),
                "--out-json",
                str(out_dir / "eval_summary.json"),
                "--out-md",
                str(out_dir / "eval_summary.md"),
            ]
            subprocess.run(sum_cmd, check=False)

            # Tear down immediately unless the next pending env shares this pool_group
            next_shares_pool = False
            for nxt in args.envs[idx + 1 :]:
                nxt_spec = ENV_SPECS[nxt]
                nxt_min = (
                    args.limit
                    if args.limit is not None
                    else int(nxt_spec.get("min_valid", nxt_spec["expected"]))
                )
                if count_completed(run_root / nxt, args.limit) < nxt_min:
                    next_shares_pool = str(nxt_spec["pool_group"]) == pool_group
                    break
            if not next_shares_pool and not args.keep_simpool:
                teardown_simpool(active_pid_file, sim_gpus=sim_gpus)
                active_pool_group = None
                active_pid_file = None
                active_workers = None
    finally:
        if not args.keep_simpool and active_pid_file is not None:
            teardown_simpool(active_pid_file, sim_gpus=sim_gpus)

    log(f"=== Summarizing {len(args.envs)} benchmarks for {args.model_tag} ===")
    subprocess.run(
        [
            str(args.sglang_python),
            str(SCRIPTS_DIR / "summarize_eval.py"),
            "--runs",
            f"{args.model_tag}={run_root}",
            "--envs",
            *args.envs,
            "--tokenizer",
            str(tokenizer_dir),
            "--out-json",
            str(run_root / "tier1_summary.json"),
            "--out-md",
            str(run_root / "tier1_summary.md"),
        ],
        check=True,
    )
    # A successful summary can describe a partial run. Keep it for diagnosis and resume.
    summary = run_root / "tier1_summary.json"
    report = json.loads(summary.read_text())[args.model_tag]
    incomplete = []
    for name in args.envs:
        if name not in report:
            incomplete.append(f"{name}: no results")
            continue
        overall = report[name]["overall"]
        missing = overall.get("missing_query_ids", [])
        duplicates = overall.get("duplicate_query_ids", [])
        if args.limit is not None and args.limit < overall["expected"]:
            if overall["completed"] < args.limit:
                incomplete.append(
                    f"{name}: {overall['completed']}/{args.limit} episodes"
                )
        elif missing:
            incomplete.append(f"{name}: {len(missing)} missing (e.g. {missing[0]})")
        if duplicates:
            incomplete.append(f"{name}: duplicate ID {duplicates[0]}")
    if incomplete:
        raise SystemExit(
            f"Sim Eval incomplete: {', '.join(incomplete)}. "
            f"See {summary} and the rollout logs. Resume with the same model tag."
        )
    log(f"=== Sim Eval Complete: {args.model_tag} -> {run_root} ===")


if __name__ == "__main__":
    main()
