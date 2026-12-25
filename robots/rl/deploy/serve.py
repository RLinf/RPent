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

"""Launch and supervise SAM3, reward scoring, warm simulator pools, and routers from YAML."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from robots.rl.pool.isaac_pear import presize_fd_table
from robots.rl.pool.server import _raise_nofile_limit
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client, wait_for_ready

logger = get_logger("rpent_serve")


def _spawn(
    name: str,
    cmd: list[str],
    log_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    fh = (log_dir / f"{name}.log").open("ab")
    fh.write(
        f"\n===== [rpent_serve] starting {name} at {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode(
            "utf-8"
        )
    )
    fh.flush()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    fh.close()
    logger.info("Started %s (pid=%d): %s", name, proc.pid, " ".join(cmd))
    return proc


def _terminate_proc(proc: subprocess.Popen, timeout_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _probe_http_health(url: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{url}/health", timeout=timeout_s, trust_env=False)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def _probe_rpc_health(url: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    del timeout_s
    client = None
    try:
        client = make_rpc_client(url)
        res = client.call("healthz")
        return res if isinstance(res, dict) else {"ok": True}
    except Exception:
        return None
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def _wait_http_health(
    url: str, proc: subprocess.Popen, timeout_s: float = 600.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Service exited early with code {proc.returncode} ({url})"
            )
        status = _probe_http_health(url, timeout_s=10.0)
        if status is not None:
            return status
        time.sleep(1.0)
    _terminate_proc(proc)
    raise TimeoutError(f"Timed out waiting for {url}/health")


def _build_sim_cmd(
    sim_name: str,
    sim_cfg: dict[str, Any],
    *,
    default_host: str,
    sam3_pool_url: str | None,
    curobo_endpoints: str | None = None,
    log_dir: Path,
) -> tuple[list[str], str]:
    sim_host = str(sim_cfg.get("host", default_host))
    port = int(sim_cfg["port"])
    sim_py = str(sim_cfg.get("python", sys.executable))
    endpoint = sim_cfg.get(
        "sam3_endpoint", None if sim_name == "robopaint" else sam3_pool_url
    )
    curobo_ep = sim_cfg.get(
        "curobo_endpoints", curobo_endpoints if sim_name == "robotwin" else None
    )
    cmd = [
        sim_py,
        "-m",
        "robots.rl.pool.server",
        "serve",
        "--env",
        sim_name,
        "--host",
        sim_host,
        "--port",
        str(port),
        "--workers",
        str(int(sim_cfg["workers"])),
        "--sim-python",
        sim_py,
        "--sam3-timeout-s",
        str(float(sim_cfg.get("sam3_timeout_s", 120.0))),
        "--max-episodes-per-worker",
        str(int(sim_cfg.get("max_episodes_per_worker", 30))),
        "--max-concurrent-spawns",
        str(int(sim_cfg.get("max_concurrent_spawns", 16))),
        "--log-dir",
        str(log_dir / sim_name),
    ]
    if endpoint:
        cmd.extend(["--sam3-endpoint", str(endpoint)])
    if curobo_ep:
        cmd.extend(["--curobo-endpoints", str(curobo_ep)])
    if sim_cfg.get("sleepable"):
        cmd.append("--sleepable")
    if sim_cfg.get("gpus"):
        cmd.extend(["--gpus", *(str(g) for g in sim_cfg["gpus"])])
    if sim_cfg.get("assets_path"):
        cmd.extend(["--assets-path", str(sim_cfg["assets_path"])])
    if sim_cfg.get("libero_type"):
        cmd.extend(["--libero-type", str(sim_cfg["libero_type"])])
    for yaml_key, flag in (
        ("max_concurrent_opens", "--max-concurrent-opens"),
        ("max_workers_per_case", "--max-workers-per-case"),
        ("min_free_vram_gb", "--min-free-vram-gb"),
        ("open_est_vram_gb", "--open-est-vram-gb"),
        ("open_vram_wait_timeout_s", "--open-vram-wait-timeout-s"),
        ("open_oom_retries", "--open-oom-retries"),
        ("open_oom_backoff_s", "--open-oom-backoff-s"),
        ("execute_rpc_timeout_s", "--execute-rpc-timeout-s"),
        ("render_quality", "--render-quality"),
        ("slots_per_worker", "--slots-per-worker"),
        ("port_base", "--port-base"),
        ("port_stride", "--port-stride"),
        ("reward_endpoint", "--reward-endpoint"),
        ("reward_timeout_s", "--reward-timeout-s"),
    ):
        if sim_cfg.get(yaml_key) is not None:
            cmd.extend([flag, str(sim_cfg[yaml_key])])
    health_host = "127.0.0.1" if sim_host == "0.0.0.0" else sim_host
    return cmd, f"http://{health_host}:{port}"


def _configure_robopaint(sim_cfg: dict[str, Any], sim_env: dict[str, str]) -> None:
    gpus = list(dict.fromkeys(str(gpu) for gpu in (sim_cfg.get("gpus") or [])))
    if not gpus:
        raise ValueError("RoboPaint service requires GPU ordinals in gpus")
    if displays := sim_cfg.get("displays"):
        mapping = {
            str(gpu): str(display) for gpu, display in displays.items() if display
        }
    elif (display_base := sim_cfg.get("display_base")) is not None:
        mapping = {gpu: f":{int(display_base) + int(gpu)}" for gpu in gpus}
    elif len(gpus) == 1:
        display = (
            sim_cfg.get("display") or sim_env.get("DISPLAY") or os.getenv("DISPLAY")
        )
        mapping = {gpus[0]: str(display)} if display else {}
    else:
        mapping = {}
    if missing := set(gpus).difference(mapping):
        raise ValueError(
            f"RoboPaint service requires an Xorg display for GPU ordinals {sorted(missing)}"
        )
    if len({mapping[gpu] for gpu in gpus}) != len(gpus):
        raise ValueError("RoboPaint GPUs must use distinct Xorg displays")
    sim_env["ROBOPAINT_GPU_DISPLAYS"] = json.dumps(mapping)
    sim_env.setdefault("RPENT_WORKER_CPU_CORES", "4")
    if assets := sim_cfg.get("assets_path"):
        player = Path(assets).resolve() / "AgentArk.x86_64"
        if not player.is_file():
            raise ValueError(f"RoboPaint Unity player is missing at {player}")
        sim_env["AGENTARK_ENV_PATH"] = str(player)


def _build_reward_cmd(
    cfg: dict[str, Any], default_host: str, common_env: dict[str, str]
) -> tuple[list[str], dict[str, str], str]:
    host = str(cfg.get("host", default_host))
    port = int(cfg["port"])
    gpu = str(cfg["gpu"])
    if not (gpu.isdecimal() or (gpu.startswith("GPU-") and "," not in gpu)):
        raise ValueError(
            "RoboPaint reward requires one dedicated CUDA GPU ordinal or UUID"
        )
    env = {
        **common_env,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        **{str(key): str(value) for key, value in (cfg.get("env") or {}).items()},
        "CUDA_VISIBLE_DEVICES": gpu,
    }
    cmd = [
        str(cfg.get("python", sys.executable)),
        "-m",
        "robots.rl.reward.server",
        "--host",
        host,
        "--port",
        str(port),
        "--device",
        "cuda:0",
    ]
    for key, flag in (
        ("dino_model", "--dino-model"),
        ("siglip_model", "--siglip-model"),
        ("concurrency", "--concurrency"),
        ("max_pending", "--max-pending"),
    ):
        if cfg.get(key) is not None:
            cmd.extend([flag, str(cfg[key])])
    if cfg.get("local_files_only"):
        cmd.append("--local-files-only")
    health_host = "127.0.0.1" if host == "0.0.0.0" else host
    return cmd, env, f"http://{health_host}:{port}"


def _build_reward_pool_cmds(
    cfg: dict[str, Any], default_host: str, common_env: dict[str, str]
) -> tuple[
    list[tuple[str, list[str], dict[str, str], str]], list[str], dict[str, str], str
]:
    """Build multi-GPU shared reward server backends + load-balancing pool commands."""
    gpus = [str(g) for g in (cfg.get("gpus") or [])]
    if not gpus:
        raise ValueError("RoboPaint reward pool requires non-empty gpus list")
    pool_host = str(cfg.get("host", default_host))
    pool_port = int(cfg.get("pool_port", cfg.get("port", 28569)))
    backend_host = str(cfg.get("backend_host", "127.0.0.1"))
    backend_base_port = int(cfg.get("backend_base_port", 28570))
    py = str(cfg.get("python", sys.executable))
    backend_specs: list[tuple[str, list[str], dict[str, str], str]] = []
    backend_urls: list[str] = []
    for idx, gpu in enumerate(gpus):
        bport = backend_base_port + idx
        bcfg = {
            **cfg,
            "host": backend_host,
            "port": bport,
            "gpu": gpu,
            "max_pending": int(
                cfg.get("backend_max_pending", cfg.get("max_pending", 128))
            ),
        }
        bcmd, benv, burl = _build_reward_cmd(bcfg, backend_host, common_env)
        backend_specs.append((f"robopaint_reward_{idx}_gpu{gpu}", bcmd, benv, burl))
        backend_urls.append(burl)

    extra_backends = [str(u) for u in (cfg.get("extra_backends") or [])]
    pool_cmd = [
        py,
        "-m",
        "robots.rl.reward.pool",
        "--host",
        pool_host,
        "--port",
        str(pool_port),
        "--max-pending",
        str(int(cfg.get("max_pending", 512))),
        "--failover-cooldown-s",
        str(float(cfg.get("failover_cooldown_s", 5.0))),
        "--backend-timeout-s",
        str(float(cfg.get("backend_timeout_s", 60.0))),
        "--backends",
        *backend_urls,
        *extra_backends,
    ]
    health_host = "127.0.0.1" if pool_host == "0.0.0.0" else pool_host
    return (
        backend_specs,
        pool_cmd,
        dict(common_env),
        f"http://{health_host}:{pool_port}",
    )


def main() -> None:
    _raise_nofile_limit()
    presize_fd_table()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated subset of simulators or robopaint_reward to launch",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )

    raw_cfg = args.config.read_text(encoding="utf-8")
    if "${RPENT_EVAL_STAGE}" in raw_cfg:
        raw_cfg = raw_cfg.replace(
            "${RPENT_EVAL_STAGE}",
            os.environ.get("RPENT_EVAL_STAGE", "/dev/shm/rpent_eval"),
        )
    cfg = yaml.safe_load(raw_cfg)
    log_dir = Path(cfg["log_dir"])
    host = cfg.get("host", "127.0.0.1")
    common_env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    only_sims: set[str] | None = (
        {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    )
    procs: list[tuple[str, subprocess.Popen]] = []

    def _shutdown(exit_code: int = 0) -> None:
        logger.info("Stopping all %d RPent services...", len(procs))
        for _name, p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 10.0
        for _name, p in reversed(procs):
            if p.poll() is None:
                try:
                    p.wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    p.kill()
        sys.exit(exit_code)

    signal.signal(signal.SIGINT, lambda *_: _shutdown(0))
    signal.signal(signal.SIGTERM, lambda *_: _shutdown(0))

    try:
        # name -> (cmd, env, health_url, probe_kind) for non-blocking auto-restart
        restartable_specs: dict[str, tuple[list[str], dict[str, str], str, str]] = {}

        # 1. Start local SAM3 backends + Sam3Pool (optional for sim-only nodes)
        sam3_pool_url: str | None = cfg.get("sam3_endpoint")
        if cfg.get("sam3"):
            sam3_cfg = cfg["sam3"]
            sam3_py = sam3_cfg.get("python", sys.executable)
            sam3_host = sam3_cfg.get("host", host)
            backend_host = sam3_cfg.get("backend_host", "127.0.0.1")
            sam3_env = {
                **common_env,
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                **{str(k): str(v) for k, v in (sam3_cfg.get("env") or {}).items()},
                "SAM3_CHECKPOINT_PATH": str(sam3_cfg["checkpoint"]),
            }
            inst_interactivity = bool(sam3_cfg.get("inst_interactivity", True))
            backend_urls: list[str] = []
            base_port = int(sam3_cfg["backend_base_port"])
            for idx, gpu in enumerate(sam3_cfg["gpus"]):
                port = base_port + idx
                url = f"http://{backend_host}:{port}"
                backend_urls.append(url)
                svc_name = f"sam3_{idx}_gpu{gpu}"
                sam3_cmd = [
                    sam3_py,
                    "-m",
                    "components.models.sam3.server",
                    "--transport",
                    "http",
                    "--host",
                    backend_host,
                    "--port",
                    str(port),
                    "--cuda-device",
                    str(gpu),
                ]
                if not inst_interactivity:
                    sam3_cmd.append("--no-inst-interactivity")
                procs.append(
                    (
                        svc_name,
                        _spawn(
                            svc_name,
                            sam3_cmd,
                            log_dir,
                            sam3_env,
                        ),
                    )
                )
                restartable_specs[svc_name] = (sam3_cmd, sam3_env, url, "rpc")
            for url in backend_urls:
                client = make_rpc_client(url)
                wait_for_ready(client, timeout_s=240.0)
                client.close()
            logger.info("All %d SAM3 backends ready", len(backend_urls))

            extra_backends = [str(u) for u in (sam3_cfg.get("extra_backends") or [])]
            pool_port = int(sam3_cfg["pool_port"])
            sam3_pool_url = f"http://{sam3_host}:{pool_port}"
            pool_cmd = [
                sam3_py,
                "-m",
                "components.models.sam3.pool",
                "--host",
                sam3_host,
                "--port",
                str(pool_port),
                "--max-pending",
                str(int(sam3_cfg.get("max_pending", 256))),
                "--timeout-s",
                str(float(sam3_cfg.get("timeout_s", 100.0))),
                "--backends",
                *backend_urls,
                *extra_backends,
            ]
            procs.append(
                ("sam3_pool", _spawn("sam3_pool", pool_cmd, log_dir, common_env))
            )
            health_sam3_host = "127.0.0.1" if sam3_host == "0.0.0.0" else sam3_host
            sam3_pool_health_url = f"http://{health_sam3_host}:{pool_port}"
            restartable_specs["sam3_pool"] = (
                pool_cmd,
                common_env,
                sam3_pool_health_url,
                "rpc",
            )
            client = make_rpc_client(sam3_pool_health_url)
            wait_for_ready(client, timeout_s=60.0)
            client.close()
            logger.info(
                "Sam3Pool ready at %s (max_pending=%s)",
                sam3_pool_url,
                sam3_cfg.get("max_pending", 256),
            )

        # 1b. Start per-GPU shared CuRobo motion planning servers for RoboTwin (optional)
        curobo_endpoints_spec: str | None = cfg.get("curobo_endpoints")
        want_robotwin = "robotwin" in (cfg.get("simulators") or {}) and (
            only_sims is None or "robotwin" in only_sims
        )
        if cfg.get("curobo") and want_robotwin:
            curobo_cfg = cfg["curobo"]
            curobo_py = str(curobo_cfg.get("python", sys.executable))
            curobo_host = str(curobo_cfg.get("host", "127.0.0.1"))
            curobo_base_port = int(curobo_cfg.get("backend_base_port", 28530))
            curobo_env = {
                **common_env,
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                **{str(k): str(v) for k, v in (curobo_cfg.get("env") or {}).items()},
            }
            if curobo_cfg.get("timeout_s") is not None:
                curobo_env.setdefault(
                    "RPENT_CUROBO_TIMEOUT_S", str(float(curobo_cfg["timeout_s"]))
                )
            curobo_urls: list[str] = []
            curobo_pairs: list[str] = []
            for idx, gpu in enumerate(curobo_cfg["gpus"]):
                port = curobo_base_port + idx
                health_host = "127.0.0.1" if curobo_host == "0.0.0.0" else curobo_host
                url = f"http://{health_host}:{port}"
                curobo_urls.append(url)
                curobo_pairs.append(f"{int(gpu)}={url}")
                svc_name = f"curobo_{idx}_gpu{gpu}"
                curobo_cmd = [
                    curobo_py,
                    "-m",
                    "robots.robotwin.curobo_server",
                    "--transport",
                    "http",
                    "--host",
                    curobo_host,
                    "--port",
                    str(port),
                    "--cuda-device",
                    str(gpu),
                ]
                if curobo_cfg.get("assets_path"):
                    curobo_cmd.extend(["--assets-path", str(curobo_cfg["assets_path"])])
                procs.append(
                    (svc_name, _spawn(svc_name, curobo_cmd, log_dir, curobo_env))
                )
                restartable_specs[svc_name] = (curobo_cmd, curobo_env, url, "rpc")
            for url in curobo_urls:
                client = make_rpc_client(url)
                wait_for_ready(client, timeout_s=180.0)
                client.close()
            curobo_endpoints_spec = ",".join(curobo_pairs)
            logger.info(
                "All %d per-GPU CuRobo servers ready (%s)",
                len(curobo_urls),
                curobo_endpoints_spec,
            )

        # 1c. Start RoboPaint reward service or shared-GPU multi-replica reward pool (optional)
        reward_url = None
        reward_cfg = cfg.get("robopaint_reward")
        if reward_cfg and (
            only_sims is None or {"robopaint", "robopaint_reward"} & only_sims
        ):
            startup_timeout = float(reward_cfg.get("startup_timeout_s", 600.0))
            if reward_cfg.get("gpus"):
                backend_specs, pool_cmd, pool_env, reward_url = _build_reward_pool_cmds(
                    reward_cfg, host, common_env
                )
                backend_procs: list[tuple[str, str, subprocess.Popen]] = []
                for svc_name, bcmd, benv, burl in backend_specs:
                    bproc = _spawn(svc_name, bcmd, log_dir, benv)
                    procs.append((svc_name, bproc))
                    restartable_specs[svc_name] = (bcmd, benv, burl, "http")
                    backend_procs.append((svc_name, burl, bproc))
                for svc_name, burl, bproc in backend_procs:
                    status = _wait_http_health(burl, bproc, timeout_s=startup_timeout)
                    logger.info(
                        "RoboPaint reward backend %s ready at %s: %s",
                        svc_name,
                        burl,
                        status,
                    )
                pool_name = "robopaint_reward_pool"
                pool_proc = _spawn(pool_name, pool_cmd, log_dir, pool_env)
                procs.append((pool_name, pool_proc))
                restartable_specs[pool_name] = (pool_cmd, pool_env, reward_url, "http")
                status = _wait_http_health(reward_url, pool_proc, timeout_s=60.0)
                logger.info(
                    "RoboPaint reward pool ready at %s (%d backends): %s",
                    reward_url,
                    len(backend_procs),
                    status,
                )
            else:
                reward_cmd, reward_env, reward_url = _build_reward_cmd(
                    reward_cfg, host, common_env
                )
                service_name = "robopaint_reward"
                proc = _spawn(service_name, reward_cmd, log_dir, reward_env)
                procs.append((service_name, proc))
                restartable_specs[service_name] = (
                    reward_cmd,
                    reward_env,
                    reward_url,
                    "http",
                )
                status = _wait_http_health(
                    reward_url,
                    proc,
                    timeout_s=startup_timeout,
                )
                logger.info(
                    "RoboPaint reward service ready at %s: %s", reward_url, status
                )

        # 2. Start warm simulator pools (optional on router-only nodes).
        # Start non-Isaac pools in parallel, then serialize IsaacSim pools
        # (robolab / robodojo / robouniverse) so different Kit/Carbonite versions
        # (5.0 vs 5.1) never race on /dev/shm/sem.carbonite-sharedmemory during boot.
        isaac_sim_names = {"robolab", "robodojo", "robouniverse"}
        fast_sim_procs: list[tuple[str, str, subprocess.Popen, float]] = []
        isaac_sim_items: list[tuple[str, dict[str, Any]]] = []
        default_sim_timeout = float(cfg.get("startup_timeout_s", 1200.0))

        def _launch_sim(
            sim_name: str, sim_cfg: dict[str, Any]
        ) -> tuple[str, str, subprocess.Popen, float]:
            sim_env = {
                **common_env,
                **{str(k): str(v) for k, v in (sim_cfg.get("env") or {}).items()},
            }
            local_cfg = sim_cfg
            if sim_name == "robopaint":
                _configure_robopaint(local_cfg, sim_env)
                if reward_url is not None:
                    local_cfg = {"reward_endpoint": reward_url, **local_cfg}
            cmd, url = _build_sim_cmd(
                sim_name,
                local_cfg,
                default_host=host,
                sam3_pool_url=sam3_pool_url,
                curobo_endpoints=curobo_endpoints_spec,
                log_dir=log_dir,
            )
            svc_name = f"pool_{sim_name}"
            proc = _spawn(svc_name, cmd, log_dir, sim_env)
            procs.append((svc_name, proc))
            restartable_specs[svc_name] = (cmd, sim_env, url, "http")
            sim_timeout = float(local_cfg.get("startup_timeout_s", default_sim_timeout))
            return sim_name, url, proc, sim_timeout

        for sim_name, sim_cfg in (cfg.get("simulators") or {}).items():
            if only_sims is not None and sim_name not in only_sims:
                continue
            if sim_name in isaac_sim_names:
                isaac_sim_items.append((sim_name, sim_cfg))
            else:
                fast_sim_procs.append(_launch_sim(sim_name, sim_cfg))

        for sim_name, url, proc, sim_timeout in fast_sim_procs:
            status = _wait_http_health(url, proc, timeout_s=sim_timeout)
            logger.info("Simulator pool %s ready at %s: %s", sim_name, url, status)

        for sim_name, sim_cfg in isaac_sim_items:
            sim_name, url, proc, sim_timeout = _launch_sim(sim_name, sim_cfg)
            status = _wait_http_health(url, proc, timeout_s=sim_timeout)
            logger.info("Simulator pool %s ready at %s: %s", sim_name, url, status)

        # 3. Start multi-host SimPoolRouter frontends (optional)
        router_procs: list[tuple[str, str, subprocess.Popen]] = []
        for router_name, router_cfg in (cfg.get("routers") or {}).items():
            if only_sims is not None and router_name not in only_sims:
                continue
            router_host = router_cfg.get("host", host)
            port = int(router_cfg["port"])
            router_py = str(router_cfg.get("python", sys.executable))
            router_env = {
                **common_env,
                **{str(k): str(v) for k, v in (router_cfg.get("env") or {}).items()},
            }
            cmd = [
                router_py,
                "-m",
                "robots.rl.pool.server",
                "router",
                "--env",
                str(router_cfg.get("env_name", router_name)),
                "--host",
                router_host,
                "--port",
                str(port),
                "--request-timeout-s",
                str(float(router_cfg.get("request_timeout_s", 1800.0))),
                "--backends",
                *(str(b) for b in router_cfg["backends"]),
            ]
            if router_cfg.get("failover_cooldown_s") is not None:
                cmd.extend(
                    ["--failover-cooldown-s", str(router_cfg["failover_cooldown_s"])]
                )
            svc_name = f"router_{router_name}"
            proc = _spawn(svc_name, cmd, log_dir, router_env)
            procs.append((svc_name, proc))
            health_host = "127.0.0.1" if router_host == "0.0.0.0" else router_host
            router_url = f"http://{health_host}:{port}"
            restartable_specs[svc_name] = (cmd, router_env, router_url, "http")
            router_procs.append((router_name, router_url, proc))

        for router_name, url, proc in router_procs:
            status = _wait_http_health(url, proc, timeout_s=120.0)
            logger.info("Simulator router %s ready at %s: %s", router_name, url, status)

        logger.info("ALL SERVICES READY. Monitoring child processes...")
        restart_history: dict[str, list[float]] = {}
        # Non-blocking restart state machine: never stalls supervision of sibling services.
        pending_restarts: dict[str, dict[str, Any]] = {}
        max_restarts_window = 10
        window_s = 1800.0
        health_timeout_s = 600.0

        while True:
            now = time.monotonic()

            # Advance any in-flight restarts without blocking the supervisor loop.
            for name in list(pending_restarts):
                st = pending_restarts[name]
                if st["phase"] == "backoff":
                    if now >= st["start_at"]:
                        cmd, svc_env, url, probe_kind = restartable_specs[name]
                        new_proc = _spawn(name, cmd, log_dir, svc_env)
                        procs[st["idx"]] = (name, new_proc)
                        st["phase"] = "health"
                        st["proc"] = new_proc
                        st["probe_kind"] = probe_kind
                        st["deadline"] = now + health_timeout_s
                elif st["phase"] == "health":
                    proc = st["proc"]
                    if proc.poll() is not None:
                        logger.error(
                            "Restarted %s exited before becoming healthy (code=%s)",
                            name,
                            proc.returncode,
                        )
                        pending_restarts.pop(name, None)
                        continue
                    status = (
                        _probe_rpc_health(st["url"], timeout_s=2.0)
                        if st.get("probe_kind") == "rpc"
                        else _probe_http_health(st["url"], timeout_s=2.0)
                    )
                    if status is not None:
                        logger.info(
                            "Restarted %s ready at %s: %s", name, st["url"], status
                        )
                        pending_restarts.pop(name, None)
                    elif now >= st["deadline"]:
                        logger.error(
                            "Restarted %s timed out waiting for %s after %.0fs; "
                            "killing hung process to retry cleanly",
                            name,
                            st["url"],
                            health_timeout_s,
                        )
                        _terminate_proc(proc)
                        pending_restarts.pop(name, None)

            for idx, (name, proc) in enumerate(list(procs)):
                if name in pending_restarts:
                    continue
                code = proc.poll()
                if code is not None:
                    if name in restartable_specs:
                        hist = [
                            ts
                            for ts in restart_history.get(name, [])
                            if now - ts < window_s
                        ]
                        if len(hist) >= max_restarts_window:
                            raise RuntimeError(
                                f"Service {name} crashed {len(hist)} times within "
                                f"{int(window_s)}s (last exit code {code}); aborting crash loop"
                            )
                        backoff_s = min(60.0, 2.0 * (2 ** min(len(hist), 5)))
                        hist.append(now)
                        restart_history[name] = hist
                        _, _, url, probe_kind = restartable_specs[name]
                        logger.error(
                            "Service %s exited with code %s; scheduling restart in %.1fs "
                            "(attempt %d/%d in %ds window) without blocking sibling services",
                            name,
                            code,
                            backoff_s,
                            len(hist),
                            max_restarts_window,
                            int(window_s),
                        )
                        pending_restarts[name] = {
                            "phase": "backoff",
                            "idx": idx,
                            "start_at": now + backoff_s,
                            "url": url,
                            "probe_kind": probe_kind,
                        }
                    else:
                        raise RuntimeError(
                            f"Service {name} exited unexpectedly with code {code}"
                        )
            time.sleep(2.0)
    except Exception:
        logger.exception("Service supervisor failed; shutting down")
        _shutdown(1)


if __name__ == "__main__":
    main()
