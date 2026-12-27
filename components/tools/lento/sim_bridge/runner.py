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

"""Multi-GPU strict single-pass Pass@1 runner for Lento external benchmark shards."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from rpent.utils.logging import get_logger

from .client import SimBridgeClient
from .helpers import resolve_sim_python, sim_env_vars, wait_http, wait_sock
from .toolkit import run_lento_episode

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Launch perception services, warm simulator workers, and evaluate one shard."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--env",
        required=True,
        choices=["metaworld", "maniskill", "robopaint", "robodojo", "robouniverse"],
    )
    ap.add_argument("--shard", required=True, help="JSONL benchmark manifest shard")
    ap.add_argument("--out-dir", required=True, help="Fresh shard output directory")
    ap.add_argument(
        "--sgl-urls", required=True, help="Comma-separated OpenAI /v1 base URLs"
    )
    ap.add_argument("--model-name", default="lento-1.0")
    ap.add_argument(
        "--molmo-gpus", default="", help="Comma-separated GPU IDs for Molmo2-8B"
    )
    ap.add_argument(
        "--seg-gpus",
        default="",
        help="Comma-separated GPU IDs for FastSAM+SigLIP2 (empty for robopaint)",
    )
    ap.add_argument(
        "--sim-gpus",
        required=True,
        help="Comma-separated GPU IDs for simulator bridge workers",
    )
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--port-offset", type=int, default=0)
    ap.add_argument("--reward-endpoint", default="")
    ap.add_argument("--assets-path", default="")
    ap.add_argument(
        "--external-sim-repo",
        default=os.environ.get("RPENT_EXTERNAL_SIM_REPO", ""),
    )
    ap.add_argument(
        "--lento-python",
        default=os.environ.get("RPENT_LENTO_PYTHON", sys.executable),
    )
    ap.add_argument(
        "--nono-bin-dir",
        default=os.environ.get("RPENT_NONO_BIN_DIR", ""),
    )
    ap.add_argument("--molmo-path", default="")
    ap.add_argument("--fastsam-path", default="")
    ap.add_argument("--siglip-path", default="")
    ap.add_argument("--gallery-dir", default="")
    args = ap.parse_args(argv)

    if args.nono_bin_dir and args.nono_bin_dir not in os.environ.get("PATH", "").split(
        ":"
    ):
        os.environ["PATH"] = f"{args.nono_bin_dir}:{os.environ.get('PATH', '')}"

    out_dir = Path(args.out_dir)
    eps_dir = out_dir / "episodes"
    logs_dir = out_dir / "logs"
    if eps_dir.exists() and any(eps_dir.iterdir()):
        raise SystemExit(
            f"STRICT PASS@1 VIOLATION: {eps_dir} is non-empty! Refusing to overwrite."
        )
    eps_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(line)
        for line in Path(args.shard).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sgl_urls = [u.strip() for u in args.sgl_urls.split(",") if u.strip()]
    molmo_gpus = [int(x) for x in args.molmo_gpus.split(",") if x.strip()]
    seg_gpus = [int(x) for x in args.seg_gpus.split(",") if x.strip()]
    sim_gpus = [int(x) for x in args.sim_gpus.split(",") if x.strip()]
    gallery_root = Path(args.gallery_dir) if args.gallery_dir else None

    pkg_dir = Path(__file__).resolve().parent
    procs: list[subprocess.Popen[Any]] = []
    socks: list[str] = []
    molmo_urls: list[str] = []
    seg_urls: list[str] = []
    host_name = socket.gethostname()
    t_start = time.time()

    try:
        base_m_port = 19400 + args.port_offset * 40
        for idx, gpu in enumerate(molmo_gpus if args.env != "robopaint" else []):
            port = base_m_port + idx
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd = [
                args.lento_python,
                "-u",
                "-m",
                "components.tools.lento.sim_bridge.perception_server",
                "--role",
                "grounder",
                "--port",
                str(port),
            ]
            if args.molmo_path:
                cmd += ["--model-path", args.molmo_path]
            with (logs_dir / f"molmo_g{gpu}.log").open("wb") as logf:
                procs.append(
                    subprocess.Popen(
                        cmd, env=env, stdout=logf, stderr=subprocess.STDOUT
                    )
                )
            molmo_urls.append(f"http://127.0.0.1:{port}")

        base_s_port = 19420 + args.port_offset * 40
        if args.env != "robopaint" and seg_gpus:
            for idx, gpu in enumerate(seg_gpus):
                port = base_s_port + idx
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                cmd = [
                    args.lento_python,
                    "-u",
                    "-m",
                    "components.tools.lento.sim_bridge.perception_server",
                    "--role",
                    "segmenter",
                    "--port",
                    str(port),
                ]
                if args.fastsam_path:
                    cmd += ["--fastsam-path", args.fastsam_path]
                if args.siglip_path:
                    cmd += ["--siglip-path", args.siglip_path]
                with (logs_dir / f"seg_g{gpu}.log").open("wb") as logf:
                    procs.append(
                        subprocess.Popen(
                            cmd, env=env, stdout=logf, stderr=subprocess.STDOUT
                        )
                    )
                seg_urls.append(f"http://127.0.0.1:{port}")

        sim_py = resolve_sim_python(args.env)
        worker_specs: list[tuple[int, int, str]] = []
        slot_idx = 0
        for gpu in sim_gpus:
            for worker_id in range(args.workers_per_gpu):
                sock_p = f"/tmp/lento_bridge_{args.env}_{args.port_offset}_g{gpu}_w{worker_id}.sock"
                Path(sock_p).unlink(missing_ok=True)
                env = sim_env_vars(
                    args.env,
                    gpu,
                    worker_tag=f"le_p{args.port_offset}_w{worker_id}",
                    external_sim_repo=args.external_sim_repo,
                )
                cmd = [
                    sim_py,
                    "-u",
                    str(pkg_dir / "worker.py"),
                    "--env",
                    args.env,
                    "--gpu",
                    str(gpu),
                    "--sock",
                    sock_p,
                    "--port-base",
                    str(24000 + args.port_offset * 500),
                    "--port-slot",
                    str(slot_idx),
                ]
                if args.external_sim_repo:
                    cmd += ["--external-sim-repo", args.external_sim_repo]
                if args.assets_path:
                    cmd += ["--assets-path", args.assets_path]
                if args.reward_endpoint:
                    cmd += ["--reward-endpoint", args.reward_endpoint]
                with (logs_dir / f"bridge_g{gpu}_w{worker_id}.log").open("wb") as logf:
                    procs.append(
                        subprocess.Popen(
                            cmd, env=env, stdout=logf, stderr=subprocess.STDOUT
                        )
                    )
                socks.append(sock_p)
                worker_specs.append((gpu, worker_id, sock_p))
                slot_idx += 1
                if args.env in {"robodojo", "robouniverse"}:
                    time.sleep(1.5)

        for url in molmo_urls + seg_urls:
            wait_http(f"{url}/health", timeout_s=180.0)
        for sp in socks:
            wait_sock(
                sp,
                timeout_s=900.0 if args.env in {"robodojo", "robouniverse"} else 600.0,
            )
        logger.info(
            "[%s] LENTO READY env=%s tasks=%d workers=%d molmo=%d seg=%d",
            host_name,
            args.env,
            len(rows),
            len(worker_specs),
            len(molmo_urls),
            len(seg_urls),
        )

        task_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        for row in rows:
            task_queue.put(row)
        lock = threading.Lock()
        stats = {"done": 0, "ok": 0, "err": 0, "score_sum": 0.0, "score_n": 0}
        audit_rows: list[dict[str, Any]] = []

        def _worker(idx: int, gpu: int, sock_p: str) -> None:
            m_url = molmo_urls[idx % len(molmo_urls)] if molmo_urls else ""
            s_url = seg_urls[idx % len(seg_urls)] if seg_urls else None
            llm_url = sgl_urls[idx % len(sgl_urls)]
            client = SimBridgeClient(sock_p)
            try:
                while True:
                    try:
                        row = task_queue.get_nowait()
                    except queue.Empty:
                        return
                    qid = str(row["query_id"])
                    safe_qid = qid.replace(":", "__").replace("/", "_")
                    tmp_dir = eps_dir / f".tmp_{safe_qid}"
                    fin_dir = eps_dir / safe_qid
                    if tmp_dir.exists():
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    res = run_lento_episode(
                        bridge=client,
                        task_row=row,
                        env_name=args.env,
                        out_dir=tmp_dir,
                        sgl_base_url=llm_url,
                        model_name=args.model_name,
                        molmo_url=m_url,
                        fast_perception_url=s_url,
                        max_cells=args.max_turns,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        gallery_root=gallery_root,
                    )
                    tmp_dir.rename(fin_dir)
                    with lock:
                        stats["done"] += 1
                        if res.get("success"):
                            stats["ok"] += 1
                        if res.get("errors"):
                            stats["err"] += 1
                        if res.get("score") is not None:
                            stats["score_sum"] += float(res["score"])
                            stats["score_n"] += 1
                        audit_rows.append(
                            {
                                "query_id": qid,
                                "gpu": gpu,
                                "success": bool(res.get("success")),
                                "score": res.get("score"),
                                "turns": res.get("turns"),
                                "tokens": res.get("tokens"),
                                "errors": res.get("errors"),
                                "seconds": res.get("seconds"),
                            }
                        )
            finally:
                client.close()

        threads = [
            threading.Thread(target=_worker, args=(i, g, sp), daemon=True)
            for i, (g, _, sp) in enumerate(worker_specs)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        audit = {
            "model": args.model_name,
            "harness": "lento_1.0_stateless",
            "env": args.env,
            "host": host_name,
            "shard": args.shard,
            "total": len(rows),
            "completed": stats["done"],
            "success": stats["ok"],
            "errors": stats["err"],
            "strict_pass1_single_pass": True,
            "elapsed_s": round(time.time() - t_start, 1),
            "episodes": audit_rows,
        }
        (out_dir / "pass1_audit.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "SHARD_COMPLETE lento/%s %d/%d (%.2f%%) err=%d in %.1fs",
            args.env,
            stats["ok"],
            stats["done"],
            100.0 * stats["ok"] / max(int(stats["done"]), 1),
            stats["err"],
            time.time() - t_start,
        )
    finally:
        for proc in procs:
            with contextlib.suppress(Exception):
                proc.terminate()
        time.sleep(1.0)
        for proc in procs:
            with contextlib.suppress(Exception):
                proc.kill()
        for sp in socks:
            Path(sp).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
