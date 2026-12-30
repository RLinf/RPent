#!/usr/bin/env bash
# Start the paper's simulator pools on each host, then its routers on the head.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the shared RUA-R1 workspace}"
cd "$root/repos/RPent"
deploy=robots/rl/deploy
case "${2:-}" in
    1) template=sim_services_stage1_5env_h100.example.yaml; displays="6 7" ;;
    2) template=sim_services_stage2_7env_h100.example.yaml; displays="5 6 7" ;;
    *) echo "Usage: bash $0 pools|routers|check 1|2" >&2; exit 2 ;;
esac

case "$1" in
    pools)
        python="$root/envs/libero/bin/python"
        logs="$root/logs/$(hostname)"
        scratch="${TMPDIR:-/tmp}/rua-r1-$USER"
        mkdir -p "$logs" "$scratch/isaac_caches" "$scratch/tmp_robopaint"
        config="$logs/pools.yaml"
        "$python" - "$deploy/$template" "$logs" "$scratch" > "$config" <<'PY'
import os, sys
from pathlib import Path

template, logs, scratch = sys.argv[1:]
text = Path(template).read_text()
text = text.replace("/path/to/rpent_ppo/logs", logs)
for folder in ("isaac_caches", "tmp_robopaint"):
    text = text.replace(f"/path/to/rpent_ppo/{folder}", f"{scratch}/{folder}")
print(text.replace("/path/to/rpent_ppo", os.environ["RPENT_ROOT"]))
PY
        bash "$deploy/start_headless_xorg.sh" start "$displays" 100
        ;;
    routers|check)
        python="$root/envs/robopaint-reward/bin/python"
        config="$root/routers.yaml"
        "$python" - "$1" "$deploy/$template" "$config" <<'PY'
import os, sys
from pathlib import Path

import httpx
import yaml

action, template, output = sys.argv[1:]
root = Path(os.environ["RPENT_ROOT"])
hosts = (root / "sim-nodes.txt").read_text().split()
if len(hosts) != 8 or len(set(hosts)) != 8:
    raise SystemExit("Expected eight distinct simulator addresses in sim-nodes.txt")

pools = yaml.safe_load(Path(template).read_text())["simulators"]
source = Path(template).with_name("sim_routers_7env.example.yaml")
cfg = yaml.safe_load(source.read_text().replace("/path/to/rpent_ppo", str(root)))
cfg["routers"] = {name: cfg["routers"][name] for name in pools}
for name, router in cfg["routers"].items():
    port = router["port"]
    router["backends"] = [f"http://{host}:{port}" for host in hosts]
    if action == "check":
        url = f"http://127.0.0.1:{port}/health"
        pool = httpx.get(url, trust_env=False, timeout=30).raise_for_status().json()
        if not (pool["ok"] and len(pool["backends"]) == len(hosts)
                and pool["workers_total"] == pool["workers_target"] > 0):
            raise SystemExit(f"{name} is not ready: {pool}")
        print(name, pool["workers_total"])
if action == "routers":
    Path(output).write_text(yaml.safe_dump(cfg))
PY
        if [[ $1 == check ]]; then exit 0; fi
        ;;
    *) echo "Usage: bash $0 pools|routers|check 1|2" >&2; exit 2 ;;
esac

exec "$python" -m robots.rl.deploy.serve --config "$config"
