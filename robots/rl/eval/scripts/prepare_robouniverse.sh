#!/usr/bin/env bash
# Fetch only the RoboUniverse archives named by the frozen evaluation split.
set -euo pipefail

cd "${RPENT_ROOT:?Set RPENT_ROOT to the RUA-R1 workspace}/repos/RPent"
ru="$RPENT_ROOT/assets/robouniverse"
mkdir -p "$ru/data" "$ru/assets"
git init "$ru/rlinf-1935"
git -C "$ru/rlinf-1935" fetch --depth 1 https://github.com/RLinf/RLinf.git \
  2cda145f96af6bc8346835cbb2437ab2e8146b1c
git -C "$ru/rlinf-1935" checkout --detach FETCH_HEAD
uv pip install --python "$RPENT_ROOT/envs/robolab/bin/python" \
  -r robots/rl/requirements/rl-robouniverse.txt

"$RPENT_ROOT/envs/rl27/bin/python" - "$ru/data" <<'PY'
import csv, json, sys
from pathlib import Path
from huggingface_hub import snapshot_download

def download(files):
    snapshot_download("Einsia/RoboUniverse-10K", repo_type="dataset",
                      revision="ae170e8093dd6061765c14f2fb6a209432517d85",
                      local_dir=sys.argv[1], allow_patterns=files)

download(["catalog.csv", "splits/heldout500.csv"])
with (Path(sys.argv[1]) / "catalog.csv").open() as stream:
    archives = {row["case"]: row["archive"] for row in csv.DictReader(stream)}
manifest = Path("robots/rl/eval/benchmarks/tier1/robouniverse_200.jsonl")
cases = [json.loads(json.loads(line)["answer"])["case"] for line in manifest.read_text().splitlines()]
assert len(set(cases)) == 200
download([archives[case] for case in cases])
PY
