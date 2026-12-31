#!/usr/bin/env bash
# Rebuild the 400 S1 and 500 S2 training references with RPent's original generator.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the shared RUA-R1 workspace}"
python="$root/envs/robopaint-reward/bin/python"
paint="$root/assets/robopaint"
version=robopaint-20261202-v2
if [[ -e "$paint/$version" ]]; then
    echo "$paint/$version already exists. Use the existing dataset or choose a new workspace." >&2
    exit 1
fi

mkdir -p "$paint"
cd "$(mktemp -d "$paint/sources.XXXXXXXX")"
raw=https://raw.githubusercontent.com
jobs="$raw/RLinf/RPent/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs"
curl -fsSL --retry 3 -O "$jobs/build_robopaint_dataset.py"
curl -fsSL --retry 3 -O "$jobs/robopaint_twemoji_whitelist.json"
curl -fsSL --retry 3 -O "$raw/notofonts/noto-cjk/Sans2.004/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf"
curl -fsSL --retry 3 -O "$raw/matplotlib/matplotlib/v3.10.8/lib/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"
sha256sum -c - <<'EOF'
c7fcd2814ea5f9fa240793fd0b92ba0d8b99b871ba4661f8a5710289a53139a1  build_robopaint_dataset.py
b140063697388aa94cc343eb40eee93782b4e04c45bd2ddd95cd593414fd0905  robopaint_twemoji_whitelist.json
b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a  NotoSansCJKsc-Bold.otf
b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167  DejaVuSans-Bold.ttf
EOF
git clone --depth 1 --branch v14.0.2 https://github.com/twitter/twemoji.git twemoji

export PYTHONPATH="$root/repos/RPent"
"$python" - > palette.json <<'PY'
import json
from robots.rl.reward.robopaint_v41 import PALETTE_RGB

# The first entry is the paper color. The generator takes the ten paint colors.
print(json.dumps({"UNITY_PALETTE_10": PALETTE_RGB[1:].astype(int).tolist()}))
PY
"$python" build_robopaint_dataset.py --programmed-only --seed 107 \
    --palette palette.json --font DejaVuSans-Bold.ttf --cjk-font NotoSansCJKsc-Bold.otf \
    --twemoji twemoji --dataset-version "$version" --out "$paint/$version"
