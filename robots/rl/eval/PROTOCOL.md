# RUA-R1 evaluation protocol

Use the [evaluation guide](README.md) to select a model and run a benchmark. See [tasks and seeds](README.md#evaluation-protocol) for the four core splits.

## Sampling and action limits

| Setting | Quick Start |
| --- | --- |
| Temperature / top-p / top-k | `0.6` / `0.90` / `20` |
| Model sampling seed | Unset. The optional `--seed` sets the model seed and leaves the environment inputs unchanged. |
| Generation and context | Up to 8,192 tokens per reply and 131,072 tokens of context |
| Model turns | Up to 100 replies per episode |
| Simulator steps | The runner passes `--max-episode-steps 25000`. Individual simulators can stop earlier. |
| Actions per call (`K_max`) | 4 on all benchmarks except ArkPaint, which uses `--robopaint-max-actions-per-call` |

**LIBERO and LIBERO-PRO** use the same budget. A single model reply can trigger several actions, each requiring multiple simulator steps. The Cartesian controller limits each step to 0.03 m of translation and 0.12 rad of rotation. For a like-for-like comparison, match the controller, turn limit and simulator step limit (Appendix G.1).

## Recompute scores

From the RPent checkout, set `RPENT_ROOT` and `tag` as in the [Quick Start](README.md#quick-start). Adjust `--envs` to match the saved run.

```bash
out="$RPENT_ROOT/runs/eval/$tag"
"$RPENT_ROOT/envs/rl27/bin/python" robots/rl/eval/scripts/summarize_eval.py \
  --runs "$tag=$out" --tokenizer "$RPENT_ROOT/models/Qwen3.8-27B" \
  --envs libero liberopro robotwin robolab \
  --out-json "$out/tier1_summary.json" --out-md "$out/tier1_summary.md"
```

## Benchmark Coverage

Table 2 averages eight success rates and the ArkPaint similarity score (0–100). Use the five-dimension macro average for RoboDojo, the MT50 task average for Meta-World and the 249 valid episodes for RoboTwin. The nine manifests contain 2,464 valid episodes. ArkPaint requires a separate image bundle.

| Benchmark | Robot / Simulator | Manifest (`benchmarks/tier1/`) | Episodes | Primary Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **LIBERO** *(ID)* | Franka single-arm (MuJoCo EGL) | `libero_200.jsonl` | 200 | 4-suite overall SR (`spatial` / `object` / `goal` / `10`) |
| **LIBERO-PRO** *(OOD)* | Franka single-arm (MuJoCo EGL) | `liberopro_780.jsonl` | 780 | Overall SR + 4 perturbation dimensions (`task` / `swap` / `lan` / `object`) |
| **RoboLab-120** | Franka single-arm (Isaac Sim 5.0) | `robolab_240.jsonl` | 240 | Overall SR, official progress score (0–100), Simple / Moderate / Complex SR |
| **RoboDojo** | ARX-X5 dual-arm (Isaac Sim 5.1) | `robodojo_270.jsonl` | 270 | Micro SR (54 settings), 5-dimension Macro SR & score (0–100) |
| **RoboUniverse** *(OOD)* | Franka + AgileX (Isaac Sim 5.0) | `robouniverse_200.jsonl` | 200 | Overall SR, Franka single-arm (100), AgileX dual-arm (100) |
| **RoboTwin 2.0** | Aloha-AgileX dual-arm (SAPIEN + CuRobo) | `robotwin_250.jsonl` | 250 *(249 valid)* | Overall SR (`249` valid), tasks with >= 1 success (`N/50`) |
| **Meta-World MT50** | Sawyer single-arm (MuJoCo EGL) | `metaworld_275.jsonl` | 275 | MT50 Macro SR (50 tasks), ML45-ID unseen-seed SR (225), ML45-OOD SR (50) |
| **ManiSkill 3** | Panda / SO-100 / WidowX / Dual-Panda (SAPIEN) | `maniskill_220.jsonl` | 220 | Overall SR (22 tasks), Single-Arm (200), Dual-Arm (20) |
| **ArkPaint** (`robopaint`) *(OOD)* | Brush arm (Unity AgentArk + DINOv2/SigLIP) | `robopaint_30.jsonl` | 30 | Mean visual score (0–100), pass rate (`>= 0.5`), Stage 1 / 2 / 3 breakdown |

<details>
<summary>Additional benchmark splits</summary>

1. [RoboDojo](benchmarks/tier1/robodojo_270.jsonl) covers 54 settings on layouts 20–24 (`seed=0`). Training uses layouts 0–19.
2. [RoboUniverse](benchmarks/tier1/robouniverse_200.jsonl) uses 100 Franka and 100 AgileX cases from `splits/heldout500.csv`. Seed `20261209` selects the cases.
3. [Meta-World](benchmarks/tier1/metaworld_275.jsonl) uses five unseen initial states per ML45 training task and ten states per held-out task.
4. [ManiSkill 3](benchmarks/tier1/maniskill_220.jsonl) uses seeds 1000–1009 for 22 tasks.
5. [RoboPaint](benchmarks/tier1/robopaint_30.jsonl) uses ten references per difficulty level from `robopaint-test-ood-30-v1` with seed 2026. The JSONL lists the relative paths and SHA-256 digests. The separate image bundle supplies the images and masks.

</details>

<details>
<summary>Verify Manifest SHA-256 Checksums</summary>

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path

bench_dir = Path("robots/rl/eval/benchmarks/tier1")
manifest = json.loads((bench_dir / "manifest.json").read_text())
assert manifest["num_benchmarks"] == 9
assert manifest["total_episodes"] == 2465
assert manifest["valid_episodes"] == 2464
for name, info in manifest["benchmarks"].items():
    p = bench_dir / info["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], name
    n = sum(1 for ln in p.read_text().splitlines() if ln.strip())
    assert n == info["count"], (name, n, info["count"])
    print(f"OK {name:14s}: {n:4d} eps | {info['file']} | {info['sha256'][:12]}")
PY
```

</details>
