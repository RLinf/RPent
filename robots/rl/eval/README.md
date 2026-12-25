# RUA-R1 9-Environment Simulation Evaluation

Evaluate `RUA-R1` checkpoints (or any compatible VLM served through an OpenAI-compatible SGLang endpoint) across **9 embodied manipulation benchmarks (`2,465` scheduled / `2,464` valid episodes)** with zero overlap against RL training splits. All benchmark manifests are committed under `benchmarks/tier1/` with SHA-256 checksums locked in `benchmarks/tier1/manifest.json`.

## Overview

| Benchmark | Robot / Simulator | Manifest (`benchmarks/tier1/`) | Episodes | Primary Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **LIBERO** | Franka single-arm (MuJoCo EGL) | `libero_200.jsonl` | 200 | 4-suite overall SR (`spatial` / `object` / `goal` / `10`) |
| **LIBERO-PRO** *(OOD)* | Franka single-arm (MuJoCo EGL) | `liberopro_780.jsonl` | 780 | Overall SR + 4 perturbation dimensions (`task` / `swap` / `lan` / `object`) |
| **RoboLab-120** | Franka single-arm (Isaac Sim 5.0) | `robolab_240.jsonl` | 240 | Overall SR, official progress score (0–100), Simple / Moderate / Complex SR |
| **RoboDojo** | ARX-X5 dual-arm (Isaac Sim 5.1) | `robodojo_270.jsonl` | 270 | Micro SR (54 settings), 5-dimension Macro SR & score (0–100) |
| **RoboUniverse** *(OOD)* | Franka + AgileX (Isaac Sim 5.0) | `robouniverse_200.jsonl` | 200 | Overall SR, Franka single-arm (100), AgileX dual-arm (100) |
| **RoboTwin 2.0** | Aloha-AgileX dual-arm (SAPIEN + CuRobo) | `robotwin_250.jsonl` | 250 *(249 valid)* | Overall SR (`249` valid), tasks with >= 1 success (`N/50`) |
| **MetaWorld MT50** | Sawyer single-arm (MuJoCo EGL) | `metaworld_275.jsonl` | 275 | MT50 Macro SR (50 tasks), ML45-ID unseen-seed SR (225), ML45-OOD SR (50) |
| **ManiSkill** | Panda / SO-100 / WidowX / Dual-Panda (SAPIEN) | `maniskill_220.jsonl` | 220 | Overall SR (22 tasks), Single-Arm (200), Dual-Arm (20) |
| **RoboPaint** *(OOD)* | Brush arm (Unity AgentArk + DINOv2/SigLIP) | `robopaint_30.jsonl` | 30 | Mean visual score (0–100), pass rate (`>= 0.5`), Stage 1 / 2 / 3 breakdown |

All 9 benchmarks share the **128K evaluation protocol** (`temperature=0.6`, `top_p=0.90`, `top_k=20`, `max_tokens=8192`, `context_window=131072`, dynamic compaction at `115000` tokens keeping `10` messages / `4` images / `4` thinking turns, `max_turns=100`, `max_episode_steps=25000`, `max_parallel_read_calls=1`, `max_actions_per_call=4`).

## Prerequisites

1. An 8×80 GB H100 evaluation node (4 GPUs for `TP=4` SGLang `0.5.22+`, 4 GPUs for one simulator pool at a time).
2. Paired checkouts of **`RLinf:reproduce/rua-r1`** and **`RPent:reproduce/rua-r1`**.
3. Shared evaluation root (`RPENT_PUBLIC_ROOT`) containing the simulator venvs (`envs/`), assets (`assets/`, including unpacked `robopaint-test-ood-30-v1`), repos (`repos/`), and model weights (`models/`).

## Step-by-Step Evaluation

### 1. Stage Simulator Venvs and Assets to Local `/dev/shm`

Staging runtimes to node-local tmpfs avoids distributed filesystem contention during parallel simulator startup:

```bash
export RPENT_PUBLIC_ROOT=/path/to/shared_eval_root
export RPENT_EVAL_WORKTREE=/path/to/RPent
export RLINF_EVAL_WORKTREE=/path/to/RLinf
export RPENT_EVAL_STAGE=/dev/shm/rpent_eval
export ROBOPAINT_XORG_GPU=3  # physical sim_gpus[3] used for RoboPaint Xorg (:103)

bash robots/rl/eval/scripts/stage_eval_node.sh
```

### 2. Minimal 2-Episode Verification

Verify SGLang serving, the LIBERO pool, and trajectory output before launching the full 2,465-episode run:

```bash
export RPENT_SGLANG_PYTHON=/path/to/sglang_venv/bin/python
export RPENT_EVAL_TOKENIZER=/path/to/Qwen3.8-27B
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs_rua_r1

"$RPENT_SGLANG_PYTHON" -u robots/rl/eval/scripts/run_tier1_eval.py \
  --model-tag stage2_step200_check \
  --model-path /path/to/global_step_200/actor/hf_checkpoint \
  --tokenizer "$RPENT_EVAL_TOKENIZER" \
  --draft-model-path "$RPENT_EVAL_TOKENIZER" \
  --envs libero \
  --limit 2 \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

**Expected output**: `summary.json` under `$RPENT_EVAL_OUTPUT_ROOT/stage2_step200_check/libero/` reporting `episodes_completed: 2` and `infra_errors: 0`.

### 3. Run the Full 9-Environment Suite (Resumable)

Remove `--envs` and `--limit` to run all 9 benchmarks sequentially. Interruptions are safe: `--resume` skips completed episodes and skips pool startup for finished environments (`done >= min_valid`).

```bash
"$RPENT_SGLANG_PYTHON" -u robots/rl/eval/scripts/run_tier1_eval.py \
  --model-tag stage2_step200 \
  --model-path /path/to/global_step_200/actor/hf_checkpoint \
  --tokenizer "$RPENT_EVAL_TOKENIZER" \
  --draft-model-path "$RPENT_EVAL_TOKENIZER" \
  --sglang-gpus 4,5,6,7 \
  --sim-gpus 0,1,2,3 \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

### 4. Generate Side-by-Side Metrics

`summarize_eval.py` computes turn, token (`thinking` vs `tool_call`), compaction, and action-chunk metrics from lossless `full_messages` for both **All Episodes** and **Success-Only Episodes**:

```bash
"$RPENT_SGLANG_PYTHON" robots/rl/eval/scripts/summarize_eval.py \
  --runs \
    stage2_step200="$RPENT_EVAL_OUTPUT_ROOT/stage2_step200" \
  --tokenizer "$RPENT_EVAL_TOKENIZER" \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/summary_9env.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/summary_9env.md"
```

---

## Reference Details

<details>
<summary>Directory Layout (<code>robots/rl/eval/</code>)</summary>

```text
eval/
├── README.md                                  # Evaluation guide and protocol specification
├── benchmarks/tier1/                          # 9 frozen JSONL manifests + manifest.json + generator
├── configs/                                   # Parameterized 4-GPU simpool_*.yaml configs (8 files)
├── rollout/                                   # Standalone async rollout client (python -m robots.rl.eval.rollout)
└── scripts/
    ├── stage_eval_node.sh                     # Idempotent ${RPENT_EVAL_STAGE} staging script
    ├── start_sglang_tp4.sh                    # TP=4 SGLang launcher (BF16, FA3, NEXTN MTP, 128K context)
    ├── run_tier1_eval.py                      # Single-node 4+4 GPU sequential orchestrator
    ├── run_tier1_campaign.sh                  # Multi-checkpoint campaign wrapper
    └── summarize_eval.py                      # Lossless full_messages metric aggregator
```

</details>

<details>
<summary>Locked 128K Evaluation Parameters (Decoding, Tool Protocol, and Compaction)</summary>

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| `temperature` / `top_p` / `top_k` | `0.6` / `0.90` / `20` | Locked evaluation sampling (do not use RL exploration `top_k=-1`). |
| `seed` | `None` | Unseeded by default (optional `--seed`). |
| `thinking` / `max_tokens` | `True` / `8192` | `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`; `finish_reason="length"` terminates the episode. |
| `context_window` / `compaction_max_tokens` | `131072` / `115000` | Dynamic compaction using the exact Qwen3.8 HF tokenizer. |
| `keep_messages` / `keep_recent_images` / `keep_recent_thinking` | `10` / `4` / `4` | `preserve_opening_images=True` always retains step-0 scene images. |
| `max_parallel_read_calls` / `max_actions_per_call` / `max_output_retries` | `1` / `4` / `1` | Single-tool-per-turn workflow (`parallel_tool_calls=false`), `enforce_seen_views=False`, `include_jaw_mm=True`. |
| `max_turns` / `max_episode_steps` / `render_quality` | `100` / `25000` / `fast` | Envs with lower native ceilings (`robolab`, `robouniverse`, `robopaint`) clamp automatically via `min`. |
| Serving (`TP=4` H100 SGLang `0.5.22+`) | `bfloat16`, FA3, `NEXTN` MTP | `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `NCCL_NVLS_ENABLE=0`. |

</details>

<details>
<summary>Per-Benchmark Exact Task, Seed, and Zero-Leakage Splits</summary>

1. **LIBERO (`libero_200.jsonl`, SHA-256 `db9869eb8401`)**: 4 standard suites (`spatial`, `object`, `goal`, `10`) × 10 tasks × 5 `.pruned_init` seeds (`40..44`). Zero overlap with `seeds 0..39` training splits (`libero_10` is 100% unseen for Stage 1).
2. **LIBERO-PRO (`liberopro_780.jsonl`, SHA-256 `39a28bebf8bc`)**: 16 perturbation suites (`{spatial, object, goal, 10} × {_task, _swap, _lan, _object}`), 156 valid tasks × 5 seeds (`40..44`; 4 upstream tasks with empty init files skipped). 100% OOD; `libero_200 + liberopro_780` matches the 980-episode 20-suite benchmark.
3. **RoboLab-120 (`robolab_240.jsonl`, SHA-256 `8007ad063f93`)**: All 120 tasks from `robots/robolab/task_catalog.json` (`64` Simple / `39` Moderate / `17` Complex) × 2 unseen seeds (`1000, 1001`; training used `0..19`).
4. **RoboDojo (`robodojo_270.jsonl`, SHA-256 `1865bb94071b`)**: 54 `arx_x5` settings across 5 capability dimensions × 5 held-out deterministic layouts (`seed=0, layout=20..24, random=False`; training used `layout 0..19`).
5. **RoboUniverse (`robouniverse_200.jsonl`, SHA-256 `103c57e41d70`)**: Stratified sample from official `splits/heldout500.csv` (`100` Franka + `100` AgileX, `SEED=20261209`). 100% OOD.
6. **RoboTwin 2.0 (`robotwin_250.jsonl`, SHA-256 `6dd0897c989a`)**: 50 dual-arm tasks × 5 official `100000+` `demo_randomized` seeds (training used `0..1133`). Known upstream issue: `robotwin-place_a2b_right-s100005` deterministically fails seed validation (`requested 100005, got 100006`), so `249/250` is full valid completion.
7. **MetaWorld MT50 (`metaworld_275.jsonl`, SHA-256 `45595909a851`)**: 45 ML45-train tasks × 5 unseen initial states (`MT1(task, seed=1000), index=0..4`, verified 0/50 `rand_vec` overlap against training `seed=0`) + 5 held-out ML45-OOD tasks (`bin-picking-v3`, `box-close-v3`, `door-lock-v3`, `door-unlock-v3`, `hand-insert-v3`) × 10 seeds.
8. **ManiSkill (`maniskill_220.jsonl`, SHA-256 `da286f1b62c4`)**: 22 tasks (`20` single-arm + `2` dual-arm) × 10 unseen seeds (`1000..1009`; training used `0..49`).
9. **RoboPaint OOD (`robopaint_30.jsonl`, SHA-256 `ae4023326a4d`)**: `robopaint-test-ood-30-v1` (`10` Stage 1 + `10` Stage 2 + `10` Stage 3, `seed=2026`, `max_steps_per_attempt=32`), audited for 0 overlap against `robopaint-20261202-v2`. Extract `robopaint-test-ood-30-v1.tar.gz` to `$RPENT_PUBLIC_ROOT/assets/robopaint/robopaint-test-ood-30-v1` (or set `ROBOPAINT_EVAL_DATASET_ROOT`).

</details>

<details>
<summary>8×H100 4+4 Physical GPU Isolation & 128K KV Concurrency Rules</summary>

- **4+4 GPU split**: `--sglang-gpus` (default `4,5,6,7`) stays resident across all 9 benchmarks; `--sim-gpus` (default `0,1,2,3`, logical slots `[g0, g1, g2, g3]`) hosts one simulator pool at a time.
- **Isaac Sim isolation (`robolab`, `robodojo`, `robouniverse`)**: `g0, g1, g2` run Isaac Sim only (no Xorg, no SAM3); `g3` runs SAM3 only.
- **RoboPaint isolation (`robopaint`)**: `g3` runs headless Xorg `:{100 + g3}` + 24 Unity workers; `g2` runs the DINOv2 + SigLIP reward service.
- **Headless EGL/Vulkan pools (`libero`, `liberopro`, `metaworld`, `maniskill`, `robotwin`)**: Use all 4 `sim_gpus`. `libero` and `liberopro` automatically share one warm pool.
- **Bypassing a Vulkan-impaired GPU**: Place any CUDA-healthy / Vulkan-degraded GPU in `--sglang-gpus` and 4 fully healthy GPUs in `--sim-gpus` (e.g., `--sglang-gpus 3,5,6,7 --sim-gpus 0,1,2,4`); `run_tier1_eval.py` remaps every `simpool_*.yaml` automatically.
- **128K KV concurrency**: Keep per-`TP=4`-server concurrency in the `14–18` range (`libero/liberopro/robopaint/robolab: 16`, `robotwin/metaworld/maniskill: 14`, `robodojo/robouniverse: 18`) to maintain `>95%` prefix cache hit rates; for multi-node speedup, shard manifests with `--shard` rather than pushing one server past `20` concurrent long episodes.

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
assert manifest["zero_train_overlap_verified"] is True
for name, info in manifest["benchmarks"].items():
    p = bench_dir / info["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], name
    n = sum(1 for ln in p.read_text().splitlines() if ln.strip())
    assert n == info["count"], (name, n, info["count"])
    print(f"OK {name:14s}: {n:4d} eps | {info['file']} | {info['sha256'][:12]}")
PY
```

</details>
