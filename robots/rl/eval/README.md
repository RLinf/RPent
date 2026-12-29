# RUA-R1 Simulation Evaluation

## Quick Start

Try [RUA-R1 (Stage 2)](https://huggingface.co/RLinf/RUA-R1) on **two LIBERO episodes** to check model serving, simulation and trajectory output. This run needs no Isaac Sim assets or training data. To measure success rates, run the [four-benchmark evaluation](#four-benchmark-evaluation).

> Use a **dedicated node with eight 80 GB H100s** for either run. The [runner](scripts/run_tier1_eval.py) uses GPUs 4–7 for SGLang and 0–3 for simulation. It stops matching simulator, SGLang and CUDA MPS processes by name and clears Isaac Sim shared memory.

### Set up the node

Use Linux with Bash, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 with NVCC and NVIDIA EGL. Request [SAM 3 access](https://huggingface.co/facebook/sam3). If you have a workspace from the [RLinf Training Quick Start](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) with SGLang, SAM 3, LIBERO and the local Qwen3.8-27B model and tokenizer, skip the installation.

<details>
<summary>Install from an empty directory</summary>

Clone both paper branches. Use the [RLinf installer for SGLang 0.5.22](https://github.com/RLinf/RLinf/tree/db099b08b85ae928f0be6f2a811c2feed03f4888/requirements) in a separate directory. The installer needs root or passwordless sudo. Add `--no-root` if the [system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) are already installed.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT"/{repos,envs,models,assets/libero-config,runs,installer}
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
cd "$RPENT_ROOT/repos/RLinf"
git archive db099b08b85ae928f0be6f2a811c2feed03f4888 requirements pyproject.toml \
  | tar -x -C "$RPENT_ROOT/installer"
cd "$RPENT_ROOT/installer"
unset MEGATRON_PATH
UV_TORCH_BACKEND=cu130 bash requirements/install.sh agentic \
  --engine sglang --sglang 0.5.22 --python 3.12 --no-install-rlinf \
  --venv "$RPENT_ROOT/envs/rl27"
```

Install SAM 3 and LIBERO. Both RUA-R1 checkpoints use the Qwen3.8-27B tokenizer and can use the base model for speculative decoding.

```bash
cd "$RPENT_ROOT/repos/RPent"
export LIBERO_CONFIG_PATH="$RPENT_ROOT/assets/libero-config"
hf="$RPENT_ROOT/envs/rl27/bin/hf"
"$hf" auth login
"$hf" download facebook/sam3 sam3.pt --local-dir "$RPENT_ROOT/assets"
"$hf" download Qwen/Qwen3.8-27B --local-dir "$RPENT_ROOT/models/Qwen3.8-27B"
./rpent-install.sh install model-sam3 --venv "$RPENT_ROOT/envs/sam3"
./rpent-install.sh install robot-libero --venv "$RPENT_ROOT/envs/libero"
"$RPENT_ROOT/envs/libero/bin/liberopro-download-assets" --skip-existing
```

</details>

Run the remaining commands in the same Bash shell. The runner starts the simulator pools locally.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
export RPENT_EVAL_STAGE="$RPENT_ROOT"
export RPENT_SERVE_PYTHON="$RPENT_ROOT/envs/libero/bin/python"
export RPENT_SGLANG_PYTHON="$RPENT_ROOT/envs/rl27/bin/python"
export RPENT_EVAL_TOKENIZER="$RPENT_ROOT/models/Qwen3.8-27B"
export RPENT_EVAL_OUTPUT_ROOT="$RPENT_ROOT/runs/eval"
```

### Choose a checkpoint

Choose one BF16 checkpoint. The download command defaults to Stage 2.

| Model | Training | First line of the download command |
| --- | --- | --- |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | 7 simulators, step 200 | `repo=RUA-R1 paint_k=4` |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | 5 simulators, step 65 | `repo=RUA-R1-Stage1 paint_k=16` |

Only the optional [ArkPaint evaluation](#benchmark-coverage) uses `paint_k`.

```bash
repo=RUA-R1 paint_k=4
tag="$repo"
model="$RPENT_ROOT/models/$repo"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$repo" --local-dir "$model"
```

<details>
<summary>Use a local training checkpoint or the base model</summary>

Select one line. The first uses the [step 65 checkpoint](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#4-train-and-evaluate).

```bash
tag=stage1_step65 paint_k=16 model="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/actor/hf_checkpoint"
# tag=stage2_step200 paint_k=4 model="$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint"
# tag=qwen3.8_27b_base paint_k=4 model="$RPENT_EVAL_TOKENIZER"
```

</details>

Use a fresh `tag` for each independent run. Reusing a tag resumes that run and skips completed episodes.

### Run two LIBERO episodes

```bash
RPENT_ROOT="$PWD" "$RPENT_SGLANG_PYTHON" robots/rl/eval/scripts/run_tier1_eval.py \
  --model-tag "${tag}-libero-check" --model-path "$model" \
  --envs libero --limit 2
```

Look for `Sim Eval Complete` and two `episodes/*/trajectory.json` files under `$RPENT_EVAL_OUTPUT_ROOT/${tag}-libero-check/libero/`. The check passes even if the robot fails both tasks. `tier1_summary.json` lists the remaining 198 LIBERO IDs as missing and omits the four-benchmark mean.

## Four-benchmark evaluation

Use a **dedicated node with eight 80 GB H100s**. The [runner](scripts/run_tier1_eval.py) stops matching simulator, SGLang and CUDA MPS processes and clears Isaac Sim shared memory.

[Set up the node](#set-up-the-node) and [choose a checkpoint](#choose-a-checkpoint) if you have not already done so. The `-libero-check` suffix keeps trial trajectories separate from the full run.

1. For RoboLab-120, download the [Isaac Sim assets](../README.md#required-assets) and install just RoboLab from the [Stage 1 instructions](../README.md#prepare-the-simulator-nodes).
2. Install [RoboTwin 2.0](../README.md#robotwin) for either checkpoint. The [evaluation splits](benchmarks/tier1/) include the test seeds. You can skip the RoboTwin training seed list and ArkPaint assets.

```bash
envs=(libero liberopro robotwin robolab)
```

<details>
<summary>Run eight benchmarks without the RoboPaint assets</summary>

Install the Meta-World, ManiSkill and RoboDojo runtimes as well. This online run includes RoboUniverse and excludes RoboPaint. Expect 2,434 valid episodes out of 2,435.

**RoboUniverse** uses the [RoboLab interpreter](configs/simpool_robouniverse.yaml), the catalog and materializer from [RLinf #1935](https://github.com/RLinf/RLinf/pull/1935), and the [RoboUniverse-10K dataset](https://huggingface.co/datasets/Einsia/RoboUniverse-10K). Fetch the adapter in a separate directory to keep the training checkout intact. Download only the 200 archives named by the evaluation manifest. The simulator may fetch shared assets on first use.

```bash
envs=(libero liberopro metaworld maniskill robotwin robolab robodojo robouniverse)
ru="$RPENT_ROOT/assets/robouniverse"
mkdir -p "$ru/data" "$ru/assets"
git init "$ru/rlinf-1935"
git -C "$ru/rlinf-1935" fetch --depth 1 https://github.com/RLinf/RLinf.git \
  2cda145f96af6bc8346835cbb2437ab2e8146b1c
git -C "$ru/rlinf-1935" checkout --detach FETCH_HEAD
uv pip install --python "$RPENT_ROOT/envs/robolab/bin/python" \
  -r robots/rl/requirements/rl-robouniverse.txt

"$RPENT_SGLANG_PYTHON" - "$ru/data" <<'PY'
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
```

</details>

<details>
<summary>Run all nine benchmarks including ArkPaint (RoboPaint)</summary>

Complete the eight-benchmark setup above. Add the [RoboPaint worker, player and scoring service](../README.md#prepare-the-simulator-nodes). This brings the expected count to 2,464 valid episodes out of 2,465.

**RoboPaint** requires the separate `robopaint-test-ood-30-v1` image bundle under `$RPENT_ROOT/assets/robopaint/`. The [30 evaluation prompts](benchmarks/tier1/robopaint_30.jsonl) are included. Supply the OOD images and masks separately. The training generator covers only the training split. The [scoring template](configs/simpool_robopaint.yaml) expects the same two model revisions as training, in revision-specific directories. Link the downloaded weights once.

```bash
models="$RPENT_ROOT/assets/robopaint/models"
mkdir -p "$models/facebook/dinov2-base" "$models/google/siglip-so400m-patch14-384"
ln -s "$models/dinov2-base" "$models/facebook/dinov2-base/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
ln -s "$models/siglip-so400m-patch14-384" \
  "$models/google/siglip-so400m-patch14-384/9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
```

**ArkPaint limits.** The [30 tasks](benchmarks/tier1/robopaint_30.jsonl) each set `max_steps_per_attempt=32`. Appendix C describes a 96-step cap. The examples allow 4 waypoints per call for Base and Stage 2, and 16 for Stage 1. Setting `paint_k=16` matches the per-call limit in Table 10 and leaves the 32-step task limit unchanged.

Check that display `:103` is free. Start Xorg for this run and release it afterwards with `bash robots/rl/deploy/start_headless_xorg.sh stop "3" 100`.

```bash
envs+=(robopaint)
bash robots/rl/deploy/start_headless_xorg.sh start "3" 100
```

</details>

### Run the evaluation

The paper reports single-pass results (Pass@1). The runner can retry missing episodes after infrastructure errors. See the [evaluation protocol](#evaluation-protocol) for tasks, seeds and sampling settings.

```bash
RPENT_ROOT="$PWD" "$RPENT_SGLANG_PYTHON" robots/rl/eval/scripts/run_tier1_eval.py \
  --model-tag "$tag" --model-path "$model" \
  --envs "${envs[@]}" --robopaint-max-actions-per-call "$paint_k"
```

### Check the results

Open `$RPENT_EVAL_OUTPUT_ROOT/$tag/tier1_summary.md`. The **Four-benchmark mean** appears when all **1,469 valid episodes** have exactly one result. It averages the unrounded success rates for LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0 with equal weight.

Compare each benchmark with the corresponding [Table 2 result](../../../README.md#paper-results). The Stage 2 score of **57.3** averages [all nine benchmarks](#benchmark-coverage). Running all nine leaves the scope of the four-benchmark mean unchanged.

In `tier1_summary.json`, read `$tag` → `four_benchmark_mean_pct`. The mean excludes `robotwin-place_a2b_right-s100005`. If the simulator completes this case, it still counts toward the raw RoboTwin results.

If the full run exits with missing or duplicate IDs, check `missing_query_ids` and `duplicate_query_ids` under each benchmark’s `overall`. Inspect `rollout.log` and `infra_errors.jsonl` in that benchmark’s directory. Fix the error and rerun with the same tag and model to resume.

<details>
<summary>Recompute the metrics from saved trajectories</summary>

The [summary script](scripts/summarize_eval.py) reads `full_messages` and reports token, turn, compaction and action counts for all episodes and successful episodes.

```bash
"$RPENT_SGLANG_PYTHON" robots/rl/eval/scripts/summarize_eval.py \
  --runs \
    "$tag=$RPENT_EVAL_OUTPUT_ROOT/$tag" \
  --tokenizer "$RPENT_EVAL_TOKENIZER" \
  --envs "${envs[@]}" \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/$tag/tier1_summary.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/$tag/tier1_summary.md"
```

</details>

## Evaluation Protocol

### Tasks and seeds

Each [JSONL file](benchmarks/tier1/) fixes the episode IDs, instructions and simulator inputs. The runner reads these files directly. You can evaluate a checkpoint without rebuilding the splits or downloading training data.

| Benchmark | Tasks | Environment inputs | Valid episodes |
| --- | ---: | --- | ---: |
| [LIBERO (ID)](benchmarks/tier1/libero_200.jsonl) | 40 | Initial states 40–44 per task | 200 |
| [LIBERO-PRO (OOD)](benchmarks/tier1/liberopro_780.jsonl) | 156 | Initial states 40–44 for each valid perturbation task | 780 |
| [RoboLab-120](benchmarks/tier1/robolab_240.jsonl) | 120 | Seeds 1000 and 1001 per task | 240 |
| [RoboTwin 2.0](benchmarks/tier1/robotwin_250.jsonl) | 50 | Five task-specific `demo_randomized` seeds per task | 249 of 250 |

**LIBERO measures in-distribution (ID) performance.** Training uses initial states 0–49. The Stage 1 pool contains 150 of the 200 evaluation combinations of suite, task and initial state. Stage 2 adds LIBERO-10 (Long) and contains all 200. The [manifest](benchmarks/tier1/manifest.json) counts matches against each training file.

**LIBERO-PRO measures out-of-distribution (OOD) generalization.** Its tasks vary object appearance, spatial relations, language or goals. Four tasks have no initial states, leaving 156 of 160.

### Sampling and action limits

| Setting | Quick Start |
| --- | --- |
| Temperature / top-p / top-k | `0.6` / `0.90` / `20` |
| Model sampling seed | Unset. The optional `--seed` sets the model seed and leaves the environment inputs unchanged. |
| Generation and context | Up to 8,192 tokens per reply and 131,072 tokens of context |
| Model turns | Up to 100 replies per episode |
| Simulator steps | The runner passes `--max-episode-steps 25000`. Individual simulators can stop earlier. |
| Actions per call (`K_max`) | 4 on all benchmarks except ArkPaint, which uses `--robopaint-max-actions-per-call` |

**LIBERO and LIBERO-PRO** use the same budget. A single model reply can trigger several actions, each requiring multiple simulator steps. The Cartesian controller limits each step to 0.03 m of translation and 0.12 rad of rotation. For a like-for-like comparison, match the controller, turn limit and simulator step limit (Appendix G.1).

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

## Evaluation files

<details>
<summary>Directory Layout (<code>robots/rl/eval/</code>)</summary>

```text
eval/
├── README.md                                  # Evaluation guide and protocol specification
├── benchmarks/tier1/                          # 9 frozen JSONL manifests + manifest.json + generator
├── configs/                                   # Parameterized 4-GPU simpool_*.yaml configs (8 files)
├── rollout/                                   # Standalone async rollout client (python -m robots.rl.eval.rollout)
└── scripts/
    ├── stage_eval_node.sh                     # Optional staging for a prebuilt dedicated node
    ├── start_sglang_tp4.sh                    # TP=4 SGLang launcher (BF16, FA3, NEXTN MTP, 128K context)
    ├── run_tier1_eval.py                      # Single-node 4+4 GPU sequential orchestrator
    ├── run_tier1_campaign.sh                  # Multi-checkpoint campaign wrapper
    └── summarize_eval.py                      # Metrics from saved trajectories
```

</details>

<details>
<summary>Serving and context management</summary>

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| `thinking` / `max_tokens` | `True` / `8192` | `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`; `finish_reason="length"` terminates the episode. |
| `context_window` / `compaction_max_tokens` | `131072` / `115000` | Dynamic compaction using the exact Qwen3.8 HF tokenizer. |
| `keep_messages` / `keep_recent_images` / `keep_recent_thinking` | `10` / `4` / `4` | `preserve_opening_images=True` always retains step-0 scene images. |
| `max_parallel_read_calls` / `max_output_retries` | `1` / `1` | The model calls one tool per turn. |
| Serving (`TP=4` H100 SGLang `0.5.22`) | `bfloat16`, FA3, `NEXTN` MTP | `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `NCCL_NVLS_ENABLE=0`. |

</details>

<details>
<summary>Additional benchmark splits</summary>

1. [RoboDojo](benchmarks/tier1/robodojo_270.jsonl) covers 54 settings on layouts 20–24 (`seed=0`). Training uses layouts 0–19.
2. [RoboUniverse](benchmarks/tier1/robouniverse_200.jsonl) uses 100 Franka and 100 AgileX cases from `splits/heldout500.csv`. Seed `20261209` selects the cases.
3. [Meta-World](benchmarks/tier1/metaworld_275.jsonl) uses five unseen initial states per ML45 training task and ten states per held-out task.
4. [ManiSkill 3](benchmarks/tier1/maniskill_220.jsonl) uses seeds 1000–1009 for 22 tasks.
5. [RoboPaint](benchmarks/tier1/robopaint_30.jsonl) uses ten references per difficulty level from `robopaint-test-ood-30-v1` with seed 2026. The JSONL lists the relative paths and SHA-256 digests. The separate image bundle supplies the images and masks.

</details>

<details>
<summary>GPU Placement During Evaluation</summary>

The default layout keeps SGLang on GPUs 4–7. The runner reuses the LIBERO pool for LIBERO-PRO and starts one pool at a time for the other benchmarks.

| Simulators | Placement on GPUs 0–3 |
| --- | --- |
| RoboLab, RoboDojo, RoboUniverse | Isaac Sim on 0–2, SAM 3 on 3 |
| RoboPaint | Unity on 3 with Xorg display `:103`, DINOv2 and SigLIP on 2 |
| LIBERO, LIBERO-PRO, Meta-World, ManiSkill, RoboTwin | Headless EGL or Vulkan across 0–3 |

The [runner](scripts/run_tier1_eval.py) sets concurrency per benchmark. If you remap GPUs, keep the inference and simulation lists disjoint and start Xorg on the last simulation GPU with display number `100 + GPU index`.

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
