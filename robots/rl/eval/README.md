# RUA-R1 Simulation Evaluation

[简体中文](README.zh-CN.md) · [Four benchmarks](#four-benchmark-evaluation) · [Evaluation protocol](#evaluation-protocol)

## Quick Start

Run **two LIBERO episodes** with [RUA-R1](https://huggingface.co/RLinf/RUA-R1) to check model serving, simulation and trajectory output. You can skip training, Isaac Sim and the multi-node simulator setup.

> **Use a dedicated node with eight 80 GB H100s.** The [runner](scripts/run_tier1_eval.py) uses GPUs 4–7 for SGLang and 0–3 for simulation. It stops matching simulator, SGLang and CUDA MPS processes by name and clears Isaac Sim shared memory.

### Evaluation budget and timing

Each of the four benchmarks allows up to **100 model turns** and **25,000 simulator steps** per episode. [One call can execute up to four actions](PROTOCOL.md#sampling-and-action-limits). Each action can take multiple simulator steps.

Per-episode averages for **RUA-R1 (Stage 2, step 200)** cover [all 1,469 valid episodes](#evaluation-protocol), including failures.

| Benchmark | Turns | Sim steps | Output tokens | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| LIBERO | 22.0 | 1,205 | 9.8k | 186.8 |
| LIBERO-PRO | 27.7 | 1,575 | 13.8k | 166.2 |
| RoboTwin 2.0 | 38.6 | 11,672 | 21.4k | 249.7 |
| RoboLab-120 | 44.9 | 2,096 | 25.0k | 1,418.1 |

[Table 16](https://arxiv.org/html/2612.41437v2#A7.T16) reports turns and output tokens under *All*. Steps and wall time come from the same evaluation runs. Wall time includes inference and simulation. It varies with hardware and concurrency.

### Set up the node

Use Linux, Bash, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 with NVCC and NVIDIA EGL. Request [SAM 3 access](https://huggingface.co/facebook/sam3). If your [training workspace](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) already has SGLang, Qwen3.8-27B, SAM 3 and LIBERO, skip the installation.

<details>
<summary>Install from an empty directory</summary>

The [installer](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/install_rua_r1.sh) downloads Qwen3.8-27B for its tokenizer and speculative decoding. It needs root or passwordless sudo. Add `--no-root` to the installer command if the [system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) are already installed.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/repos"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git "$RPENT_ROOT/repos/RLinf"
git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git "$RPENT_ROOT/repos/RPent"
bash "$RPENT_ROOT/repos/RLinf/examples/agent/rpent/install_rua_r1.sh"
"$RPENT_ROOT/envs/rl27/bin/hf" auth login
bash "$RPENT_ROOT/repos/RPent/robots/rl/deploy/install_sim.sh" libero
```

</details>

In **every new shell**, set the workspace path and enter the RPent checkout. If you use a custom path, set `RPENT_ROOT` to that absolute path instead of the default `$HOME/rua-r1`. Stay in this shell.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
```

### Choose a checkpoint

Download [Stage 2 at step 200](https://huggingface.co/RLinf/RUA-R1) or change the first line to `repo=RUA-R1-Stage1` for [step 65](https://huggingface.co/RLinf/RUA-R1-Stage1). For a local checkpoint, skip this block and use the next one.

```bash
repo=RUA-R1
tag="$repo"
model="$RPENT_ROOT/models/$repo"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$repo" --local-dir "$model"
```

<details>
<summary>Use a local training checkpoint or the base model</summary>

Copy only the line for your model and remove any leading `#`. The first selects [Stage 1](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#4-train-and-evaluate).

```bash
tag=stage1_step65 model="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/actor/hf_checkpoint"
# tag=stage2_step200 model="$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint"
# tag=qwen3.8_27b_base model="$RPENT_ROOT/models/Qwen3.8-27B"
```

</details>

### Run two LIBERO episodes

```bash
bash robots/rl/eval/run_eval.sh --model-tag "${tag}-libero-check" \
  --model-path "$model" --envs libero --limit 2
```

Look for `Sim Eval Complete` and two `episodes/*/trajectory.json` files under `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/`. Even two failed tasks can confirm that the pipeline works. The other 198 IDs are missing by design.

## Four-benchmark evaluation

Use the same **dedicated eight-H100 node**. The runner stops matching services and clears shared memory. Starting here? [Set up the node](#set-up-the-node) and [choose a checkpoint](#choose-a-checkpoint) first.

1. [Download the Isaac Sim assets](../README.md#required-assets) and install the [RoboLab system dependencies](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html). RoboLab uses CUDA 12.8. Keep CUDA 13 for SGLang.
2. Install the two extra simulators once. Skip this block if both are already installed. RPent includes the test seeds. You do not need the RoboTwin training split or ArkPaint assets.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

The trial and full run save results separately. Reuse the same `tag` to skip completed episodes. Use a new `tag` if you change the model or [evaluation budget](#evaluation-budget-and-timing), or want to start over.

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs libero liberopro robotwin robolab
```

### Check the results

Open `$RPENT_ROOT/runs/eval/$tag/tier1_summary.md`. **Four-benchmark mean** appears once all 1,469 valid episodes have exactly one result. It averages the four unrounded success rates equally. The Stage 2 score of **57.3** in [Table 2](../../../README.md#paper-results) covers all nine benchmarks.

For an incomplete run, check `missing_query_ids` and `duplicate_query_ids` in `tier1_summary.json`. Inspect `rollout.log` and `infra_errors.jsonl` for the affected benchmark. Fix the cause and rerun with the same model and tag.

## Evaluation Protocol

The [frozen splits](benchmarks/tier1/) fix tasks, initial states and seeds. The runner retries missing episodes after infrastructure errors. Each valid episode counts once (Pass@1).

| Benchmark | Tasks | Environment inputs | Valid episodes |
| --- | ---: | --- | ---: |
| [LIBERO (ID)](benchmarks/tier1/libero_200.jsonl) | 40 | Initial states 40–44 per task | 200 |
| [LIBERO-PRO (OOD)](benchmarks/tier1/liberopro_780.jsonl) | 156 | Initial states 40–44 for each valid perturbation task | 780 |
| [RoboLab-120](benchmarks/tier1/robolab_240.jsonl) | 120 | Seeds 1000 and 1001 per task | 240 |
| [RoboTwin 2.0](benchmarks/tier1/robotwin_250.jsonl) | 50 | Five task-specific `demo_randomized` seeds per task | 249 of 250 |

**LIBERO measures in-distribution (ID) performance.** Training uses initial states 0–49. The Stage 1 pool contains 150 of the 200 evaluation combinations of suite, task and initial state. Stage 2 adds LIBERO-10 (Long) and contains all 200. The [manifest](benchmarks/tier1/manifest.json) counts matches against each training file.

**LIBERO-PRO measures out-of-distribution (OOD) generalization.** Its tasks vary object appearance, spatial relations, language or goals. Four tasks have no initial states, leaving 156 of 160.

Use `four_benchmark_mean_pct` in `tier1_summary.json`. It excludes `robotwin-place_a2b_right-s100005` even if this case appears in the raw results.

[Sampling and action limits](PROTOCOL.md#sampling-and-action-limits) · [Recompute scores](PROTOCOL.md#recompute-scores) · [Run eight or nine benchmarks](EXTENDED.md)
