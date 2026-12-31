# RUA-R1 Simulation Evaluation

[简体中文](README.zh-CN.md) · [Four benchmarks](#four-benchmark-evaluation) · [Evaluation protocol](#evaluation-protocol)

## Quick Start

Run **two LIBERO episodes** with [RUA-R1](https://huggingface.co/RLinf/RUA-R1) to check inference, simulation and trajectory output. You can skip training, Isaac Sim and the multi-node simulator setup.

### Evaluation budget

All four benchmarks allow up to **100 model turns** and **25,000 simulator steps** per episode. Each `execute_actions` call can run [up to four actions](PROTOCOL.md#sampling-and-action-limits). A single action can take several simulator steps.

### Set up the node

**Hardware** · One node with eight 80 GB H100s. By default, GPUs 0–3 run the simulators and 4–7 run SGLang.

> ⚠️ The [evaluation script](scripts/run_tier1_eval.py) can stop other services and clear shared memory. Run it on a node with no other jobs.

Use Linux, Bash, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 with NVCC and NVIDIA EGL. Request [SAM 3 access](https://huggingface.co/facebook/sam3). Skip installation if your [training workspace](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) already has SGLang, Qwen3.8-27B, SAM 3 and LIBERO.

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

Run the remaining commands in one shell. If your workspace differs from `$HOME/rua-r1`, set `RPENT_ROOT` to its absolute path first.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
```

### Choose a checkpoint

Download [Stage 2 at step 200](https://huggingface.co/RLinf/RUA-R1) or set `repo=RUA-R1-Stage1` for [Stage 1 at step 65](https://huggingface.co/RLinf/RUA-R1-Stage1). For a local checkpoint, skip the download and expand the option below.

```bash
repo=RUA-R1
tag="$repo"
model="$RPENT_ROOT/models/$repo"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$repo" --local-dir "$model"
```

<details>
<summary>Use a local training checkpoint or the base model</summary>

Run only the line for your model, removing any leading `#`. The first line uses [Stage 1](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#4-train-and-evaluate).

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

Look for `Sim Eval Complete` and two `episodes/*/trajectory.json` files in `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/`. The trial checks the pipeline regardless of task success. The summary lists the other 198 episodes as missing.

## Four-benchmark evaluation

If you skipped the LIBERO trial, [set up the node](#set-up-the-node) and [choose a checkpoint](#choose-a-checkpoint) first.

1. [Download the Isaac Sim assets](../README.md#required-assets) and install the [RoboLab system dependencies](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html). RoboLab uses CUDA 12.8 and SGLang uses CUDA 13.
2. Install RoboLab and RoboTwin if needed. RPent includes the evaluation seeds. You can skip the RoboTwin training split and ArkPaint assets.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

The trial and full run save results separately. Reuse a `tag` to skip completed episodes. Use a new one if you change the model or [evaluation budget](#evaluation-budget), or want to start over.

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
