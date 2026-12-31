# RUA-R1 Simulation Evaluation

[简体中文](README.zh-CN.md) · [Four benchmarks](#four-benchmark-evaluation) · [Evaluation protocol](#evaluation-protocol)

## Quick Start

Run two LIBERO episodes with [RUA-R1](https://huggingface.co/RLinf/RUA-R1) on one node with eight 80 GB H100s. This trial requires no training data or Isaac Sim.

### Evaluation budget

All four benchmarks allow up to **100 model turns** and **25,000 simulator steps** per episode. Each `execute_actions` call runs [up to four actions](PROTOCOL.md#sampling-and-action-limits).

### Set up the node

> The [evaluation script](scripts/run_tier1_eval.py) can stop services and clear shared memory. Check that no other jobs are running on the node.

Run the following commands in one shell. To use a directory other than `$HOME/rua-r1`, set `RPENT_ROOT` before installation.

<details>
<summary>First-time setup from an empty directory</summary>

Use Linux, Bash, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/), CUDA 13 with NVCC and NVIDIA EGL. Request [SAM 3 access](https://huggingface.co/facebook/sam3).

The [installer](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/install_rua_r1.sh) downloads Qwen3.8-27B. Installing system packages requires root or passwordless sudo. Add `--no-root` if the [system packages](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) are already installed.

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

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
```

### Choose a checkpoint

For local weights, skip the download and set `tag` and `model` below. The default is Stage 2 at step 200. For [Stage 1 at step 65](https://huggingface.co/RLinf/RUA-R1-Stage1), change the first line to `repo=RUA-R1-Stage1`.

```bash
repo=RUA-R1
tag="$repo"
model="$RPENT_ROOT/models/$repo"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$repo" --local-dir "$model"
```

<details>
<summary>Use a local checkpoint or the base model (skip the download)</summary>

Run just the line for your model, removing any leading `#`. The first line uses [Stage 1](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#4-train-and-evaluate).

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

Look for `Sim Eval Complete` and two `episodes/*/trajectory.json` files in `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/`. The summary lists the other 198 episodes as missing.

## Four-benchmark evaluation

[Set up the node](#set-up-the-node) and [choose a checkpoint](#choose-a-checkpoint). The trial is optional. RPent includes the evaluation seeds.

Get the [Isaac Sim assets](../README.md#required-assets) and [RoboLab system dependencies](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html). RoboLab uses CUDA 12.8 and SGLang uses CUDA 13.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

The trial saves results separately. Reuse the same `tag` to resume a full run. Change it if you switch models or adjust the [budget](#evaluation-budget).

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs libero liberopro robotwin robolab
```

### Check the results

Open `$RPENT_ROOT/runs/eval/$tag/tier1_summary.md`. The **Four-benchmark mean** appears once all 1,469 valid episodes have exactly one result. [Table 2](../../../README.md#paper-results) reports a separate average across nine benchmarks.

<details>
<summary>Find missing or duplicate episodes</summary>

Check `missing_query_ids` and `duplicate_query_ids` in `tier1_summary.json`. Inspect `rollout.log` and `infra_errors.jsonl` for the affected benchmark. Fix the cause and rerun with the same model and `tag`.

</details>

## Evaluation Protocol

<details>
<summary>Tasks, seeds and scoring for the four benchmarks</summary>

The [evaluation splits](benchmarks/tier1/) fix tasks, initial states and seeds. Each valid episode counts once (Pass@1).

| Benchmark | Tasks | Environment inputs | Valid episodes |
| --- | ---: | --- | ---: |
| [LIBERO (ID)](benchmarks/tier1/libero_200.jsonl) | 40 | Initial states 40–44 per task | 200 |
| [LIBERO-PRO (OOD)](benchmarks/tier1/liberopro_780.jsonl) | 156 | Initial states 40–44 for each valid perturbation task | 780 |
| [RoboLab-120](benchmarks/tier1/robolab_240.jsonl) | 120 | Seeds 1000 and 1001 per task | 240 |
| [RoboTwin 2.0](benchmarks/tier1/robotwin_250.jsonl) | 50 | Five task-specific `demo_randomized` seeds per task | 249 of 250 |

- **LIBERO (ID)** · Of the 200 evaluation combinations of suite, task and initial state, 150 appear in Stage 1 training. Stage 2 adds LIBERO-10 and covers all 200. See the [manifest](benchmarks/tier1/manifest.json).
- **LIBERO-PRO (OOD)** · Tasks vary object appearance, spatial relations, language or goals. Four of the 160 tasks lack initial states, leaving 156.
- `four_benchmark_mean_pct` excludes `robotwin-place_a2b_right-s100005` and averages the four unrounded success rates.

</details>

[Sampling and action limits](PROTOCOL.md#sampling-and-action-limits) · [Recompute scores](PROTOCOL.md#recompute-scores) · [Eight or nine benchmarks](EXTENDED.md)
