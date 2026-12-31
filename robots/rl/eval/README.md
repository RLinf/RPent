# RUA-R1 Simulation Evaluation

[简体中文](README.zh-CN.md) · [Four benchmarks](#four-benchmark-evaluation) · [Evaluation protocol](#evaluation-protocol)

## Quick Start

<a name="set-up-the-node"></a>Run two LIBERO episodes with [RUA-R1](https://huggingface.co/RLinf/RUA-R1) without training data or Isaac Sim.

The [evaluation script](scripts/run_tier1_eval.py) can stop services and clear shared memory. Use one shell on an idle node.

<details>
<summary>First-time setup and hardware</summary>

The default setup uses one node with eight 80 GB H100s. Request [SAM 3 access](https://huggingface.co/facebook/sam3) and set up CUDA 13 with `nvcc`, NVIDIA EGL, Git LFS and [uv](https://docs.astral.sh/uv/getting-started/installation/).

The [installer](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/install_rua_r1.sh) downloads Qwen3.8-27B for its tokenizer. Installing system packages requires root or passwordless sudo. If you already have the [system dependencies](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html), append `--no-root` to the `install_rua_r1.sh` command.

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

> <a name="evaluation-budget"></a>Each episode allows **100 model turns** and **25,000 simulator steps**, with [up to four actions per `execute_actions` call](PROTOCOL.md#sampling-and-action-limits).

### Choose a Checkpoint

The default is Stage 2 at step 200. For [Stage 1 at step 65](https://huggingface.co/RLinf/RUA-R1-Stage1), set `tag=RUA-R1-Stage1`. Skip the download for local weights.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
tag=RUA-R1
model="$RPENT_ROOT/models/$tag"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$tag" --local-dir "$model"
```

<details>
<summary>Use a local checkpoint or the base model</summary>

The example below uses the [Stage 1 checkpoint](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#4-train-and-evaluate). For another model, replace the `tag=stage1_step65` line with one of the commented lines and remove the leading `#`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
tag=stage1_step65 model="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/actor/hf_checkpoint"
# tag=stage2_step200 model="$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint"
# tag=qwen3.8_27b_base model="$RPENT_ROOT/models/Qwen3.8-27B"
```

</details>

### Run Two Episodes

```bash
bash robots/rl/eval/run_eval.sh --model-tag "${tag}-libero-check" \
  --model-path "$model" --envs libero --limit 2
```

Look for `Sim Eval Complete` and two `episodes/*/trajectory.json` files under `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/`. The summary lists the other 198 episodes as missing.

## Four-Benchmark Evaluation

[Set up the node](#set-up-the-node) and [choose a checkpoint](#choose-a-checkpoint). You can skip the trial. RPent includes the tasks and seeds.

Download the [Isaac Sim assets](../README.md#required-assets) and install the [RoboLab system packages](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html). RoboLab uses CUDA 12.8 and SGLang uses CUDA 13.

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

The trial saves results separately. Reuse `tag` to resume a four-benchmark run. Choose a new tag if you change the model or [budget](#evaluation-budget).

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs libero liberopro robotwin robolab
```

### Check the Results

Open `$RPENT_ROOT/runs/eval/$tag/tier1_summary.md`. The **Four-benchmark mean** appears once all 1,469 valid episodes have exactly one result.

<details>
<summary>Find missing or duplicate episodes</summary>

Check `missing_query_ids` and `duplicate_query_ids` in `tier1_summary.json`, then inspect `rollout.log` and `infra_errors.jsonl` for the affected benchmark. Fix the cause and rerun with the same model and `tag`.

</details>

## Evaluation Protocol

<details>
<summary>Tasks, seeds and scoring for the four benchmarks</summary>

The [evaluation splits](benchmarks/tier1/) fix tasks, initial states and seeds. Each valid episode counts once (Pass@1). [Table 2](../../../README.md#paper-results) reports a separate nine-benchmark average.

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
