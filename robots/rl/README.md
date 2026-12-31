# RUA-R1 Simulator Setup

[简体中文](README.zh-CN.md) · [Start the pools](#start-the-pools) · [Stage 2](#stage-2) · [Development](DEVELOPMENT.md)

Use this guide for multi-node training. For [single-node evaluation](eval/README.md#quick-start), the runner starts the simulators automatically.

## Required assets

| Goal | What to prepare |
| --- | --- |
| [Two LIBERO episodes](eval/README.md#quick-start) | [SAM 3 access](https://huggingface.co/facebook/sam3) |
| [Four benchmarks](eval/README.md#four-benchmark-evaluation) | Add the Isaac Sim assets below, RoboLab and RoboTwin. |
| Stage 1 training | SAM 3, Isaac Sim assets, five simulators and [RoboPaint images](#robopaint-training-images) |
| Stage 2 training | Keep Stage 1 and add [RoboTwin, RoboDojo and a separate training split](#stage-2). |

<details>
<summary>Download Isaac Sim 5.0 assets once (about 150 GB plus space for extraction)</summary>

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/assets/isaac_nucleus"
cd "$RPENT_ROOT/assets/isaac_nucleus"
wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
unzip -qn isaac-sim-assets-complete-5.0.0.zip
test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA
```

The final check verifies both `Isaac` and `NVIDIA` directories. Check the Isaac Sim license and privacy settings in the [simulator template](deploy/sim_services_stage1_5env_h100.example.yaml) before launch.

</details>

## Prepare the simulator nodes

[Set up the RLinf training workspace](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#1-set-up-training) and mount it at the same absolute path on all training and simulator nodes. For paths other than `$HOME/rua-r1`, set `RPENT_ROOT` in each shell.

On each simulator host, install the NVIDIA driver, EGL, Vulkan, Xorg, a C++ compiler and [RoboLab system packages](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html). Match NVCC to the PyTorch build (CUDA 12.8 for RoboLab, 13 for RLinf training). Check `/usr/local/cuda/lib64` and `/etc/vulkan/icd.d/nvidia_icd.json` on each host.

Run the [installer](deploy/install_sim.sh) once on shared storage with Bash, Git LFS and [uv](https://docs.astral.sh/uv/getting-started/installation/). Omit simulators already installed. The `libero` option includes SAM 3 and LIBERO-PRO. ManiSkill downloads the full asset collection.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
"$RPENT_ROOT/envs/rl27/bin/hf" auth login
bash robots/rl/deploy/install_sim.sh libero robolab metaworld maniskill robopaint
```

### RoboPaint training images

RoboPaint is called **ArkPaint** in the paper. The installer downloads the [Linux player](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/envs/1.0.5/linux) and [task 107](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux).

Install Cairo (`libcairo2` on Ubuntu) and curl, then generate the reference images on CPU. Skip this step if `$RPENT_ROOT/assets/robopaint/robopaint-20261202-v2/` already contains the complete catalog and images.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" cairosvg==2.8.2
bash robots/rl/deploy/prepare_robopaint.sh
```

Look for **900 references and 500 masks** in `build-report.json`. The [generator](https://github.com/RLinf/RPent/blob/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs/build_robopaint_dataset.py) skips the unused photo tier, so `asset_set_complete=false` is expected. The catalog checksums validate the rebuilt images. We have not compared them with the original training files.

[Return to RLinf to prepare the five training splits](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#2-prepare-the-five-training-splits).

## Start the pools

Run the pools and routers on a private network. Keep their shells open during training. The commands use [Stage 1](deploy/sim_services_stage1_5env_h100.example.yaml) by default. For [Stage 2](deploy/sim_services_stage2_7env_h100.example.yaml), stop the services and release the displays as described below, then change `stage=1` to `stage=2` in all three blocks.

**On each simulator node**, check that displays `:106–107` (Stage 1) or `:105–107` (Stage 2) are free, then start the pools.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh pools "$stage"
```

Wait for `Sam3Pool ready` and `ALL SERVICES READY` on all eight nodes. Check `$RPENT_ROOT/logs/` if a service fails.

### Start the routers and check capacity

**On training node 0**, list the eight simulator nodes’ private IP addresses in `$RPENT_ROOT/sim-nodes.txt`, one per line, then start the routers.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh routers "$stage"
```

After `ALL SERVICES READY`, open a second shell on node 0 to check that each router sees all eight simulator nodes and all workers are ready.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh check "$stage"
```

| Expected output | Continue in RLinf |
| --- | --- |
| Stage 1 · 5 lines, no errors | [Start Ray and train to step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#start-ray) |
| Stage 2 · 7 lines, no errors | [Continue from step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#continue-from-step-65) with the existing Ray cluster |

<details>
<summary>Stop services after training or before switching stages</summary>

Stop the routers and pools with `Ctrl+C` in their shells. On each simulator node, run `bash robots/rl/deploy/start_headless_xorg.sh stop "6 7" 100` to release the displays. For Stage 2, replace `"6 7"` with `"5 6 7"`.

</details>

## Stage 2

Install RoboTwin and RoboDojo once on shared storage. If you already installed RoboTwin for evaluation, pass only `robodojo`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robotwin robodojo
```

Save the RoboTwin training seeds in `$RPENT_ROOT/assets/robotwin/train_seeds.json`. The reproduction branches do not include this file.

Table 8 uses 40 collision-checked seeds per task across 50 tasks (2,000 cases, seeds 0–1133). The file needs `task_config` and a `tasks` map from each name to records with `seed` and `task_language`. Keep any `fallback_seeds`. Neither the [test seeds](../../components/sim/robotwin/eval/demo_randomized.json) nor RLinf’s 22-task file has this training split.

[Return to RLinf to prepare Stage 2 data](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2), then [switch the simulator services](#start-the-pools).

## Evaluation and hardware

- [Run four benchmarks](eval/README.md#four-benchmark-evaluation) or [check the requirements for all nine](eval/EXTENDED.md).
- [Franka FR3 / Panda](real_robot/real_franka/README.md) · [Calibration and troubleshooting](REAL_FRANKA_GUIDE.md)
- [ARX X5](real_robot/real_arx/README.md) · [中文指南](real_robot/real_arx/README.zh-CN.md) · [Calibration and recovery](REAL_ARX_GUIDE.md)
