# RUA-R1 Simulator Setup

[简体中文](README.zh-CN.md) · [Start the pools](#start-the-pools) · [Stage 2](#stage-2)

For training, complete [RLinf setup](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#1-set-up-training) first. For single-node evaluation, go straight to the [evaluation guide](eval/README.md#quick-start).

## Required Assets

Request [SAM 3 access](https://huggingface.co/facebook/sam3). RoboLab also needs a one-time download of the Isaac Sim 5.0 assets. For a custom workspace, set `RPENT_ROOT` in each shell first.

<details>
<summary>Download Isaac Sim assets (about 150 GB plus space for extraction)</summary>

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/assets/isaac_nucleus"
cd "$RPENT_ROOT/assets/isaac_nucleus"
wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
unzip -qn isaac-sim-assets-complete-5.0.0.zip
test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA
```

The last command checks the `Isaac` and `NVIDIA` directories. Review the license and privacy settings in the [simulator configuration](deploy/sim_services_stage1_5env_h100.example.yaml) before launch.

</details>

## Prepare the Simulator Nodes

<details>
<summary>Simulator node dependencies</summary>

- Follow the [RoboLab guide](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html) for the driver and graphics libraries (EGL and Vulkan). The simulator services also need Xorg.
- RoboLab uses CUDA 12.8. Match `nvcc` to the CUDA version of PyTorch and check `/usr/local/cuda/lib64` and `/etc/vulkan/icd.d/nvidia_icd.json`.
- Installation requires a C++ compiler, Git LFS and [uv](https://docs.astral.sh/uv/getting-started/installation/). Reference images also require curl and Cairo (`libcairo2` on Ubuntu).

</details>

Run the [installer](deploy/install_sim.sh) once on a simulator node. Omit simulators you already installed. The `libero` option includes SAM 3 and LIBERO-PRO.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
"$RPENT_ROOT/envs/rl27/bin/hf" auth login
bash robots/rl/deploy/install_sim.sh libero robolab metaworld maniskill robopaint
```

### RoboPaint Training Images

Generate the reference images in the same shell. Skip this step if you have the complete `robopaint-20261202-v2` dataset.

```bash
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" cairosvg==2.8.2
bash robots/rl/deploy/prepare_robopaint.sh
```

Check `$RPENT_ROOT/assets/robopaint/robopaint-20261202-v2/build-report.json` for 900 reference images and 500 masks.

<details>
<summary>Data sources and checksums</summary>

RoboPaint appears as ArkPaint in the paper. The installer downloads the [Linux player](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/envs/1.0.5/linux) and [task 107](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux). The [generator](https://github.com/RLinf/RPent/blob/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs/build_robopaint_dataset.py) skips unused photographs, so `asset_set_complete=false` is expected. Checksums cover this build only. The files have not been compared individually with the original training assets.

</details>

[Return to RLinf to prepare the training data](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#2-prepare-the-five-training-splits) before starting the services.

## Start the Pools

These commands use the [Stage 1 configuration](deploy/sim_services_stage1_5env_h100.example.yaml). Run on a private network and leave the pool and router shells open during training.

<details>
<summary><a name="switch-to-stage-2"></a>Stop services or switch to Stage 2</summary>

Press `Ctrl+C` in the router and pool shells. On each simulator node, run `bash robots/rl/deploy/start_headless_xorg.sh stop "6 7" 100` to release the displays. Use `"5 6 7"` when stopping Stage 2.

To start [Stage 2](deploy/sim_services_stage2_7env_h100.example.yaml), check that `:105–107` are free and change the final `1` to `2` in all three `run_services.sh` commands below.

</details>

**Simulator nodes** · Stage 1 needs displays `:106–107` free. Start the pools on each simulator node.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh pools 1
```

Wait for `Sam3Pool ready` and `ALL SERVICES READY` on all eight simulator nodes.

**Training node 0** · Write the eight private IPs to `$RPENT_ROOT/sim-nodes.txt`, one per line. Then start the routers.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh routers 1
```

After `ALL SERVICES READY`, open another shell on training node 0 to check the services.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh check 1
```

The check prints one line per simulator. For errors, see the host logs under `$RPENT_ROOT/logs/`.

- Stage 1 (5 lines) · [Start Ray and train to step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#start-ray)
- Stage 2 (7 lines) · Keep Ray running and [continue from step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#continue-from-step-65).

## Stage 2

Keep the Stage 1 environments and add RoboTwin and RoboDojo. If you already installed RoboTwin, pass only `robodojo`.

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robotwin robodojo
```

Supply the RoboTwin training seeds in `$RPENT_ROOT/assets/robotwin/train_seeds.json`. The repositories do not include this file.

<details>
<summary>Seed file format (50 tasks, 2,000 entries)</summary>

Table 8 uses 40 collision-checked seeds per task (range 0–1133). The file contains `task_config` and a `tasks` map keyed by task name. Each record needs `seed` and `task_language`. Preserve any `fallback_seeds`. The [evaluation seeds](../../components/sim/robotwin/eval/demo_randomized.json) and RLinf’s 22-task split do not match the training split.

</details>

[Return to RLinf to prepare Stage 2 data](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2), then [switch the simulator services](#switch-to-stage-2).

## Evaluation and Hardware

- [Run four benchmarks](eval/README.md#four-benchmark-evaluation) or [check the requirements for all nine](eval/EXTENDED.md).
- [Franka FR3 / Panda](real_robot/real_franka/README.md) · [Calibration and troubleshooting](REAL_FRANKA_GUIDE.md)
- [ARX X5](real_robot/real_arx/README.md) · [中文指南](real_robot/real_arx/README.zh-CN.md) · [Calibration and recovery](REAL_ARX_GUIDE.md)

[Development](DEVELOPMENT.md)
