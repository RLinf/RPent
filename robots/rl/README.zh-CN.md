# 为 RUA-R1 训练准备仿真环境

[English](README.md) · [启动仿真服务](#启动仿真服务) · [Stage 2](#stage-2) · [开发文档](DEVELOPMENT.md)

这份指南介绍如何为**多机训练**安装仿真器、启动服务并检查容量。只想试用或评测模型，请直接[在 LIBERO 上试跑两个回合](eval/README.zh-CN.md#快速开始)。评测程序会在单机上自行启动仿真器。

## 准备资源

训练前先完成 [RLinf 指南第 1 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#1-准备训练环境)。16 台训练机（128 张 H100）和 8 台仿真机（64 张 H100）的共享目录路径必须一致。默认使用 `$HOME/rua-r1`，自定义目录时请在每个新终端将 `RPENT_ROOT` 设为同一个绝对路径。

| 目标 | 需要准备什么 |
| --- | --- |
| 试跑两个回合 | 申请 [SAM 3 权限](https://huggingface.co/facebook/sam3)，按[评测指南](eval/README.zh-CN.md#快速开始)安装 |
| 四项评测 | 另需下方的 Isaac Sim 资源、RoboLab 和 RoboTwin。[返回评测指南](eval/README.zh-CN.md#四项仿真评测) |
| Stage 1 训练 | SAM 3、Isaac Sim 资源、5 个仿真器和 [RoboPaint 参考图](#生成-robopaint-参考图) |
| Stage 2 训练 | 保留 Stage 1 环境，另备 [RoboTwin、RoboDojo 和训练种子表](#stage-2) |

<details>
<summary>下载 Isaac Sim 5.0 资源（约 150 GB，另需解压空间，只下载一次）</summary>

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/assets/isaac_nucleus"
cd "$RPENT_ROOT/assets/isaac_nucleus"
wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
unzip -qn isaac-sim-assets-complete-5.0.0.zip
test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA
```

最后一条命令检查 `Isaac` 和 `NVIDIA` 两个目录。启动前请确认[仿真配置](deploy/sim_services_stage1_5env_h100.example.yaml)中的 Isaac Sim 许可和隐私设置。

</details>

## 安装仿真器

每台仿真机都需要 NVIDIA 驱动、EGL、Vulkan、Xorg、C++ 编译器和 [RoboLab 系统依赖](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html)。NVCC 版本要与 PyTorch 匹配，RoboLab 使用 CUDA 12.8，RLinf 训练使用 CUDA 13。检查各节点的 `/usr/local/cuda/lib64` 和 `/etc/vulkan/icd.d/nvidia_icd.json`。

准备好 Bash、Git LFS 和 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在共享目录中[安装仿真器](deploy/install_sim.sh)，**只需执行一次**。已安装的仿真器可从命令中删去。`libero` 会一并安装 SAM 3 和 LIBERO-PRO，ManiSkill 会下载全部资源。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
"$RPENT_ROOT/envs/rl27/bin/hf" auth login
bash robots/rl/deploy/install_sim.sh libero robolab metaworld maniskill robopaint
```

### 生成 RoboPaint 参考图

论文中的 **ArkPaint** 在代码里叫 RoboPaint。安装脚本会下载 [Linux 程序](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/envs/1.0.5/linux)和[任务 107](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux)。如果 `$RPENT_ROOT/assets/robopaint/robopaint-20261202-v2/` 已有论文使用的清单和参考图，可跳过这一步。否则，装好 Cairo（Ubuntu 上为 `libcairo2`）和 curl 后，在 CPU 上运行一次以下命令。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" cairosvg==2.8.2
bash robots/rl/deploy/prepare_robopaint.sh
```

检查 `build-report.json`，应有 **900 张参考图和 500 张掩码**。[生成脚本](https://github.com/RLinf/RPent/blob/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs/build_robopaint_dataset.py) 跳过了训练用不到的照片，因此 `asset_set_complete=false` 属于正常现象。清单中的校验值可验证本次生成的图像，尚未与原始训练文件逐一比对。

[回到 RLinf 准备 5 份训练数据](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#2-准备训练数据)。

## 启动仿真服务

服务只在内网运行。以下命令默认使用 [Stage 1 配置](deploy/sim_services_stage1_5env_h100.example.yaml)。切换到 [Stage 2](deploy/sim_services_stage2_7env_h100.example.yaml) 前，先停止 Stage 1 服务并释放显示设备，再将下面**三处** `stage=1` 改为 `stage=2`。

**在每台仿真机上**，确认显示编号 `:106–107`（Stage 1）或 `:105–107`（Stage 2）空闲。启动仿真服务后保持终端开启。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh pools "$stage"
```

等 8 台仿真机都输出 `Sam3Pool ready` 和 `ALL SERVICES READY`。如有报错，查看 `$RPENT_ROOT/logs/` 下对应主机的日志。

### 启动路由并检查容量

**在 0 号训练节点上**，将 8 台仿真机的内网 IP 写入 `$RPENT_ROOT/sim-nodes.txt`，每行一个。启动路由后保持终端开启。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh routers "$stage"
```

看到 `ALL SERVICES READY` 后，在 **0 号训练节点另开终端**，检查每个路由能否连接 8 台仿真机，以及全部 worker 是否就绪。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
stage=1
bash robots/rl/deploy/run_services.sh check "$stage"
```

| 预期输出 | 回到 RLinf |
| --- | --- |
| Stage 1 · 5 行，无报错 | [启动 Ray 并训练到第 65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#启动-ray) |
| Stage 2 · 7 行，无报错 | 保留原 Ray 集群，[从第 65 步续训](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#从第-65-步续训) |

停止服务时，在路由和各仿真服务终端按 `Ctrl+C`。随后在每台仿真机上执行 `bash robots/rl/deploy/start_headless_xorg.sh stop "6 7" 100` 释放显示设备。Stage 2 请把 `"6 7"` 改为 `"5 6 7"`。

## Stage 2

在共享目录中安装 RoboTwin 和 RoboDojo。如果评测时已装好 RoboTwin，只保留 `robodojo`。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robotwin robodojo
```

复现分支未附带 RoboTwin 训练种子表。请单独准备 `$RPENT_ROOT/assets/robotwin/train_seeds.json`。表 8 的 50 项任务各用 40 个通过碰撞检查的种子，共 2,000 条，种子范围为 0–1133。文件包含 `task_config` 和按任务名组织的 `tasks`。每条记录含 `seed` 和 `task_language`，如有 `fallback_seeds` 也要保留。[评测种子](../../components/sim/robotwin/eval/demo_randomized.json) 和 RLinf 自带的 22 项任务种子表都不能替代这份文件。

[回到 RLinf 准备 Stage 2 训练数据](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2)，然后[切换仿真服务](#启动仿真服务)。

## 评测和真机部署

- [四项仿真评测](eval/README.zh-CN.md#四项仿真评测) · [八项或九项评测](eval/EXTENDED.md)
- [Franka FR3 / Panda](real_robot/real_franka/README.md) · [标定与排错](REAL_FRANKA_GUIDE.md)
- [ARX X5](real_robot/real_arx/README.zh-CN.md) · [标定与恢复](REAL_ARX_GUIDE.md)
