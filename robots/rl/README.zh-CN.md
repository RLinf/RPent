# RUA-R1 训练仿真环境

[English](README.md) · [启动仿真服务](#启动仿真服务) · [Stage 2](#stage-2)

先按 [RLinf 第 1 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#1-准备训练环境) 准备共享目录和训练环境。如只需评测，请看[单机评测指南](eval/README.zh-CN.md#快速开始)。

## 准备资源

申请 [SAM 3 访问权限](https://huggingface.co/facebook/sam3)。RoboLab 还需要 Isaac Sim 5.0 资源。自定义共享路径时，先在每个终端设置 `RPENT_ROOT`。

<details>
<summary>下载 Isaac Sim 资源（约 150 GB，另需解压空间）</summary>

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
mkdir -p "$RPENT_ROOT/assets/isaac_nucleus"
cd "$RPENT_ROOT/assets/isaac_nucleus"
wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
unzip -qn isaac-sim-assets-complete-5.0.0.zip
test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA
```

最后一条命令检查 `Isaac` 和 `NVIDIA` 目录。启动前确认[仿真配置](deploy/sim_services_stage1_5env_h100.example.yaml)中的许可和隐私设置。

</details>

## 安装仿真器

<details>
<summary>仿真节点依赖</summary>

- 按 [RoboLab 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robolab.html) 安装驱动和图形库（EGL、Vulkan）。仿真服务还需要 Xorg。
- RoboLab 使用 CUDA 12.8。确保 `nvcc` 与 PyTorch 的 CUDA 版本匹配，检查 `/usr/local/cuda/lib64` 和 `/etc/vulkan/icd.d/nvidia_icd.json`。
- 安装时需要 C++ 编译器、Git LFS 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。生成参考图还需要 curl 和 Cairo（Ubuntu 上为 `libcairo2`）。

</details>

在一台仿真机上运行[安装脚本](deploy/install_sim.sh)，已安装的仿真器可以略去。`libero` 包含 SAM 3 和 LIBERO-PRO。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
"$RPENT_ROOT/envs/rl27/bin/hf" auth login
bash robots/rl/deploy/install_sim.sh libero robolab metaworld maniskill robopaint
```

### 生成 RoboPaint 参考图

在同一终端生成参考图。已有完整的 `robopaint-20261202-v2` 数据集时可跳过。

```bash
uv pip install --python "$RPENT_ROOT/envs/robopaint-reward/bin/python" cairosvg==2.8.2
bash robots/rl/deploy/prepare_robopaint.sh
```

在 `$RPENT_ROOT/assets/robopaint/robopaint-20261202-v2/build-report.json` 中确认有 900 张参考图和 500 张掩码。

<details>
<summary>数据来源和校验</summary>

RoboPaint 对应论文中的 ArkPaint。安装脚本下载 [Linux 程序](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/envs/1.0.5/linux)和[任务 107](https://huggingface.co/datasets/P90-RushB/AgentArk/tree/main/artifacts/tasks/0100-0199/0107-RobotPainting/task-v1/env-1.0.5/linux)。[生成脚本](https://github.com/RLinf/RPent/blob/f05c757eb09656842585c15624b29d829455b533/tools/rl/jobs/build_robopaint_dataset.py) 跳过训练用不到的照片，因此 `asset_set_complete=false` 属于正常现象。校验值仅对应本次生成的文件，尚未与原始训练文件逐一比对。

</details>

[回到 RLinf 生成训练数据](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#2-准备训练数据)，完成后再启动服务。

## 启动仿真服务

下方命令以 [Stage 1](deploy/sim_services_stage1_5env_h100.example.yaml) 为例。仅在内网运行，训练期间保持服务和路由终端开启。

<details>
<summary><a name="切换到-stage-2"></a>停止服务或切换到 Stage 2</summary>

在路由和仿真服务终端按 `Ctrl+C`。在每台仿真机上运行 `bash robots/rl/deploy/start_headless_xorg.sh stop "6 7" 100` 释放显示设备。停止 Stage 2 时用 `"5 6 7"`。

启动 [Stage 2](deploy/sim_services_stage2_7env_h100.example.yaml) 前，确认 `:105–107` 空闲。将下方三条 `run_services.sh` 命令末尾的 `1` 改为 `2`。

</details>

**仿真节点**　Stage 1 使用显示编号 `:106–107`。确认空闲后，在每台仿真机上启动服务。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh pools 1
```

等 8 台仿真机都输出 `Sam3Pool ready` 和 `ALL SERVICES READY`。

**0 号训练节点**　将 8 台仿真机的内网 IP 写入 `$RPENT_ROOT/sim-nodes.txt`，每行一个，再启动路由。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh routers 1
```

看到 `ALL SERVICES READY` 后，在 0 号训练节点另开终端检查服务。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/run_services.sh check 1
```

每个仿真器应输出一行。若有报错，查看 `$RPENT_ROOT/logs/` 下对应主机的日志。

- Stage 1（5 行）　[启动 Ray 并训练到第 65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#启动-ray)
- Stage 2（7 行）　保留 Ray 集群，[从第 65 步续训](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#从第-65-步续训)

## Stage 2

保留 Stage 1 环境，另装 RoboTwin 和 RoboDojo。若已安装 RoboTwin，只保留 `robodojo`。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robotwin robodojo
```

另备 RoboTwin 训练种子表，存到 `$RPENT_ROOT/assets/robotwin/train_seeds.json`。仓库未提供这份文件。

<details>
<summary>种子表格式（50 项任务，共 2,000 条）</summary>

论文表 8 每项任务使用 40 个通过碰撞检查的种子（范围 0–1133）。文件包含 `task_config` 和按任务名组织的 `tasks`。每条记录含 `seed` 和 `task_language`，如有 `fallback_seeds` 也要保留。[评测种子](../../components/sim/robotwin/eval/demo_randomized.json) 和 RLinf 的 22 项任务种子表均不适用。

</details>

[回到 RLinf 准备 Stage 2 训练数据](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2)，然后[切换仿真服务](#切换到-stage-2)。

## 评测和真机部署

- [四项仿真评测](eval/README.zh-CN.md#四项仿真评测) · [八项或九项评测](eval/EXTENDED.md)
- [Franka FR3 / Panda](real_robot/real_franka/README.md) · [标定与排错](REAL_FRANKA_GUIDE.md)
- [ARX X5](real_robot/real_arx/README.zh-CN.md) · [标定与恢复](REAL_ARX_GUIDE.md)

[开发文档](DEVELOPMENT.md)
