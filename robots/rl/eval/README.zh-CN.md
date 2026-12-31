# RUA-R1 仿真评测

[English](README.md) · [四项仿真评测](#四项仿真评测) · [评测设置](#评测设置)

## 快速开始

先用 [RUA-R1](https://huggingface.co/RLinf/RUA-R1) 在 LIBERO 上跑**两个回合**，确认模型能响应、仿真器能运行、轨迹能保存。试跑无需训练数据、Isaac Sim 或多机仿真服务。

> **请独占一台配备 8 张 H100（每张 80 GB）的机器。** [评测程序](scripts/run_tier1_eval.py) 用 4–7 号卡运行 SGLang，0–3 号卡运行仿真器。它会按进程名停止匹配的仿真器、SGLang 和 CUDA MPS 进程，并清理 Isaac Sim 共享内存。

### 评测预算与耗时

四项评测中，每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。[一次调用最多执行 4 个动作](PROTOCOL.md#sampling-and-action-limits)，每个动作可能需要多个仿真步。

下表列出 **RUA-R1（Stage 2，第 200 步）** 的单回合均值。[全部 1,469 个有效回合](#评测设置)均计入统计，包括失败回合。

| 基准 | 回复轮数 | 仿真步数 | 生成 token 数 | 耗时（秒） |
| --- | ---: | ---: | ---: | ---: |
| LIBERO | 22.0 | 1,205 | 9.8k | 186.8 |
| LIBERO-PRO | 27.7 | 1,575 | 13.8k | 166.2 |
| RoboTwin 2.0 | 38.6 | 11,672 | 21.4k | 249.7 |
| RoboLab-120 | 44.9 | 2,096 | 25.0k | 1,418.1 |

回复轮数和生成 token 数见[论文表 16](https://arxiv.org/html/2612.41437v2#A7.T16) 的 *All* 列。仿真步数和耗时来自同一批评测轨迹。耗时包含模型推理和仿真，受硬件和并发数影响。

### 准备评测节点

准备 Linux、Bash、Git LFS、[uv](https://docs.astral.sh/uv/getting-started/installation/)、带 NVCC 的 CUDA 13 和 NVIDIA EGL，并申请 [SAM 3 访问权限](https://huggingface.co/facebook/sam3)。如果[训练目录](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md)已有 SGLang、Qwen3.8-27B、SAM 3 和 LIBERO，跳过安装。

<details>
<summary>从空目录安装</summary>

[安装脚本](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/install_rua_r1.sh) 会下载 Qwen3.8-27B，用于分词和投机解码。安装需要 root 或免密 sudo。已装好[系统依赖](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/start/installation.html)时，可在 `install_rua_r1.sh` 命令末尾加上 `--no-root`。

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

**每次新开终端**，都先设置工作目录并进入 RPent 仓库。默认目录为 `$HOME/rua-r1`。如已自定义路径，请将 `RPENT_ROOT` 设为原目录的绝对路径。后续命令在同一终端执行。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
```

### 选择模型

默认下载 [Stage 2 第 200 步的权重](https://huggingface.co/RLinf/RUA-R1)。要评测 [Stage 1 第 65 步](https://huggingface.co/RLinf/RUA-R1-Stage1)，把第一行改成 `repo=RUA-R1-Stage1`。已有本地 checkpoint 时，跳过下载，展开下方的本地模型选项。

```bash
repo=RUA-R1
tag="$repo"
model="$RPENT_ROOT/models/$repo"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$repo" --local-dir "$model"
```

<details>
<summary>使用本地训练的 checkpoint 或基座模型</summary>

只复制需要的一行，去掉行首的 `#` 后执行。第一行使用本地 [Stage 1 权重](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#4-训练与评测)。

```bash
tag=stage1_step65 model="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/actor/hf_checkpoint"
# tag=stage2_step200 model="$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint"
# tag=qwen3.8_27b_base model="$RPENT_ROOT/models/Qwen3.8-27B"
```

</details>

### 在 LIBERO 上试跑两个回合

```bash
bash robots/rl/eval/run_eval.sh --model-tag "${tag}-libero-check" \
  --model-path "$model" --envs libero --limit 2
```

看到 `Sim Eval Complete` 后，检查 `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/` 下是否有两份 `episodes/*/trajectory.json`。即使机器人两次都没完成任务，也能据此确认流程跑通。汇总中其余 198 个回合显示缺失，属于正常现象。

## 四项仿真评测

请继续使用**独占的 8 卡 H100 节点**。评测程序会停止匹配的服务并清理共享内存。如果从这里开始，请先[准备评测节点](#准备评测节点)并[选择模型](#选择模型)。

1. [下载 Isaac Sim 资源](../README.zh-CN.md#准备资源)，安装 [RoboLab 系统依赖](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html)。RoboLab 使用 CUDA 12.8，SGLang 仍用 CUDA 13。
2. 补装 RoboLab 和 RoboTwin，已安装可跳过。评测种子随仓库提供，无需准备 RoboTwin 训练种子或 ArkPaint 素材。

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

试跑和正式评测的结果分开保存。沿用原 `tag` 续跑时，程序会跳过已完成的回合。更换模型、调整[评测预算](#评测预算与耗时)或从头重跑时，请换用新 `tag`。

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs libero liberopro robotwin robolab
```

### 查看结果

打开 `$RPENT_ROOT/runs/eval/$tag/tier1_summary.md`。1,469 个有效回合各有一条结果后，报告会显示 **Four-benchmark mean**，即四项成功率在四舍五入前的等权平均值。论文[表 2](../../../README.zh-CN.md#论文结果) 中 Stage 2 的 **57.3** 是九项均分。

若评测未完成，在 `tier1_summary.json` 中查看缺失或重复的回合 ID（`missing_query_ids` 和 `duplicate_query_ids`），再检查对应目录的 `rollout.log` 和 `infra_errors.jsonl`。排除问题后用原模型和 `tag` 重跑。

## 评测设置

[评测清单](benchmarks/tier1/) 固定了任务、初始状态和种子。遇到服务异常时，程序会重试缺失的回合。每个有效回合只计一次（Pass@1）。

| 基准 | 任务数 | 初始状态或种子 | 有效回合 |
| --- | ---: | --- | ---: |
| [LIBERO（ID）](benchmarks/tier1/libero_200.jsonl) | 40 | 每项任务使用初始状态 40–44 | 200 |
| [LIBERO-PRO（OOD）](benchmarks/tier1/liberopro_780.jsonl) | 156 | 每项有效扰动任务使用初始状态 40–44 | 780 |
| [RoboLab-120](benchmarks/tier1/robolab_240.jsonl) | 120 | 每项任务使用种子 1000 和 1001 | 240 |
| [RoboTwin 2.0](benchmarks/tier1/robotwin_250.jsonl) | 50 | 每项任务使用 5 个 `demo_randomized` 种子 | 249 / 250 |

**LIBERO 衡量域内表现。** 训练使用初始状态 0–49。按套件、任务和初始状态匹配，200 个评测组合中有 150 个出现在 Stage 1 训练集中。Stage 2 加入 LIBERO-10 后覆盖全部 200 个组合。详见[清单](benchmarks/tier1/manifest.json)。

**LIBERO-PRO 衡量分布外泛化。** 扰动涉及物体外观、空间关系、语言和任务目标。160 项任务中有 4 项缺少初始状态，实际评测 156 项。

JSON 中的 `four_benchmark_mean_pct` 排除 `robotwin-place_a2b_right-s100005`，即使原始结果包含该回合也不计分。

[采样与动作限制](PROTOCOL.md#sampling-and-action-limits) · [从轨迹重新计分](PROTOCOL.md#recompute-scores) · [扩展到八项或九项评测](EXTENDED.md)
