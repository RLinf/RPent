# RUA-R1 仿真评测

[English](README.md) · [四项仿真评测](#四项仿真评测) · [评测设置](#评测设置)

## 快速开始

<a name="准备评测节点"></a>用 [RUA-R1](https://huggingface.co/RLinf/RUA-R1) 在 LIBERO 上跑两个回合，无需训练数据或 Isaac Sim。

[评测脚本](scripts/run_tier1_eval.py) 会停止相关服务并清理共享内存。在空闲节点上用同一终端运行以下命令。

<details>
<summary>首次安装与硬件配置</summary>

默认配置为单机 8 张 H100（每张 80 GB）。先申请 [SAM 3 访问权限](https://huggingface.co/facebook/sam3)，准备 CUDA 13（含 `nvcc`）、NVIDIA EGL、Git LFS 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

[安装脚本](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/install_rua_r1.sh) 会下载 Qwen3.8-27B，评测时使用它的分词器。安装系统包需要 root 或免密 sudo。已装好[系统依赖](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/start/installation.html)时，可在 `install_rua_r1.sh` 后加 `--no-root`。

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

> <a name="评测预算"></a>每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。每次调用 `execute_actions` [最多执行 4 个动作](PROTOCOL.md#sampling-and-action-limits)。

### 选择模型

默认下载 Stage 2（第 200 步）。下载 [Stage 1（第 65 步）](https://huggingface.co/RLinf/RUA-R1-Stage1) 时，改用 `tag=RUA-R1-Stage1`。已有本地权重可跳过下载。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
tag=RUA-R1
model="$RPENT_ROOT/models/$tag"
"$RPENT_ROOT/envs/rl27/bin/hf" download "RLinf/$tag" --local-dir "$model"
```

<details>
<summary>使用本地 checkpoint 或基座模型</summary>

下方示例使用 [Stage 1 训练结果](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#4-训练与评测)。切换模型时，用注释中的一行替换 `tag=stage1_step65` 所在行，去掉行首的 `#`。

```bash
export RPENT_ROOT="${RPENT_ROOT:-$HOME/rua-r1}"
cd "$RPENT_ROOT/repos/RPent"
tag=stage1_step65 model="$RPENT_ROOT/runs/rua-stage1/checkpoints/global_step_65/actor/hf_checkpoint"
# tag=stage2_step200 model="$RPENT_ROOT/runs/rua-stage2/checkpoints/global_step_200/actor/hf_checkpoint"
# tag=qwen3.8_27b_base model="$RPENT_ROOT/models/Qwen3.8-27B"
```

</details>

### 试跑两个回合

```bash
bash robots/rl/eval/run_eval.sh --model-tag "${tag}-libero-check" \
  --model-path "$model" --envs libero --limit 2
```

看到 `Sim Eval Complete` 后，检查 `$RPENT_ROOT/runs/eval/${tag}-libero-check/libero/` 下的两份 `episodes/*/trajectory.json`。汇总中其余 198 个回合显示为缺失。

## 四项仿真评测

[准备评测节点](#准备评测节点)并[选择模型](#选择模型)后，可跳过试跑。仓库已提供任务和种子。

下载 [Isaac Sim 资源](../README.zh-CN.md#准备资源)并安装 [RoboLab 系统依赖](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robolab.html)。RoboLab 使用 CUDA 12.8，SGLang 使用 CUDA 13。

```bash
cd "$RPENT_ROOT/repos/RPent"
bash robots/rl/deploy/install_sim.sh robolab robotwin
```

试跑结果单独保存。续跑四项评测时沿用原 `tag`，更换模型或调整[预算](#评测预算)时换用新 `tag`。

```bash
bash robots/rl/eval/run_eval.sh --model-tag "$tag" --model-path "$model" \
  --envs libero liberopro robotwin robolab
```

### 查看结果

在 `$RPENT_ROOT/runs/eval/$tag/tier1_summary.md` 查看结果。1,469 个有效回合各有一条结果后，汇总中会显示四项平均成功率（**Four-benchmark mean**）。

<details>
<summary>排查缺失或重复的回合</summary>

在 `tier1_summary.json` 中查看 `missing_query_ids` 和 `duplicate_query_ids`，再查对应基准的 `rollout.log` 和 `infra_errors.jsonl`。排除问题后用原模型和 `tag` 重跑。

</details>

## 评测设置

<details>
<summary>四项基准的任务、种子和计分规则</summary>

[评测清单](benchmarks/tier1/) 固定了任务、初始状态和种子。每个有效回合只计一次（Pass@1）。九项均分见[论文表 2](../../../README.zh-CN.md#论文结果)。

| 基准 | 任务数 | 初始状态或种子 | 有效回合 |
| --- | ---: | --- | ---: |
| [LIBERO（ID）](benchmarks/tier1/libero_200.jsonl) | 40 | 每项任务使用初始状态 40–44 | 200 |
| [LIBERO-PRO（OOD）](benchmarks/tier1/liberopro_780.jsonl) | 156 | 每项有效扰动任务使用初始状态 40–44 | 780 |
| [RoboLab-120](benchmarks/tier1/robolab_240.jsonl) | 120 | 每项任务使用种子 1000 和 1001 | 240 |
| [RoboTwin 2.0](benchmarks/tier1/robotwin_250.jsonl) | 50 | 每项任务使用 5 个 `demo_randomized` 种子 | 249 / 250 |

- **LIBERO（ID）**　按套件、任务和初始状态匹配，200 个评测组合中有 150 个出现在 Stage 1 训练集中。Stage 2 加入 LIBERO-10 后覆盖全部 200 个组合。详见[清单](benchmarks/tier1/manifest.json)。
- **LIBERO-PRO（OOD）**　扰动涉及物体外观、空间关系、语言和目标。160 项任务中有 4 项缺少初始状态，实际评测 156 项。
- 计算 `four_benchmark_mean_pct` 时，先排除 `robotwin-place_a2b_right-s100005`，再对四项未经四舍五入的成功率取平均。

</details>

[采样与动作限制](PROTOCOL.md#sampling-and-action-limits) · [从轨迹重新计分](PROTOCOL.md#recompute-scores) · [八项或九项评测](EXTENDED.md)
