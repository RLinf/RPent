<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent-logo" width="520"/>
</div>

<div align="center">
<a href="https://github.com/RLinf/RPent"><img src="https://img.shields.io/badge/RPent-主仓库-181717?logo=github" alt="RPent 主仓库"></a>
<a href="https://github.com/RLinf/RLinf/tree/reproduce/rua-r1"><img src="https://img.shields.io/badge/RLinf-reproduce%2Frua--r1-24292F?logo=github" alt="RLinf reproduce/rua-r1"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/RPent%20中文文档-red?logo=readthedocs" alt="RPent 中文文档"></a>
<a href="https://rlinf.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/RLinf%20中文文档-00ADEF?logo=readthedocs&logoColor=white" alt="RLinf 中文文档"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html"><img src="https://img.shields.io/badge/排行榜-00ADEF?logo=readthedocs&logoColor=white" alt="排行榜"></a>
<a href="https://huggingface.co/RLinf"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<br>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/微信交流群-green?logo=wechat" alt="微信交流群"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true"><img src="https://badgen.net/badge/icon/Slack%20%E9%A2%91%E9%81%93?icon=slack&amp;label&amp;color=4A154B&amp;labelColor=4A154B" alt="Slack 频道"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true"><img src="https://img.shields.io/badge/Discord%20社区-5865F2?logo=discord&logoColor=white" alt="Discord 社区"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RUA-R1（机器人交互框架）：面向异构仿真器扩展的具身智能体强化学习</sub>
</h1>

本分支为 **[RPent](https://github.com/RLinf/RPent)** 的 `reproduce/rua-r1` 复现分支，提供 **RUA-R1** 所需的 **RUA-Harness** 交互接口、分布式多卡仿真环境池、9 环境统一仿真评测套件以及真机零样本部署工具。它与配套分支 **[`RLinf:reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)** 协同工作，后者提供 **DAGPO** 强化学习算法与分布式训练引擎。

> **主线合入说明**：本分支作为 RUA-R1 技术报告的独立复现快照维护。模块化的 RUA-R1 会话运行时、上下文压缩与仿真器适配器正陆续合入 **[`RPent:main`](https://github.com/RLinf/RPent)** 与 **[`RLinf:main`](https://github.com/RLinf/RLinf)**。

## 项目概览

用纯强化学习把开源视觉语言模型（VLM）训练成通用机器人智能体（RUA），面临两类核心瓶颈：裸二维图像到末端位姿的接口迫使模型在冗长文本推理中盲猜三维尺度，容易引发冷启动奖励稀疏；而在单一仿真器内优化，模型容易过拟合固定相机视角与物理先验，在分布外（OOD）场景下显著退化。

**RUA-R1** 协同设计了 **RUA-Harness**（本分支）、**DAGPO** 与 **RUA-Infra**（配合 `RLinf:reproduce/rua-r1`）。在**零轨迹示范（无 SFT）**的前提下，直接对 `Qwen3.8-27B` 开展跨 **7 个异构仿真器**（5 种物理/渲染引擎、10 种机器人构型）的在线强化学习，显著提升分布外（OOD）泛化能力与推理效率，并零样本迁移至未见过的 `RoboUniverse` 仿真器以及多款单臂、双臂物理机器人。

## RUA-Harness 与覆盖范围

**RUA-Harness** 将确定性的三维几何计算与底层运动控制留在经过验证的原生原语中，让 VLM 策略专注于主动视角选择、空间校验与闭环纠错，同时完整保留各仿真器真实的渲染、运动学与接触物理差异：

- **统一机器人空间**：将单臂与双臂平台统一映射到右手安装基座坐标系（`+X` 向前、`+Y` 向左、`+Z` 向上），以指垫抓取中心作为 TCP，提供归一化夹爪开合度与结构化闭环执行回执。
- **双决策工具空间**：暴露极简的单工具协议，将只读三维感知（`view_env`、基于冻结 SAM 3 的 `segment`、RGB-D `back_project`）与接触不阻塞的动作分块执行（`execute_actions`）及按需视角刷新统一起来。
- **有界动态上下文**：固定保留 `step=0` 初始视角，在上下文触达预算时按需压缩早期视觉轮次，兼顾长程闭环交互与前缀缓存复用。

| 角色 | 仿真环境 / 硬件平台 | 底层引擎 / 硬件配置 |
| :--- | :--- | :--- |
| **Stage 1 基础训练（5 环境）** | LIBERO、RoboLab-120、ManiSkill 3、Meta-World、RoboPaint | MuJoCo、IsaacLab (PhysX 5)、SAPIEN、Unity Canvas |
| **Stage 2 跨构型扩展（+2 环境）** | RoboTwin 2.0、RoboDojo（双臂协作与铰接操作） | SAPIEN + cuRobo、Isaac Sim + cuRobo |
| **零样本未见仿真评测** | LIBERO-PRO（四维 OOD 扰动）、RoboUniverse（OpenUSD） | MuJoCo、Isaac Sim (Omniverse RTX) |
| **零样本真机部署** | 单臂/双臂 Franka FR3、双臂 ARX X5 | RealSense RGB-D 与闭环笛卡尔/关节伺服 |

## 快速开始

RUA-R1 的全部交互框架、仿真池、评测套件与真机脚本均收口在 [`robots/rl/`](robots/rl/README.md) 目录下。

1. **拉取配套的两个分支**：
   ```bash
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git
   ```
2. **启动独立仿真环境池与 SAM 3 服务**（供 `RLinf:reproduce/rua-r1` 训练接入）：
   ```bash
   python -m robots.rl.deploy.serve --config /path/to/sim_services.yaml
   ```
3. **运行 9 环境统一仿真评测**：参考 [`robots/rl/eval/README.md`](robots/rl/eval/README.md)。
4. **真机零样本部署**：参考 [`robots/rl/real_robot/real_franka/README.md`](robots/rl/real_robot/real_franka/README.md)（Franka FR3）或 [`robots/rl/real_robot/real_arx/README.zh-CN.md`](robots/rl/real_robot/real_arx/README.zh-CN.md)（ARX X5）。

完整的目录结构、仿真器前置依赖与单元测试命令见 [`robots/rl/README.md`](robots/rl/README.md)。

## 基于 RPent 与 RLinf 构建

RUA-R1 是 **RPent 与 RLinf 开源具身强化学习生态**的一部分。如果你希望开展通用的具身智能体开发或使用持续更新的主线版本，推荐直接从两个主仓库的 `main` 分支起步：

### [RPent](https://github.com/RLinf/RPent) — 面向物理世界的智能体基础设施

**[RPent (Recursive Physical Agent)](https://github.com/RLinf/RPent)** 是一个服务化、标准化、可组合的具身智能体框架，将感知、推理、记忆、动作执行与自我演化统一到物理智能体中。除 RUA-R1 外，RPent 还支持 Code as Policy、Harness VLA、Lento 1.0、数据飞轮（`rpent-flywheel`）、多基准交互式排行榜以及多款真机扩展。

- **主仓库（`main`）**：[github.com/RLinf/RPent](https://github.com/RLinf/RPent)
- **文档与排行榜**：[中文文档](https://rpent.readthedocs.io/zh-cn/latest/) · [English Docs](https://rpent.readthedocs.io/en/latest/) · [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)
- **相关论文**：[Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627)

### [RLinf](https://github.com/RLinf/RLinf) — 面向具身智能与智能体的强化学习基础设施

**[RLinf](https://github.com/RLinf/RLinf)** 是一个灵活且可扩展的开源强化学习训练框架，覆盖 VLA、VLM、世界模型与多轮在线/异步智能体 RL，原生支持 Megatron-LM、FSDP、SGLang 与 vLLM。

- **主仓库（`main`）**：[github.com/RLinf/RLinf](https://github.com/RLinf/RLinf) · **RUA-R1 训练分支**：[`RLinf:reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)
- **文档与模型**：[中文文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [English Docs](https://rlinf.readthedocs.io/en/latest/) · [HuggingFace (`RLinf`)](https://huggingface.co/RLinf) · [rlinf.org](https://rlinf.org/zh/)
- **论文**：[RLinf: Flexible and Efficient Large-Scale Reinforcement Learning via Macro-to-Micro Flow Transformation](https://arxiv.org/abs/2509.15965)

## 引用

如果你的研究或工程使用了 **RPent**、**RLinf** 或 **RUA-R1**，欢迎引用以下论文：

```bibtex
@article{zhang2026harnessvla,
  title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
  author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and Liu, Zhihao and Nie, Yi and others},
  journal={arXiv preprint arXiv:2607.08448},
  year={2026}
}

@article{yu2025rlinf,
  title={RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation},
  author={Yu, Chao and Wang, Yuanqing and Guo, Zhen and Lin, Hao and Xu, Si and Zang, Hongzhi and Zhang, Quanlu and Wu, Yongji and Zhu, Chunyang and Hu, Junhao and others},
  journal={arXiv preprint arXiv:2509.15965},
  year={2025}
}
```

## 社区与联系

欢迎加入开源社区交流（[微信交流群](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack 频道](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord 社区](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)），或在 [RPent](https://github.com/RLinf/RPent) / [RLinf](https://github.com/RLinf/RLinf) 仓库提交 Issue 与 PR。
