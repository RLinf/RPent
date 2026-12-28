<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [项目主页](https://rua-r1.github.io) · [快速开始](#快速开始) · [权重与结果](#论文结果) · [引用论文](https://rua-r1.github.io/#citation)

RUA-R1 通过 RPent 提供的 **RUA-Harness** 观察场景、确定物体的三维位置并控制机器人。这套工具贯穿 7 个仿真器上的训练、九项仿真评测和真机部署。

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/f437f2a2ac365651d8cad020795cb50f28f67d84/assets/figures/overview.png)

## 快速开始

| 目标 | H100 卡数 | 操作指南 |
| --- | ---: | --- |
| 试用 RUA-R1 | 8 | [在 LIBERO 上试跑 2 个回合](robots/rl/eval/README.md#quick-start) |
| 评测模型 | 8 | [4 项基准 · 1,469 个有效回合](robots/rl/eval/README.md#four-benchmark-evaluation) |
| 训练 Stage 1 | 128 + 64 | [5 个仿真器 · 第 1–65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) |
| 续训 Stage 2 | 128 + 64 | [7 个仿真器 · 第 66–200 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) |

两个仓库均使用 `reproduce/rua-r1` 分支。[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 用 128 张卡训练和采样，[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 另用 64 张卡[运行仿真器](robots/rl/README.md)。试跑和正式评测可共用一台配备 8 张 H100（80 GB）的专用节点。

## 论文结果

[论文表 2](https://rua-r1.github.io/#results) 的九项平均分由八项任务成功率（%）和 ArkPaint 图像相似度（0–100 分）等权计算。四项评测单独统计 LIBERO、LIBERO-PRO、RoboLab-120 和 RoboTwin 2.0 的平均成功率。

| 模型权重 | 训练步数 | 仿真器数量 | 九项平均分 |
| --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) | 5 | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) | 7 | **57.3** |

论文中，Stage 2 的起点是另一次 5-Sim 训练在第 65 步保存的 checkpoint。

<details>
<summary>查看九项仿真评测结果</summary>

| 评测基准 | Qwen3.8-27B + RUA-Harness | Stage 1 | Stage 2 |
| --- | ---: | ---: | ---: |
| LIBERO (ID) | 13.0% | 78.5% | **89.0%** |
| RoboTwin 2.0 | 26.1% | 47.0% | **60.2%** |
| RoboDojo | 3.0% | 12.2% | **13.7%** |
| RoboLab-120 | 25.4% | 65.0% | **66.7%** |
| Meta-World | 18.2% | 68.2% | **69.6%** |
| ManiSkill 3 | 40.0% | 63.6% | **64.5%** |
| ArkPaint (OOD) | 25.7 | 37.9 | **42.0** |
| LIBERO-PRO (OOD) | 15.0% | 73.2% | **83.8%** |
| RoboUniverse (OOD) | 10.5% | 24.0% | **26.5%** |

</details>

### 真机零样本迁移

论文图 9 给出前两项任务各 10 次测试中的成功次数。最后一项任务中，三个模型均完成了全部 3 次测试，图 10 比较了平均用时。

| 任务 | Qwen3.8-27B | GPT-6 Astra | RUA-R1 |
| --- | ---: | ---: | ---: |
| 打开最上层抽屉 | 3/10 | **9/10** | 8/10 |
| 把一个杯子套进另一个杯子 | 2/10 | **10/10** | **10/10** |
| 将所有黄色物体放到绿色盘子上 | 96.0 s | 207.3 s | **67.5 s** |

真机部署见 [Franka FR3](robots/rl/real_robot/real_franka/README.md) 和 [ARX X5](robots/rl/real_robot/real_arx/README.zh-CN.md)。

[RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/) · [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html) · [RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [微信交流群](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>相关工作与引用</summary>

[Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627) · [RLinf](https://arxiv.org/abs/2509.15965) · [RLinf 官网](https://rlinf.org/zh/) · [模型库](https://huggingface.co/RLinf)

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

</details>
