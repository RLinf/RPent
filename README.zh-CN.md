<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [项目主页](https://rua-r1.github.io) · [权重与结果](#论文结果) · [引用论文](https://rua-r1.github.io/#citation)

RUA-R1 通过 RPent 提供的 **RUA-Harness** 观察场景、确定物体的三维位置并控制机器人。这套工具贯穿 7 个仿真器上的训练、九项仿真评测和真机部署。

## 快速开始

**[训练至第 65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md)** · [部署 5 个仿真器](robots/rl/README.md) · [四项评测（8 张 H100）](robots/rl/eval/README.md#quick-start)

| 仓库与论文分支 | 分工 |
| --- | --- |
| [RPent](https://github.com/RLinf/RPent) · [`reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | RUA-Harness、SAM 3、仿真环境池、评测和真机部署 |
| [RLinf](https://github.com/RLinf/RLinf) · [`reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) | 准备训练数据、异步采样、policy 更新和 checkpoint 恢复 |

## 论文结果

论文表 2 的[四项平均成功率](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.zh-CN.md#论文结果)中，LIBERO（ID）、LIBERO-PRO（OOD）、RoboLab-120 和 RoboTwin 2.0 各占 25%。Stage 2 从另一轮 Stage 1 训练的第 65 步续训。

| BF16 权重 | 训练阶段 | 仿真器数量 | 四项平均 |
| --- | --- | ---: | ---: |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [Stage 1 · 第 65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) | 5 | 70.8% |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [Stage 2 · 第 200 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) | 7 | **80.0%** |

<details>
<summary>查看九项仿真评测结果</summary>

| 评测基准 | Qwen3.8-27B + RUA-Harness | Stage 1 | Stage 2 |
| --- | ---: | ---: | ---: |
| LIBERO (ID) | 13.0% | 82.5% | **89.0%** |
| LIBERO-PRO (OOD) | 15.0% | 78.5% | **88.3%** |
| RoboLab-120 | 25.4% | **67.9%** | 66.7% |
| RoboTwin 2.0 | 26.1% | 54.2% | **75.9%** |
| RoboDojo | 3.0% | 12.2% | **13.7%** |
| Meta-World | 18.2% | 73.0% | **76.4%** |
| ManiSkill 3 | 40.0% | 65.0% | **66.8%** |
| RoboPaint OOD（图像相似度，满分 100） | 25.7 | 37.9 | **42.0** |
| RoboUniverse | 10.5% | 23.0% | **34.0%** |

RoboPaint 评测中，Stage 1 每次调用最多提交 16 个路径点，基座模型和 Stage 2 最多提交 4 个。

</details>

### 真机零样本迁移

前两项列出 10 次测试中的成功次数。最后一项三个模型均完成了全部 3 次测试，表中比较平均用时（论文图 11）。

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
