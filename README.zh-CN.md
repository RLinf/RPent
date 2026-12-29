<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [项目主页](https://rua-r1.github.io) · [arXiv](https://arxiv.org/abs/2612.41437) · [Hugging Face](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) · [快速开始](#快速开始) · [论文结果](#论文结果)

RUA-R1 通过 RPent 提供的 **RUA-Harness** 观察场景、定位物体并控制机器人。从 7 个仿真器上的训练到九项仿真评测，再到 4 个真机平台上的零样本迁移，模型使用同一套工具。

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## 快速开始

| 目标 | H100 卡数 | 操作指南 |
| --- | ---: | --- |
| 试用 RUA-R1 | 8 | [在 LIBERO 上试跑 2 个回合](robots/rl/eval/README.md#quick-start) |
| 评测模型 | 8 | [4 项基准 · 1,469 个有效回合](robots/rl/eval/README.md#four-benchmark-evaluation) |
| 训练 Stage 1 | 128 + 64 | [5 个仿真器 · 第 1–65 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) |
| 续训 Stage 2 | 128 + 64 | [7 个仿真器 · 第 66–200 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) |

两个仓库均使用 `reproduce/rua-r1` 分支。[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 用 128 张卡训练和采样，[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 另用 64 张卡[运行仿真器](robots/rl/README.md)。试跑和正式评测都需独占一台配备 8 张 H100（每张 80 GB）的节点。

## 论文结果

[表 2](https://rua-r1.github.io/#results) 对八项任务成功率（%）和 ArkPaint 图像相似度（0–100 分）取算术平均。四项评测单独计算 LIBERO、LIBERO-PRO、RoboLab-120 和 RoboTwin 2.0 的平均成功率。

| 模型权重 | 步数 | 仿真器数 | LIBERO（ID） | LIBERO-PRO（OOD） | 九项均分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 13.0% | 15.0% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) | 5 | 78.5% | 73.2% | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) | 7 | **89.0%** | **83.8%** | **57.3** |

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

图 9 比较了 4 个平台上 5 项任务的成功率，涵盖单臂和双臂 Franka FR3、双臂 ARX X5 和单臂 YAM。每个模型每项测试 10 次。图 10 比较另外 3 项任务的平均用时，每个模型每项测试 3 次，全部成功。

| 模型 | 成功率（图 9） | 平均用时（图 10） |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0%（7/50） | 91.1 秒 |
| GPT-6 Astra | 80.0%（40/50） | 232.0 秒 |
| RUA-R1（Stage 2） | **82.0%（41/50）** | **64.9 秒** |

真机部署见 [Franka FR3](robots/rl/real_robot/real_franka/README.md) 和 [ARX X5](robots/rl/real_robot/real_arx/README.zh-CN.md)。

[RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/) · [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html) · [RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [微信交流群](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>引用 RUA-R1 和相关框架</summary>

```bibtex
@article{xu2026ruar1,
  title={RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents},
  author={Xu, Zhexuan and Yan, Yuchen and Li, Zuojun and Cheng, Ke and Peng, Changwei and Lin, Hao and Zhu, Chunyang and Guo, Zhen and Huang, Zhanpeng and Jia, Ranwen and Shen, Caizimu and Zhang, Jialin and Fu, Xu and Ke, Lei and Chen, Zhijun and Li, Yanghao and Tang, Wenhao and Li, Wenbo and Chen, Yinuo and Yao, Qi and Yang, Ke and Wang, Weiyang and Liu, Shengbang and Chen, Yufan and Yu, Haoyang and Li, Tianlin and Zhang, Quanlu and Li, Boxun and Gao, Feng and Yu, Chao and Wang, Yu},
  journal={arXiv preprint arXiv:2612.41437},
  year={2026}
}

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
