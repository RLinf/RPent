<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

RUA-R1 从 Qwen3.8-27B 出发，在**多个异构仿真器**中联合训练同一个 policy。<br>
训练采用**纯在线强化学习**，不使用机器人示范数据，也不针对具体任务做监督微调（SFT）。

[用 RPent 评测](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RLinf](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## 论文结果

Stage 1 使用 5 个仿真器，Stage 2 扩展到 7 个，共覆盖 13,890 个场景。训练完成后，同一个模型无需微调就能操控单臂和双臂机器人。

- **样本效率**　在 LIBERO 上达到 85% 的在线成功率，单独训练需要 5.73 万个有效回合，联合 5 个仿真器训练只需 2.47 万个 LIBERO 回合，样本效率是前者的 **2.3&nbsp;倍**。
- **跨域泛化**　在三个共有套件上，LIBERO 与 LIBERO-PRO 的成功率差距从 8.2 个百分点（只用 LIBERO 训练）降至 2.7 个百分点（Stage 2），缩小约 **68%**。
- **真机迁移**　模型无需真机微调，在 4 个平台的 50 次测试中成功 41 次（**82%**）。在另外 3 项任务上，执行速度是云端 GPT-6 Astra 的 **3.0–5.6&nbsp;倍**。

### 模型权重

使用相同的感知和控制接口，RUA-R1 在九项仿真基准上的平均分为 **57.3**，比基座模型高 **37.6 分**。

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练阶段 | LIBERO | LIBERO-PRO | RoboUniverse | 九项均分 |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | 13.0% | 15.0% | 10.5% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [Stage 1 · 第&nbsp;65&nbsp;步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) | 78.5% | 73.2% | 24.0% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [Stage 2 · 第&nbsp;200&nbsp;步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) | **89.0%** | **83.8%** | **26.5%** | **57.3** |

> LIBERO / LIBERO-PRO · 每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。[实测均值](robots/rl/eval/README.zh-CN.md#评测预算与耗时)

[表 2](https://rua-r1.github.io/#results) 将八项成功率（%）和 ArkPaint 图像相似度（0–100）等权平均。LIBERO 评测域内表现，LIBERO-PRO 和 RoboUniverse 分别评测模型应对新扰动和新仿真器的能力。

<details>
<summary>九项仿真评测结果（表 2）</summary>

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

<details>
<summary><a name="真机零样本迁移"></a>真机成功率与执行用时（图 9、图 10）</summary>

图 9 比较了 4 个平台上 5 项任务的成功率，涵盖单臂和双臂 Franka FR3、双臂 ARX X5 和单臂 YAM。每个模型每项测试 10 次。图 10 比较 3 个平台上另外 3 项任务的平均用时，每个模型每项测试 3 次，全部成功。

| 模型 | 成功率（图 9） | 平均用时（图 10） |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0%（7/50） | 91.1 秒 |
| GPT-6 Astra | 80.0%（40/50） | 232.0 秒 |
| RUA-R1（Stage 2） | **82.0%（41/50）** | **64.9 秒** |

</details>

## 快速开始

[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 和 [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 均使用 `reproduce/rua-r1` 分支。

| 目标 | 操作指南 |
| --- | --- |
| 试用 RUA-R1 | [在 LIBERO 上运行 2 个回合](robots/rl/eval/README.zh-CN.md#快速开始) |
| 仿真评测 | [4 项基准 · 1,469 个有效回合](robots/rl/eval/README.zh-CN.md#四项仿真评测) |
| 复现训练 | [RLinf 训练指南](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) · [从第 65 步续训到第 200 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) |
| 真机部署 | [Franka FR3](robots/rl/real_robot/real_franka/README.md) · [ARX X5](robots/rl/real_robot/real_arx/README.zh-CN.md) |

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
