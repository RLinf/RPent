<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

借助 RPent 的 **RUA-Harness**，RUA-R1 在仿真和真机上使用同一套三维感知和机械臂控制工具。

[快速开始](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RLinf](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

![RUA-R1 架构与实验结果。训练先后使用 5 个和 7 个仿真器，模型可直接迁移到真机。](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## 论文结果

我们以 Qwen3.8-27B 为基座，在 7 个仿真器的 13,890 个场景中用在线强化学习训练 RUA-R1，未使用机器人示范或监督微调。

在相同的 RUA-Harness 下，九项仿真基准的平均分从 19.7 提升至 **57.3**，提高了 **37.6 分**。

- **真机迁移**　4 个平台上的零样本成功率为 **82%**（41/50）。在另 3 项任务上，端到端速度是云端 GPT-6 Astra 的 **3.0–5.6 倍**。
- **跨域泛化**　从 1-Sim 到 Stage 2，LIBERO 与 LIBERO-PRO 在三个共有套件上的成功率差距缩小约 **68%**（8.2 → 2.7 个百分点）。
- **样本效率**　5-Sim 的 LIBERO 样本效率是 1-Sim 的 **2.3 倍**。达到 85% 在线成功率所需的有效 LIBERO 回合从 5.73 万降至 2.47 万。

### 模型权重

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练配置 | 九项均分 | LIBERO-PRO | RoboUniverse |
| --- | --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | 19.7 | 15.0% | 10.5% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [5-Sim · 第&nbsp;65&nbsp;步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) | 52.2 | 73.2% | 24.0% |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [7-Sim · 第&nbsp;200&nbsp;步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) | **57.3** | **83.8%** | **26.5%** |

[表 2](https://rua-r1.github.io/#results) 取八项成功率（%）与 ArkPaint 图像相似度（0–100）的均值。LIBERO-PRO 测试新扰动，RoboUniverse 测试跨仿真器迁移。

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

| 目标 | 操作指南 |
| --- | --- |
| 试用 RUA-R1 | [在 LIBERO 上试跑 2 个回合](robots/rl/eval/README.md#quick-start) |
| 仿真评测 | [4 项基准 · 1,469 个有效回合](robots/rl/eval/README.md#four-benchmark-evaluation) |
| 复现训练 | [RLinf 训练 Quick Start](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) · [从第 65 步续训到第 200 步](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2) |
| 真机部署 | [Franka FR3](robots/rl/real_robot/real_franka/README.md) · [ARX X5](robots/rl/real_robot/real_arx/README.zh-CN.md) |

试跑和四项评测都需独占一台配备 8 张 H100（每张 80 GB）的节点。

训练时，两个仓库均使用 `reproduce/rua-r1` 分支。[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 用 128 张 H100 训练和采样，[RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 另用 64 张[运行仿真器](robots/rl/README.md)。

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
