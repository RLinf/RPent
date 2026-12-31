<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 项目主页"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**面向机器人操作的大规模在线强化学习**

我们从 Qwen3.8-27B 出发，在 7 个仿真器中联合训练同一个 policy，覆盖 332 项任务、13,890 个场景。<br>
训练全程采用在线强化学习，未使用机器人示范数据，也未针对具体任务做监督微调（SFT）。

[用 RPent 评测](#快速开始) &emsp; [论文](https://arxiv.org/abs/2612.41437) &emsp; [RLinf](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.zh-CN.md) &emsp; [English](README.md)

</div>

## 训练流程

RPent 并行运行仿真器，为单臂和双臂机器人提供统一的观测和动作接口。RLinf 异步收集轨迹，每步用 1,024 个有效回合更新 policy。

- **Stage 1**　在 5 个仿真器中训练 65 步，覆盖 218 项任务、7,650 个场景。
- **Stage 2**　从第 65 步的完整 checkpoint 续训到第 200 步，加入 RoboTwin 2.0 和 RoboDojo 的双臂任务。

<details>
<summary>训练架构与实验概览（论文图 1）</summary>

![RUA-R1 的仿真训练流程、系统架构、真机任务与评测结果](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

图中各组的训练步数、任务和采样方式见[论文第 5.3 节](https://arxiv.org/html/2612.41437v2#S5.SS3)。

</details>

## 论文结果

- **仿真评测**　Stage 2 模型在九项仿真基准上的平均得分为 **57.3**。
- **真机评测**　模型未经真机微调，在 4 个平台的 50 次测试中成功 41 次（**82%**）。

### 模型权重

| [模型](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | 训练阶段 | 仿真器数 | LIBERO | LIBERO-PRO | 九项均分 |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 基座模型 | — | 13.0% | 15.0% | 19.7 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1-Stage1 "RLinf/RUA-R1-Stage1") | Stage&nbsp;1 · 第&nbsp;65&nbsp;步 | 5 | 78.5% | 73.2% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1 "RLinf/RUA-R1") | Stage&nbsp;2 · 第&nbsp;200&nbsp;步 | 7 | **89.0%** | **83.8%** | **57.3** |

> [LIBERO / LIBERO-PRO 评测预算](robots/rl/eval/README.zh-CN.md#评测预算) · 每回合模型最多回复 **100 次**，仿真器最多执行 **25,000 步**。

LIBERO 为域内评测（ID），LIBERO-PRO 为分布外评测（OOD）。完整结果见[论文表 2](https://rua-r1.github.io/#results)。

<details>
<summary>九项仿真评测结果（表 2）</summary>

三组模型使用相同的感知和控制接口。

| 评测基准 | Qwen3.8-27B | Stage 1 | Stage 2 |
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

图 9 统计 5 项任务的成功率，每个模型每项任务测试 10 次。测试平台包括单臂和双臂 Franka FR3、双臂 ARX X5 和单臂 YAM。

图 10 统计另外 3 项任务的平均用时，涉及 3 个平台。每个模型每项任务测试 3 次，均成功。

| 模型 | 成功率（图 9） | 平均用时（图 10） |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0%（7/50） | 91.1 秒 |
| GPT-6 Astra | 80.0%（40/50） | 232.0 秒 |
| RUA-R1（Stage 2） | **82.0%（41/50）** | **64.9 秒** |

</details>

## 快速开始

[RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) 和 [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) 都用 `reproduce/rua-r1` 分支。

- **评测**　[LIBERO 试跑（2 个回合）](robots/rl/eval/README.zh-CN.md#快速开始) · [四项基准](robots/rl/eval/README.zh-CN.md#四项仿真评测)
- **训练**　[Stage 1](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md) · [从第 65 步续训](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.zh-CN.md#stage-2)
- **真机部署**　[Franka FR3](robots/rl/real_robot/real_franka/README.md) · [ARX X5](robots/rl/real_robot/real_arx/README.zh-CN.md)

<details>
<summary>文档与引用</summary>

[RPent 文档](https://rpent.readthedocs.io/zh-cn/latest/) · [RLinf 文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)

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
