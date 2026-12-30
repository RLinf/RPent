<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents**

RPent provides RUA-R1 with a unified interface for 3D perception and robot arm control across simulators and real robots.

[Quick Start](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RLinf](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## Paper Results

We trained RUA-R1 from Qwen3.8-27B using online RL across 13,890 scenarios in seven simulators, without robot demonstrations or supervised fine-tuning.

With the same RUA-Harness, the average score across nine simulation benchmarks rose from 19.7 to **57.3**, a gain of **37.6 points**.

- **Real robots** · RUA-R1 achieved **82%** zero-shot success (41/50) across four platforms. On three separate tasks, its end-to-end speedup over cloud-hosted GPT-6 Astra ranged from **3.0× to 5.6×**.
- **Generalization** · On three matched suites, the success rate gap between LIBERO and LIBERO-PRO narrowed by about **68%**, from 8.2 percentage points with 1-Sim to 2.7 in Stage 2.
- **Sample efficiency** · 5-Sim achieved **2.3×** the LIBERO sample efficiency of 1-Sim. Reaching 85% online success took 24.7k LIBERO episodes after filtering, down from 57.3k.

### Model Checkpoints

| [Model](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Training | 9-benchmark avg. | LIBERO-PRO | RoboUniverse |
| --- | --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Base | 19.7 | 15.0% | 10.5% |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [5-Sim · step&nbsp;65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) | 52.2 | 73.2% | 24.0% |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1) | [7-Sim · step&nbsp;200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) | **57.3** | **83.8%** | **26.5%** |

[Table 2](https://rua-r1.github.io/#results) averages eight success rates (%) and ArkPaint image similarity (0–100). LIBERO-PRO tests unseen perturbations. RoboUniverse tests transfer to an unseen simulator.

<details>
<summary>Simulation results across nine benchmarks (Table 2)</summary>

| Benchmark | Qwen3.8-27B + RUA-Harness | Stage 1 | Stage 2 |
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
<summary><a name="zero-shot-transfer-to-physical-robots"></a>Physical robot success rates and completion times (Figures 9 and 10)</summary>

Figure 9 measures success on five tasks across single-arm and dual-arm Franka FR3, bimanual ARX X5 and single-arm YAM. Each model had 10 trials per task. Figure 10 reports completion times for three other tasks on three platforms. Each model completed all three trials per task.

| Model | Success (Fig. 9) | Mean time (Fig. 10) |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0% (7/50) | 91.1 s |
| GPT-6 Astra | 80.0% (40/50) | 232.0 s |
| RUA-R1 (Stage 2) | **82.0% (41/50)** | **64.9 s** |

</details>

## Quick Start

| Goal | Guide |
| --- | --- |
| Try RUA-R1 | [Run 2 LIBERO episodes](robots/rl/eval/README.md#quick-start) |
| Evaluate in simulation | [4 benchmarks · 1,469 valid episodes](robots/rl/eval/README.md#four-benchmark-evaluation) |
| Reproduce training | [RLinf Training Quick Start](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) · [Continue from step 65 to step 200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) |
| Deploy on a robot | [Franka FR3](robots/rl/real_robot/real_franka/README.md) · [ARX X5](robots/rl/real_robot/real_arx/README.md) |

Use one dedicated node with eight 80 GB H100s for the LIBERO trial or the four-benchmark evaluation.

For training, use the `reproduce/rua-r1` branch of both [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) and [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1). RLinf uses 128 H100s for training and rollout. RPent uses 64 more to [run the simulators](robots/rl/README.md).

[RPent docs](https://rpent.readthedocs.io/en/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html) · [RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>Cite RUA-R1 and the underlying frameworks</summary>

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
