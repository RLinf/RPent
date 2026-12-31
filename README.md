<h1 align="center">
  <a href="https://rua-r1.github.io/" title="RUA-R1 project page"><img src="https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/rua-r1.png" alt="RUA-R1" width="260"></a>
</h1>

<div align="center">

**Large-scale online reinforcement learning for robot manipulation**

Starting from Qwen3.8-27B, we trained a single policy on 332 tasks across 13,890 scenarios in seven simulators.<br>
Training used online RL throughout, with no robot demonstrations or task-specific supervised fine-tuning (SFT).

[Evaluate with RPent](#quick-start) &emsp; [Paper](https://arxiv.org/abs/2612.41437) &emsp; [RLinf](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.md) &emsp; [简体中文](README.zh-CN.md)

</div>

## Training

RPent runs simulators in parallel and provides a common observation and action interface for single- and dual-arm robots. RLinf collects trajectories asynchronously and uses 1,024 episodes per policy update after filtering.

- **Stage 1** · We trained for 65 steps on 218 tasks across 7,650 scenarios in five simulators.
- **Stage 2** · We resumed from the full checkpoint at step 65, added bimanual tasks from RoboTwin 2.0 and RoboDojo, and trained through step 200.

<details>
<summary>Training architecture and experiments (Figure 1)</summary>

![RUA-R1 simulation training, system architecture, physical tasks and evaluation results](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

[Section 5.3](https://arxiv.org/html/2612.41437v2#S5.SS3) details the training steps, tasks and sampling strategy for each run.

</details>

## Paper Results

- **Simulation** · The Stage 2 model averaged **57.3** across nine simulation benchmarks.
- **Physical robots** · Without fine-tuning on real robots, the model succeeded in 41 of 50 trials (**82%**) across four robot platforms.

### Model Checkpoints

| [Model](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) | Training | Simulators | LIBERO | LIBERO-PRO | 9-benchmark avg. |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Base | — | 13.0% | 15.0% | 19.7 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1-Stage1 "RLinf/RUA-R1-Stage1") | Stage&nbsp;1 · step&nbsp;65 | 5 | 78.5% | 73.2% | 52.2 |
| [**RUA-R1**](https://huggingface.co/RLinf/RUA-R1 "RLinf/RUA-R1") | Stage&nbsp;2 · step&nbsp;200 | 7 | **89.0%** | **83.8%** | **57.3** |

> [LIBERO / LIBERO-PRO evaluation budget](robots/rl/eval/README.md#evaluation-budget) · Up to **100 model turns** and **25,000 simulator steps** per episode.

LIBERO measures in-distribution (ID) performance and LIBERO-PRO measures out-of-distribution (OOD) generalization. [Table 2](https://rua-r1.github.io/#results) reports all nine benchmarks.

<details>
<summary>Simulation results across nine benchmarks (Table 2)</summary>

All three models used the same perception and control interface.

| Benchmark | Qwen3.8-27B | Stage 1 | Stage 2 |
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

Figure 9 measures success on five tasks across single-arm and dual-arm Franka FR3, bimanual ARX X5 and single-arm YAM. Each model ran 10 trials per task.

Figure 10 reports completion times for three other tasks on three platforms. Each model completed all three trials per task.

| Model | Success (Fig. 9) | Mean time (Fig. 10) |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0% (7/50) | 91.1 s |
| GPT-6 Astra | 80.0% (40/50) | 232.0 s |
| RUA-R1 (Stage 2) | **82.0% (41/50)** | **64.9 s** |

</details>

## Quick Start

Use `reproduce/rua-r1` for [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) and [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1).

- **Evaluation** · [Run two LIBERO episodes](robots/rl/eval/README.md#quick-start) · [Evaluate on four benchmarks](robots/rl/eval/README.md#four-benchmark-evaluation)
- **Training** · [Stage 1](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) · [Continue from step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2)
- **Robot deployment** · [Franka FR3](robots/rl/real_robot/real_franka/README.md) · [ARX X5](robots/rl/real_robot/real_arx/README.md)

<details>
<summary>Documentation and citations</summary>

[RPent docs](https://rpent.readthedocs.io/en/latest/) · [RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html)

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
