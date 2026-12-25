<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [Project](https://rua-r1.github.io) · [Checkpoints and results](#paper-results) · [Cite RUA-R1](https://rua-r1.github.io/#citation)

RPent provides **RUA-Harness**, the tools RUA-R1 uses to inspect scenes, locate objects in 3D and control robots. We use the same tools across seven training simulators, nine simulation benchmarks and physical robots.

## Quick Start

**[Train to step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md)** · [Deploy five simulators](robots/rl/README.md) · [Evaluate on four benchmarks (8 H100s)](robots/rl/eval/README.md#quick-start)

| Repository and branch | Role |
| --- | --- |
| [RPent](https://github.com/RLinf/RPent) · [`reproduce/rua-r1`](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) | RUA-Harness, SAM 3, simulator pools, evaluation and robot deployment |
| [RLinf](https://github.com/RLinf/RLinf) · [`reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) | Training data, asynchronous rollouts, policy updates and checkpoint recovery |

## Paper Results

The [four-benchmark mean](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/README.md#paper-results) in Table 2 gives equal weight to LIBERO (ID), LIBERO-PRO (OOD), RoboLab-120 and RoboTwin 2.0. Stage 2 started from step 65 of a separate five-simulator run.

| BF16 weights | Training | Simulators | Mean |
| --- | --- | ---: | ---: |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [Stage 1 · Step 65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) | 5 | 70.8% |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [Stage 2 · Step 200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) | 7 | **80.0%** |

<details>
<summary>Compare all nine simulation benchmarks</summary>

| Benchmark | Qwen3.8-27B + RUA-Harness | Stage 1 | Stage 2 |
| --- | ---: | ---: | ---: |
| LIBERO (ID) | 13.0% | 82.5% | **89.0%** |
| LIBERO-PRO (OOD) | 15.0% | 78.5% | **88.3%** |
| RoboLab-120 | 25.4% | **67.9%** | 66.7% |
| RoboTwin 2.0 | 26.1% | 54.2% | **75.9%** |
| RoboDojo | 3.0% | 12.2% | **13.7%** |
| Meta-World | 18.2% | 73.0% | **76.4%** |
| ManiSkill 3 | 40.0% | 65.0% | **66.8%** |
| RoboPaint OOD (visual similarity, 0–100) | 25.7 | 37.9 | **42.0** |
| RoboUniverse | 10.5% | 23.0% | **34.0%** |

RoboPaint allowed 16 waypoints per call for Stage 1 and 4 for the base model and Stage 2.

</details>

### Zero-Shot Transfer to Physical Robots

Figure 11 reports successes in 10 trials for the first two tasks. All three models succeeded in all three trials on the last task, so we report mean completion time.

| Task | Qwen3.8-27B | GPT-6 Astra | RUA-R1 |
| --- | ---: | ---: | ---: |
| Open the top drawer | 3/10 | **9/10** | 8/10 |
| Nest one cup inside another | 2/10 | **10/10** | **10/10** |
| Place all yellow objects on the green plate | 96.0 s | 207.3 s | **67.5 s** |

For physical robots, see [Franka FR3](robots/rl/real_robot/real_franka/README.md) and [ARX X5](robots/rl/real_robot/real_arx/README.md).

[RPent docs](https://rpent.readthedocs.io/en/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html) · [RLinf docs](https://rlinf.readthedocs.io/en/latest/) · [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true) · [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true) · [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true)

<details>
<summary>Related work and citations</summary>

[Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627) · [RLinf](https://arxiv.org/abs/2509.15965) · [RLinf website](https://rlinf.org/) · [Models](https://huggingface.co/RLinf)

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
