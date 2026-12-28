<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [Project](https://rua-r1.github.io) · [Quick Start](#quick-start) · [Checkpoints and results](#paper-results) · [Cite RUA-R1](https://rua-r1.github.io/#citation)

RPent provides **RUA-Harness**, the tools RUA-R1 uses to inspect scenes, locate objects in 3D and control robots. We use the same tools across seven training simulators, nine simulation benchmarks and physical robots.

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/f437f2a2ac365651d8cad020795cb50f28f67d84/assets/figures/overview.png)

## Quick Start

| Goal | H100s | Guide |
| --- | ---: | --- |
| Try RUA-R1 | 8 | [Run 2 LIBERO episodes](robots/rl/eval/README.md#quick-start) |
| Evaluate a checkpoint | 8 | [4 benchmarks · 1,469 valid episodes](robots/rl/eval/README.md#four-benchmark-evaluation) |
| Train Stage 1 | 128 + 64 | [5 simulators · steps 1–65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) |
| Continue to Stage 2 | 128 + 64 | [7 simulators · steps 66–200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) |

Use the `reproduce/rua-r1` branch of both repositories. [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) uses 128 GPUs for training and rollout. [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) uses 64 more to [run the simulators](robots/rl/README.md). For either evaluation, use one dedicated node with eight 80 GB H100s.

## Paper Results

[Table 2](https://rua-r1.github.io/#results) averages eight success rates (%) and the ArkPaint visual similarity score (0–100) with equal weight. The four-benchmark report averages success rates on LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0.

| Weights | Training step | Simulators | Nine-benchmark average |
| --- | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) | 5 | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) | 7 | **57.3** |

For Stage 2, we resumed training from the step 65 checkpoint of a separate five-simulator run.

<details>
<summary>Compare all nine simulation benchmarks</summary>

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

### Zero-Shot Transfer to Physical Robots

Figure 9 reports successes in 10 trials for each of the first two tasks. All three models completed all three trials of the last task, so Figure 10 compares mean completion times.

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
