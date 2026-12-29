<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" width="250"/>
</div>

# RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

[English](README.md) · [简体中文](README.zh-CN.md) · [Project](https://rua-r1.github.io) · [arXiv](https://arxiv.org/abs/2612.41437) · [Hugging Face](https://huggingface.co/collections/RLinf/rua-r1-6b2cfa2f56c128bcc099da37) · [Quick Start](#quick-start) · [Results](#paper-results)

RPent provides **RUA-Harness**, the tools RUA-R1 uses to inspect scenes, locate objects in 3D and control robots. The same interface supports training in seven simulators, evaluation on nine benchmarks and zero-shot transfer to four physical robot platforms.

![RUA-R1 architecture and results. Training expands from five to seven simulators before zero-shot transfer to physical robots.](https://raw.githubusercontent.com/rua-r1/rua-r1.github.io/4f469670bfe6e1296e230c7e83bcd7399eca8e83/assets/figures/overview.png)

## Quick Start

| Goal | H100s | Guide |
| --- | ---: | --- |
| Try RUA-R1 | 8 | [Run 2 LIBERO episodes](robots/rl/eval/README.md#quick-start) |
| Evaluate a checkpoint | 8 | [4 benchmarks · 1,469 valid episodes](robots/rl/eval/README.md#four-benchmark-evaluation) |
| Train Stage 1 | 128 + 64 | [5 simulators · steps 1–65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) |
| Continue to Stage 2 | 128 + 64 | [7 simulators · steps 66–200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) |

Use the `reproduce/rua-r1` branch of both repositories. [RLinf](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1) uses 128 GPUs for training and rollout. [RPent](https://github.com/RLinf/RPent/tree/reproduce/rua-r1) uses 64 more to [run the simulators](robots/rl/README.md). For either evaluation, use one dedicated node with eight 80 GB H100s.

## Paper Results

[Table 2](https://rua-r1.github.io/#results) gives equal weight to eight success rates (%) and the ArkPaint visual similarity score (0–100). The four-benchmark evaluation reports the mean success rate across LIBERO, LIBERO-PRO, RoboLab-120 and RoboTwin 2.0.

| Weights | Step | Simulators | LIBERO (ID) | LIBERO-PRO (OOD) | 9-benchmark avg. |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) + RUA-Harness | 0 | 0 | 13.0% | 15.0% | 19.7 |
| [RUA-R1-Stage1](https://huggingface.co/RLinf/RUA-R1-Stage1) | [65](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md) | 5 | 78.5% | 73.2% | 52.2 |
| [RUA-R1](https://huggingface.co/RLinf/RUA-R1) | [200](https://github.com/RLinf/RLinf/blob/reproduce/rua-r1/examples/agent/rpent/README.md#stage-2) | 7 | **89.0%** | **83.8%** | **57.3** |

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

Figure 9 measures success on five tasks across single-arm and dual-arm Franka FR3, bimanual ARX X5 and single-arm YAM. Each model had 10 trials per task. Figure 10 times three other tasks. All models completed all three trials per task.

| Model | Success (Fig. 9) | Mean time (Fig. 10) |
| --- | ---: | ---: |
| Qwen3.8-27B | 14.0% (7/50) | 91.1 s |
| GPT-6 Astra | 80.0% (40/50) | 232.0 s |
| RUA-R1 (Stage 2) | **82.0% (41/50)** | **64.9 s** |

For physical robots, see [Franka FR3](robots/rl/real_robot/real_franka/README.md) and [ARX X5](robots/rl/real_robot/real_arx/README.md).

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
