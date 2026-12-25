<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent-logo" width="520"/>
</div>

<div align="center">
<a href="https://github.com/RLinf/RPent"><img src="https://img.shields.io/badge/RPent-Main%20Repo-181717?logo=github" alt="RPent Main Repo"></a>
<a href="https://github.com/RLinf/RLinf/tree/reproduce/rua-r1"><img src="https://img.shields.io/badge/RLinf-reproduce%2Frua--r1-24292F?logo=github" alt="RLinf reproduce/rua-r1"></a>
<a href="https://rpent.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/RPent%20Docs-Purple?color=8A2BE2&logo=readthedocs" alt="RPent Docs"></a>
<a href="https://rlinf.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/RLinf%20Docs-00ADEF?logo=readthedocs&logoColor=white" alt="RLinf Docs"></a>
<a href="https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html"><img src="https://img.shields.io/badge/Leaderboard-00ADEF?logo=readthedocs&logoColor=white" alt="Leaderboard"></a>
<a href="https://huggingface.co/RLinf"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<br>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/WeChat%20Group-green?logo=wechat" alt="WeChat Group"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true"><img src="https://badgen.net/badge/icon/Slack%20Channel?icon=slack&amp;label&amp;color=4A154B&amp;labelColor=4A154B" alt="Slack Channel"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true"><img src="https://img.shields.io/badge/Discord%20Community-5865F2?logo=discord&logoColor=white" alt="Discord Community"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RUA-R1 (Robot-Interaction Harness): Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agent</sub>
</h1>

This `reproduce/rua-r1` reproduction branch of **[RPent](https://github.com/RLinf/RPent)** provides **RUA-Harness**, disaggregated multi-GPU simulator pools, the nine-benchmark simulation evaluation suite, and zero-shot physical robot deployment for **RUA-R1**. It pairs with **[`RLinf:reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)**, which hosts the **DAGPO** reinforcement learning algorithm and distributed actor/rollout training engine.

> **Upstream Status**: This branch serves as a self-contained reproduction snapshot for the RUA-R1 technical report. The modular RUA-R1 runtime, context compaction, and simulator adapters are actively being upstreamed to **[`RPent:main`](https://github.com/RLinf/RPent)** alongside **[`RLinf:main`](https://github.com/RLinf/RLinf)**.

## Overview

Training open-weight vision-language models (VLMs) as generalist Robot-Use Agents (RUAs) via pure reinforcement learning faces two core obstacles: bare 2D-to-end-effector interfaces force the model to guess metric 3D geometry in verbose text reasoning, while optimizing inside a single simulator causes observational overfitting to fixed camera views and physics priors.

**RUA-R1** overcomes both bottlenecks by co-designing **RUA-Harness** (in this branch), **DAGPO**, and **RUA-Infra** (paired with `RLinf:reproduce/rua-r1`). Without any SFT trajectory demonstrations, RUA-R1 scales online RL on `Qwen3.8-27B` across **seven heterogeneous simulators** spanning five physics/rendering engines and ten robot morphologies—substantially improving out-of-distribution generalization and reasoning efficiency while transferring zero-shot to the strictly unseen `RoboUniverse` simulator and physical single- and dual-arm robots.

## RUA-Harness & Environment Coverage

**RUA-Harness** separates deterministic 3D geometry and low-level motion tracking from VLM decision-making while preserving the genuine rendering, kinematic, and contact diversity of every simulator:

- **Canonical Robot Space**: Unifies every single- and dual-arm platform into a right-handed mounting-base frame (`+X` forward, `+Y` left, `+Z` up) with inner-pad grasp-center TCPs, normalized gripper apertures, and structured closed-loop execution receipts.
- **Dual Decision Space**: Exposes a compact single-tool interface combining read-only 3D perception (`view_env`, SAM 3 `segment`, RGB-D `back_project`) with contact-non-blocking action chunking (`execute_actions`) and selective camera capture.
- **Bounded Dynamic Context**: Pins the opening `step=0` views while compacting older intermediate visual turns on demand, keeping long-horizon interaction within context budgets without breaking prefix-cache reuse.

| Role | Environments / Platforms | Engines / Hardware |
| :--- | :--- | :--- |
| **Stage 1 Training (5 Sims)** | LIBERO, RoboLab-120, ManiSkill 3, Meta-World, RoboPaint | MuJoCo, IsaacLab (PhysX 5), SAPIEN, Unity Canvas |
| **Stage 2 Expansion (+2 Sims)** | RoboTwin 2.0, RoboDojo *(bimanual + articulated)* | SAPIEN + cuRobo, Isaac Sim + cuRobo |
| **Zero-Shot Unseen Simulation** | LIBERO-PRO (4-axis OOD), RoboUniverse (OpenUSD) | MuJoCo, Isaac Sim (Omniverse RTX) |
| **Zero-Shot Physical Robots** | Single- & Dual-Arm Franka FR3, Bimanual ARX X5 | RealSense RGB-D + closed-loop Cartesian/joint servo |

## Quick Start

All RUA-R1 harness code, simulator pools, evaluation scripts, and real-robot runners live under [`robots/rl/`](robots/rl/README.md).

1. **Check out both paired branches**:
   ```bash
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RPent.git
   git clone -b reproduce/rua-r1 https://github.com/RLinf/RLinf.git
   ```
2. **Start disaggregated simulator & SAM 3 pools** (for RL training with `RLinf:reproduce/rua-r1`):
   ```bash
   python -m robots.rl.deploy.serve --config /path/to/sim_services.yaml
   ```
3. **Run the unified 9-benchmark simulation evaluation**: follow [`robots/rl/eval/README.md`](robots/rl/eval/README.md).
4. **Deploy zero-shot on physical robots**: follow [`robots/rl/real_robot/real_franka/README.md`](robots/rl/real_robot/real_franka/README.md) (Franka FR3) or [`robots/rl/real_robot/real_arx/README.md`](robots/rl/real_robot/real_arx/README.md) (ARX X5).

For full harness structure, simulator setup, and unit tests, see [`robots/rl/README.md`](robots/rl/README.md).

## Built on RPent & RLinf

RUA-R1 is part of the **RPent & RLinf Open-Source Embodied RL Ecosystem**. For general embodied agent development and actively maintained mainline releases, start from the flagship `main` repositories:

### [RPent](https://github.com/RLinf/RPent) — Agentic Infrastructure for the Physical World

**[RPent (Recursive Physical Agent)](https://github.com/RLinf/RPent)** is a service-oriented, standardized, and composable open framework for building physical agents that perceive, reason, act, remember, and evolve across simulators and real hardware. Beyond RUA-R1, RPent supports Code as Policy, Harness VLA, Lento 1.0, recursive memory, a trajectory data flywheel (`rpent-flywheel`), an interactive multi-benchmark leaderboard, and real-world robot extensions.

- **Repository (`main`)**: [github.com/RLinf/RPent](https://github.com/RLinf/RPent)
- **Documentation & Leaderboard**: [English Docs](https://rpent.readthedocs.io/en/latest/) · [中文文档](https://rpent.readthedocs.io/zh-cn/latest/) · [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html)
- **Papers**: [Harness VLA](https://arxiv.org/abs/2607.08448) · [Lento 1.0](https://arxiv.org/abs/2612.18627)

### [RLinf](https://github.com/RLinf/RLinf) — Reinforcement Learning Infrastructure for Embodied & Agentic AI

**[RLinf](https://github.com/RLinf/RLinf)** is a flexible, scalable open-source RL framework for post-training foundation models across embodied intelligence and agentic workflows—supporting VLAs, VLMs, World Models, and multi-turn online/asynchronous RL on Megatron-LM, FSDP, SGLang, and vLLM.

- **Repository (`main`)**: [github.com/RLinf/RLinf](https://github.com/RLinf/RLinf) · **RUA-R1 Training Branch**: [`RLinf:reproduce/rua-r1`](https://github.com/RLinf/RLinf/tree/reproduce/rua-r1)
- **Documentation & Models**: [English Docs](https://rlinf.readthedocs.io/en/latest/) · [中文文档](https://rlinf.readthedocs.io/zh-cn/latest/) · [HuggingFace (`RLinf`)](https://huggingface.co/RLinf) · [rlinf.org](https://rlinf.org/)
- **Paper**: [RLinf: Flexible and Efficient Large-Scale Reinforcement Learning via Macro-to-Micro Flow Transformation](https://arxiv.org/abs/2509.15965)

## Citation

If you build on **RPent**, **RLinf**, or **RUA-R1**, please cite our work:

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

## Community & Contact

Join our open-source community via [WeChat](https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true), [Slack](https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true), or [Discord](https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true), or open an issue on [RPent](https://github.com/RLinf/RPent) / [RLinf](https://github.com/RLinf/RLinf).
