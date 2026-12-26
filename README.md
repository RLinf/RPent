<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent-logo" width="520"/>
</div>

<div align="center">
<a href="https://arxiv.org/abs/2612.18627"><img src="https://img.shields.io/badge/arXiv-Lento%201.0-b31b1b?logo=arxiv" alt="Lento 1.0 Paper"></a>
<a href="https://arxiv.org/abs/2607.08448"><img src="https://img.shields.io/badge/arXiv-Harness%20VLA-b31b1b?logo=arxiv" alt="Harness VLA Paper"></a>
<a href="https://huggingface.co/RLinf"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<a href="https://rpent.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Documentation-Purple?color=8A2BE2&logo=readthedocs" alt="Documentation"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/中文文档-red?logo=readthedocs" alt="Chinese Documentation"></a>
<a href="https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html"><img src="https://img.shields.io/badge/Leaderboard-00ADEF?logo=readthedocs&logoColor=white" alt="Leaderboard"></a>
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
  <sub>RPent: Agentic Infrastructure for the Physical World</sub>
</h1>

**RPent (Recursive Physical Agent)** is an open framework for building embodied agents that continuously evolve through recursive interaction with the physical world. Rather than prescribing a single foundation model, RPent provides a recursive agent framework that harnesses heterogeneous intelligence, including perception, reasoning, memory, execution, and self-evolution, into a unified physical agent. Through continuous interaction, reflection, and adaptation, RPent enables physical agents to acquire new capabilities and evolve beyond their initial design. We build RPent upon a foundation of **service-oriented**, **standardized**, and **composable** design principles, ensuring the framework remains highly extensible.

<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_framework.png" alt="RPent framework"/>
</div>

## Leaderboard

RPent substantially lifts task success over standalone frozen VLA/WAM policies across tabletop, household, bimanual, and real-world benchmarks. Explore the **[Interactive Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html)** for full model rankings, RoboDojo results (**74.44%** equal-weight mean across four capability dimensions; 1,236/1,700 episodes across 46 ARX X5 task variants), evaluation protocols, and time/token costs.

<a href="https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-light.svg">
    <img alt="RPent Performance Evaluation" src="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-light.svg">
  </picture>
</a>

## What's NEW!

- [2026/12] 🔥 RPent supports real-world dual-arm 3x3 Rubik's Cube solving on the Robbyant R2 humanoid robot with three-camera RGB-D FoundationPose 6D tracking and 96-state DP move compilation. See the [Robbyant R2 Guide](https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/r2.html).
- [2026/12] 🔥 Upgraded `--policy-mode code` to run isolated Python cells in a built-in [`pydantic-monty`](https://github.com/pydantic/monty) sandbox (no manual setup), saving JSON `memo` state across cells when a cell completes cleanly. Doc: [Code as Policy](https://rpent.readthedocs.io/en/latest/rst_source/guides/code_as_policy.html).
- [2026/12] 🎉 Released **Lento 1.0**, our first open-source System 2 embodied brain built on RPent with the Minimal-Complete Agent-Robot Interface (Min ARI) and the [RUAInfer](https://github.com/RLinf/RUAInfer) serving engine. Fine-tuned solely on simulation trajectories, Lento 1.0 raises Base Qwen from **7.04%** to **52.44%** across 8 simulation benchmarks (10 splits, 3 seeds) while retaining **93.96%** on AIME 2026, and transfers zero-shot to physical Franka, ARX X5, and YAM robots (**82.5%**, 33/40 on single-arm Franka at **0.89 s** steady-state per-action latency excluding network transport, **12.5×** faster than GPT-6 Astra). Resources: [Lento 1.0 Docs](https://rpent.readthedocs.io/en/latest/rst_source/resources/lento.html) · [Project Page](https://lento-1.github.io/) · [Weights](https://huggingface.co/RLinf/Lento-1.0) · [`dev/rpent-lento`](https://github.com/RLinf/RPent/tree/dev/rpent-lento).
- [2026/12] 🔥 Added `--context-strategy reconstructed_history` for `--policy-mode code` (`api` and `codex`), rebuilding each turn's prompt from structured execution history for long-horizon runs. Doc: [Reconstructed History Context Strategy](https://rpent.readthedocs.io/en/latest/rst_source/guides/code_as_policy.html#code-as-policy-stateless).
- [2026/12] 🔥 Added tiered context compaction for the API planner (`--planner api`): once context usage reaches 80% of the context window, the planner trims oversized messages, deduplicates repeated file reads, and clears older tool outputs; it summarizes earlier turns only if usage remains above 80%. Doc: [API Planner](https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-api).
- [2026/12] 🔥 Added VLM training data export (`rpent-flywheel --vlm`) to the data flywheel. Fine-tuning Qwen3.8-27B on exported RoboTwin trajectories raised task success from **16%** (8/50) to **30%** (15/50) overall, and from **7.5%** (3/40) to **17.5%** (7/40) on unseen task-seeds. Doc: [Data Flywheel](https://rpent.readthedocs.io/en/latest/rst_source/guides/flywheel.html).
- [2026/12] 🔥 Added sandboxed Python Code as Policy execution (`--policy-mode code`) and action-model-free direct control (`--no-am`) so planners can branch and loop over live tool results within a turn. With DeepSeek V4.1 Flash (1017), the API planner reached **83.50% (668/800)** on LIBERO-PRO (from the previous persistent-process runtime with NumPy and full standard library; equivalent numbers under the `pydantic-monty` sandbox are not yet available). Doc: [Code as Policy](https://rpent.readthedocs.io/en/latest/rst_source/guides/code_as_policy.html).
- [2026/12] 🔥 Unified RoboTwin 2.0, LIBERO / LIBERO-PRO, and RoboCasa365 onto a shared planner prompt workflow, cutting combined prompt length by **82.5%** and mean solved-episode runtime by **18.5%** while maintaining task success (38/60 vs. 37/60 across 20 cells per benchmark with the API planner and DeepSeek V4.1 Flash). Doc: [Robot Prompt Guide](https://rpent.readthedocs.io/en/latest/rst_source/development/add_robot.html#add-robot-prompts).
- [2026/12] 🔥 Added RoboDojo dual-arm simulation results to the [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html), achieving **74.44%** overall success (equal-weight mean across four capability dimensions; 1,236/1,700 episodes across 46 ARX X5 task variants) with Codex and GPT-6.2 Astra. Doc: [RoboDojo Reproduction](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robodojo.html#robodojo-experiment-reproduction).

<details>
<summary><b>More updates</b></summary>

- [2026/11] 🎉 Replaced per-robot `pyproject.toml` extras with component-isolated installation and diagnostics via `./rpent-install.sh` (`rpent-install`). Doc: [Installation & Migration](https://rpent.readthedocs.io/en/latest/rst_source/get_started/installation.html).
- [2026/11] 🔥 RPent supports MetaWorld tasks with RGB-D observations and Cartesian motion tools, without a VLA checkpoint. Doc: [MetaWorld](https://rpent.readthedocs.io/en/latest/rst_source/simulators/metaworld.html).
- [2026/11] 🔥 Improved API planner prompt alignment; with DeepSeek V4.1 Flash (1017), the API planner achieved **65.6% (164/250)** on RoboTwin C2R. See the [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html).
- [2026/11] 🔥 RPent supports Embodied First Exam (EFE) tasks through Harbor, with Skills or the task's native actions. Doc: [EFE](https://rpent.readthedocs.io/en/latest/rst_source/simulators/efe.html).
- [2026/11] 🔥 Added an [embodied RGB-D toolkit](https://rpent.readthedocs.io/en/latest/rst_source/toolkits/rgbd.html) for reading 3D coordinates, segmenting objects, and measuring object parts from recorded camera views.
- [2026/11] 🔥 RPent supports external MCP tools through `--mcp-config`, exposing third-party Streamable HTTP servers across all online planners. Doc: [External MCP](https://rpent.readthedocs.io/en/latest/rst_source/toolkits/mcp.html).
- [2026/11] 🔥 Added the trajectory data flywheel. Supervised fine-tuning of the VLA on successful trajectories collected with RPent raised RoboTwin task success from **48%** to **72%** (**+24 pp**). Doc: [Data Flywheel](https://rpent.readthedocs.io/en/latest/rst_source/guides/flywheel.html).
- [2026/10] 🔥 Added an optional APXInf VLA endpoint. Doc: [Advanced Deployment](https://rpent.readthedocs.io/en/latest/rst_source/guides/advanced_deployment.html#apxinf-vla-service-optional).
- [2026/09] 🔥 Added the interactive RPent Leaderboard for LIBERO, LIBERO-PRO, RoboCasa365, and RoboTwin, with model comparisons and suite-level results. Explore the [Leaderboard](https://rpent.readthedocs.io/en/latest/rst_source/leaderboard/index.html).
- [2026/09] 🔥 RPent supports Franka single-arm and dual-arm real-robot extensions. Docs: [Franka](https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/franka.html) · [Dual Franka](https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/dual_franka.html).
- [2026/08] 🔥 RPent supports RoboCasa with RLDX-1 as the manipulation model. Doc: [RoboCasa Setup & Target50](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robocasa.html).
- [2026/08] 🔥 RPent supports non-reasoning mode, reducing average execution time by ~40%.
- [2026/08] 🔥 RPent supports exploration mode for LIBERO. Doc: [LIBERO Exploration](https://rpent.readthedocs.io/en/latest/rst_source/simulators/libero.html#libero-exploration).
- [2026/08] 🔥 RPent supports RoboTwin with LingBot-VLA for dual-arm manipulation tasks. Doc: [RoboTwin](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html).
- [2026/07] 🎉 Released our first RPent paper, [Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents](https://arxiv.org/abs/2607.08448).

</details>

## Key Features

- **Unified Agent–Robot Harness ([Architecture](https://rpent.readthedocs.io/en/latest/rst_source/development/architecture.html) · [Harness VLA](https://rpent.readthedocs.io/en/latest/rst_source/resources/harnessvla.html))**: Connects arbitrary System 2 planners (`api`, `claude_code`, `codex`, `gemini_cli`, `opencode`, or custom brains) to System 1 VLA/WAM policies, [RGB-D perception tools](https://rpent.readthedocs.io/en/latest/rst_source/toolkits/rgbd.html), sandboxed Python [Code as Policy](https://rpent.readthedocs.io/en/latest/rst_source/guides/code_as_policy.html) (`--policy-mode code`, including deterministic `reconstructed_history` prompt rebuilding for `api`/`codex`), and external [MCP servers](https://rpent.readthedocs.io/en/latest/rst_source/toolkits/mcp.html) over standardized RPC services.
- **Recursive Memory & Data Flywheel ([Memory](https://rpent.readthedocs.io/en/latest/rst_source/guides/memory.html) · [Data Flywheel](https://rpent.readthedocs.io/en/latest/rst_source/guides/flywheel.html))**: Online exploration distills validated manipulation compositions and failure-recovery strategies into reusable task and global memories, while `rpent-flywheel` exports verified trajectories to fine-tune both System 1 VLAs (**+24 pp** on RoboTwin) and System 2 VLMs with [RLinf](https://github.com/RLinf/RLinf).
- **Real-Time Embodied Brain & Sim-to-Real Execution ([Lento 1.0](https://rpent.readthedocs.io/en/latest/rst_source/resources/lento.html) · [RUAInfer](https://github.com/RLinf/RUAInfer))**: Pairing the Minimal-Complete Agent-Robot Interface (Min ARI) with RUAInfer cloud-edge pre-settling overlap enables simulation-trained **Lento 1.0** to deploy zero-shot across physical **Franka**, **Dual-Franka**, **YAM**, and **ARX X5** platforms—reaching **0.89 s** steady-state end-to-end latency on single-arm Franka (excluding network transport, **12.5×** faster than GPT-6 Astra) and live mid-motion disturbance recovery.

<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/real_world_knowledge.jpg" alt="Open-world reasoning and cross-embodiment physical deployment across Franka, ARX X5, and YAM"/>
  <p>
    <sub>Real-world deployment across Franka, ARX X5, and YAM — Watch task videos: <a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_demos/franka.html">Dual-Arm Franka Demos</a> · <a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_demos/yam.html">YAM Demos</a> · <a href="https://lento-1.github.io/">Lento 1.0 Live Disturbance &amp; Cross-Embodiment Rollouts</a></sub>
  </p>
</div>

## Supported Ecosystem

<table width="100%" style="width: 100%; table-layout: auto; border-collapse: collapse;">
  <thead align="center" valign="bottom">
    <tr>
      <th width="25%" style="width: 25%; min-width: 150px;">Agentic Planner</th>
      <th width="27%" style="width: 27%; min-width: 160px;">Action Primitive</th>
      <th width="24%" style="width: 24%; min-width: 150px;">Simulator</th>
      <th width="24%" style="width: 24%; min-width: 150px;">Real World</th>
    </tr>
  </thead>
  <tbody valign="top">
    <tr>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/resources/lento.html">Lento 1.0</a> (<code>dev/rpent-lento</code>) ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-api">API Planner</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-claude-code">Claude Code</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-codex">Codex</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-gemini-cli">Gemini CLI</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html#planner-opencode">OpenCode</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/flash.html">Flash Mode</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/development/add_planner.html">Custom Planner</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/guides/code_as_policy.html">Code as Policy Mode</a> (<code>--policy-mode code</code>; <code>reconstructed_history</code> for <code>api</code>/<code>codex</code>) ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><b>VLA</b>
            <ul style="margin-left: 0; padding-left: 16px;">
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/libero.html">π₀.₅ (OpenPI)</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robocasa.html">RLDX-1</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html">LingBot-VLA</a> ✅</li>
            </ul>
          </li>
          <li><b>WAM</b>
            <ul style="margin-left: 0; padding-left: 16px;">
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robodojo.html#vpp2-setup">VPP2</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robodojo.html#awomo05-setup">Awomo05</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/development/add_action_model.html#action-model-deployment">Fast-WAM</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/development/add_action_model.html#action-model-deployment">Cosmos Policy / Cosmos3</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/development/add_action_model.html#wam-protocol">UniWAM</a> ✅</li>
            </ul>
          </li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/libero.html">LIBERO / LIBERO-PRO</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robocasa.html">RoboCasa365</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html">RoboTwin 2.0</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robodojo.html">RoboDojo</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/robolab.html">RoboLab</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/metaworld.html">MetaWorld</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/simulators/efe.html">EFE</a> ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/franka.html">Single-Arm Franka</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/dual_franka.html">Dual-Arm Franka</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/yam.html">YAM</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/en/latest/rst_source/real_world_robots/r2.html">Robbyant R2</a> ✅</li>
          <li><a href="https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/arx5.rst">ARX X5</a> (<code>dev/rpent-lento</code>) ✅</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

## Quick Start

**1. Install an isolated RPent environment (LIBERO-PRO example).**

```bash
git clone https://github.com/RLinf/RPent rpent && cd rpent
uv tool install ./cli      # install the zero-dependency rpent-cli launcher (or: pip install ./cli)
rpent install --robot libero --venv .venv-libero
source .venv-libero/bin/activate
```

> 💡 Need China mirrors? Add `--use-mirror` to `rpent install`. Without `rpent-cli`, run `bash requirements/install.sh --robot libero --venv .venv-libero` directly.

Other simulators and real-robot stacks install into dedicated environments the same way; see the [Installation Guide](https://rpent.readthedocs.io/en/latest/rst_source/get_started/installation.html) for all component targets and diagnostics.

**2. Download the LIBERO-PRO simulator assets.**

```bash
liberopro-download-assets --skip-existing
```

> 💡 Slow connection to Hugging Face? Download through the mirror: `HF_ENDPOINT=https://hf-mirror.com liberopro-download-assets --skip-existing`.

**3. Configure keys and checkpoints, then run a task.**

```bash
export ANTHROPIC_API_KEY=sk-xxx

# VLA checkpoint: https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --exclude optimizer.pt \
  --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
export PI05_CHECKPOINT_PATH=$PWD/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT

# SAM 3.0 checkpoint: https://modelscope.cn/models/facebook/sam3
uv pip install -U modelscope
modelscope download --model facebook/sam3 sam3.pt --local_dir ./checkpoints/sam3
export SAM3_CHECKPOINT_PATH=$PWD/checkpoints/sam3/sam3.pt

# Run libero_object_swap, task 2, seed 0 with Claude Code:
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --env-cuda-device 0 --am-cuda-device 0 --sam3-cuda-device 0 \
  --planner claude_code --model claude-opus-4-8
```

See [Planner Configuration](https://rpent.readthedocs.io/en/latest/rst_source/guides/configure_planner.html) for `api`, `codex`, `gemini_cli`, and `opencode`, and [LIBERO Exploration](https://rpent.readthedocs.io/en/latest/rst_source/simulators/libero.html#libero-exploration) for memory-guided workflows.

### Interactive CLI Mode

Pass `--tui` (`-t`) with `claude_code`, `codex`, `gemini_cli`, or `opencode` for interactive terminal control (edit or submit the pre-filled prompt at `you>`, queue follow-ups, or steer mid-run with `/interrupt [message]`; requires a TTY; the `api` planner provides a native interactive CLI):

```bash
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model claude-opus-4-8 --tui
```

### Live Dashboard

Pass `--dashboard` to launch the local web monitor streaming agent reasoning, camera views, and the action timeline (start tasks with `/rpent-task <suite> <task> <seed>`; add `--dashboard-language zh-cn` for the Chinese UI):

```bash
rpent --robot libero --dashboard --dashboard-language zh-cn \
  --planner claude_code --model claude-opus-4-8
```

See the [Command-Line Reference](https://rpent.readthedocs.io/en/latest/rst_source/guides/cli.html) and full [RPent Documentation](https://rpent.readthedocs.io/en/latest/) for more details.

## Adoption

We are happy to see RPent adopted by leading companies and research institutions, with users and collaborators including NVIDIA, Huawei, Tencent, ROBAM, Z-Trans AI (Zetta project), Tsinghua University, Peking University, and the National University of Singapore.

✨ If your organization is using RPent for embodied AI research or robotics applications, feel free to reach out or submit a PR to be listed here.

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/RLinf/misc@beb75d9289a0dee012004c26436f8fb1c688f310/rpent/adoption/adoption.png" alt="RPent community: 10 companies, including Z-Trans AI (Zetta project) and ROBAM, followed by 22 universities and 8 research institutions"/>
</div>

## Contribution Guidelines

We welcome contributions to RPent. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, required checks, testing policy, and integration checklists. Thank you to everyone who contributes to the project.

<a href="https://github.com/RLinf/RPent/graphs/contributors"><img src="https://stg.contrib.rocks/image?repo=RLinf/RPent&max=240&columns=18" alt="RPent contributors"/></a>

## Citation and Acknowledgement

If you find **RPent** or **Harness VLA** helpful, please cite our paper:

```bibtex
@article{zhang2026harnessvla,
  title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
  author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and Liu, Zhihao and Zhu, Chunyang and Qiu, Jiaxing and Yan, Yuchen and Liu, Jiyuan and Tang, Wenhao and Fang, Zhengru and Nie, Yi and Wei, Changxu and Wang, Yu and Ding, Wenbo and Yu, Chao},
  journal={arXiv preprint arXiv:2607.08448},
  year={2026},
  url={https://arxiv.org/abs/2607.08448}
}
```

If you use **Lento 1.0** or the **Minimal-Complete Agent-Robot Interface (Min ARI)**, please also cite our paper:

```bibtex
@article{zhang2026lento,
  title={Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces},
  author={Zhang, Yixian and Nie, Yi and Li, Zuojun and Zhang, Huanming and Wei, Jing and Hu, Zhipeng and Li, Wenbo and Zhou, Jiakai and Cheng, Ke and Fu, Xu and Chen, Zhijun and Zhu, Chunyang and Xu, Xin and Rao, Jiaji and Luo, Xi and Ke, Lei and Tang, Wenhao and Gu, Qiuyi and Chen, Xu and Ao, Rui and Li, Kangyu and Huang, Minhang and Chen, Chao and Miao, Yuzhuo and Zhang, Jialin and Wu, Baodong and Zhang, Quanlu and Li, Boxun and Ding, Wenbo and Wang, Yu and Gao, Feng and Yu, Chao},
  journal={arXiv preprint arXiv:2612.18627},
  year={2026},
  url={https://arxiv.org/abs/2612.18627}
}
```

RPent builds on the simulators, action models, and post-training infrastructure of [RLinf](https://github.com/RLinf/RLinf) and the real-time serving stack of RUAInfer, and benefits from the agent SDKs and robotics toolkits of the broader open-source community — including pydantic-ai, the Claude Agent SDK, the OpenAI Codex SDK, LIBERO, RoboCasa, RoboTwin, robosuite, MuJoCo, and OpenPI. If we have inadvertently missed your project or contribution, please open an issue or a pull request so we can properly credit you.
