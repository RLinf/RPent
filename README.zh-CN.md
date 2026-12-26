<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent-logo" width="520"/>
</div>

<div align="center">
<a href="https://arxiv.org/abs/2612.18627"><img src="https://img.shields.io/badge/arXiv-Lento%201.0-b31b1b?logo=arxiv" alt="Lento 1.0 论文"></a>
<a href="https://arxiv.org/abs/2607.08448"><img src="https://img.shields.io/badge/arXiv-Harness%20VLA-b31b1b?logo=arxiv" alt="Harness VLA 论文"></a>
<a href="https://huggingface.co/RLinf"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<a href="https://rpent.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Documentation-Purple?color=8A2BE2&logo=readthedocs" alt="英文文档"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/中文文档-red?logo=readthedocs" alt="中文文档"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html"><img src="https://img.shields.io/badge/排行榜-00ADEF?logo=readthedocs&logoColor=white" alt="排行榜"></a>
<br>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/微信交流群-green?logo=wechat" alt="微信交流群"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/slack.jpg?raw=true"><img src="https://badgen.net/badge/icon/Slack%20%E9%A2%91%E9%81%93?icon=slack&amp;label&amp;color=4A154B&amp;labelColor=4A154B" alt="Slack 频道"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/discord.jpg?raw=true"><img src="https://img.shields.io/badge/Discord%20社区-5865F2?logo=discord&logoColor=white" alt="Discord 社区"></a>
</div>

<div align="center">

[![English](https://img.shields.io/badge/lang-English-blue.svg)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-red.svg)](README.zh-CN.md)

</div>

<h1 align="center">
  <sub>RPent: 面向物理世界的智能体基础设施</sub>
</h1>

**RPent (Recursive Physical Agent)** 是一个用于构建具身智能体的开放框架，使智能体能够通过与物理世界的递归交互持续演化。RPent 并不预设单一基础模型，而是提供一个递归智能体框架，将感知、推理、记忆、执行与自我演化等异构智能统一到一个物理智能体中。通过持续交互、反思与适应，RPent 使物理智能体能够获得新的能力，并超越其初始设计不断演进。我们将 RPent 构建于**服务化**、**标准化**和**可组合**的设计原则之上，确保框架具备高度的可扩展性。

<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_framework.png" alt="RPent framework"/>
</div>

## 排行榜

RPent 在桌面长程操作、家庭厨房、双臂协同与真机评测上均较独立冻结 VLA/WAM 模型取得显著提升。完整模型排名、RoboDojo 仿真成绩（四个能力维度等权平均 **74.44%**；46 个 ARX X5 任务变体共 1,236/1,700 回合成功）、评测协议及耗时/Token 开销请访问 **[交互式排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)**。

<a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-light.svg">
    <img alt="RPent 评测表现" src="https://raw.githubusercontent.com/RLinf/RPent/main/docs/_static/leaderboard/readme-leaderboard-light.svg">
  </picture>
</a>

## 最新动态

- [2026/12] 🔥 RPent 支持在 Robbyant R2 双臂人形机器人真机上通过 3 路 RGB-D FoundationPose 6D 跟踪与 96 状态 DP 动作编译完成三阶魔方闭环还原。详见 [Robbyant R2 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/r2.html)。
- [2026/12] 🔥 升级 `--policy-mode code`，改为在内置 [`pydantic-monty`](https://github.com/pydantic/monty) 沙箱（无需手动配置）中运行独立 Python 代码单元，并在单元正常结束时保存跨单元的 JSON `memo` 状态。文档：[Code as Policy 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/code_as_policy.html)。
- [2026/12] 🎉 发布我们的首个开源 System 2 具身大脑 **Lento 1.0**，基于 RPent 构建，结合极简完备智能体-机器人接口（Min ARI）与 [RUAInfer](https://github.com/RLinf/RUAInfer) 推理引擎。仅用仿真轨迹微调，Lento 1.0 将 Base Qwen 在 8 个仿真基准（10 个分集、3 组随机种子）上的平均得分从 **7.04%** 提升至 **52.44%**（AIME 2026 保持 **93.96%**），并零样本迁移至 Franka、ARX X5 与 YAM 真机（单臂 Franka 四类套件平均成功率 **82.5%**、33/40，稳态端到端单步延迟 **0.89 s**，不含网络传输，较 GPT-6 Astra 提速 **12.5×**）。资源：[Lento 1.0 文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/resources/lento.html) · [项目主页](https://lento-1.github.io/) · [模型权重](https://huggingface.co/RLinf/Lento-1.0) · [`dev/rpent-lento`](https://github.com/RLinf/RPent/tree/dev/rpent-lento)。
- [2026/12] 🔥 为 `--policy-mode code` 新增 `--context-strategy reconstructed_history`（支持 `api` 与 `codex`），每轮按结构化执行历史重建提示词以应对长程任务。文档：[重建历史上下文策略](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/code_as_policy.html#code-as-policy-stateless)。
- [2026/12] 🔥 API 规划器（`--planner api`）新增分级上下文压缩：上下文占用达到窗口上限 80% 时，先截断过长消息、去除重复文件读取并清理早期工具输出，仍高于 80% 时再总结前文。文档：[API 规划器](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-api)。
- [2026/12] 🔥 数据飞轮新增 VLM 训练样本导出（`rpent-flywheel --vlm`）。用导出轨迹微调 Qwen3.8-27B 后，RoboTwin 50 个任务-种子组合的成功率从 **16%**（8/50）提升至 **30%**（15/50），未见组合从 **7.5%**（3/40）提升至 **17.5%**（7/40）。文档：[数据飞轮指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flywheel.html)。
- [2026/12] 🔥 新增沙箱化 Python Code as Policy 执行（`--policy-mode code`）与无动作模型直控模式（`--no-am`），规划器可在单轮内根据实时工具返回动态分支与循环；搭配 DeepSeek V4.1 Flash (1017) 的 API 规划器在 LIBERO-PRO 上达到 **83.50%（668/800）** 成功率（该成绩测自旧版持久化进程运行时，含 NumPy 与完整标准库；`pydantic-monty` 沙箱运行时下的同口径评测尚未发布）。文档：[Code as Policy 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/code_as_policy.html)。
- [2026/12] 🔥 统一 RoboTwin 2.0、LIBERO / LIBERO-PRO 与 RoboCasa365 的共享规划器提示词工作流。在每基准 20 cell（共 60 cell，API 规划器 + DeepSeek V4.1 Flash）评测中，任务成功率保持稳定（38/60 vs. 37/60），提示词总长度压缩 **82.5%**，成功回合平均耗时降低 **18.5%**。文档：[机器人提示词开发指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_robot.html#add-robot-prompts)。
- [2026/12] 🔥 [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)新增 RoboDojo 双臂仿真成绩：Codex 搭配 GPT-6.2 Astra 在 46 个 ARX X5 任务变体上取得 **74.44%** 总体成功率（四个能力维度等权平均，1,700 个回合中成功 1,236 次）。文档：[RoboDojo 复现指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#robodojo-experiment-reproduction)。

<details>
<summary><b>更多动态</b></summary>

- [2026/11] 🎉 新增按组件隔离的环境安装与诊断工具 `./rpent-install.sh`（`rpent-install`），替代原有的 `pyproject.toml` extras。文档：[安装与迁移指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/get_started/installation.html)。
- [2026/11] 🔥 RPent 支持 MetaWorld 任务，提供 RGB-D 观测和笛卡尔运动工具，无需 VLA 模型权重。文档：[MetaWorld](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/metaworld.html)。
- [2026/11] 🔥 优化 API 规划器提示词对齐；搭配 DeepSeek V4.1 Flash (1017) 在 RoboTwin C2R 上取得 **65.6%（164/250）** 成功率。见[排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)。
- [2026/11] 🔥 RPent 支持通过 Harbor 运行 Embodied First Exam（EFE）任务，可使用 Skills 或任务原生动作。文档：[EFE](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/efe.html)。
- [2026/11] 🔥 新增[具身 RGB-D 工具包](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/rgbd.html)，可从相机观测中读取三维坐标、分割物体并测量指定部位尺寸。
- [2026/11] 🔥 RPent 支持通过 `--mcp-config` 接入外部 Streamable HTTP MCP 服务，在所有在线规划器中调用第三方工具。文档：[外部 MCP 工具](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/mcp.html)。
- [2026/11] 🔥 新增轨迹数据飞轮：采集并清洗成功轨迹用于 VLA 监督微调后，RoboTwin 任务成功率从 **48%** 升至 **72%**（**+24 个百分点**）。文档：[数据飞轮指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flywheel.html)。
- [2026/10] 🔥 新增可选的 APXInf VLA endpoint 接入。文档：[高级部署](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/advanced_deployment.html#apxinf-vla-service-optional)。
- [2026/09] 🔥 新增交互式 RPent 排行榜，覆盖 LIBERO、LIBERO-PRO、RoboCasa365 与 RoboTwin，提供模型对比及套件汇总。查看[排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)。
- [2026/09] 🔥 RPent 支持 Franka 单臂与双臂真机扩展。文档：[Franka](https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/franka.html) · [Dual Franka](https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/dual_franka.html)。
- [2026/08] 🔥 支持 RoboCasa，使用 RLDX-1 作为操作模型。文档：[RoboCasa 安装与 Target50](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html)。
- [2026/08] 🔥 新增非推理（non-reasoning）模式，平均执行时间降低约 40%。
- [2026/08] 🔥 支持 LIBERO 探索模式。文档：[LIBERO 探索模式](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html#libero-exploration)。
- [2026/08] 🔥 支持 RoboTwin，使用 LingBot-VLA 处理双臂操作任务。文档：[RoboTwin](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html)。
- [2026/07] 🎉 发布 RPent 首篇论文 [Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents](https://arxiv.org/abs/2607.08448)。

</details>

## 核心特性

- **统一的智能体-机器人底座（[架构设计](https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/architecture.html) · [Harness VLA](https://rpent.readthedocs.io/zh-cn/latest/rst_source/resources/harnessvla.html)）**：通过标准化服务契约连接各类 System 2 规划器（`api`、`claude_code`、`codex`、`gemini_cli`、`opencode` 及自研大脑）与 System 1 VLA/WAM 动作模型、[具身 RGB-D 感知工具](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/rgbd.html)、沙箱化 Python [Code as Policy](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/code_as_policy.html)（`--policy-mode code`，支持 `api`/`codex` 的 `reconstructed_history` 上下文重建）及外部 [MCP 服务](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/mcp.html)。
- **递归记忆蒸馏与数据飞轮（[记忆与探索](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/memory.html) · [数据飞轮](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flywheel.html)）**：在线探索将有效原语组合与失败恢复经验沉淀为可复用的任务记忆与全局记忆；`rpent-flywheel` 将高质轨迹清洗回流，与 [RLinf](https://github.com/RLinf/RLinf) 协同微调底层 VLA（RoboTwin **+24 个百分点**）和上层 VLM 大脑。
- **实时具身大脑与真机零样本闭环（[Lento 1.0](https://rpent.readthedocs.io/zh-cn/latest/rst_source/resources/lento.html) · [RUAInfer](https://github.com/RLinf/RUAInfer)）**：将极简完备接口（Min ARI）与 RUAInfer 云边预稳态异步重叠相结合，使仅用仿真轨迹微调的 **Lento 1.0** 零样本迁移至 **Franka**、**Dual-Franka**、**YAM** 与 **ARX X5** 真机；在单臂 Franka 上稳态端到端单步延迟降至 **0.89 s**（不含网络传输，较 GPT-6 Astra 提速 **12.5×**），并支持运动途中的实时动态抗干扰恢复。

<div align="center">
  <img src="https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/real_world_knowledge.jpg" alt="Franka、ARX X5 与 YAM 真机上的开放世界推理与跨构型部署"/>
  <p>
    <sub>Franka、ARX X5 与 YAM 跨构型真机部署——观看任务视频：<a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_demos/franka.html">双臂 Franka 演示</a> · <a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_demos/yam.html">YAM 演示</a> · <a href="https://lento-1.github.io/">Lento 1.0 动态干扰恢复与跨构型真机演示</a></sub>
  </p>
</div>

## 支持生态

<table width="100%" style="width: 100%; table-layout: auto; border-collapse: collapse;">
  <thead align="center" valign="bottom">
    <tr>
      <th width="25%" style="width: 25%; min-width: 150px;">智能体规划器</th>
      <th width="27%" style="width: 27%; min-width: 160px;">动作原语</th>
      <th width="24%" style="width: 24%; min-width: 150px;">仿真环境</th>
      <th width="24%" style="width: 24%; min-width: 150px;">真实世界</th>
    </tr>
  </thead>
  <tbody valign="top">
    <tr>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/resources/lento.html">Lento 1.0</a>（<code>dev/rpent-lento</code>）✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-api">API 规划器</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-claude-code">Claude Code</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-codex">Codex</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-gemini-cli">Gemini CLI</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-opencode">OpenCode</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flash.html">Flash Mode</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_planner.html">Custom Planner</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/code_as_policy.html">Code as Policy 模式</a>（<code>--policy-mode code</code>；<code>api</code>/<code>codex</code> 支持 <code>reconstructed_history</code>）✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><b>VLA</b>
            <ul style="margin-left: 0; padding-left: 16px;">
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html">π₀.₅ (OpenPI)</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html">RLDX-1</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html">LingBot-VLA</a> ✅</li>
            </ul>
          </li>
          <li><b>WAM</b>
            <ul style="margin-left: 0; padding-left: 16px;">
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#vpp2">VPP2</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#awomo05">Awomo05</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html#action-model-deployment">Fast-WAM</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html#action-model-deployment">Cosmos Policy / Cosmos3</a> ✅</li>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html#wam-protocol">UniWAM</a> ✅</li>
            </ul>
          </li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html">LIBERO / LIBERO-PRO</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html">RoboCasa365</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html">RoboTwin 2.0</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html">RoboDojo</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robolab.html">RoboLab</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/metaworld.html">MetaWorld</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/efe.html">EFE</a> ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/franka.html">单臂 Franka</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/dual_franka.html">双臂 Franka</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/yam.html">YAM</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/r2.html">Robbyant R2</a> ✅</li>
          <li><a href="https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-zh/rst_source/real_world_robots/arx5.rst">ARX X5</a>（<code>dev/rpent-lento</code>）✅</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

## 快速开始

**1. 安装组件隔离的 RPent 环境（以 LIBERO-PRO 为例）。**

```bash
git clone https://github.com/RLinf/RPent rpent && cd rpent
uv tool install ./cli      # 安装零依赖的 rpent-cli 启动器（或：pip install ./cli）
rpent install --robot libero --venv .venv-libero
source .venv-libero/bin/activate
```

> 💡 国内网络可在 `rpent install` 后加 `--use-mirror`；未安装 `rpent-cli` 时可直接运行 `bash requirements/install.sh --robot libero --venv .venv-libero`。

其他仿真与真机环境同样按独立虚拟环境安装，全部组件列表与环境诊断见[安装指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/get_started/installation.html)。

**2. 下载 LIBERO-PRO 仿真资产。**

```bash
liberopro-download-assets --skip-existing
```

> 💡 访问 Hugging Face 较慢时，可走镜像加速：`HF_ENDPOINT=https://hf-mirror.com liberopro-download-assets --skip-existing`。

**3. 配置密钥与模型权重，运行单任务。**

```bash
export ANTHROPIC_API_KEY=sk-xxx

# VLA 权重：https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --exclude optimizer.pt \
  --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
export PI05_CHECKPOINT_PATH=$PWD/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT

# SAM 3.0 权重：https://modelscope.cn/models/facebook/sam3
uv pip install -U modelscope
modelscope download --model facebook/sam3 sam3.pt --local_dir ./checkpoints/sam3
export SAM3_CHECKPOINT_PATH=$PWD/checkpoints/sam3/sam3.pt

# 使用 Claude Code 运行 libero_object_swap（task 2，seed 0）：
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --env-cuda-device 0 --am-cuda-device 0 --sam3-cuda-device 0 \
  --planner claude_code --model claude-opus-4-8
```

`api`、`codex`、`gemini_cli`、`opencode` 的接入见[规划器配置](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html)，探索与记忆评测见 [LIBERO 探索模式](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html#libero-exploration)。

### 终端交互模式

使用 `claude_code`、`codex`、`gemini_cli` 或 `opencode` 时，追加 `--tui`（`-t`）进入终端交互（可在 `you>` 提示符处编辑或提交预设任务、排队追加指令，或用 `/interrupt [消息]` 实时打断重规划，需要真实终端 TTY；`api` 规划器提供原生命令行交互）：

```bash
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model claude-opus-4-8 --tui
```

### 实时 Dashboard

追加 `--dashboard` 启动本地 Web 监控面板，实时查看智能体推理轨迹、相机画面与动作时间线（服务就绪后用 `/rpent-task <suite> <task> <seed>` 启动任务，`--dashboard-language zh-cn` 切换中文界面）：

```bash
rpent --robot libero --dashboard --dashboard-language zh-cn \
  --planner claude_code --model claude-opus-4-8
```

完整命令行参数见[命令行参考](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/cli.html)，更多教程请查阅 [RPent 中文文档](https://rpent.readthedocs.io/zh-cn/latest/)。

## 社区采用

我们很高兴看到 RPent 已被领先企业和科研机构采用，用户与合作伙伴包括 NVIDIA、华为、腾讯、老板电器、Z-Trans AI（Zetta 项目）、清华大学、北京大学和新加坡国立大学等。

✨ 如果你的组织正在使用 RPent 开展具身智能研究或机器人应用开发，欢迎联系我们或提交 PR 将你的组织加入列表。

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/RLinf/misc@beb75d9289a0dee012004c26436f8fb1c688f310/rpent/adoption/adoption.png" alt="RPent 社区：上方为含 Z-Trans AI（Zetta 项目）和老板电器在内的 10 家企业，下方为 22 所高校和 8 家科研机构"/>
</div>

## 参与贡献

欢迎社区贡献。开发环境配置、必需检查、测试规范与集成检查清单请参见 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)。感谢每一位贡献者对项目的支持。

<a href="https://github.com/RLinf/RPent/graphs/contributors"><img src="https://stg.contrib.rocks/image?repo=RLinf/RPent&max=240&columns=18" alt="RPent 贡献者"/></a>

## 引用与致谢

如果 **RPent** 或 **Harness VLA** 对你的研究有帮助，欢迎引用我们的论文：

```bibtex
@article{zhang2026harnessvla,
  title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
  author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and Liu, Zhihao and Zhu, Chunyang and Qiu, Jiaxing and Yan, Yuchen and Liu, Jiyuan and Tang, Wenhao and Fang, Zhengru and Nie, Yi and Wei, Changxu and Wang, Yu and Ding, Wenbo and Yu, Chao},
  journal={arXiv preprint arXiv:2607.08448},
  year={2026},
  url={https://arxiv.org/abs/2607.08448}
}
```

如果在研究中使用了 **Lento 1.0** 或**极简完备智能体-机器人接口（Min ARI）**，也欢迎引用我们的论文：

```bibtex
@article{zhang2026lento,
  title={Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces},
  author={Zhang, Yixian and Nie, Yi and Li, Zuojun and Zhang, Huanming and Wei, Jing and Hu, Zhipeng and Li, Wenbo and Zhou, Jiakai and Cheng, Ke and Fu, Xu and Chen, Zhijun and Zhu, Chunyang and Xu, Xin and Rao, Jiaji and Luo, Xi and Ke, Lei and Tang, Wenhao and Gu, Qiuyi and Chen, Xu and Ao, Rui and Li, Kangyu and Huang, Minhang and Chen, Chao and Miao, Yuzhuo and Zhang, Jialin and Wu, Baodong and Zhang, Quanlu and Li, Boxun and Ding, Wenbo and Wang, Yu and Gao, Feng and Yu, Chao},
  journal={arXiv preprint arXiv:2612.18627},
  year={2026},
  url={https://arxiv.org/abs/2612.18627}
}
```

RPent 构建于 [RLinf](https://github.com/RLinf/RLinf) 的仿真器、动作模型与后训练基础设施以及 RUAInfer 的实时推理栈之上，并受益于更广泛开源社区的智能体 SDK 与机器人工具链——包括 pydantic-ai、Claude Agent SDK、OpenAI Codex SDK、LIBERO、RoboCasa、RoboTwin、robosuite、MuJoCo 与 OpenPI。如果不慎遗漏了你的项目或贡献，请提交 issue 或 pull request，以便我们补充致谢。
