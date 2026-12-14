<div align="center">
  <img src="https://github.com/RLinf/misc/raw/main/pic/rpent_logo.png" alt="RPent-logo" width="520"/>
</div>

<div align="center">
<a href="https://arxiv.org/abs/2607.08448"><img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv" alt="arXiv 论文"></a>
<a href="https://huggingface.co/RLinf"><img src="https://img.shields.io/badge/HuggingFace-yellow?logo=huggingface&logoColor=white" alt="Hugging Face"></a>
<a href="https://rpent.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Documentation-Purple?color=8A2BE2&logo=readthedocs" alt="英文文档"></a>
<a href="https://rpent.readthedocs.io/zh-cn/latest/"><img src="https://img.shields.io/badge/中文文档-red?logo=readthedocs" alt="中文文档"></a>
<a href="https://github.com/RLinf/misc/blob/main/pic/wechat.jpg?raw=true"><img src="https://img.shields.io/badge/微信-green?logo=wechat" alt="微信"></a>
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
  <img src="https://github.com/RLinf/misc/raw/main/pic/rpent_framework.png" alt="RPent framework"/>
</div>

## 排行榜

对比 RPent 与参考方法在 LIBERO、LIBERO-PRO、RoboCasa365 Target50 和 RoboTwin C2R 上的成功率。排行榜同时展示 RPent 的 RoboDojo 仿真成绩。排名以图中所列方法和评测范围为准。套件成绩和模型配置见 [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)。

Codex / GPT-6 Astra / low / reasoning 已完成全部八套 LIBERO-PRO，**Overall 92.63%（741/800）**。详见 [套件汇总与 memory 批次说明](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html#libero-pro-astra-memory)，其中 Long 与 Spatial/Object/Goal 分别使用各自冻结的 memory 批次。

[![RPent 排行榜](https://rpent.readthedocs.io/zh-cn/latest/_static/leaderboard/leaderboard-zh-light.svg)](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)


## 适用用户

RPent 面向以下四类用户：

- **具身智能研究者**：希望在具身任务与基准上取得更高成功率，尤其是长程操作任务。RPent 基于记忆引导的智能体组合方案，能够显著提升任务成功率，超越单纯依赖冻结 VLA 的效果。
- **在线学习 / 强化学习研究者**：致力于研究可自我演化的具身智能体。RPent 提供的递归交互、反思与记忆蒸馏闭环，可作为在物理世界中开展持续学习与强化学习研究的现成基础。
- **机器人应用开发者**：希望将具身方案部署到真实机器人硬件上。RPent 的服务化、标准化架构以及可定制的智能体控制逻辑，能够提升真实场景下的任务成功率，并缩短从原型到生产部署的周期。
- **具身智能体的最终用户**：即上一类开发者所服务的用户。只需安装 RPent 及相应的真实机器人扩展，即可开箱即用地运行预定义任务，无需具备机器学习专业知识。

## 最新动态

- [2026/12] 🔥 发布我们的首个开源 System 2 具身大脑 **Lento 1.0**，基于 RPent 构建，结合极简完备智能体-机器人接口（Min ARI）与 [RUAInfer](https://github.com/RLinf/RUAInfer) 推理引擎。仅用仿真轨迹微调，Lento 1.0 将 Base Qwen 在 8 个仿真基准（10 个分集、3 组随机种子）上的平均得分从 **7.04%** 提升至 **52.44%**，同时在 AIME 2026 上保持 **93.96%**。该模型可零样本迁移至 Franka、ARX X5 与 YAM 真机，在 4 个单臂 Franka 套件上取得 **82.5%（33/40）** 平均成功率，稳态端到端单步延迟降至 **0.89 s**（较 GPT-6 Astra 提速 **12.5×**）。详见 [Lento 1.0 文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/resources/lento.html)、[项目主页](https://lento-1.github.io/)与 [`dev/rpent-lento` 代码分支](https://github.com/RLinf/RPent/tree/dev/rpent-lento)。
- [2026/12] 🔥 API 规划器（`--planner api`）新增分级上下文压缩：上下文占用达到窗口上限的 80% 时，先截断过长消息、去除重复文件读取并清理早期工具输出；若仍高于 80%，再总结前文。详见 [API 规划器指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-api)。
- [2026/12] 🔥 新增 PyRUA 模式（`--policy-mode code`）：规划器可用 Python 根据工具返回结果动态编排后续动作，也可在支持的机器人上用 `--no-am` 跳过动作模型直接控制；搭配 DeepSeek V4.1 Flash 的 API 规划器在 LIBERO-PRO 上达到 **83.50%（668/800）** 成功率。详见 [PyRUA 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/pyrua.html)。
- [2026/12] 🔥 统一 RoboTwin 2.0、LIBERO / LIBERO-PRO 与 RoboCasa365 的共享规划器提示词工作流。在每基准 20 cell（共 60 cell，API 规划器 + DeepSeek V4.1 Flash）评测中，任务成功率保持稳定（38/60 vs. 37/60），提示词总长度减少 **82.5%**，成功回合平均耗时降低 **18.5%**。详见[机器人提示词开发指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_robot.html#add-robot-prompts)。
- [2026/12] 🔥 数据飞轮新增 VLM 训练样本导出（`rpent-flywheel --vlm`）。用导出轨迹微调 Qwen3.8-27B 后，RoboTwin 50 个任务与 seed 组合的成功率从 16%（8/50）提升至 30%（15/50），其中 40 个未出现在训练中的组合从 7.5%（3/40）提升至 17.5%（7/40）。详见 [使用指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flywheel.html)。
- [2026/12] 🔥 [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html) 新增 RoboDojo 仿真成绩。Codex 搭配 GPT-6.2 Astra 在 46 个任务变体上取得 **74.44% 的总体成功率**（四个维度等权平均）。1,700 个评测回合中有 1,236 个成功。详见 [RoboDojo 复现指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#robodojo-experiment-reproduction)。
- [2026/11] 🔥 RPent 支持 MetaWorld 任务，提供 RGB-D 观测和笛卡尔运动工具，无需 VLA 模型权重。详见 [MetaWorld 使用指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/metaworld.html)。
- [2026/11] 🔥 新增按组件隔离的环境安装与诊断工具 `./rpent-install.sh`（`rpent-install`），替代原有的 `pyproject.toml` extras。详见 [安装与迁移指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/get_started/installation.html)。
- [2026/11] 🔥 修复 API 规划器性能较差的问题。搭配 DeepSeek V4.1 Flash，API 规划器在 RoboTwin C2R 上的成功率达到 **65.6%（164/250）**。详见 [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)。
- [2026/11] 🔥 RPent 支持通过 Harbor 运行 Embodied First Exam（EFE）任务，可使用 Skills 或任务原生动作。详见 [EFE 使用指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/efe.html)。
- [2026/11] 🔥 新增[具身 RGB-D 工具包](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/rgbd.html)，可从已记录的相机观测中读取三维坐标、分割物体并测量指定部位的尺寸。
- [2026/11] 🔥 RPent 支持通过 `--mcp-config` 接入外部 Streamable HTTP MCP 服务，在所有在线规划器中调用其工具。详见 [外部 MCP 工具指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/toolkits/mcp.html)。
- [2026/11] 🔥 新增数据飞轮。支持轨迹采集和数据清洗功能，用采集的成功轨迹对 VLA 进行监督微调后，RPent 在 RoboTwin 评测中的任务成功率从 48% 升至 72%，提高 **24 个百分点**。详见 [使用指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/flywheel.html)。
- [2026/10] 🔥 新增可选的 APXInf VLA endpoint 接入，参见 [部署指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/advanced_deployment.html#apxinf-vla-service-optional)。
- [2026/09] 🔥 新增交互式 RPent 排行榜，覆盖 LIBERO、LIBERO-PRO、RoboCasa365 与 RoboTwin，提供模型对比及套件汇总。查看 [排行榜](https://rpent.readthedocs.io/zh-cn/latest/rst_source/leaderboard/index.html)。
- [2026/09] 🔥 RPent 支持 Franka 单臂与双臂真机扩展。文档：[Franka](https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/franka.html) · [Dual Franka](https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/dual_franka.html)。
- [2026/08] 🔥 支持 RoboCasa，使用 RLDX-1 作为操作模型。参见 [RoboCasa 安装与 Target50 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html)。
- [2026/08] 🔥 新增非推理（non-reasoning）模式，平均执行时间降低约 40%。
- [2026/08] 🔥 支持 LIBERO 探索模式。文档：[LIBERO 探索模式](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html#libero-exploration)。
- [2026/08] 🔥 支持 RoboTwin，使用 LingBot-VLA 处理双臂操作任务。文档：[RoboTwin](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html)。
- [2026/07] 🔥 RPent 首篇论文 [Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents](https://arxiv.org/abs/2607.08448) 发布。

## 功能矩阵

<table width="100%" style="width: 100%; table-layout: auto; border-collapse: collapse;">
  <thead align="center" valign="bottom">
    <tr>
      <th style="min-width: 300px;">智能体规划器</th>
      <th style="min-width: 340px;">动作原语</th>
      <th style="min-width: 300px; text-align: left;">仿真环境</th>
      <th style="min-width: 260px;">真实世界</th>
    </tr>
  </thead>
  <tbody valign="top">
    <tr>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-claude-code">Claude Code</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-codex">Codex</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-gemini-cli">Gemini CLI</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html#planner-opencode">OpenCode</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_planner.html">Custom Planner</a> ✅</li>
          <li><b>策略模式</b>
            <ul>
              <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/pyrua.html">PyRUA 模式（<code>--policy-mode code</code>）</a>（可与上述规划器组合）✅</li>
            </ul>
          </li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><b>VLA</b></li>
          <ul>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html">Pi0.5</a> ✅</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html">RLDX-1</a> ✅</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html">LingBot-VLA</a> ✅</li>
          </ul>
          <li><b>WAM</b></li>
          <ul>
            <li>DreamZero</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#vpp2">VPP2</a>（RoboDojo）✅</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html#awomo05">Awomo05</a>（RoboDojo）✅</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html">Cosmos Policy</a>（LIBERO / LIBERO-Pro）</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html">Fast-WAM</a>（LIBERO / LIBERO-Pro / RoboTwin）</li>
            <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/development/add_action_model.html">UniWAM</a>（RoboTwin）</li>
          </ul>
        </ul>
      </td>
      <td style="text-align: left; padding-left: 8px;">
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html">LIBERO-PRO</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html">RoboCasa</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html">RoboTwin</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/metaworld.html">MetaWorld</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robodojo.html">RoboDojo</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robolab.html">RoboLab</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/efe.html">EFE</a> ✅</li>
        </ul>
      </td>
      <td>
        <ul style="margin-left: 0; padding-left: 16px;">
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/franka.html">Franka</a> ✅</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/dual_franka.html">Dual Franka</a> ✅</li>
          <li>SO-101（规划中）</li>
          <li><a href="https://rpent.readthedocs.io/zh-cn/latest/rst_source/real_world_robots/yam.html">YAM</a> ✅</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

## 快速开始

**1. 选择一个环境并安装 RPent。**

```bash
git clone https://github.com/RLinf/RPent rpent && cd rpent
# 默认推荐（LIBERO-PRO）：
./rpent-install.sh install robot-libero --venv .venv-libero
source .venv-libero/bin/activate

# 其他机器人用同样方式安装到各自环境（按需取消注释一条）：
# ./rpent-install.sh install robot-robocasa --venv .venv-robocasa
# ./rpent-install.sh install robot-robotwin --venv .venv-robotwin
# ./rpent-install.sh install robot-robolab --venv .venv-robolab-policy
# ./rpent-install.sh install robot-metaworld --venv .venv-metaworld
# ./rpent-install.sh install robot-franka --venv .venv-franka-real
```

`robot-libero` 是默认推荐。全部组件与诊断方法见 [安装文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/get_started/installation.html)，其他仿真平台可直接查看 [RoboLab 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robolab.html) 与 [RoboCasa 指南](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html)（含 [RPent-memory](https://huggingface.co/datasets/RLinf/RPent-memory/tree/main/robocasa) 与 Target50 说明）。

下面的示例继续使用 LIBERO-PRO。

**2. 下载 LIBERO-PRO 仿真资产。**

```bash
liberopro-download-assets --skip-existing
```

> 💡 访问 Hugging Face 较慢时，可走镜像加速：`HF_ENDPOINT=https://hf-mirror.com liberopro-download-assets --skip-existing`。

其他仿真环境见[安装文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/get_started/installation.html)。

**3. 配置密钥与 checkpoint，然后运行。**

```bash
# Anthropic 密钥；使用官方端点时无需 export base url。
export ANTHROPIC_API_KEY=sk-xxx

# VLA checkpoint —— 从以下地址下载：
# https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --exclude optimizer.pt \
  --local-dir ./checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT

export PI05_CHECKPOINT_PATH=$PWD/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT

# SAM 3.0 checkpoint —— 从以下地址下载：
# https://modelscope.cn/models/facebook/sam3
uv pip install -U modelscope

modelscope download --model facebook/sam3 sam3.pt \
  --local_dir ./checkpoints/sam3

export SAM3_CHECKPOINT_PATH=$PWD/checkpoints/sam3/sam3.pt

# 运行一个任务：libero_object_swap，task 2，seed 0，使用 Claude Code
# 和 Claude Opus 4.8。
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --env-cuda-device 0 --am-cuda-device 0 --sam3-cuda-device 0 \
  --planner claude_code --model claude-opus-4-8
```

其他规划器（`api`、`codex`、`gemini_cli`、`opencode`）与模型提供商的配置见[规划器文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/configure_planner.html)。
探索模式与本地 memory 评测详见 [LIBERO 文档](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html#libero-exploration)。

### 交互模式

使用 `claude_code`、`codex`、`gemini_cli` 或 `opencode` 时，加上 `--tui`（`-t`）即可在终端交互。内置任务会预填在 `you>` 提示符处，可编辑后提交，也可直接按 Enter。追加消息默认排队，等待当前轮次完成；使用 `/interrupt [消息]` 可中断当前轮次，附带的消息会优先于队列发送。`/help` 查看命令，`/quit` 或 Ctrl-D 结束会话。需要真实终端（TTY）。`api` planner 使用原生 CLI，先运行预设任务，再在每轮运行完成后接收输入，使用 `/exit` 退出。

```bash
rpent --robot libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model claude-opus-4-8 --tui
```

### 实时 Dashboard

加上 `--dashboard` 后，会启动本地 Dashboard，并在终端输出访问地址。Session 配置全部来自命令行，页面打开后直接进入实时监控；服务就绪后，通过 `/rpent-task <suite> <task> <seed>` 启动任务。页面会实时显示智能体的推理过程、相机画面和动作时间线，任务结束后可以继续提交下一任务。使用 `--dashboard-language zh-cn` 可切换到中文界面。

```bash
rpent --robot libero --dashboard --dashboard-language zh-cn \
  --planner claude_code --model claude-opus-4-8
```

完整的命令行参数列表见 [命令行参考](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/cli.html)。RoboCasa 与 RoboTwin 提供各自的任务参数，参见 [RoboCasa](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robocasa.html) 与 [RoboTwin](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/robotwin.html) 文档。

更详细的文档请参见 [RPent 中文文档](https://rpent.readthedocs.io/zh-cn/latest/)。

## 社区采用

我们很高兴看到 RPent 已被领先企业和科研机构采用，其用户与合作伙伴包括 NVIDIA、华为、腾讯、老板电器、Z-Trans AI（Zetta 项目）、清华大学、北京大学和新加坡国立大学等。

✨ 如果您觉得 RPent 对具身智能研究或机器人应用开发有所帮助，欢迎联系我们或提交 PR，将您的组织加入该列表。

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/RLinf/misc@beb75d9289a0dee012004c26436f8fb1c688f310/rpent/adoption/adoption.png" alt="RPent 社区：上方为含 Z-Trans AI（Zetta 项目） 和老板电器在内的 10 家企业，下方为 22 所高校和 8 家科研机构"/>
</div>

## 参与贡献

欢迎社区贡献。开发环境、必需检查、测试规范和集成检查清单请参见
[CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)。

## 引用与致谢

如果 **RPent** 或 **Harness VLA** 对你的工作有帮助，请引用：

```bibtex
@article{zhang2026harnessvla,
  title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
  author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and Liu, Zhihao and Zhu, Chunyang and Qiu, Jiaxing and Yan, Yuchen and Liu, Jiyuan and Tang, Wenhao and Fang, Zhengru and Nie, Yi and Wei, Changxu and Wang, Yu and Ding, Wenbo and Yu, Chao},
  journal={arXiv preprint arXiv:2607.08448},
  year={2026},
  url={https://arxiv.org/abs/2607.08448}
}
```

如果在研究中使用了 PyRUA 模式，请引用 PyRUA-Lean 论文 [《Fewer Tokens, Better Action》](https://arxiv.org/abs/2610.01939)。

```bibtex
@misc{si2026fewertokensbetteraction,
  title={{Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14\% Higher Success Rate but 65\% Fewer Tokens}},
  author={Ruiyang Si and Jianxin Bi and Shunyu Yang and Rui Ni and Wenbo Huang and
          Qiang Wang and Shulong Jiang and Yintianrun Zhang and Feixiang Ruan and
          Kewei Zhang and Duomin Wang and Xiuyu Li and Haiwen Feng and Zhen Dong and
          Daquan Zhou},
  year={2026},
  eprint={2610.01939},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.01939}
}
```

RPent 构建于 [RLinf](https://github.com/RLinf/RLinf) 的仿真器、VLA 模型与训练基础设施之上，也得益于更广泛开源社区的 agent SDK — [pydantic-ai](https://ai.pydantic.dev/)、[Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview) 与 OpenAI Codex SDK。感谢 LIBERO、RoboCasa、robosuite、MuJoCo、openpi 背后的团队。
