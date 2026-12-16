RPent 简介
============

RPent（Recursive Physical Agent）是一个开源框架，用于构建能够在与物理世界的递归交互中持续演进的具身智能体。RPent 不限定基础模型的选择，而是提供一套递归的智能体框架，将感知、推理、记忆、执行和自我演进等不同类型的智能能力整合到统一的物理智能体中。物理智能体在持续交互中不断反思和调整，从而获得新能力，逐步突破初始设计的能力边界。

Pent 这个名字源自五芒星（Pentagram），其五个顶点象征多模态智能融合为一个统一的具身智能体。中心的无穷符号（∞）代表感知、推理、执行和自我演进的递归循环，让智能持续向物理世界扩展。

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_framework.png
   :alt: RPent 规划、感知、记忆和执行架构
   :width: 100%

RPent 的三条核心设计原则是服务化、标准化和可组合（service-oriented, standardized, and composable）。各种能力以可复用服务的形式部署，通过统一接口连接，并灵活组合成不同的物理智能体。这些原则使 RPent 能够超越传统机器人控制框架，成为面向物理世界的智能体基础设施，让智能在部署后继续被构建、扩展和演进。

排行榜
------

对比 LIBERO、LIBERO-PRO、RoboCasa365 Target50 和 RoboTwin C2R 上的成功率。排行榜同时展示 RPent 的 RoboDojo 仿真成绩。排名仅限图中方法及评测范围。完整结果、模型配置和来源见 :doc:`../leaderboard/index`。

.. raw:: html

   <a href="../leaderboard/index.html">
     <img class="only-light" src="../../_static/leaderboard/leaderboard-zh-light.svg" alt="RPent 排行榜" width="100%">
     <img class="only-dark" src="../../_static/leaderboard/leaderboard-zh-dark.svg" alt="RPent 排行榜" width="100%">
   </a>

选择平台
------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 平台
     - 文档内容
   * - :doc:`LIBERO <../simulators/libero>`
     - Pi0.5、SAM3、LIBERO / LIBERO-PRO 运行与复现。
   * - :doc:`RoboCasa365 <../simulators/robocasa>`
     - RLDX-1、厨房任务和 Target50 复现。
   * - :doc:`RoboTwin <../simulators/robotwin>`
     - LingBot-VLA、双臂仿真任务和 C2R 复现。
   * - :doc:`MetaWorld <../simulators/metaworld>`
     - 用脚本化笛卡尔运动运行 RGB-D 桌面任务，无需 VLA 模型权重。
   * - :doc:`RoboDojo <../simulators/robodojo>`
     - Isaac Sim 双臂 ARX-X5 操作，支持 VPP2 与 Awomo05 策略。参见 :ref:`排行榜复现指南 <robodojo-experiment-reproduction>`。
   * - :doc:`RoboLab <../simulators/robolab>`
     - RLinf RoboLab Isaac Sim 仿真环境与策略部署。
   * - :doc:`EFE <../simulators/efe>`
     - 通过 Harbor 运行 Embodied First Exam（EFE）任务，支持 Skills 或原生动作。
   * - :doc:`单臂 Franka <../real_world_robots/franka>`
     - 硬件准备、标定、自检和运行。
   * - :doc:`双臂 Franka <../real_world_robots/dual_franka>`
     - 双节点部署、操作与人工参与的探索。
   * - :doc:`YAM <../real_world_robots/yam>`
     - 双臂双机部署、手动技能测试与任务运行。
   * - :doc:`SO-101 <../real_world_robots/so101>`
     - 规划中（暂未支持）。

在线规划器可选择 ``api``\ 、``claude_code``\ 、``codex``\ 、``codex-items``\ （实验性）、``gemini_cli`` 或 ``opencode``\ 。它们均可搭配 :doc:`Code as Policy 模式 <../guides/code_as_policy>`\ （``--policy-mode code``）以 Python 代码编排工具调用；长程任务中也可对 ``api``\ 、``codex`` 和实验性 ``codex-items`` 传入 ``--context-strategy history_first``\ （或自定义 :doc:`ContextStrategy <../development/custom_context_strategy>`\ ），每轮按结构化历史重建提示词。LIBERO 还提供用于执行已有计划的 :doc:`Flash Mode <../guides/flash>`\ 。模型服务配置见 :doc:`../guides/configure_planner`\ 。

从 :doc:`quickstart` 开始运行第一个任务。评测成绩和资源开销见 :doc:`../leaderboard/index`，研究背景见 :doc:`../resources/harnessvla`。
