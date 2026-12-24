.. _home:

欢迎使用 RPent
==================

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png
   :alt: RPent
   :class: rpent-hero-logo

RPent（Recursive Physical Agent）是一个开源框架，用于构建在与物理世界的递归交互中持续演进的具身智能体。

从这里开始
----------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: 快速开始
      :link: rst_source/get_started/quickstart
      :link-type: doc

      安装 RPent，运行一个 LIBERO-PRO 任务，查看执行结果。

   .. grid-item-card:: RPent 简介
      :link: rst_source/get_started/overview
      :link-type: doc

      了解规划、感知、动作和记忆如何协同完成任务。

   .. grid-item-card:: 使用记忆与探索模式
      :link: rst_source/guides/memory
      :link-type: doc

      使用已有任务经验，或通过探索积累本地记忆。

   .. grid-item-card:: 排行榜
      :link: rst_source/leaderboard/index
      :link-type: doc

      查看评测成绩、运行耗时和 Token 开销。

   .. grid-item-card:: 真实世界演示
      :link: rst_source/real_world_demos/franka
      :link-type: doc

      观看双臂 Franka 任务演示，并进入对应的部署文档。

   .. grid-item-card:: 扩展 RPent
      :link: rst_source/development/architecture
      :link-type: doc

      了解执行流程，添加机器人、动作原语或规划器。

按需组件安装见 :doc:`安装文档 <rst_source/get_started/installation>`，也可直接进入仿真环境（:doc:`LIBERO <rst_source/simulators/libero>`、:doc:`RoboCasa365 <rst_source/simulators/robocasa>`、:doc:`RoboTwin <rst_source/simulators/robotwin>`、:doc:`MetaWorld <rst_source/simulators/metaworld>`、:doc:`RoboDojo <rst_source/simulators/robodojo>`、:doc:`RoboLab <rst_source/simulators/robolab>`、:doc:`EFE <rst_source/simulators/efe>`）或真实机器人（:doc:`单臂 Franka <rst_source/real_world_robots/franka>`、:doc:`双臂 Franka <rst_source/real_world_robots/dual_franka>`、:doc:`YAM <rst_source/real_world_robots/yam>`、:doc:`Robbyant R2 <rst_source/real_world_robots/r2>`、:doc:`SO-101 <rst_source/real_world_robots/so101>`\ （计划中））。

为什么选择 RPent
----------------

.. list-table::
   :header-rows: 1

   * - 特点
     - 能力说明
   * - 不限定基础模型
     - 用同一套机器人工具包对接不同 :doc:`规划器 <rst_source/guides/configure_planner>`\ （API、Claude Code、Codex、Gemini CLI、OpenCode）或 :doc:`Flash Mode <rst_source/guides/flash>`。
   * - 统一具身闭环
     - 在 :doc:`仿真环境 <rst_source/simulators/index>` 与 :doc:`真实机器人 <rst_source/real_world_robots/index>` 上打通感知、推理、:doc:`动作原语 <rst_source/toolkits/overview>`、VLA 执行与任务记忆。
   * - 持续自我演进
     - 在执行中反思，通过 :doc:`探索模式 <rst_source/guides/memory>` 积累长期任务记忆，并用 :doc:`数据飞轮 <rst_source/guides/flywheel>` 将采集轨迹转化为更强的策略。

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 开始使用

   RPent 简介 <rst_source/get_started/overview>
   安装 <rst_source/get_started/installation>
   快速开始 <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 排行榜

   评测成绩 <rst_source/leaderboard/performance>
   耗时与 Token 开销 <rst_source/leaderboard/time-token-costs>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 真实世界演示

   双臂 Franka <rst_source/real_world_demos/franka>
   YAM <rst_source/real_world_demos/yam>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 使用指南

   使用记忆与探索模式 <rst_source/guides/memory>
   规划器配置 <rst_source/guides/configure_planner>
   命令行参考 <rst_source/guides/cli>
   交互使用 <rst_source/guides/dashboard>
   使用 Flash Mode <rst_source/guides/flash>
   Code as Policy 模式 <rst_source/guides/code_as_policy>
   采集轨迹与数据飞轮 <rst_source/guides/flywheel>
   远程服务与并行运行 <rst_source/guides/advanced_deployment>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 工具包

   动作原语与工具 <rst_source/toolkits/overview>
   具身 RGB-D 工具包 <rst_source/toolkits/rgbd>
   外部 MCP 工具 <rst_source/toolkits/mcp>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 仿真环境

   LIBERO <rst_source/simulators/libero>
   RoboCasa365 <rst_source/simulators/robocasa>
   RoboTwin <rst_source/simulators/robotwin>
   MetaWorld <rst_source/simulators/metaworld>
   RoboDojo <rst_source/simulators/robodojo>
   RoboLab <rst_source/simulators/robolab>
   Embodied First Exam <rst_source/simulators/efe>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 真实机器人

   单臂 Franka <rst_source/real_world_robots/franka>
   双臂 Franka <rst_source/real_world_robots/dual_franka>
   YAM <rst_source/real_world_robots/yam>
   Robbyant R2 <rst_source/real_world_robots/r2>
   SO-101 <rst_source/real_world_robots/so101>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 原理与开发

   系统架构与执行流程 <rst_source/development/architecture>
   核心接口 <rst_source/development/interfaces>
   记忆机制 <rst_source/development/memory>
   添加机器人或仿真环境 <rst_source/development/add_robot>
   添加动作原语 <rst_source/development/add_primitive>
   添加动作模型 <rst_source/development/add_action_model>
   添加规划器 <rst_source/development/add_planner>
   测试与 CI <rst_source/development/testing>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: 项目资源

   Harness VLA <rst_source/resources/harnessvla>
   Lento 1.0 <rst_source/resources/lento>
   贡献指南 <rst_source/resources/contributing>
   v0.1 发布说明 <rst_source/resources/release_v0.1>
