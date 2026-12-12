Harness VLA
===========

*Steering Frozen VLAs into Reliable Manipulation Primitives via
Memory-Guided Agents*

**资源：**\ `论文 <https://arxiv.org/abs/2607.08448>`_ | `项目主页 <https://harnessvla.github.io/>`_ | `代码 <https://github.com/RLinf/RPent>`_

概述
----

Harness VLA 是 RPent 的首篇论文，通过记忆引导的 Agentic Planner 将冻结的视觉—语言—动作（VLA）模型封装为可重试的接触原语。π\ :sub:`RLinf` 在标准 LIBERO 上取得 95.3% 成功率，在 LIBERO-PRO 扰动评测下则降至 50.0%；这类失败多半源于选错目标、所处状态不利或长程阶段误判，即使局部动作看似合理。

Harness VLA 不再训练更大的 VLA，而是由 Agentic Planner 编排冻结的 VLA 与一组固定的 Analytic Primitives：规划器负责重新理解任务、调整出适合 VLA 接管的局部状态、检查物理执行效果，并在失败后调整流程。

在保持 VLA 权重与原语库不变的前提下，Harness VLA 在 LIBERO-PRO 上取得 **82.4%** 成功率（Opus-4.7；GPT-6 Astra 达 **92.63%**），在 RoboCasa365 上取得 **57.2%**\ （GPT-5.5；GPT-6 Astra 达 **59.20%**），在 RoboTwin C2R 上取得 **58.4%**\ （Opus-4.7），并已迁至双臂 Franka 真机实现在线自适应与 :doc:`Flash Mode <../guides/flash>` 部署。

.. figure:: ../../../_static/harnessvla/scheme.png
   :alt: Harness VLA 系统总览、基准对比与双臂 Franka 真机适应效果
   :align: center
   :width: 100%

   系统总览：记忆引导的 Agentic Planner 组合编排冻结 VLA 接触技能与 Analytic Primitives；底部对比双臂 Franka 真机上全量 VLA 放篮与 Harness VLA 的目标重定向、视觉分拣、抓取恢复和按序放置。

框架
----

Harness VLA 协同三个组件：

* **Agentic Planner。**\ 编程智能体结合任务指令与当前 RGB-D 观测重新绑定目标物体和区域，检查物理执行结果，并选择、串联或重试原语。
* **Action Primitives。**\ 规划器可调用两类封装后的机器人原语：

  * **Analytic Primitives。**\ 固定集合的非接触原语，负责预置位、空间搬运、姿态调整、夹爪控制、移动导航和释放。
  * **VLA Primitive。**\ 将冻结的 VLA 封装为按需调用的接触密集型原语，负责不规则物体抓取、受约束放置、按钮按压以及操作抽屉和柜门等铰接结构；若执行未达预期，规划器依据 RGB-D 观测调整机械臂状态后再重试。
* **Memory。**\ Task-Specific Memory 将有效轨迹提炼为可参数化的原语组合；Global Memory 跨任务沉淀成功模式、失败模式与恢复策略。

探索阶段中，Agentic Planner 从单个基准 seed 任务实例出发，确定 Analytic Primitives 与 VLA 之间的分工，并将有效策略与恢复经验写入两类记忆。部署阶段中，规划器结合记忆与实时观测动态重绑定目标和空间参数，适应指令变更与布局变化。

若任务子目标顺序固定，系统还可将有效轨迹编译为锚定物体的任务卡，供 :doc:`Flash Mode <../guides/flash>` 直接回放。部署时，VLM 在 RGB-D 视图中定位目标锚点以更新相对路点，无需在线规划器即可按序执行原语序列。

实验结果
--------

评测覆盖标准桌面、扰动桌面、家庭厨房长程任务与双臂迁移（C2R）四类基准。下表汇总论文中 Opus-4.7、GPT-5.5 与 GPT-6 Astra 的代表性成绩；持续更新的仓库复现与更多模型对比见 :doc:`排行榜 <../leaderboard/performance>`。

.. list-table:: Harness VLA 不同规划器仿真实验结果汇总
   :header-rows: 1
   :widths: 15 29 17 13 13 13

   * - 基准
     - 评测协议
     - 冻结 VLA 基线
     - Opus-4.7
     - GPT-5.5
     - GPT-6 Astra (low)
   * - LIBERO
     - 4 个标准套件（400 回合，40 任务 × 10 seed）
     - π\ :sub:`RLinf`\ ：95.3%
     - **96.0%**\ （384/400）
     - —
     - —
   * - LIBERO-PRO
     - 8 个 Task/Swap 扰动套件（800 回合，80 任务 × 10 seed）
     - π\ :sub:`RLinf`\ ：50.0%
     - 82.4%
     - 72.1%
     - **92.63%**\ （741/800）
   * - RoboCasa365
     - Target50 分组（250 回合，50 任务 × 5 个留出 seed）
     - RLDX-1：30.0%
     - 48.8%
     - 57.2%
     - **59.20%**\ （148/250）
   * - RoboTwin C2R
     - Clean-to-Randomized 双臂迁移（250 回合，50 任务 × 5 seed）
     - LingBot-VLA：50.4%
     - **58.4%**
     - 58.0%
     - —

在标准 LIBERO 上，搭配 Opus-4.7 的 Harness VLA 取得 96.0% 总体成功率（Object 达 100.0%，LIBERO-10 达 93.0%），与冻结 π\ :sub:`RLinf` 策略（95.3%）持平。在 LIBERO-PRO 上，Opus-4.7 取得 82.4%（RATS 与 Cap-X 分别仅达 43.8% 和 18.2%，且二者仅评测 6 个非 LIBERO-10 套件）。使用 Codex 搭配 low 推理强度的 GPT-6 Astra 后，LIBERO-PRO 总体成功率提升至 **92.63%**\ （741/800）：Spatial-T 100.0%、Spatial-S 98.0%、Object-T 100.0%、Object-S 99.0%、Goal-T 88.0%、Goal-S 99.0%、LIBERO-10-T（Long-T）85.0%、LIBERO-10-S（Long-S）72.0%。相比之下，若不接入 VLA 与 Analytic Primitives，仅让 GPT-6 Astra 在 low 推理强度下直接输出末端位姿增量与夹爪指令，它在 Long-T 和 Long-S 上分别只有 38% 和 28%。

在 RoboCasa365 上（s0 保留用于探索，5 个留出评测 seed s1–s5 共计 90 个 Atomic-Seen、80 个 Composite-Seen 与 80 个 Composite-Unseen 回合），GPT-5.5 将总体成功率从 RLDX-1 的 30.0% 提升至 57.2%（Atomic-Seen 92.2%，Composite-Seen 61.3%，Composite-Unseen 13.8%）。GPT-6 Astra（low 推理强度）达到 **59.20%**\ （148/250），其中 Composite-Unseen 达到 **42.50%**\ （Atomic-Seen 87.78%，Composite-Seen 43.75%），比同框架下不接入 VLA 的 GPT-6 Astra 智能体高出 29.20 个百分点（后者总体 30.00%：Atomic-Seen 51.11%，Composite-Seen 18.75%，Composite-Unseen 17.50%）。仓库自有的 340 单元 Target50 评测协议见 :doc:`排行榜 <../leaderboard/performance>`。在 RoboTwin C2R 上，Harness VLA 从单个 ``demo_clean`` seed 提炼 Task-Specific Memory，无需在随机化场景重新探索，即可直接迁移至每项任务的 5 个 ``demo_randomized`` seed。

消融与机制分析拆解了各模块的贡献：

* **记忆消融。**\ 在 LIBERO-PRO Long 上使用 GPT-5.6 规划器时，无记忆为 44.5%，仅用 Task-Specific Memory 升至 56.5%，仅用 Global Memory 为 55.0%，同时启用两类记忆达到 62.5%（Task 68.0%，Swap 57.0%）。
* **规划器重预置位与重试。**\ 在 58 个 LIBERO-PRO 片段中，VLA 原本在规划器调整机械臂或夹爪位姿后才成功抓取；若跳过位姿调整直接重复前一次 VLA 调用，抓取成功率会从 100%（58/58）降至 69.0%（40/58）。
* **Flash Mode 回放。**\ 在 LIBERO-PRO 上直接回放编译好的任务卡（在同组 10 seed 批次中选取最佳任务卡，且缺失任务卡的两项任务按 0/10 计），成功率为 **72.63%**\ （581/800），来源回合的平均工具耗时为 56.17 s，介于无推理 Codex（62.50%）与高推理 Codex（78.50%）之间。详见 :doc:`Flash Mode 指南 <../guides/flash>`。

真机实验
--------

Harness VLA 已在两套双臂 Franka 平台上验证（部署说明见 :doc:`双臂 Franka <../real_world_robots/dual_franka>`，演示视频见 :doc:`双臂 Franka 演示 <../real_world_demos/franka>`）。底座和腕部相机提供策略观测，标定后的 RealSense D455 提供真实尺度三维定位；冻结的 π\ :sub:`0.5` 桌面清理策略原本只在固定“抓取—交接—放置”流程上训练，运行时由 Codex（GPT-5.5）负责编排（下文与不接入 Harness VLA、端到端运行的独立全量 VLA 对比）。

在 3 项在线适应任务（每项每种方法各 3 次测试）的对照试验中，独立全量 VLA 在 9 次测试里均重复原有放篮动作并全部失败（每项 0/3）；使用同一套冻结接触技能，在线 Harness VLA 共成功 7/9 次：

.. list-table:: 双臂 Franka 在线适应重复试验结果（每项每种方法各 3 次）
   :header-rows: 1
   :widths: 20 50 15 15

   * - 任务
     - 超出原训练流程的任务要求
     - Harness VLA
     - 全量 VLA
   * - 目标重定向
     - 将两个碗改放入纸箱
     - **3/3**
     - 0/3
   * - 按序放置
     - 按先绿盘、后蓝盘的顺序转移盘子
     - **2/3**
     - 0/3
   * - 视觉分拣
     - 根据可见脏污标记将脏碗放入金属篮、干净碗放入纸箱
     - **2/3**
     - 0/3

.. figure:: ../../../_static/harnessvla/dual_franka_online.png
   :alt: 双臂 Franka 上全量 VLA 放篮与在线 Harness VLA 适应能力对比
   :align: center
   :width: 100%

   从固定流程到在线适应。每行自左向右展开：全量 VLA 仅重复“抓取—交接—放篮”；在线 Harness VLA 可将碗具重定向放入纸箱、先转移绿盘再转移蓝盘、依据脏污标记视觉分拣，并在漏抓后重新检测、再次抓取。

在另一套双臂 Franka 平台上，:doc:`Flash Mode <../guides/flash>` 无需在线规划即可执行编译后的任务卡，将同一批冻结接触技能组合为新的双臂流程：将钢珠倒入接料碗，以及拿起海绵擦拭手持盘子后把盘子放回收纳盒。

.. figure:: ../../../_static/harnessvla/dual_franka_flash.png
   :alt: 双臂 Franka 上全量 VLA 放箱与 Flash Mode 任务卡组合对比
   :align: center
   :width: 100%

   从固定流程到 Flash 任务组合。首行：全量 VLA 重复“抓取容器—交接—放箱”；中行与末行：Flash Mode 无需在线规划即可执行任务卡，双臂协同倒钢珠并取海绵擦拭盘子后收纳。

快速开始
--------

安装配置与运行命令见各环境教程；复现历史实验时需匹配当时配套的代码与数据版本：

* **LIBERO：**\ :doc:`教程 <../simulators/libero>` — `reproduce/libero <https://github.com/RLinf/RPent/tree/reproduce/libero>`_
* **RoboCasa：**\ :doc:`教程 <../simulators/robocasa>` — ``main`` 上的 Task-Specific + Global Memory 评测流程
* **RoboTwin：**\ :doc:`教程 <../simulators/robotwin>` — `reproduce/robotwin <https://github.com/RLinf/RPent/tree/reproduce/robotwin>`_

``reproduce/libero`` 与 ``reproduce/robotwin`` 分支仍保留各自原有的资源加载代码，未针对 Hugging Face 上归档的 ``reproduce/memory`` 分支重新验证。

引用
----

.. code-block:: bibtex

   @article{zhang2026harnessvla,
     title={Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents},
     author={Zhang, Yixian and Zhang, Huanming and Gao, Feng and Li, Xiao and
             Liu, Zhihao and Zhu, Chunyang and Qiu, Jiaxing and Yan, Yuchen and
             Liu, Jiyuan and Tang, Wenhao and Fang, Zhengru and Nie, Yi and
             Wei, Changxu and Wang, Yu and Ding, Wenbo and Yu, Chao},
     journal={arXiv preprint arXiv:2607.08448},
     year={2026},
     url={https://arxiv.org/abs/2607.08448}
   }
