Harness VLA
===========

*Steering Frozen VLAs into Reliable Manipulation Primitives via
Memory-Guided Agents*

**资源：** `论文 <https://arxiv.org/abs/2607.08448>`_ | `项目主页 <https://harnessvla.github.io/>`_ | `代码 <https://github.com/RLinf/RPent>`_

概述
----

当前的视觉—语言—动作（Vision-Language-Action，VLA）模型在标准机器人基准上表现出色，但当任务指令、目标绑定或空间布局发生变化时，性能可能明显下降。π\ :sub:`RLinf` 在标准 LIBERO 上的成功率为 95.3%，面对 LIBERO-PRO 扰动时则降至 50.0%。许多失败并不是因为 VLA 不会抓取或放置，而是因为它在错误的目标、不合适的状态或长时序任务的错误阶段，执行了局部上看似合理的动作。

Harness VLA 将问题的重点从“如何训练更大的 VLA”转向“应该如何组织和调用已有的 VLA”。它把冻结的 VLA 封装为可重试的接触密集型 Action Primitive，并由 Agentic Planner 将其与一组规模较小且固定的 Analytic Primitives 组合。Planner 负责重新理解当前任务、为 VLA 创造合适的局部接管条件、检查实际执行结果，并在失败后重新组织后续操作；整个过程中，VLA 权重始终保持冻结。

Harness VLA 是 RPent 的首篇论文。在部署阶段不更新 VLA、也不扩展 Action Primitive library 的条件下，它使用 Opus-4.7 在 LIBERO-PRO 上取得 **82.4%**\ （GPT-6 Astra 为 **92.63%**），使用 GPT-5.5 在 RoboCasa365 上取得 **57.2%**\ （GPT-6 Astra 为 **59.20%**），使用 Opus-4.7 在 RoboTwin C2R 上取得 **58.4%** 的成功率。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/scheme.png
   :alt: Harness VLA 框架概览
   :align: center
   :width: 100%

   Harness VLA 框架概览。成绩与模型配置见下方“实验结果”。

框架
----

Harness VLA 将 Agentic Planner、Action Primitives 与两类记忆组织在同一框架中：

* **Agentic Planner。** 编程智能体结合任务描述和当前 RGB-D 观测，重新绑定目标物体与目标区域，检查执行反馈，并选择、组合或重试可用的 Action Primitives。
* **Action Primitives。** RPent 将不同类型的机器人能力封装为可由 Planner 调用的 Action Primitives。Harness VLA 主要组合以下两类：

  * **Analytic Primitives。** 固定的 Analytic Primitives 负责预置位、空间搬运、姿态调整、夹爪控制、导航和释放等非接触操作，与 VLA 负责的接触密集型操作形成明确分工。
  * **VLA Primitive。** Harness VLA 将冻结的 VLA 转化为可由 Agentic Planner 灵活调用的 Action Primitive，负责不规则物体抓取、受约束放置、按钮按压，以及抽屉和门等铰接机构交互中的接触密集型操作。每次执行后，Agentic Planner 会结合最新的 RGB-D 观测检查结果，并在必要时调整机器人状态，发起更有针对性的尝试。
* **Memory。** Task-Specific Memory 将经过验证的执行策略沉淀为可参数化的 Action Primitive 组合，使 Agentic Planner 能够结合当前观测重新绑定目标与空间参数；Global Memory 则提炼可跨任务复用的成功经验、失败模式和恢复策略，为后续规划提供指导。

在探索阶段，Agentic Planner 从一个 seed 任务实例出发，探索 Analytic Primitives 与 VLA 的合理分工，并将有效的执行策略和恢复经验沉淀到 Task-Specific Memory 与 Global Memory 中。部署时，Agentic Planner 将这些记忆与实时观测结合，动态重新绑定目标与空间参数，使经过验证的策略能够适应目标绑定和空间布局的变化。

实验结果
--------

Harness VLA 的评估覆盖标准和扰动后的桌面操作、家庭厨房长时序任务，以及 RoboTwin C2R 双臂操作。代表性论文结果如下；当前模型对比与更新的复现结果见 :doc:`排行榜 <../leaderboard/performance>`。

.. list-table:: Harness VLA 代表性实验结果
   :header-rows: 1
   :widths: 24 34 42

   * - 基准
     - 评估设置
     - 报告的成功率
   * - LIBERO
     - 标准任务套件
     - Harness VLA / Opus-4.7：**96.0%**；π\ :sub:`RLinf`：95.3%
   * - LIBERO-PRO
     - 扰动后的桌面操作
     - Harness VLA / GPT-6 Astra：**92.63%**；Opus-4.7：**82.4%**；π\ :sub:`RLinf`：50.0%
   * - RoboCasa365
     - 家庭厨房操作
     - Harness VLA / GPT-6 Astra：**59.20%**；GPT-5.5：**57.2%**；RLDX-1：30.0%
   * - RoboTwin C2R
     - 双臂操作（Clean to Random）
     - Harness VLA / Opus-4.7：**58.4%**；LingBot-VLA：50.4%

Harness VLA / Opus-4.7 在标准 LIBERO 上取得 96.0% 的成功率，与 π\ :sub:`RLinf` 的 95.3% 相当；在 LIBERO-PRO 上达到 82.4%（GPT-6 Astra 为 **92.63%**），超过 π\ :sub:`RLinf` 的 50.0%。Cap-X 和 RATS 仅报告六项评测，其有效分项成绩在排行榜的完整结果表中单独列出。在 RoboCasa365 上，Harness VLA 将任务加权总体成功率从 RLDX-1 的 30.0% 提升至 GPT-5.5 的 57.2% 和 GPT-6 Astra 的 **59.20%**。在 RoboTwin C2R 上，Harness VLA / Opus-4.7 达到 58.4%，超过 LingBot-VLA 的 50.4%。这些提升来自三种相互配合的机制：Planner 完成语义重新定位，在重新预置位后对 VLA 做稀疏且有针对性的重试，以及使用 Analytic Primitives 隔离非接触执行。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/robodojo_leaderboard.png
   :alt: RPent-HarnessVLA 平均得分 76.85，平均成功率 71.81%
   :align: center
   :width: 100%

   RPent-HarnessVLA / GPT-6.2 Astra 在 `RoboDojo Agent 赛道 <https://robodojo-benchmark.com/leaderboard/>`_\ 的评测结果。

真机实验
--------

在双臂 Franka 真机平台上，系统复用同一个冻结 π\ :sub:`0.5` 桌面清理策略：直接运行冻结 VLA 在三项在线适应任务中均仅重复原有的“抓取—交接—放入金属篮”流程（均为 0/3），而在线 Harness VLA 完成了将碗重定向放入盒子（**3/3**）、绿盘先于蓝盘的按序放置（**2/3**）、按脏污标记视觉分拣（**2/3**）以及漏抓检测重试。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/dual_franka_online.png
   :alt: 双臂 Franka 在线适应实验结果
   :align: center
   :width: 100%

   双臂 Franka 在线适应结果（首行为直接运行冻结 VLA 的原有流程）。

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/dual_franka_flash.png
   :alt: 双臂 Franka Flash Mode 组合执行结果
   :align: center
   :width: 100%

   双臂 Franka 在 :doc:`Flash Mode <../guides/flash>` 下无需在线规划，重放任务卡完成倾倒钢珠与持盘擦拭收纳。

快速开始
--------

以下链接给出各环境已有文档中的代码入口。安装配置和运行命令见对应教程；历史复现应保留当时配套的代码与数据。

* **LIBERO：** :doc:`教程 <../simulators/libero>` — `reproduce/libero <https://github.com/RLinf/RPent/tree/reproduce/libero>`_
* **RoboCasa：** :doc:`教程 <../simulators/robocasa>` — ``main`` 上的 task-specific + global memory 评测流程
* **RoboTwin：** :doc:`教程 <../simulators/robotwin>` — `reproduce/robotwin <https://github.com/RLinf/RPent/tree/reproduce/robotwin>`_

HF ``reproduce/memory`` 分支保留历史目录布局。上面的 LIBERO、RoboTwin 分支各自保留原有资源加载代码；这些链接不代表已经针对该 HF 归档重新完成运行验证。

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
