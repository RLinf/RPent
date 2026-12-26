SKIM
==========

`项目主页 <https://rpent-skim.github.io/>`__ | `论文 <https://arxiv.org/pdf/2612.39037v1>`__ | `方法演示 <https://rpent-skim.github.io/#method>`__ | `实验结果 <https://rpent-skim.github.io/#results>`__ | :doc:`使用指南 <../guides/skim>`

概述
----------

机器人整理桌面时，连续几帧画面可能几乎相同，但夹爪松开后物体落在了哪里，直接影响下一步决策。把所有历史都发给规划器，每轮都要重复处理相似的画面。把整段历史改写成摘要，又可能丢失判断抓取是否成功所需的细节。

**SKIM（Selective Key Information Management）** 在每次请求前，从历史图像、文本计划、动作反馈和经验中挑选与当前任务有关的记录。规划器仍能看到最新观测，也能回看关键时刻的原始图像。基础方法 SKIM-Zero 无需训练，轻量级强化学习策略还可以逐轮调整各类记录的保留阈值。两种方式都保持规划器权重不变。

论文报告的长程仿真结果如下。实验覆盖的配置与当前实现支持的配置有所不同，具体支持范围见 :doc:`使用指南 <../guides/skim>`。

与保留完整历史（Full History）相比，SKIM 的平均成功率提高了 **8.3 个百分点**，输入 token 减少了 **53.0%**，任务耗时缩短了 **24.4%**。

.. figure:: https://arxiv.org/html/2612.39037v1/fig1_1218.png
   :alt: SKIM 将选出的历史记录放在稳定前缀之后，右侧对比摆放物品任务的输入量和耗时。
   :align: center
   :width: 100%

   SKIM 总览。记录数量仅作示意，右图展示了 Dual-Franka 执行 Arrange Objects (Hard) 任务时的平均输入 token 数和平均耗时。

框架
----------

.. figure:: https://arxiv.org/html/2612.39037v1/fig3.png
   :alt: 四类历史记录分别按分数筛选，再与稳定前缀和当前观测组合。阈值可预设，也可由策略预测。
   :align: center
   :width: 100%

   SKIM 框架。每轮先按模态筛选历史，再将保留的记录放在稳定前缀之后。SKIM-Zero 使用预设阈值，SKIM-Adapt 由策略逐轮调整阈值。

SKIM 主要针对 HTTP 请求场景优化，同时支持 WebSocket 通信。通过在规划器与模型服务之间引入轻量级代理，SKIM 在每次请求前筛选并重新组织多模态上下文，减少冗余历史记录带来的输入 token 开销与数据传输开销，无需修改基础模型权重或机器人控制逻辑。

按模态独立筛选
~~~~~~~~~~~~~~

每个通道先保留受保护的记录，再将其余候选按分数从高到低排列，依次选取，直到累计分数达到候选总分的指定比例。假设四张候选图片的分数分别为 0.60、0.25、0.10 和 0.05，覆盖阈值为 0.8，前两张合计 0.85，已经满足要求。若候选分数全为零，则全部保留。

稳定前缀与当前观测
~~~~~~~~~~~~~~~~~~

RPent 提供提示词、工具定义和任务指令。固定阈值模式默认保留全部经验，SKIM 把能识别的完整经验读取结果放在初始提示之后，便于模型服务复用相同前缀。后续历史随任务进展更新。机器人适配器精简重复的状态字段，保留近期观测和故障证据。实际缓存命中率取决于请求内容和模型服务。

自适应阈值
~~~~~~~~~~~~

固定阈值适合首次运行。自适应模式下，策略根据当前各类记录的数量、上一轮的阈值和筛选统计，在每轮请求前重新选择覆盖比例。两种模式共用同一套评分和筛选规则。

实验结果
----------

所有实验均采用 HTTP 作为规划器与模型服务之间的通信协议。

在 LIBERO-10 上，我们比较了三种控制方式下的任务成功率、输入 token 数和耗时。每格左侧为 Full History，右侧为 SKIM-Zero。

.. list-table:: LIBERO-PRO / LIBERO-10
   :header-rows: 1

   * - 控制方式
     - 成功率
     - 输入 token（千）
     - 耗时（秒）
   * - Policy Orchestration
     - 61.67% → 73.33%
     - 819.57 → 370.14
     - 299.06 → 218.07
   * - Agent-as-Policy
     - 80% → 80%
     - 1,276.13 → 472.46
     - 252.34 → 178.16
   * - Code-as-Policy
     - 51.67% → 65%
     - 424.43 → 249.88
     - 271.01 → 225.51

在 Agent-as-Policy 下，两组成功率均为 80%，SKIM-Zero 减少了 62.98% 的输入 token。不同任务的收益有差异，例如在 RoboCasa365 Composite-seen 的 Code-as-Policy 实验中，成功率从 37.5% 降至 35%。

.. figure:: https://arxiv.org/html/2612.39037v1/context-management_v2.svg
   :alt: 完整历史、滑动窗口、智能体自摘要和 SKIM-Zero 在 LIBERO-PRO 上的成功率、输入 token 数和耗时。
   :align: center
   :width: 100%
   :class: bg-white

   在 Policy Orchestration 下，SKIM-Zero 在 16 组 LIBERO-PRO 配置中的成功率为 87.5%。图中比较了四种上下文管理方法，评测范围与上表的 LIBERO-10 不同。

真机实验
----------

在三种机器人的六组真机任务中，SKIM-Zero 将平均成功率从 **58.3%** 提高到 **71.7%**，输入 token 减少了 **73.0%**，耗时缩短了 **55.0%**。下表沿用 Full History → SKIM-Zero 的顺序。

.. list-table:: 真机任务
   :header-rows: 1

   * - 平台与任务
     - 成功率
     - 输入 token（百万）
     - 耗时（秒）
   * - YAM · 瓶子分类
     - 100% → 100%
     - 10.85 → 3.65
     - 1,523.17 → 796.06
   * - AGIBOT G2 · 整理桌面
     - 40% → 50%
     - 8.87 → 3.76
     - 3,242.32 → 1,371.83
   * - Dual-Franka · 清理工作区（简单）
     - 70% → 80%
     - 7.55 → 1.59
     - 1,336.86 → 624.63
   * - Dual-Franka · 清理工作区（困难）
     - 30% → 30%
     - 11.14 → 2.19
     - 1,906.00 → 848.67
   * - Dual-Franka · 摆放物品（简单）
     - 80% → 100%
     - 10.17 → 2.20
     - 1,667.50 → 662.00
   * - Dual-Franka · 摆放物品（困难）
     - 30% → 70%
     - 18.54 → 4.33
     - 3,101.33 → 1,370.43

.. figure:: https://arxiv.org/html/2612.39037v1/Real-Results-Combined.png
   :alt: Dual-Franka、AGIBOT G2 和 YAM 的六组真机任务中，完整历史与 SKIM-Zero 的成功率、输入 token 数和耗时对比。
   :align: center
   :width: 100%

   真机实验中完整历史与 SKIM-Zero 的表现对比。

快速开始
----------

按 :doc:`SKIM 使用指南 <../guides/skim>` 运行首个 LIBERO-PRO 任务，查看每轮保留的图像数量和筛选耗时。

引用
----------

.. code-block:: bibtex

   @misc{rao2026skim,
     title = {Selection, Not Compression: Adaptive Context Management for Embodied Agents in Long-Horizon Manipulation},
     author = {Rao, Jiaji and Liu, Shengbang and Zhang, Yixian and Shi, Xinyu and
               Ge, Chang and Yan, Yuyang and Chen, Yufan and Wan, Zhilong and
               Li, Wenbo and Tang, Wenhao and Zhao, Yang and Teng, Gongyue and
               Gao, Feng and Xiong, Ziyu and Ren, Guanghui and Yao, Maoqing and
               Wang, Yu and Ding, Wenbo and Yu, Chao},
     year = {2026},
     eprint = {2612.39037},
     archivePrefix = {arXiv},
     url = {https://arxiv.org/pdf/2612.39037v1}
   }
