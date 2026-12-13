Lento 1.0
=========

**相关资源：** `项目主页 <https://lento-1.github.io/>`__ | 论文（即将发布） | `代码（RPent） <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__ | `代码（RUAInfer） <https://github.com/RLinf/RUAInfer>`__

概述
----

面向多构型、未见场景与开放指令的通用机器人操作，依赖固定动作空间的专有视觉-语言-动作（VLA）模型仍难以胜任。将前沿视觉-语言模型（VLM）与无约束代码生成及外部工具结合，虽能拓宽语义泛化边界，但长思维链（CoT）解码与云端 API 往返引入了数秒级延迟，使闭环策略难以在持续动态扰动下保持快速响应。

直接替换为轻量级开源权重 VLM 并无法消除这一瓶颈：在缺少面向物理控制接口约束的情况下，小体量模型难以把通用视觉-语言先验稳定转化为精准的三维运动与执行校验。系统性的接口分析揭示了接口复杂度上的倒 U 型权衡——过简的原语集迫使策略从底层坐标拼装技能，而臃肿的工具集则会分散学习容量。策略性能在 **极简完备智能体-机器人接口（Min ARI）** 处达到峰值，将控制能力收束为语义-空间定位、三维相对运动以及闭环校验与自我纠错三项核心。

基于 RPent 构建的 **Lento 1.0** 将能力对齐的轨迹训练与 Min ARI 深度结合，使基座模型 ``Base Qwen`` 在 8 个仿真基准（10 个评测分集）上的平均得分由 **7.04%** 提升至 **52.44%**，整体接近 ``GPT-6 Astra`` 的 54.40%，并超越已有开源具身智能体（RUA）。依托 **RUAInfer** 实时推理引擎，Lento 1.0 无需测试期思维链即可直接输出代码动作，将真机端到端单步延迟压低至 **0.89 s**\ （较 ``GPT-6 Astra`` 提速超过 **10×**），同时在 ``AIME 2026`` 上保持 **93.96%** 的通用推理水准。

.. figure:: ../../../_static/lento/overview.png
   :alt: Lento 1.0 在通用能力保持、跨构型仿真基准、推理速度与真机部署方面的整体概览
   :align: center
   :width: 100%

   Lento 1.0 在开放世界通用能力保持、跨构型仿真基准评测、推理加速与物理机器人部署（Franka、ARX X5 与 YAM）上的整体概览。

框架
----

极简完备智能体-机器人接口
~~~~~~~~~~~~~~~~~~~~~~~~~~

**Lento 1.0** 用极简完备的 Python 控制接口 **Min ARI** 取代堆叠的启发式工具集，以三项核心能力统一单臂、双臂与移动操作控制：

- **语义-空间定位**：通过 ``ground`` 按需检索目标物体的坐标与边界框提示，并利用空间记忆在多步交互中维持参考系一致。
- **三维相对运动**：以 ``move_pose``、 ``move_delta``、 ``set_gripper`` 与 ``finish`` 参数化面向目标及逐帧递增的末端位姿控制，并平滑扩展至双臂并发原语（``arm``、 ``parallel``）以及移动底盘/躯干原语（``navigate_to``、 ``move_base``、 ``move_torso``）。
- **闭环校验与自我纠错**：策略不再一次性开环下发整段轨迹，而是在每次交互后核验最新观测，识别停滞或位姿偏移并即时改写后续代码动作。

在训练侧，Lento 1.0 采用融合物理空间查询（MolmoPoint）、归一化相对运动目标与闭环恢复过程的轨迹数据集，冻结视觉编码器并通过 LoRA 微调，使模型直接输出无思维链冗余的紧凑代码动作。

.. figure:: ../../../_static/lento/minimal_ari.png
   :alt: 极简完备智能体-机器人接口（Min ARI）原语设计与能力对齐示意
   :align: center
   :width: 100%

   极简完备智能体-机器人接口（Min ARI），以语义-空间定位、三维相对运动和闭环校验统一单臂、双臂与移动构型控制。

实时推理与云边协同执行
~~~~~~~~~~~~~~~~~~~~~~

为在高频物理交互中维持低延迟闭环响应，**Lento 1.0** 与 **RUAInfer** 推理框架在以下两层紧密协同：

- **云端推理加速**：通过共享观测缓冲区与可替换动态尾部的 KV-cache 前缀复用机制减少重复预填充，搭配权重共享的无历史成对状态对比观测器及运动中途截断机制，并将视觉定位工具池化后与异步模型推断协同调度。
- **云边异步重叠**：以预稳态执行重叠取代保守的动作后等待，在机械臂完全静止前提前触发观测采集、视觉定位与下一步动作推理。

.. figure:: ../../../_static/lento/async_serving.png
   :alt: RUAInfer 双层加速与云边预稳态异步重叠架构图
   :align: center
   :width: 100%

   RUAInfer 双层加速架构，结合云端 KV-cache 前缀复用、权重共享校验与云边预稳态执行重叠实现实时闭环控制。

实验结果
--------

下表汇总了 8 个仿真基准（共 10 个评测分集，每项 3 组随机种子）的综合实验结果，覆盖分布内已见构型与零样本未见构型。

.. list-table:: 8 个仿真基准（10 个评测分集，3 组随机种子）综合性能对比
   :header-rows: 1

   * - 基准套件
     - 构型与评测指标
     - 最佳历史开源 RUA
     - Base Qwen
     - GPT-6 Astra
     - Lento 1.0
   * - LIBERO
     - 单臂桌面操作（成功率 %）
     - 74.4 (PEAR)
     - 5.38
     - 80.00
     - **84.87**
   * - RoboTwin
     - 双臂桌面操作（成功率 %）
     - 22.6 (CaPtain)
     - 1.33
     - 54.00
     - **64.00**
   * - RoboCasa-Seen
     - 轮式移动厨房（成功率 %）
     - /
     - 0.00
     - **55.88**
     - 39.21
   * - RoboPainter-Seen
     - 三维笔刷轨迹（平均 IoU）
     - /
     - 0.00
     - 25.25
     - **39.50**
   * - LIBERO-Pro
     - 单臂扰动泛化（成功率 %）
     - 68.6 (CaPtain)
     - 6.41
     - **84.00**
     - 76.67
   * - RoboCasa-Unseen
     - 轮式移动分布外（成功率 %）
     - /
     - 0.00
     - 4.17
     - **8.33**
   * - RoboPainter-Unseen
     - 草书与油画笔刷（平均 IoU）
     - /
     - 0.00
     - 20.94
     - **31.82**
   * - VLABench
     - 四相机单臂操作（成功率 %）
     - --
     - 14.00
     - **79.80**
     - 65.50
   * - RoboLab
     - DROID 单臂操作（成功率 %）
     - 39.3 (RoMA)
     - 10.56
     - **63.89**
     - 55.50
   * - RoboColiseum
     - 双臂人形操作（综合得分）
     - /
     - 32.75
     - **76.10**
     - 59.00
   * - **已见平均（Seen Average）**
     - **4 个分布内分集（统一 %）**
     - **/**
     - **1.68**
     - **53.78**
     - **56.90**
   * - **未见平均（Unseen Average）**
     - **6 个零样本分布外分集（统一 %）**
     - **/**
     - **10.62**
     - **54.82**
     - **49.47**
   * - **总平均（Average）**
     - **全部 10 个评测分集（统一 %）**
     - **/**
     - **7.04**
     - **54.40**
     - **52.44**

.. note::

   ``最佳历史开源 RUA`` 取自 PEAR、CaPtain、RoMA、MotorMind 与 Guava 在各单项上已发表的最高成绩；``/`` 表示原方法不支持该构型或无法计算对应均值；``--`` 表示未报告该基准评测结果。

在全部 10 个评测分集上，Lento 1.0 将 ``Base Qwen`` 的总平均表现由 **7.04%** 提升至 **52.44%**，在已见分布内分集上的平均成绩达 **56.90%**，超越包括 ``GPT-6 Astra``\ （53.78%）在内的所有对比模型，并在全部可比基准上刷新已有开源 RUA 最好水平（``LIBERO`` 达 **84.87%**、``RoboTwin`` 达 **64.00%**、``LIBERO-Pro`` 达 **76.67%**、``RoboLab`` 达 **55.50%**）。在 ``VLABench``、``RoboLab`` 与 ``RoboColiseum`` 等零样本未见构型上，模型亦保持稳定的跨构型迁移表现。

配合 RUAInfer 部署后，Lento 1.0 在 ``1×B300`` 上的仿真单步交互中位延迟降至 **0.57 s**\ （较 ``GPT-6 Astra`` 的 10.25 s 提速 **18.1×**，较 ``PEAR-27B`` 的 3.26 s 提速 **5.7×**），在 ``8×H100`` 上同样实现 **0.93 s** 的低延迟交互。在动态干扰测试 ``LIBERO-Dynamic`` 中，低延迟闭环控制带来 **49.2%** 的总成功率，超过 ``GPT-6 Astra`` 的 41.3% 与 ``PEAR-27B`` 的 36.7%，同时通用推理能力不受损（``AIME 2026`` 得分 **93.96%**）。

.. figure:: ../../../_static/lento/latency_speedup.png
   :alt: RUAInfer 推理延迟加速比与动态干扰任务性能对比
   :align: center
   :width: 100%

   RUAInfer 不同部署配置与基线模型的推理延迟对比，以及动态扰动场景下的闭环成功率表现。

真机实验
--------

在单臂 Franka 物理机械臂上，我们对 4 组真机测试套件（每组 10 次试验）系统评测了 ``Base Qwen``、**Lento 1.0** 与 ``GPT-6 Astra``。

.. list-table:: 单臂 Franka 真机四类任务套件评测（每套 10 次试验）
   :header-rows: 1

   * - 模型
     - 多物体操作
     - 光照扰动
     - 桌布扰动
     - 指令遵循
     - 平均成功率 (%)
     - 端到端延迟 (s)
     - 单轮耗时 (s)
   * - Base Qwen
     - 7/10
     - 2/10
     - 2/10
     - 1/10
     - 30.0
     - 2.53
     - 83.4
   * - **Lento 1.0**
     - **10/10**
     - 7/10
     - 8/10
     - 8/10
     - 82.5
     - **0.89**
     - **70.8**
   * - GPT-6 Astra
     - **10/10**
     - **10/10**
     - **10/10**
     - **9/10**
     - **97.5**
     - 11.10
     - 165.9

在单臂 Franka 真机任务中，Lento 1.0 取得 **82.5%** 的平均成功率——多物体任务实现 **10/10** 全胜，并在光照扰动（7/10）、桌布更换（8/10）与指令遵循（8/10）测试中保持稳定，远高于 ``Base Qwen`` 的 30.0%。通过 RUAInfer 的预稳态云边异步重叠，动作后等待耗时由 **1,380 ms** 压缩至 **97 ms**，稳态端到端单步延迟低至 **0.89 s**\ （较 ``GPT-6 Astra`` 的 11.10 s 提速 **12.5×**），单轮任务总耗时降至 **70.8 s**\ （较 ``GPT-6 Astra`` 的 165.9 s 提速 **2.3×**）。

除单臂 Franka 平台外，Lento 1.0 还可零样本泛化至 **ARX X5** 与 **YAM** 等异构双臂真机，在未见构型下保持语义-空间定位、闭环重抓恢复与开放世界常识推理能力。

.. figure:: ../../../_static/lento/real_zero_shot.jpg
   :alt: Franka 在多物体杂乱桌面、光照扰动、印花桌布与人工干扰下的零样本真机测试
   :align: center
   :width: 100%

   Franka 单臂零样本真机测试：覆盖多物体杂乱桌面拾放、光照扰动、纹理桌布泛化与动态人工干扰恢复。

.. figure:: ../../../_static/lento/real_world_knowledge.jpg
   :alt: 跨 Franka、ARX X5 与 YAM 真机平台的开放世界推理与跨构型操作展示
   :align: center
   :width: 100%

   跨 Franka、ARX X5 与 YAM 真机平台的开放世界常识推理、手势条件操作与跨构型物理部署实测。

快速开始
--------

- **RPent 代码分支**：`RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__
- **核心运行模块**：`code_policy <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/code_policy>`__ | `stateless <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/stateless>`__ | `inference <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/inference>`__
- **仿真与真机入口**：`LIBERO Lento <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/libero/lento>`__ | `Franka <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/franka>`__ | `ARX X5 <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/arx5>`__ （`ARX X5 配置说明 <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-zh/rst_source/real_world_robots/arx5.rst>`__） | `YAM <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/yam>`__
- **实时推理引擎**：`RUAInfer <https://github.com/RLinf/RUAInfer>`__
