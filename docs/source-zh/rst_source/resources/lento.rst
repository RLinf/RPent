Lento 1.0
=========

**相关资源：** `项目主页 <https://lento-1.github.io/>`__ | 论文（即将发布） | `代码（RPent） <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__ | `代码（RUAInfer） <https://github.com/RLinf/RUAInfer>`__

概述
----

面向多构型、未见场景与开放指令的通用机器人操作，依赖固定动作空间的专有视觉-语言-动作（VLA）模型仍难以胜任。将前沿视觉-语言模型（VLM）与无约束代码生成及外部工具结合，虽能拓宽语义泛化边界，但长思维链（CoT）解码与云端 API 往返引入了数秒级延迟，使闭环策略难以在持续动态扰动下保持快速响应。

直接替换为轻量级开源权重 VLM（如 Qwen）并无法消除这一瓶颈：在缺少面向物理控制接口约束的情况下，小体量模型难以把通用视觉-语言先验稳定转化为精准的三维运动与执行校验。系统性的接口分析揭示了接口复杂度上的倒 U 型权衡——过简的原语集迫使策略从底层坐标拼装技能，而臃肿的工具集则会分散学习容量。策略性能在 **极简完备智能体-机器人接口（Min ARI）** 处达到峰值，将控制能力收束为语义-空间定位、三维相对运动以及闭环校验与自我纠错三项核心。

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

- **云端推理加速**：通过共享观测缓冲区与可替换动态尾部的 KV-cache 前缀复用机制减少重复预填充，并将视觉定位工具与策略模型同机池化调度；同时复用策略权重的观测器（Observer）通过无历史前后帧对比实时监测执行过程，一旦发现物体滑落或外部动态干扰即触发运动中途截断，交由策略即时重规划。
- **云边异步重叠**：以预稳态执行重叠取代保守的动作后等待，在机械臂完全静止前提前触发观测回传、视觉特征编码与下一步动作推理。

.. figure:: ../../../_static/lento/async_serving.png
   :alt: RUAInfer 双层加速与云边预稳态异步重叠架构图
   :align: center
   :width: 100%

   RUAInfer 双层加速架构，结合云端 KV-cache 前缀复用、权重共享校验与云边预稳态执行重叠实现实时闭环控制。

实验结果
--------

Lento 1.0 的仿真评测涵盖 8 个基准共 10 个分集（4 个分布内已见分集与 6 个零样本未见分集，每项运行 3 组随机种子），在统一评测框架下对比零样本 ``Base Qwen`` 与无约束 ``GPT-6 Astra``。“最佳历史开源 RUA”汇总了 PEAR、CaPtain、RoMA、MotorMind 与 Guava 在各单项上已发表的最高成绩；表中 ``/`` 表示原方法不支持该构型或无法计算对应均值，``--`` 表示未报告该项结果。

.. list-table:: 8 个仿真基准（10 个评测分集，3 组随机种子）综合性能对比
   :header-rows: 1

   * - 基准套件
     - 划分
     - 构型与评测指标
     - 最佳历史开源 RUA
     - Base Qwen
     - GPT-6 Astra
     - Lento 1.0
   * - LIBERO
     - 已见
     - 单臂桌面操作（成功率 %）
     - 74.4 (PEAR)
     - 5.38
     - 80.00
     - **84.87**
   * - RoboTwin
     - 已见
     - 双臂桌面操作（成功率 %）
     - 22.6 (CaPtain)
     - 1.33
     - 54.00
     - **64.00**
   * - RoboCasa-Seen
     - 已见
     - 轮式移动厨房（成功率 %）
     - /
     - 0.00
     - **55.88**
     - 39.21
   * - RoboPainter-Seen
     - 已见
     - 三维笔刷轨迹（平均 IoU）
     - /
     - 0.00
     - 25.25
     - **39.50**
   * - LIBERO-Pro
     - 未见
     - 单臂扰动泛化（成功率 %）
     - 68.6 (CaPtain)
     - 6.41
     - **84.00**
     - 76.67
   * - RoboCasa-Unseen
     - 未见
     - 轮式移动分布外（成功率 %）
     - /
     - 0.00
     - 4.17
     - **8.33**
   * - RoboPainter-Unseen
     - 未见
     - 草书与油画笔刷（平均 IoU）
     - /
     - 0.00
     - 20.94
     - **31.82**
   * - VLABench
     - 未见
     - 四相机单臂操作（成功率 %）
     - --
     - 14.00
     - **79.80**
     - 65.50
   * - RoboLab
     - 未见
     - DROID 单臂操作（成功率 %）
     - 39.3 (RoMA)
     - 10.56
     - **63.89**
     - 55.50
   * - RoboColiseum
     - 未见
     - 双臂人形操作（综合得分）
     - /
     - 32.75
     - **76.10**
     - 59.00
   * - **已见平均**
     - **已见（4 项）**
     - **分布内测试分集（统一 %）**
     - **/**
     - **1.68**
     - **53.78**
     - **56.90**
   * - **未见平均**
     - **未见（6 项）**
     - **零样本分布外分集（统一 %）**
     - **/**
     - **10.62**
     - **54.82**
     - **49.47**
   * - **总平均**
     - **全部（10 项）**
     - **全部评测分集（统一 %）**
     - **/**
     - **7.04**
     - **54.40**
     - **52.44**

Lento 1.0 将 ``Base Qwen`` 的 10 项总平均成绩从 **7.04%** 提升至 **52.44%**，整体逼近无约束 ``GPT-6 Astra``\ （54.40%）。在 4 个已见分集上，Lento 1.0 的平均表现达到 **56.90%**，超过 ``GPT-6 Astra``\ （53.78%），并在所有可比基准上超过此前依赖思维链或强化学习的开源 RUA。在 6 个零样本未见分集上，已有开源 RUA 大多受限于单臂桌面场景，而 Lento 1.0 无需针对目标平台微调即可直接迁移至多视角单臂（``VLABench``、``RoboLab``）、未见书画笔刷风格（``RoboPainter-Unseen``）与双臂人形（``RoboColiseum``）等异构环境；同时在通用推理基准 ``AIME 2026`` 上保持 **93.96%** 的准确率，保留了基座模型的开放世界知识。

推理效率方面，结合无思维链的紧凑代码输出与 RUAInfer 多模型协同加速，Lento 1.0 在 ``1×B300`` 上的仿真端到端单步交互中位延迟降至 **0.57 s**\ （较 ``GPT-6 Astra`` 的 10.25 s 提速 **18.1×**，较同尺寸长思维链模型 ``PEAR-27B`` 的 3.26 s 提速 **5.7×**），在 ``8×H100`` 上亦达到 **0.93 s** 的亚秒级响应。

.. figure:: ../../../_static/lento/latency_speedup.png
   :alt: 不同推理栈下的 VLM 策略解码耗时与仿真端到端单步交互延迟对比
   :align: center
   :width: 100%

   不同推理栈下的 VLM 策略解码耗时与仿真端到端单步交互延迟对比。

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

在单臂 Franka 四类桌面套件上，仅用仿真轨迹微调的 Lento 1.0 零样本取得 **82.5%** 的平均成功率（多物体操作 **10/10**），远超 ``Base Qwen``\ （30.0%）。借助 RUAInfer 的预稳态云边异步重叠，机械臂停止后的观测等待耗时由 **1,380 ms** 压缩至 **97 ms**，使稳态端到端单步延迟降至 **0.89 s**\ （较 ``GPT-6 Astra`` 提速 **12.5×**），单轮任务平均总耗时缩短至 **70.8 s**\ （提速 **2.3×**）。

在目标位置实时变化的动态干扰场景中，数秒级的规划延迟会导致机械臂按过期轨迹抓空，而 RUAInfer 的亚秒级闭环与观测器（Observer）运动中途截断机制可在干扰发生时即时中止旧动作并基于最新观测重规划。在单臂 Franka 真机动态人为干扰测试中——操作员在机械臂接近或搬运途中多次挪动玉米与目标餐盘（见下图末行）——Lento 1.0 取得 **8/10** 的恢复成功率，含云边网络传输的单步中位响应延迟为 **1.74 s**；在物体持续漂移、推理期间物理环境实时推进的 ``LIBERO-Dynamic`` 动态基准上，相同机制亦取得 **49.2%** 的总成功率，超过 ``GPT-6 Astra``\ （41.3%）与 ``PEAR-27B``\ （36.7%）。

.. figure:: ../../../_static/lento/real_zero_shot.jpg
   :alt: Franka 在多物体杂乱桌面、光照扰动、印花桌布与动态人为干扰下的零样本真机测试
   :align: center
   :width: 100%

   Franka 单臂零样本真机测试：覆盖多物体杂乱桌面拾放、光照扰动、纹理桌布泛化与动态人为干扰恢复。

除桌面拾放与动态抗干扰外，同一仿真训练权重还可零样本完成白板绘画、解方程、四宫数独与手势条件交互等开放世界常识任务，并直接迁移至 **ARX X5** 与 **YAM** 等未见双臂真机平台（见下图）。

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
