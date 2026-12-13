Lento 1.0
=========

*基于 RPent 与 RUAInfer 构建的 27B 开源具身大脑，面向低延迟闭环机器人控制。*

**资源：**

* 论文（即将发布）
* 代码导航：\ `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`_
* 推理引擎：\ `RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_

概述
----

Lento 1.0 是基于 **Qwen3.8-27B** 构建的 27B 开源具身大脑，面向 Robot-Use Agent（RUA），融合了 **RPent** 执行框架与 **RUAInfer** 推理引擎。通用前沿模型配合无约束代码生成在语义规划上表现突出，但长思维链（CoT）解码与云端 API 往返带来了秒级交互延迟（GPT-6 Astra 在仿真中交互间延迟达 ``10.25 s``，真机达 ``11.10 s``），导致闭环策略在持续动态扰动场景下难以及时响应。

Lento 1.0 通过三项核心能力兼顾泛化性能与执行实时性：

* **Minimal Agent-Robot Interface (ARI)**\ ：将无约束 Python 代码压缩至表达能力饱和点处的紧凑类型化技能原语集。
* **闭环轨迹 SFT 与无思维链直接推理**\ ：在 4 套仿真基准的约 6.6k（``6,584``）条闭环交互轨迹上微调，采用冻结 ViT 与 rank-8 LoRA（在 ``q/k/v/o_proj`` 上设置 ``r=8``、``α=8``）并开启 ``enable_thinking=False``，在保持泛化精度的同时消除长 CoT 解码开销。
* **异步推理与无状态观测**\ ：将 **RUAInfer**\ （NVFP4 量化、DFlash2 投机解码、MPS 共卡调度与前缀感知 KV 缓存）与 ``O(1)`` 无状态观测器结合，实现快速物理异常检测与重规划。

在通用多模态与推理基准上，相比 Base Qwen，Lento 1.0 保持了稳定的通用能力（`RealWorldQA`：``82.75%`` 对比 ``83.01%``；`ERQA`：``63.75%`` 对比 ``64.25%``；`MMMU-Pro`：``74.10%`` 对比 ``76.18%``；`IFBench`：``69.33%`` 对比 ``72.33%``；`AIME 2026`：``93.96%`` 对比 ``98.33%``；`LiveCodeBench v6`：``84.35%`` 对比 ``88.93%``），同时在 LIBERO 取得 ``76.8%`` 成功率、LIBERO-Pro 取得 ``76.2%`` 成功率，并将真机端到端单步推理耗时（不含通信）降至 ``0.88 s``。

.. figure:: ../../../_static/lento/overview.png
   :align: center
   :width: 100%

   Lento 1.0 概览，展示真机端到端单步推理耗时（不含通信 ``0.88 s``，对比 Qwen ``2.57 s`` 与 Astra ``11.10 s``）、零样本泛化与多平台部署效果。

框架
----

极简智能体-机器人接口
~~~~~~~~~~~~~~~~~~~~~

在 LIBERO-Pro、RoboTwin 与 RoboCasa（加权 ``0.45 / 0.275 / 0.275``）上的系统性 ARI 收缩实验揭示了 **ARI 倒 U 型规律**\ （inverted-U law of ARIs）：

* GPT-6 Astra 在 **Minimal ARI** 表达能力饱和点（``61.3%``）附近基本保持无约束代码生成的准确率（``65.2%``）；若进一步删去空间或反馈原语，成功率会急剧下降（仅相对运动为 ``41.2%``，单轮开环仅 ``5.6%``）。
* Base Qwen 在 Minimal ARI 下的成功率仅为 ``2.3%``，表明闭环交互监督是激活紧凑技能词表所必需的条件。
* 语义查询结合 MolmoPoint 空间定位在 LIBERO-Pro 上较直接像素坐标 ``<u, v>`` 提升 ``+12.4 pp``\ （``76.2%`` 对比 ``63.8%``）；闭环交互监督显著优于离线编译单元训练（``76.8%`` LIBERO / ``76.2%`` LIBERO-Pro 对比 ``30.0%`` / ``21.3%``）。

.. figure:: ../../../_static/lento/minimal_ari.png
   :align: center
   :width: 100%

   Minimal ARI 设计与覆盖 ``6,584`` 条轨迹的闭环 SFT 数据管线（`LIBERO-130`：``1,649``；`RoboTwin`：``2,296``；`RoboCasa Seen`：``1,870``；`RoboPainter Seen`：``769``）。

异步推理与无状态控制
~~~~~~~~~~~~~~~~~~~~

为消除真机动态场景中的推理阻塞，Lento 1.0 将 **RUAInfer** 服务引擎与 ``O(1)`` 无状态运行时结合：

* **前缀稳定 KV 缓存与共卡部署**\ ：稳定的提示词前缀将云端策略 KV 缓存命中率提升至最高 ``70%``\ （在 ``48`` 轮物理扰动长任务中持续高于 ``61%``）。在 ``1×B300``\ （``175.2 GiB`` 显存）上，MPS 共卡推理与 MolmoPoint 定位实现 ``259.5 ms`` 冷帧 p50 轮次延迟（LIBERO-Pro 全量 p50 为 ``451.1 ms``，``8×H100`` 上为 ``399.1 ms``）。
* **云边流水线重叠**\ ：动作执行与视觉校验并行重叠，将动作后等待延迟从 ``1.38 s`` 缩短至 ``97 ms``\ （加速 ``14.2×``），视觉流带宽仅占 ``0.41–0.50 MB/step``。
* **无状态 O(1) 观测器**\ ：独立状态校验在 ``1×B300`` 上耗时 ``172.4 ms``\ （``8×H100`` Franka 部署为 ``416.8 ms``），使异常发生到重规划的平均恢复时间（MTTR）达到 ``1–2 s``。

.. figure:: ../../../_static/lento/async_serving.png
   :align: center
   :width: 100%

   RUAInfer 异步推理架构、前缀 KV 缓存复用及 ``O(1)`` 无状态物理观测闭环。

实验结果
--------

在严格 8 单元零样本 LIBERO 与 LIBERO-Pro 评测中，Lento 1.0 无需测试时思维链解码（`PEAR-27B` 单步消耗 ``3.2k`` CoT token），即可在分布外扰动下保持 ``99.2%`` 的性能留存率（``-0.6 pp``）。

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - 模型
     - LIBERO / LIBERO-Pro
     - 特性说明
   * - OpenRUA (Claude Opus 5)
     - ``-- / 87.0%``
     - 闭源前沿智能体基线
   * - GPT-6 Astra
     - ``80.0% / 84.0%``
     - 云端 API（仿真交互间延迟 ``10.25 s``）
   * - **Lento 1.0 (27B, CoT-free)**
     - **76.8% / 76.2%**
     - ``99.2%`` 留存率（``-0.6 pp``）；仿真延迟 ``0.57 s``\ （``1×B300``）
   * - PEAR-27B
     - ``74.4% / 57.5%``
     - 4 类扰动均值 ``62.1%``；消耗 ``3.2k`` CoT token，延迟 ``3.26 s``
   * - CaPtain-4B (SFT+RL)
     - ``73.8% / 68.6%``
     - 轻量 RL 微调 RUA 基线
   * - FlashRobo-27B
     - ``-- / 63.6%``
     - 27B LIBERO-Pro 基线
   * - π0.5
     - ``96.9% / 10.8%``
     - 端到端 VLA 基线

在 **LIBERO-Dynamic**\ （``0.03 m/s`` 移动目标、L1 任务、3 组随机种子 × 40 = ``120`` 回合，``1×B300`` NVFP4 + DFlash2）上，**Lento-Async** 达到 ``49.17%``\ （``59/120``，``±5.77 pp``，单回合平均耗时 ``194.9 s``，仿真推理耗时 ``42.5 s``），相比 **PEAR-Native** 的 ``36.67%``\ （``44/120``，``±9.46 pp``，``468.8 s``，``205.2 s``）提升 ``+12.50 pp``，且单回合快 ``2.41×``。

跨硬件平台上，**Lento + RUAInfer** 将 VLM 策略解码延迟在 ``1×B300`` 上从 ``4.16 s`` 降至 ``0.093 s``\ （加速 ``44.7×``，对比 `PEAR-27B` 的 ``3.02 s``），在 ``8×H100`` 上从 ``4.90 s`` 降至 ``0.31 s``\ （``15.9×``），在 ``8×A800`` 上从 ``5.71 s`` 降至 ``0.55 s``\ （``10.4×``）。仿真端到端交互间延迟在 ``1×B300`` 上从 ``5.81 s`` 降至 ``0.57 s``\ （``10.3×``），在 ``8×H100`` 上从 ``6.26 s`` 降至 ``0.93 s``\ （``6.7×``），在 ``8×A800`` 上从 ``7.75 s`` 降至 ``1.92 s``\ （``4.0×``，对比 `PEAR-27B` 的 ``3.26 s`` 与 `GPT-6 Astra Cloud API` 的 ``10.25 s``）。

.. figure:: ../../../_static/lento/latency_speedup.png
   :align: center
   :width: 100%

   Lento + RUAInfer 在 ``1×B300``、``8×H100`` 与 ``8×A800`` 上的 VLM 策略解码延迟与端到端仿真交互延迟加速对比。

真机实验
--------

Lento 1.0 部署于三套真机平台：**单臂 Franka**、**双臂 ARX X5** 与 **双臂 YAM ABC Box**。

真机部署中，无思维链 Minimal ARI 预测配合 RUAInfer 实现 ``0.88 s`` 的端到端单步推理耗时（不含通信），优于 Base Qwen（``2.57 s``）与 GPT-6 Astra（``11.10 s``）。在长达 ``48`` 轮的外部物理扰动任务中，``O(1)`` 无状态观测器可在 ``8×H100`` Franka 环境下以 ``416.8 ms``\ （``1×B300`` 上为 ``172.4 ms``）完成状态校验并在 ``1–2 s`` MTTR 内触发重规划，同时维持 ``61%`` 以上的 KV 缓存命中率。

快速开始
--------

Lento 1.0 相关代码与真机接口托管于 `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`_ 分支及 `RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_ 仓库：

* **代码策略与 Minimal ARI**：`rpent/code_policy <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/code_policy>`_
* **无状态观测与异常恢复**：`rpent/stateless <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/stateless>`_
* **推理引擎集成**：`rpent/inference <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/inference>`_
* **LIBERO 基准评测**：`robots/libero/lento <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/libero/lento>`_
* **真机平台代码与指南**：`robots/franka <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/franka>`_、`robots/arx5 <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/arx5>`_\ （\ `ARX5 部署指南 <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-zh/rst_source/real_world_robots/arx5.rst>`_\ ）与 `robots/yam <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/yam>`_
* **RUAInfer 异步推理引擎**：`RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_
