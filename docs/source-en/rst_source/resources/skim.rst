SKIM
==========

`Project page <https://rpent-skim.github.io/>`__ | `Paper <https://arxiv.org/pdf/2612.39037v1>`__ | `Method demo <https://rpent-skim.github.io/#method>`__ | `Results <https://rpent-skim.github.io/#results>`__ | :doc:`User guide <../guides/skim>`

Overview
----------

When a robot clears a table, consecutive views may look nearly identical. The frame that shows where an object landed after release can determine the next action. Replaying every frame makes the planner process the same scene repeatedly. A summary can lose the visual detail needed to verify a grasp.

**Selective Key Information Management (SKIM)** selects records from visual observations, textual plans, action feedback and experience memory before each request. The planner sees the current observation and can inspect original images from earlier decisions. SKIM-Zero works without training. A lightweight reinforcement learning policy can also adjust coverage at each step. Both approaches keep the planner weights frozen.

The paper evaluates configurations beyond those available in this release. See the :doc:`user guide <../guides/skim>` for supported configurations.

Across long-horizon simulation tasks, the paper reports that SKIM increased average success rates by **8.3 percentage points**, reduced input tokens by **53.0%** and cut task duration by **24.4%** compared with Full History.

.. figure:: https://arxiv.org/html/2612.39037v1/fig1_1218.png
   :alt: SKIM places selected history after a stable prefix. Charts compare input tokens and latency for arranging objects.
   :align: center
   :width: 100%

   SKIM overview. Record counts are illustrative. The plots show mean input tokens and wall-clock latency for Arrange Objects (Hard) on Dual-Franka.

Framework
----------

.. figure:: https://arxiv.org/html/2612.39037v1/fig3.png
   :alt: Four selectors build the history between a stable prefix and the current observation. Thresholds come from presets or a learned policy.
   :align: center
   :width: 100%

   SKIM framework. Each step selects records by modality and places them after a stable prefix. SKIM-Zero uses preset thresholds. SKIM-Adapt learns to adjust them at each step.

SKIM is primarily optimized for HTTP-based model requests and also supports WebSocket communication. A lightweight proxy between the planner and the model service selects and reorganizes multimodal context before each request, reducing input token usage and data transmission overhead without modifying the underlying model weights or robot control logic.

Selection by Modality
~~~~~~~~~~~~~~~~~~~~~

Within each channel, SKIM sets protected records aside. It keeps the remaining candidates in descending score order until their combined score reaches the target fraction of the total. For four images scoring 0.60, 0.25, 0.10 and 0.05, a target of 0.8 keeps the first two images because their scores sum to 0.85. If all scores are zero, SKIM keeps every candidate.

Stable Prefix and Current Observation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RPent supplies the prompts, tool definitions and task instructions. With fixed thresholds, SKIM keeps all memory by default and places recognized complete reads after the initial prompts. This gives the model service a stable prefix to reuse as the selected history changes. Robot adapters remove redundant state fields while preserving recent observations and evidence of failures. Cache hits depend on the requests and the model service.

Adaptive Thresholds
~~~~~~~~~~~~~~~~~~~

Start with fixed thresholds. In adaptive mode, the policy chooses coverage for each request using current record counts, previous thresholds and statistics from the last selection. Both modes use the same scoring and selection rules.

Experimental Results
--------------------

In all experiments, the planner communicated with the model service over HTTP.

On LIBERO-10, we compared success rates, input tokens and task duration across three control modes. Each cell shows Full History → SKIM-Zero.

.. list-table:: LIBERO-PRO / LIBERO-10
   :header-rows: 1

   * - Paradigm
     - Success
     - Input tokens (k)
     - Latency (s)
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

With Agent-as-Policy, SKIM-Zero used 62.98% fewer input tokens at the same 80% success rate. Results vary by task. For example, Code-as-Policy success on RoboCasa365 Composite-seen fell from 37.5% to 35%.

.. figure:: https://arxiv.org/html/2612.39037v1/context-management_v2.svg
   :alt: Success, input tokens and latency for Full History, Sliding Window, Agent Self-Summarization and SKIM-Zero on LIBERO-PRO.
   :align: center
   :width: 100%
   :class: bg-white

   A separate Policy Orchestration experiment compares four context strategies across 16 LIBERO-PRO configurations. SKIM-Zero achieves 87.5% success. The LIBERO-10 table above covers a different set of tasks.

Real-World Experiments
----------------------

Across six task settings on three physical robots, SKIM-Zero raised the average success rate from **58.3%** to **71.7%**, reduced input tokens by **73.0%** and cut task duration by **55.0%**. Each cell shows Full History → SKIM-Zero.

.. list-table:: Physical robot tasks
   :header-rows: 1

   * - Platform and task
     - Success
     - Input tokens (M)
     - Latency (s)
   * - YAM · Sort Bottles
     - 100% → 100%
     - 10.85 → 3.65
     - 1,523.17 → 796.06
   * - AGIBOT G2 · Organize Tabletop
     - 40% → 50%
     - 8.87 → 3.76
     - 3,242.32 → 1,371.83
   * - Dual-Franka · Clear Workspace (Easy)
     - 70% → 80%
     - 7.55 → 1.59
     - 1,336.86 → 624.63
   * - Dual-Franka · Clear Workspace (Hard)
     - 30% → 30%
     - 11.14 → 2.19
     - 1,906.00 → 848.67
   * - Dual-Franka · Arrange Objects (Easy)
     - 80% → 100%
     - 10.17 → 2.20
     - 1,667.50 → 662.00
   * - Dual-Franka · Arrange Objects (Hard)
     - 30% → 70%
     - 18.54 → 4.33
     - 3,101.33 → 1,370.43

.. figure:: https://arxiv.org/html/2612.39037v1/Real-Results-Combined.png
   :alt: Full History and SKIM-Zero compared across six physical tasks on Dual-Franka, AGIBOT G2 and YAM by success, input tokens and latency.
   :align: center
   :width: 100%

   Full History and SKIM-Zero on physical robots.

Quick Start
-----------

Follow the :doc:`SKIM guide <../guides/skim>` to run a LIBERO-PRO task and check how many images SKIM kept and how long selection took for each request.

Citation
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
