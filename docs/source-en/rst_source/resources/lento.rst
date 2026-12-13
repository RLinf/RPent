Lento 1.0
=========

*An open-weight 27B embodied brain built on RPent and RUAInfer for low-latency closed-loop robot control.*

**Resources:**

* Paper (Coming Soon)
* Code Navigation: `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`_
* Serving Engine: `RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_

Overview
--------

Lento 1.0 is an open-weight 27B embodied brain built on **Qwen3.8-27B** for Robot-Use Agents (RUAs), unifying the **RPent** execution framework with the **RUAInfer** serving engine. While frontier reasoning models and unconstrained code generation achieve strong semantic planning, long chain-of-thought (CoT) decoding and cloud API round-trips produce multi-second inter-action delays (up to ``10.25 s`` for GPT-6 Astra in simulation and ``11.10 s`` on real robots), leaving closed-loop policies vulnerable during continuous dynamic perturbations.

Lento 1.0 addresses this latency-capability trade-off through three core capabilities:

* **Minimal Agent-Robot Interface (ARI)**: Contracts unconstrained Python synthesis into a compact typed skill interface calibrated at the expressivity saturation point.
* **Closed-loop trajectory SFT & direct CoT-free inference**: Trains on roughly ``6.6k`` (``6,584``) closed-loop trajectories across four simulation benchmarks using a frozen ViT and rank-8 LoRA (``r=8``, ``α=8`` on ``q/k/v/o_proj``) with ``enable_thinking=False``, matching frontier generalization while cutting per-turn decode overhead.
* **Asynchronous inference and stateless observation**: Pairs **RUAInfer** (NVFP4 quantization, DFlash2 speculative decoding, MPS co-location, and prefix-aware KV caching) with an ``O(1)`` stateless observer for fast physical fault detection and recovery.

Across general multimodal and reasoning benchmarks relative to Base Qwen, Lento 1.0 preserves general capabilities (`RealWorldQA`: ``82.75%`` vs. ``83.01%``; `ERQA`: ``63.75%`` vs. ``64.25%``; `MMMU-Pro`: ``74.10%`` vs. ``76.18%``; `IFBench`: ``69.33%`` vs. ``72.33%``; `AIME 2026`: ``93.96%`` vs. ``98.33%``; `LiveCodeBench v6`: ``84.35%`` vs. ``88.93%``) while reaching ``76.8%`` on LIBERO, ``76.2%`` on LIBERO-Pro, and ``0.88 s`` real-world end-to-end turn latency (excluding communication).

.. figure:: ../../../_static/lento/overview.png
   :align: center
   :width: 100%

   Lento 1.0 overview, comparing real-world end-to-end execution speed (``0.88 s`` excluding communication vs. ``2.57 s`` Qwen and ``11.10 s`` Astra), zero-shot generalization, and cross-platform deployment.

Framework
---------

Minimal Agent-Robot Interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Systematic ARI contraction across LIBERO-Pro, RoboTwin, and RoboCasa (weighted ``0.45 / 0.275 / 0.275``) exhibits an **inverted-U law of ARIs**:

* GPT-6 Astra retains most of its unconstrained coding accuracy (``65.2%``) under **Minimal ARI** (``61.3%``) at the **expressivity saturation point**, whereas dropping spatial or verification primitives collapses accuracy (``41.2%`` with relative motion only; ``5.6%`` with single-turn open-loop control).
* Under Minimal ARI, Base Qwen scores ``2.3%``, demonstrating that closed-loop supervision is required to activate the compact skill vocabulary.
* Semantic queries paired with MolmoPoint grounding outperform direct pixel coordinates ``<u, v>`` by ``+12.4 pp`` on LIBERO-Pro (``76.2%`` vs. ``63.8%``), and closed-loop interaction supervision outperforms offline compiled cells (``76.8%`` LIBERO / ``76.2%`` LIBERO-Pro vs. ``30.0%`` / ``21.3%``).

.. figure:: ../../../_static/lento/minimal_ari.png
   :align: center
   :width: 100%

   Minimal ARI formulation and closed-loop trajectory SFT pipeline across ``6,584`` training episodes (`LIBERO-130`: ``1,649``; `RoboTwin`: ``2,296``; `RoboCasa Seen`: ``1,870``; `RoboPainter Seen`: ``769``).

Asynchronous Serving and Stateless Control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To eliminate inference stalls under real-world dynamics, Lento 1.0 integrates **RUAInfer** with an ``O(1)`` stateless runtime:

* **Prefix-stable KV caching & co-location**: Stabilized prompt layouts raise cloud policy KV cache hit rates up to ``70%`` (exceeding ``61%`` across ``48``-turn physical disturbance episodes). On ``1×B300`` (`175.2 GiB` VRAM), MPS co-location executes policy inference and MolmoPoint grounding at ``259.5 ms`` cold-frame p50 turn latency (``451.1 ms`` full LIBERO-Pro turn p50, and ``399.1 ms`` on ``8×H100``).
* **Cloud-edge execution overlap**: Overlapped robot execution and visual verification cut post-motion waiting from ``1.38 s`` down to ``97 ms`` (``14.2×`` speedup) at ``0.41–0.50 MB/step`` visual stream bandwidth.
* **Stateless O(1) observer**: Independent state inspection runs in ``172.4 ms`` on ``1×B300`` (``416.8 ms`` on ``8×H100`` for Franka), triggering physical fault-to-replan recovery within ``1–2 s`` MTTR.

.. figure:: ../../../_static/lento/async_serving.png
   :align: center
   :width: 100%

   RUAInfer asynchronous serving architecture, prefix KV cache reuse, and ``O(1)`` stateless physical observation loop.

Results
-------

On strict 8-cell zero-shot LIBERO and LIBERO-Pro evaluation, Lento 1.0 narrows the gap to cloud frontier agents without test-time CoT generation (`PEAR-27B` consumes ``3.2k`` CoT tokens per step) while preserving ``99.2%`` accuracy retention (``-0.6 pp``) under out-of-distribution perturbations.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Model
     - LIBERO / LIBERO-Pro
     - Characteristics
   * - OpenRUA (Claude Opus 5)
     - ``-- / 87.0%``
     - Closed frontier agent baseline
   * - GPT-6 Astra
     - ``80.0% / 84.0%``
     - Cloud API (``10.25 s`` sim inter-action latency)
   * - **Lento 1.0 (27B, CoT-free)**
     - **76.8% / 76.2%**
     - ``99.2%`` retention (``-0.6 pp``); ``0.57 s`` sim latency (``1×B300``)
   * - PEAR-27B
     - ``74.4% / 57.5%``
     - ``62.1%`` 4-pert avg; ``3.2k`` CoT tokens, ``3.26 s`` sim latency
   * - CaPtain-4B (SFT+RL)
     - ``73.8% / 68.6%``
     - Compact RL-tuned RUA baseline
   * - FlashRobo-27B
     - ``-- / 63.6%``
     - 27B LIBERO-Pro baseline
   * - π0.5
     - ``96.9% / 10.8%``
     - End-to-end VLA baseline

On **LIBERO-Dynamic** (`0.03 m/s` moving targets, L1, 3 seeds × 40 = ``120`` episodes on ``1×B300`` with NVFP4 and DFlash2), **Lento-Async** reaches ``49.17%`` (``59/120``, ``±5.77 pp``, ``194.9 s`` mean wall time, ``42.5 s`` simulation latency) compared to **PEAR-Native** at ``36.67%`` (``44/120``, ``±9.46 pp``, ``468.8 s`` mean wall time, ``205.2 s`` simulation latency)—a ``+12.50 pp`` improvement and ``2.41×`` faster episode completion.

Across hardware platforms, **Lento + RUAInfer** accelerates VLM policy decode from ``4.16 s`` to ``0.093 s`` (``44.7×``) on ``1×B300`` (vs. ``3.02 s`` for `PEAR-27B`), ``4.90 s`` to ``0.31 s`` (``15.9×``) on ``8×H100``, and ``5.71 s`` to ``0.55 s`` (``10.4×``) on ``8×A800``. End-to-end simulated inter-action latency drops from ``5.81 s`` to ``0.57 s`` (``10.3×``) on ``1×B300``, ``6.26 s`` to ``0.93 s`` (``6.7×``) on ``8×H100``, and ``7.75 s`` to ``1.92 s`` (``4.0×``) on ``8×A800`` (vs. ``3.26 s`` for `PEAR-27B` and ``10.25 s`` for `GPT-6 Astra Cloud API`).

.. figure:: ../../../_static/lento/latency_speedup.png
   :align: center
   :width: 100%

   VLM policy decode latency and end-to-end simulated inter-action latency speedups for Lento + RUAInfer across ``1×B300``, ``8×H100``, and ``8×A800``.

Real-World Deployment
---------------------

Lento 1.0 operates across three physical robot platforms: **single-arm Franka**, **bimanual ARX X5**, and **bimanual YAM ABC Box**.

On physical deployments, CoT-free Minimal ARI prediction paired with RUAInfer reaches ``0.88 s`` real-world end-to-end per-turn inference latency (excluding communication), compared to ``2.57 s`` for Base Qwen and ``11.10 s`` for GPT-6 Astra. Under physical perturbations across multi-step episodes (up to ``48`` turns), the ``O(1)`` stateless observer verifies contact and task states in ``416.8 ms`` on ``8×H100`` (``172.4 ms`` on ``1×B300``) and triggers replanning with ``1–2 s`` fault-to-replan MTTR while preserving over ``61%`` KV cache hit rates.

Quick Start
-----------

Explore the Lento 1.0 code and robot integrations on the `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`_ branch and the `RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_ repository:

* **Code Policy & Minimal ARI**: `rpent/code_policy <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/code_policy>`_
* **Stateless Observer & Recovery**: `rpent/stateless <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/stateless>`_
* **Inference Integration**: `rpent/inference <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/inference>`_
* **LIBERO Evaluation**: `robots/libero/lento <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/libero/lento>`_
* **Physical Robot Platforms**: `robots/franka <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/franka>`_, `robots/arx5 <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/arx5>`_ (`ARX5 Deployment Guide <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/arx5.rst>`_), and `robots/yam <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/yam>`_
* **RUAInfer Serving Engine**: `RLinf/RUAInfer <https://github.com/RLinf/RUAInfer>`_
