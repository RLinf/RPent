Lento 1.0
=========

**Resources:** `Project Page <https://lento-1.github.io/>`__ | Paper (Coming Soon) | `Code (RPent) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__ | `Code (RUAInfer) <https://github.com/RLinf/RUAInfer>`__

Overview
--------

Generalist robotic manipulation across diverse embodiments, unseen scenes, and open-world instructions remains difficult for specialist Vision-Language-Action (VLA) models bound to fixed action spaces. Pairing frontier Vision-Language Models (VLMs) with unconstrained code generation and external tools expands semantic generalization, yet long chain-of-thought decoding and cloud API round-trips introduce multi-second latency that disrupts closed-loop control under dynamic disturbances.

Directly swapping in a compact open-weight VLM fails to resolve this tension: without an agent-robot interface tailored to physical control, compact models struggle to translate general visual-language priors into grounded 3D motion and verification. Interface analysis reveals an inverted-U trade-off in interface complexity, where overly sparse primitives overload synthesis and sprawling tool suites fragment learning. Performance peaks at a **Minimal-Complete Agent-Robot Interface (Min ARI)** organized around three core capabilities: semantic-spatial grounding, 3D relative motion, and closed-loop verification with self-correction.

Built on RPent, **Lento 1.0** aligns capability-focused trajectory training with Min ARI, lifting the average score of ``Base Qwen`` across 8 simulation benchmarks (10 splits) from **7.04%** to **52.44%**, closely approaching ``GPT-6 Astra`` (**54.40%**) and exceeding all prior open Robot Universal Agents (RUAs). Paired with the **RUAInfer** serving engine, Lento 1.0 emits direct code actions without test-time chain-of-thought, cutting real-world end-to-end per-action latency to **0.89 s** (over **10×** faster than ``GPT-6 Astra``) while preserving strong general reasoning (**93.96%** on ``AIME 2026``).

.. figure:: ../../../_static/lento/overview.png
   :alt: Overview of Lento 1.0 across general retention, simulation benchmarks, inference speed, and physical robot deployment
   :align: center
   :width: 100%

   Overview of Lento 1.0 across open-world general capability retention, cross-embodiment simulation benchmarks, inference speed, and real-world deployment (Franka, ARX X5, and YAM).

Framework
---------

Minimal-Complete Agent-Robot Interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lento 1.0 replaces sprawling heuristic toolkits with **Min ARI**, a minimal and complete Python control interface spanning single-arm, bimanual, and mobile manipulation through three core capabilities:

- **Semantic-Spatial Grounding**: ``ground`` resolves target coordinates and bounding boxes on demand, while spatial memory retains reference frames across sequential interactions.
- **3D Relative Motion**: ``move_pose``, ``move_delta``, ``set_gripper``, and ``finish`` parameterize target-relative and step-wise end-effector motion, extending cleanly to dual-arm primitives (``arm``, ``parallel``) and mobile base/torso control (``navigate_to``, ``move_base``, ``move_torso``).
- **Closed-Loop Verification and Self-Correction**: Rather than committing an entire trajectory open-loop, the policy inspects intermediate observations, detects stalled progress or misalignment, and updates subsequent code actions.

On the training side, capability-aligned trajectories combine MolmoPoint spatial queries, canonicalized relative motion targets, and closed-loop recovery traces. LoRA fine-tuning with a frozen vision encoder teaches the policy to emit direct code actions without chain-of-thought overhead.

.. figure:: ../../../_static/lento/minimal_ari.png
   :alt: Minimal-Complete Agent-Robot Interface primitives and capability alignment
   :align: center
   :width: 100%

   Minimal-Complete Agent-Robot Interface (Min ARI) uniting semantic-spatial grounding, 3D relative motion, and closed-loop verification across single-arm, bimanual, and mobile embodiments.

Real-Time Serving and Cloud-Edge Execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To sustain low latency during physical interaction, Lento 1.0 pairs with **RUAInfer** across two coordinated layers:

- **Cloud Acceleration**: Reuses KV-cache prefixes through a shared observation buffer with replaceable live tails, runs a weight-sharing Observer for history-free pairwise state contrast and mid-motion stops, and pools grounding tools alongside asynchronous model inference.
- **Cloud-Edge Overlap**: Replaces conservative post-motion waiting with pre-settling overlap so observation capture, visual grounding, and next-action inference begin before physical robot motion fully settles.

.. figure:: ../../../_static/lento/async_serving.png
   :alt: RUAInfer two-layer serving and cloud-edge pre-settling overlap architecture
   :align: center
   :width: 100%

   RUAInfer two-layer architecture combining cloud KV-cache reuse and weight-sharing verification with cloud-edge pre-settling overlap.

Results
-------

Table 1 reports overall simulation performance across 8 benchmarks (10 splits, 3 evaluation seeds), covering both seen training embodiments and zero-shot unseen embodiments.

.. list-table:: Overall performance across 8 simulation benchmarks (10 splits, 3 evaluation seeds)
   :header-rows: 1

   * - Benchmark
     - Embodiment / Metric
     - Prior Open RUAs (Best)
     - Base Qwen
     - GPT-6 Astra
     - Lento 1.0
   * - LIBERO
     - Single-arm tabletop (SR %)
     - 74.4 (PEAR)
     - 5.38
     - 80.00
     - **84.87**
   * - RoboTwin
     - Bimanual tabletop (SR %)
     - 22.6 (CaPtain)
     - 1.33
     - 54.00
     - **64.00**
   * - RoboCasa-Seen
     - Wheeled mobile kitchen (SR %)
     - /
     - 0.00
     - **55.88**
     - 39.21
   * - RoboPainter-Seen
     - 3D brush trajectory (Mean IoU)
     - /
     - 0.00
     - 25.25
     - **39.50**
   * - LIBERO-Pro
     - Single-arm perturbed (SR %)
     - 68.6 (CaPtain)
     - 6.41
     - **84.00**
     - 76.67
   * - RoboCasa-Unseen
     - Wheeled mobile OOD (SR %)
     - /
     - 0.00
     - 4.17
     - **8.33**
   * - RoboPainter-Unseen
     - 3D brush, Caoshu & oil (Mean IoU)
     - /
     - 0.00
     - 20.94
     - **31.82**
   * - VLABench
     - 4-camera single-arm (SR %)
     - --
     - 14.00
     - **79.80**
     - 65.50
   * - RoboLab
     - DROID single-arm (SR %)
     - 39.3 (RoMA)
     - 10.56
     - **63.89**
     - 55.50
   * - RoboColiseum
     - Bimanual humanoid (Score)
     - /
     - 32.75
     - **76.10**
     - 59.00
   * - **Seen Average**
     - **4 in-distribution splits (Unified %)**
     - **/**
     - **1.68**
     - **53.78**
     - **56.90**
   * - **Unseen Average**
     - **6 zero-shot OOD splits (Unified %)**
     - **/**
     - **10.62**
     - **54.82**
     - **49.47**
   * - **Average**
     - **All 10 evaluation splits (Unified %)**
     - **/**
     - **7.04**
     - **54.40**
     - **52.44**

.. note::

   ``Prior Open RUAs (Best)`` takes the pointwise best published score across PEAR, CaPtain, RoMA, MotorMind, and Guava. ``/`` marks unsupported embodiments or inapplicable full-suite averages; ``--`` marks unreported evaluations.

Lento 1.0 lifts ``Base Qwen`` from **7.04%** to **52.44%** across all 10 evaluation splits, leads all models on the seen average (**56.90%** vs. **53.78%** for ``GPT-6 Astra``), and outperforms prior open RUA systems on every applicable benchmark (**84.87%** on ``LIBERO``, **64.00%** on ``RoboTwin``, **76.67%** on ``LIBERO-Pro``, and **55.50%** on ``RoboLab``). On zero-shot unseen embodiments including ``VLABench``, ``RoboLab``, and ``RoboColiseum``, it also sustains cross-embodiment generalization without platform-specific fine-tuning.

Served with RUAInfer, Lento 1.0 reaches **0.57 s** median simulation inter-action latency on ``1×B300`` (**18.1×** faster than ``GPT-6 Astra`` at **10.25 s** and **5.7×** faster than ``PEAR-27B`` at **3.26 s**) and **0.93 s** on ``8×H100``. On ``LIBERO-Dynamic``, low-latency closed-loop execution raises overall success rate to **49.2%**, exceeding both ``GPT-6 Astra`` (**41.3%**) and ``PEAR-27B`` (**36.7%**), while retaining general reasoning performance (**93.96%** on ``AIME 2026``).

.. figure:: ../../../_static/lento/latency_speedup.png
   :alt: RUAInfer inference latency speedup and dynamic manipulation performance
   :align: center
   :width: 100%

   Inference latency across RUAInfer deployments and baselines alongside dynamic closed-loop responsiveness.

Real-World Deployment
---------------------

On a physical single-arm Franka setup, Lento 1.0 is evaluated across four manipulation suites (10 episodes per suite) against ``Base Qwen`` and ``GPT-6 Astra``.

.. list-table:: Real-world evaluation on single-arm Franka across four suites (10 episodes per suite)
   :header-rows: 1

   * - Model
     - Multi-Object
     - Lighting Perturb.
     - Tablecloth Perturb.
     - Instruction Follow.
     - Average (%)
     - E2E Lat. (s)
     - Episode Time (s)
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

Lento 1.0 achieves **82.5%** average success on single-arm Franka tasks—solving all multi-object trials (**10/10**) and holding steady under lighting perturbations (**7/10**), tablecloth changes (**8/10**), and instruction-following prompts (**8/10**)—far above ``Base Qwen`` (**30.0%**). Pre-settling cloud-edge overlap in RUAInfer reduces post-motion wait from **1,380 ms** to **97 ms**, delivering **0.89 s** steady-state end-to-end latency (**12.5×** faster than ``GPT-6 Astra``) and **70.8 s** average episode duration (**2.3×** faster than ``GPT-6 Astra``).

Lento 1.0 also transfers zero-shot to heterogeneous real-world platforms including **ARX X5** and **YAM** dual-arm robots, maintaining closed-loop grasp recovery and open-world commonsense grounding without robot-specific tuning.

.. figure:: ../../../_static/lento/real_zero_shot.jpg
   :alt: Zero-shot Franka rollouts under multi-object clutter, lighting changes, textured tablecloths, and human disturbances
   :align: center
   :width: 100%

   Zero-shot Franka rollouts across cluttered multi-object pick-and-place, lighting perturbation, textured-background generalization, and human disturbance recovery.

.. figure:: ../../../_static/lento/real_world_knowledge.jpg
   :alt: Open-world reasoning and cross-embodiment physical tasks across Franka, ARX X5, and YAM
   :align: center
   :width: 100%

   Open-world reasoning, gesture-conditioned manipulation, and cross-embodiment physical deployment across Franka, ARX X5, and YAM.

Quick Start
-----------

- **RPent Code Branch**: `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__
- **Core Runtime Modules**: `code_policy <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/code_policy>`__ | `stateless <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/stateless>`__ | `inference <https://github.com/RLinf/RPent/tree/dev/rpent-lento/rpent/inference>`__
- **Simulation and Robot Runners**: `LIBERO Lento <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/libero/lento>`__ | `Franka <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/franka>`__ | `ARX X5 <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/arx5>`__ (`ARX X5 Docs <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/arx5.rst>`__) | `YAM <https://github.com/RLinf/RPent/tree/dev/rpent-lento/robots/yam>`__
- **Serving Engine**: `RUAInfer <https://github.com/RLinf/RUAInfer>`__
