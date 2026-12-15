Lento 1.0
=========

**Resources:** `Project Page <https://lento-1.github.io/>`__ | `Paper (arXiv) <https://arxiv.org/abs/2612.18627>`__ | `HF Paper <https://huggingface.co/papers/2612.18627>`__ | `Model (HF) <https://huggingface.co/RLinf/Lento-1.0>`__ | `Code (RPent) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__ | `Code (RUAInfer) <https://github.com/RLinf/RUAInfer>`__ | `RLark <https://github.com/RLinf/RLark>`__

Overview
--------

Generalist robotic manipulation across diverse embodiments, unseen scenes, and open-world instructions remains difficult for specialist Vision-Language-Action (VLA) models bound to fixed action spaces. Pairing frontier Vision-Language Models (VLMs) with unconstrained code generation and external tools expands semantic generalization, yet long chain-of-thought decoding and cloud API round-trips introduce multi-second latency that disrupts closed-loop control under dynamic disturbances.

Directly swapping in a compact open-weight VLM (such as Qwen) fails to resolve this tension: without an agent-robot interface tailored to physical control, compact models struggle to translate general visual-language priors into grounded 3D motion and verification. Interface analysis reveals an inverted-U trade-off in interface complexity, where overly sparse primitives overload synthesis and sprawling tool suites fragment learning. Performance peaks at a **Minimal-Complete Agent-Robot Interface (Min ARI)** organized around three core capabilities: semantic-spatial grounding, 3D relative motion, and closed-loop verification with self-correction.

Built on RPent, **Lento 1.0** aligns capability-focused trajectory training with Min ARI, lifting the average score of Base Qwen across 8 simulation benchmarks (10 splits) from **7.04%** to **52.44%**, closely approaching GPT-6 Astra (**54.40%**) and exceeding all prior open Robot-Use Agents (RUAs). Paired with the **RUAInfer** serving engine, Lento 1.0 emits direct code actions without test-time chain-of-thought, cutting real-world end-to-end per-action latency to **0.89 s** (**12.5×** faster than GPT-6 Astra) while preserving strong general reasoning (**93.96%** on AIME 2026).

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/overview.png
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

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/minimal_ari.png
   :alt: Minimal-Complete Agent-Robot Interface primitives and capability alignment
   :align: center
   :width: 100%

   Minimal-Complete Agent-Robot Interface (Min ARI) uniting semantic-spatial grounding, 3D relative motion, and closed-loop verification across single-arm, bimanual, and mobile embodiments.

Real-Time Serving and Cloud-Edge Execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To sustain low latency during physical interaction, Lento 1.0 pairs with **RUAInfer** across two coordinated layers:

- **Cloud Acceleration**: Reuses KV-cache prefixes through a shared observation buffer with replaceable live tails and pools visual perception tools alongside policy inference. Concurrently, a weight-sharing Observer monitors ongoing motion via history-free frame contrast, triggering an immediate mid-motion stop for replanning whenever object slip or external dynamic disturbances occur.
- **Cloud-Edge Overlap**: Replaces conservative post-motion waiting with pre-settling overlap so observation streaming, visual encoding, and next-action inference start before the robot arm comes to a full stop.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/async_serving.png
   :alt: RUAInfer two-layer serving and cloud-edge pre-settling overlap architecture
   :align: center
   :width: 100%

   RUAInfer two-layer architecture combining cloud KV-cache reuse and weight-sharing verification with cloud-edge pre-settling overlap.

Results
-------

Simulation evaluation spans 8 benchmarks and 10 splits (4 seen in-distribution splits and 6 zero-shot unseen splits, each averaged over 3 random seeds), comparing zero-shot Base Qwen and unconstrained GPT-6 Astra under the same evaluation harness. Prior Open RUAs (Best) takes the pointwise highest published score among PEAR, CaPtain, RoMA, MotorMind, and Guava; ``/`` marks unsupported embodiments or inapplicable full-suite averages, and ``--`` marks unreported evaluations.

.. list-table:: Overall performance across 8 simulation benchmarks (10 splits, 3 evaluation seeds)
   :header-rows: 1

   * - Benchmark
     - Split
     - Embodiment / Metric
     - Prior Open RUAs (Best)
     - Base Qwen
     - GPT-6 Astra
     - Lento 1.0
   * - LIBERO
     - Seen
     - Single-arm tabletop (SR %)
     - 74.4 (PEAR)
     - 5.38
     - 80.00
     - **84.87**
   * - RoboTwin
     - Seen
     - Bimanual tabletop (SR %)
     - 22.6 (CaPtain)
     - 1.33
     - 54.00
     - **64.00**
   * - RoboCasa-Seen
     - Seen
     - Wheeled mobile kitchen (SR %)
     - /
     - 0.00
     - **55.88**
     - 39.21
   * - RoboPainter-Seen
     - Seen
     - 3D brush trajectory (Mean IoU)
     - /
     - 0.00
     - 25.25
     - **39.50**
   * - LIBERO-PRO
     - Unseen
     - Single-arm perturbed (SR %)
     - 68.6 (CaPtain)
     - 6.41
     - **84.00**
     - 76.67
   * - RoboCasa-Unseen
     - Unseen
     - Wheeled mobile OOD (SR %)
     - /
     - 0.00
     - 4.17
     - **8.33**
   * - RoboPainter-Unseen
     - Unseen
     - 3D brush, Caoshu & oil (Mean IoU)
     - /
     - 0.00
     - 20.94
     - **31.82**
   * - VLABench
     - Unseen
     - 4-camera single-arm (SR %)
     - --
     - 14.00
     - **79.80**
     - 65.50
   * - RoboLab
     - Unseen
     - DROID single-arm (SR %)
     - 39.3 (RoMA)
     - 10.56
     - **63.89**
     - 55.50
   * - RoboColiseum
     - Unseen
     - Bimanual humanoid (Score)
     - /
     - 32.75
     - **76.10**
     - 59.00
   * - **Seen Average**
     - **Seen (4)**
     - **In-distribution splits (Unified %)**
     - **/**
     - **1.68**
     - **53.78**
     - **56.90**
   * - **Unseen Average**
     - **Unseen (6)**
     - **Zero-shot OOD splits (Unified %)**
     - **/**
     - **10.62**
     - **54.82**
     - **49.47**
   * - **Average**
     - **All (10)**
     - **All evaluation splits (Unified %)**
     - **/**
     - **7.04**
     - **54.40**
     - **52.44**

Lento 1.0 raises Base Qwen from **7.04%** to **52.44%** across all 10 evaluation splits, closely tracking unconstrained GPT-6 Astra (**54.40%**). Across the 4 seen splits, it averages **56.90%**, ahead of GPT-6 Astra (**53.78%**) and every comparable prior open RUA relying on chain-of-thought or reinforcement learning. Across the 6 zero-shot unseen splits, prior open RUAs remain largely confined to single-arm tabletop tasks, whereas Lento 1.0 transfers without platform-specific tuning to multi-camera single-arm setups (VLABench, RoboLab), unseen brush styles (RoboPainter-Unseen), and bimanual humanoid control (RoboColiseum), while scoring **93.96%** on AIME 2026.

With RUAInfer co-acceleration and compact chain-of-thought-free code generation, median simulation end-to-end inter-action latency drops to **0.57 s** on 1×B300 (**18.1×** faster than GPT-6 Astra at **10.25 s** and **5.7×** faster than long-CoT PEAR-27B at **3.26 s**) and **0.93 s** on 8×H100.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/latency_speedup.png
   :alt: VLM policy decode latency and simulation end-to-end inter-action latency across serving stacks
   :align: center
   :width: 100%

   VLM policy decode latency and simulation end-to-end inter-action latency across serving stacks.

Real-World Deployment
---------------------

On a physical single-arm Franka setup, Lento 1.0 is evaluated across four manipulation suites (10 episodes per suite) against Base Qwen and GPT-6 Astra.

.. list-table:: Real-world evaluation on single-arm Franka across four suites (10 episodes per suite; steady-state E2E latency excludes network transport)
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

On the four physical Franka suites, simulation-trained Lento 1.0 achieves **82.5%** zero-shot average success (solving **10/10** multi-object trials), far above Base Qwen (**30.0%**). Through RUAInfer pre-settling cloud-edge overlap, observation-to-policy wait drops from **1,380 ms** to **97 ms**, lowering steady-state end-to-end latency to **0.89 s** (excluding network transport, **12.5×** faster than GPT-6 Astra) and mean episode duration to **70.8 s** (**2.3×** faster).

When target poses shift dynamically mid-motion, multi-second planning leaves the robot executing stale trajectories. RUAInfer avoids this failure mode with sub-second closed-loop control and Observer mid-motion stops that abort interrupted trajectories for immediate replanning. In live human disturbance trials on physical Franka—where an operator shifts the corn cob or target plate mid-episode (bottom row below)—Lento 1.0 recovers in **8/10** episodes with **1.74 s** median edge-to-action latency including network transport. On the continuous-drift LIBERO-Dynamic simulation benchmark, where simulated physics advances during inference, the same mechanism reaches **49.2%** overall success, exceeding GPT-6 Astra (41.3%) and PEAR-27B (36.7%).

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/real_zero_shot.jpg
   :alt: Zero-shot Franka rollouts under multi-object clutter, lighting perturbations, textured tablecloths, and live human disturbances
   :align: center
   :width: 100%

   Zero-shot Franka rollouts across cluttered multi-object pick-and-place, lighting perturbation, textured-background generalization, and live human disturbance recovery.

Beyond tabletop pick-and-place and dynamic recovery, the same simulation-trained weights handle open-world reasoning tasks—including whiteboard drawing, linear equation solving, physical Sudoku, and gesture-conditioned manipulation—and transfer zero-shot to unseen bimanual **ARX X5** and **YAM** platforms below.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/lento/real_world_knowledge.jpg
   :alt: Open-world reasoning and cross-embodiment physical tasks across Franka, ARX X5, and YAM
   :align: center
   :width: 100%

   Open-world reasoning, gesture-conditioned manipulation, and cross-embodiment physical deployment across Franka, ARX X5, and YAM.

Quick Start
-----------

- **Model Weights**: `RLinf/Lento-1.0 (Hugging Face) <https://huggingface.co/RLinf/Lento-1.0>`__
- **RPent Code Branch**: `RLinf/RPent (dev/rpent-lento) <https://github.com/RLinf/RPent/tree/dev/rpent-lento>`__
- **Real-World Robots**: `Single-Arm Franka <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/franka.rst>`__ | `Dual-Arm Franka <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/dual_franka.rst>`__ | `YAM <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/yam.rst>`__ | `ARX X5 <https://github.com/RLinf/RPent/blob/dev/rpent-lento/docs/source-en/rst_source/real_world_robots/arx5.rst>`__
- **Serving & Cloud-Edge**: `RUAInfer <https://github.com/RLinf/RUAInfer>`__ | `RLark <https://github.com/RLinf/RLark>`__

Citation
--------

.. code-block:: bibtex

   @article{zhang2026lento,
     title={Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces},
     author={Zhang, Yixian and Nie, Yi and Li, Zuojun and Zhang, Huanming and
             Wei, Jing and Hu, Zhipeng and Li, Wenbo and Zhou, Jiakai and
             Cheng, Ke and Fu, Xu and Chen, Zhijun and Zhu, Chunyang and
             Xu, Xin and Rao, Jiaji and Luo, Xi and Ke, Lei and Tang, Wenhao and
             Gu, Qiuyi and Chen, Xu and Ao, Rui and Li, Kangyu and
             Huang, Minhang and Chen, Chao and Miao, Yuzhuo and Zhang, Jialin and
             Wu, Baodong and Zhang, Quanlu and Li, Boxun and Ding, Wenbo and
             Wang, Yu and Gao, Feng and Yu, Chao},
     journal={arXiv preprint arXiv:2612.18627},
     year={2026},
     url={https://arxiv.org/abs/2612.18627}
   }
