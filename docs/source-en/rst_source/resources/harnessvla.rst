Harness VLA
===========

*Steering Frozen VLAs into Reliable Manipulation Primitives via
Memory-Guided Agents*

**Resources:** `Paper <https://arxiv.org/abs/2607.08448>`_ | `Project Page
<https://harnessvla.github.io/>`_ | `Code <https://github.com/RLinf/RPent>`_

Overview
--------

Harness VLA is RPent's first paper. It wraps a frozen vision-language-action
(VLA) model as a retryable contact primitive orchestrated by a memory-guided
Agentic Planner. Although π\ :sub:`RLinf` achieves 95.3% success on standard
LIBERO, it drops to 50.0% on LIBERO-PRO under perturbations—most failures stem
from acting on the wrong target, from an unfavorable state, or at the wrong
stage of a long-horizon task.

Instead of training a larger VLA, Harness VLA pairs the frozen VLA with a
small, fixed library of Analytic Primitives under the Agentic Planner. The
planner re-grounds the task, stages suitable local conditions for the VLA,
checks physical outcomes, and reorganizes execution after a failure.

With frozen VLA weights and a fixed primitive library, Harness VLA reaches
**82.4%** success on LIBERO-PRO with Opus-4.7 (**92.63%** with GPT-6 Astra),
**57.2%** on RoboCasa365 with GPT-5.5 (**59.20%** with GPT-6 Astra), and
**58.4%** on RoboTwin C2R with Opus-4.7, and transfers to dual-Franka robots for
online adaptation and :doc:`Flash Mode <../guides/flash>` execution.

.. figure:: ../../../_static/harnessvla/scheme.png
   :alt: Overview of the Harness VLA framework, benchmark gains, and dual-Franka adaptations
   :align: center
   :width: 100%

   System overview: the memory-guided Agentic Planner composes frozen VLA
   contact skills with Analytic Primitives, while the bottom panels contrast
   fullshot basket placement with dual-Franka target redirection, visual
   sorting, grasp recovery, and ordered placement.

Framework
---------

Harness VLA coordinates three components:

* **Agentic Planner.** A coding agent interprets the task and current RGB-D
  observations, rebinds target objects and regions, checks physical outcomes,
  and selects, sequences, or retries primitives.
* **Action Primitives.** Two primitive types encapsulate robot capabilities for
  the planner:

  * **Analytic Primitives.** Non-contact primitives handle staging, spatial
    transport, pose adjustment, gripper control, navigation, and release.
  * **VLA Primitive.** The frozen VLA handles contact-rich skills such as
    irregular-object grasping, constrained placement, button pressing, and
    operating drawers and doors. When an attempt falls short, the planner checks
    RGB-D feedback and adjusts the robot state before retrying.
* **Memory.** Task-Specific Memory stores validated execution strategies as
  parameterized primitive compositions for target and spatial rebinding;
  Global Memory records cross-task success patterns, failure modes, and
  recovery rules.

During exploration on a single seed task instance, the Agentic Planner finds
how to divide work between Analytic Primitives and the VLA, then writes
validated strategies and recovery rules into both memories. At deployment, it
combines those memories with live observations to rebind targets and spatial
parameters when instructions or layouts change.

For tasks with a fixed subgoal order, Harness VLA can also compile validated
trajectories into object-anchored task cards for :doc:`Flash Mode
<../guides/flash>`. At deployment, a VLM localizes the anchors in RGB-D views
to update relative waypoints and replay the primitive sequence without online
planner calls.

Results
-------

Evaluations cover four benchmark suites: standard and perturbed tabletop
manipulation, household-kitchen long-horizon tasks, and clean-to-randomized
bimanual transfer. The table below reports paper results across Opus-4.7,
GPT-5.5, and GPT-6 Astra; ongoing repository runs and expanded model matrices
appear in the :doc:`Leaderboard <../leaderboard/performance>`.

.. list-table:: Representative Harness VLA simulation results across planners
   :header-rows: 1
   :widths: 15 29 17 13 13 13

   * - Benchmark
     - Evaluation protocol
     - Frozen VLA
     - Opus-4.7
     - GPT-5.5
     - GPT-6 Astra (low)
   * - LIBERO
     - 4 standard suites (400 rollouts, 40 tasks × 10 seeds)
     - π\ :sub:`RLinf`: 95.3%
     - **96.0%** (384/400)
     - —
     - —
   * - LIBERO-PRO
     - 8 perturbed Task/Swap suites (800 rollouts, 80 tasks × 10 seeds)
     - π\ :sub:`RLinf`: 50.0%
     - 82.4%
     - 72.1%
     - **92.63%** (741/800)
   * - RoboCasa365
     - Target50 splits (250 rollouts, 50 tasks × 5 held-out seeds)
     - RLDX-1: 30.0%
     - 48.8%
     - 57.2%
     - **59.20%** (148/250)
   * - RoboTwin C2R
     - Clean-to-randomized transfer (250 rollouts, 50 tasks × 5 seeds)
     - LingBot-VLA: 50.4%
     - **58.4%**
     - 58.0%
     - —

On standard LIBERO, Harness VLA with Opus-4.7 reaches 96.0% overall success
(100.0% on Object and 93.0% on LIBERO-10), matching the 95.3% of the frozen
π\ :sub:`RLinf` policy. On LIBERO-PRO, Opus-4.7 reaches 82.4%, exceeding RATS
(43.8%) and Cap-X (18.2%), which report only the six non-LIBERO-10 suites. With
Codex and GPT-6 Astra at low reasoning effort, LIBERO-PRO rises to **92.63%**
(741/800): 100.0% on Spatial-T, 98.0% on Spatial-S, 100.0% on Object-T, 99.0%
on Object-S, 88.0% on Goal-T, 99.0% on Goal-S, 85.0% on LIBERO-10-T (Long-T),
and 72.0% on LIBERO-10-S (Long-S). At the same low reasoning effort without
the VLA or Analytic Primitives, GPT-6 Astra reaches 38% on Long-T and 28% on
Long-S when issuing direct end-effector pose increments and gripper commands.

On RoboCasa365 (90 Atomic-Seen, 80 Composite-Seen, and 80 Composite-Unseen
rollouts across held-out seeds s1–s5, with s0 reserved for exploration),
GPT-5.5 raises overall success from 30.0% (RLDX-1) to 57.2% (92.2% Atomic-Seen,
61.3% Composite-Seen, 13.8% Composite-Unseen). GPT-6 Astra at low reasoning
effort reaches **59.20%** (148/250) overall and **42.50%** on Composite-Unseen
(87.78% Atomic-Seen, 43.75% Composite-Seen); a non-VLA GPT-6 Astra agent in
the same framework reaches 30.00% overall (51.11% Atomic-Seen, 18.75%
Composite-Seen, 17.50% Composite-Unseen), 29.20 percentage points lower. The
:doc:`Leaderboard <../leaderboard/performance>` separately tracks the
repository's 340-cell Target50 protocol. On RoboTwin C2R, Harness VLA transfers
Task-Specific Memory distilled from one ``demo_clean`` seed directly to five
``demo_randomized`` seeds per task without randomized-setting exploration.

Ablation studies isolate each component:

* **Memory ablation.** On LIBERO-PRO Long with GPT-5.6, Task-Specific Memory
  alone raises success from 44.5% (no memory) to 56.5%, Global Memory alone
  reaches 55.0%, and using both reaches 62.5% (68.0% Task, 57.0% Swap).
* **Planner re-staging and retry.** Across 58 LIBERO-PRO segments where the VLA
  grasped its target after planner pose or gripper adjustments, skipping those
  adjustments and directly repeating the preceding VLA call drops grasp success
  from 100% (58/58) to 69.0% (40/58).
* **Flash Mode replay.** Replaying compiled task cards on LIBERO-PRO solves
  **72.63%** (581/800) with 56.17 s mean source-episode tool duration (using
  same-seed max-card selection across the 10-seed batch and counting two
  missing-card tasks as 0/10)—falling between Codex without reasoning (62.50%)
  and Codex with high reasoning (78.50%). See :doc:`Flash Mode
  <../guides/flash>` for details.

Real-World Deployment
---------------------

Real-world experiments run on two dual-Franka setups (see :doc:`Dual-Arm Franka
<../real_world_robots/dual_franka>` and the videos in :doc:`Dual-Arm Franka
Demos <../real_world_demos/franka>`). Base and wrist cameras supply policy
observations, a calibrated RealSense D455 provides metric 3D localization, and
Codex with GPT-5.5 orchestrates a frozen π\ :sub:`0.5` desk-clearing policy
trained on a fixed grasp–handoff–placement routine (compared below against the
standalone fullshot VLA running end-to-end without Harness VLA).

Across nine online trials (three per task), the standalone fullshot VLA repeats
its learned basket-placement routine and fails every task (0/3 each). Using
the same frozen contact skills, online Harness VLA succeeds in 7/9 trials:

.. list-table:: Dual-Franka online adaptation trials (3 trials per method per task)
   :header-rows: 1
   :widths: 22 48 15 15

   * - Task
     - Objective beyond learned routine
     - Harness VLA
     - Fullshot VLA
   * - Target redirection
     - Redirect both bowls into a cardboard box
     - **3/3**
     - 0/3
   * - Ordered placement
     - Transfer the green plate before the blue plate
     - **2/3**
     - 0/3
   * - Visual sorting
     - Route dirty-marked bowls to the basket and clean bowls to the box
     - **2/3**
     - 0/3

.. figure:: ../../../_static/harnessvla/dual_franka_online.png
   :alt: Dual-Franka comparison between fullshot VLA basket placement and online Harness VLA adaptation
   :align: center
   :width: 100%

   From the learned routine to online adaptation. Each row reads left to right:
   fullshot VLA executes grasp–handoff–basket placement, while online Harness
   VLA redirects bowls to a cardboard box, transfers the green plate before the
   blue plate, sorts bowls by a visible dirty marker, and inspects and retries a
   missed grasp.

On a second dual-Franka setup, :doc:`Flash Mode <../guides/flash>` executes
compiled task cards without online planning to compose the same frozen contact
skills into pouring steel beads into a receiving bowl and wiping a held plate
with a sponge before stowing the plate.

.. figure:: ../../../_static/harnessvla/dual_franka_flash.png
   :alt: Dual-Franka comparison between fullshot VLA bin placement and Flash Mode task-card compositions
   :align: center
   :width: 100%

   From the learned routine to Flash composition. Top row: fullshot VLA repeats
   grasp–handoff–bin placement. Middle and bottom rows: Flash Mode executes
   task cards without online planning to pour steel beads into a receiving bowl
   and wipe a held plate with a sponge before stowing it.

Quick Start
-----------

Use each tutorial for setup and run commands, and match historical reproduction
runs with their paired code and data revisions:

* **LIBERO:** :doc:`Tutorial <../simulators/libero>` —
  `reproduce/libero <https://github.com/RLinf/RPent/tree/reproduce/libero>`_
* **RoboCasa:** :doc:`Tutorial <../simulators/robocasa>` — Task-Specific + Global Memory evaluation on ``main``
* **RoboTwin:** :doc:`Tutorial <../simulators/robotwin>` —
  `reproduce/robotwin <https://github.com/RLinf/RPent/tree/reproduce/robotwin>`_

The ``reproduce/libero`` and ``reproduce/robotwin`` branches keep their
original resource-loading code and are not verified against the archived
Hugging Face ``reproduce/memory`` branch.

Citation
--------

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
