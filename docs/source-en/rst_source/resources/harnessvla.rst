Harness VLA
===========

*Steering Frozen VLAs into Reliable Manipulation Primitives via
Memory-Guided Agents*

**Resources:** `Paper <https://arxiv.org/abs/2607.08448>`_ | `Project Page
<https://harnessvla.github.io/>`_ | `Code <https://github.com/RLinf/RPent>`_

Overview
--------

Modern vision-language-action (VLA) models perform strongly on standard robot
benchmarks, yet can degrade sharply when instructions, target bindings, or
spatial layouts change. π\ :sub:`RLinf` achieves 95.3% success on standard
LIBERO but drops to 50.0% on LIBERO-PRO under perturbations. Many such failures
do not arise because the VLA cannot grasp or place an object. Instead, the
model applies a locally plausible action to the wrong target, from an
unfavorable state, or at the wrong stage of a long-horizon task.

Harness VLA shifts the question from how to train a larger VLA to how an
existing VLA should be organized and invoked. It turns the frozen VLA into a
retryable primitive for contact-rich manipulation, while an Agentic Planner
combines it with a small, fixed library of Analytic Primitives. The planner
re-grounds the task, creates suitable local conditions for the VLA, checks the
physical outcome, and reorganizes execution after a failure. The VLA weights
remain frozen throughout.

Harness VLA is RPent's first publication. Without updating the VLA or expanding
the primitive library during deployment, it reaches **82.4%** success on
LIBERO-PRO with Opus-4.7 (**92.63%** with GPT-6 Astra), **57.2%** on
RoboCasa365 with GPT-5.5 (**59.20%** with GPT-6 Astra), and **58.4%** on
RoboTwin C2R with Opus-4.7.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/scheme.png
   :alt: Overview of the Harness VLA framework
   :align: center
   :width: 100%

   Overview of the Harness VLA framework. Scores and model
   configurations are listed under Results below.

Framework
---------

Harness VLA organizes the planner, Action Primitives, and two forms of memory
within a unified framework:

* **Agentic Planner.** A coding agent interprets the task and current RGB-D
  observations, rebinds target objects and regions, checks execution feedback,
  and selects, sequences, or retries the available primitives.
* **Action Primitives.** RPent encapsulates different robot capabilities as
  Action Primitives that the planner can invoke. Harness VLA primarily combines
  the following two types:

  * **Analytic Primitives.** A fixed set of Analytic Primitives handles
    non-contact operations such as staging, spatial transport, pose adjustment,
    gripper control, navigation, and release, complementing the contact-rich
    operations handled by the VLA.
  * **VLA Primitive.** Harness VLA turns the frozen VLA into an Action Primitive
    that the Agentic Planner can invoke flexibly. It handles contact-rich
    operations such as irregular-object grasping, constrained placement, button
    pressing, and interaction with articulated mechanisms such as drawers and
    doors. After each execution, the Agentic Planner checks the outcome from the
    latest RGB-D observations and, when needed, adjusts the robot state for a
    more targeted attempt.
* **Memory.** Task-Specific Memory distills validated execution strategies into
  parameterized compositions of Action Primitives, allowing the Agentic Planner
  to rebind targets and spatial parameters from current observations. Global
  Memory captures reusable success patterns, failure modes, and recovery
  strategies across tasks to guide subsequent planning.

During exploration, the Agentic Planner starts from a single seed task instance
to discover an effective division of labor between Analytic Primitives and the
VLA, then distills successful execution strategies and recovery experience into
Task-Specific Memory and Global Memory. At deployment time, the Agentic Planner
combines these memories with live observations to dynamically rebind targets
and spatial parameters, allowing validated strategies to adapt to changes in
target bindings and spatial layouts.

Results
-------

Harness VLA is evaluated across standard and perturbed tabletop manipulation,
household-kitchen long-horizon tasks, and clean-to-randomized bimanual
manipulation. Representative paper results are summarized below; current model
comparisons and updated reproduction results are in the
:doc:`Leaderboard <../leaderboard/performance>`.

.. list-table:: Representative Harness VLA results
   :header-rows: 1
   :widths: 24 34 42

   * - Benchmark
     - Evaluation setting
     - Reported success rate
   * - LIBERO
     - Standard task suites
     - Harness VLA / Opus-4.7: **96.0%**; π\ :sub:`RLinf`: 95.3%
   * - LIBERO-PRO
     - Perturbed tabletop manipulation
     - Harness VLA / GPT-6 Astra: **92.63%**; Opus-4.7: **82.4%**; π\ :sub:`RLinf`: 50.0%
   * - RoboCasa365
     - Household-kitchen manipulation
     - Harness VLA / GPT-6 Astra: **59.20%**; GPT-5.5: **57.2%**; RLDX-1: 30.0%
   * - RoboTwin C2R
     - Clean-to-randomized bimanual manipulation
     - Harness VLA / Opus-4.7: **58.4%**; LingBot-VLA: 50.4%

Harness VLA / Opus-4.7 reaches 96.0% success on standard LIBERO, comparable to
the 95.3% of π\ :sub:`RLinf`, and 82.4% on LIBERO-PRO (**92.63%** with GPT-6
Astra), outperforming π\ :sub:`RLinf` at 50.0%. Cap-X and RATS report only six
suites; their available suite scores are shown separately in the Leaderboard's
full results table. On RoboCasa365, Harness VLA raises the task-weighted overall
success rate from 30.0% with RLDX-1 to 57.2% with GPT-5.5 and **59.20%** with
GPT-6 Astra. On RoboTwin C2R, Harness VLA / Opus-4.7
reaches 58.4%, outperforming LingBot-VLA at 50.4%. These gains come from three
complementary mechanisms: semantic re-grounding by the planner, sparse and
targeted VLA retries after restaging, and Analytic Primitives that isolate
non-contact execution.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/robodojo_leaderboard.png
   :alt: RPent-HarnessVLA averaged 76.85 points and 71.81% success.
   :align: center
   :width: 100%

   RPent-HarnessVLA / GPT-6.2 Astra results on the
   `RoboDojo Agent Track <https://robodojo-benchmark.com/leaderboard/>`_.

Real-World Deployment
---------------------

On dual-Franka robots with a frozen π\ :sub:`0.5` desk-clearing policy, running
the VLA directly repeats its learned grasp–handoff–basket-placement routine
(0/3 across all three adaptation tasks), whereas online Harness VLA redirects
bowls to a box (**3/3**), places the green plate before the blue plate (**2/3**),
sorts bowls by a visible dirty marker (**2/3**), and recovers from missed
grasps.

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/dual_franka_online.png
   :alt: Dual-Franka online adaptation results
   :align: center
   :width: 100%

   Online adaptation on dual-Franka robots compared with direct frozen-VLA
   execution (top row).

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/rpent/harnessvla/dual_franka_flash.png
   :alt: Dual-Franka Flash Mode composition results
   :align: center
   :width: 100%

   :doc:`Flash Mode <../guides/flash>` task-card replay on dual-Franka robots for pouring steel beads
   and wiping and storing a held plate without online planning.

Quick Start
-----------

The following links identify the documented code entry points. See each
tutorial for setup and commands, and retain the code/data pairing of historical
reproduction runs.

* **LIBERO:** :doc:`Tutorial <../simulators/libero>` —
  `reproduce/libero <https://github.com/RLinf/RPent/tree/reproduce/libero>`_
* **RoboCasa:** :doc:`Tutorial <../simulators/robocasa>` — task-specific + global memory evaluation on ``main``
* **RoboTwin:** :doc:`Tutorial <../simulators/robotwin>` —
  `reproduce/robotwin <https://github.com/RLinf/RPent/tree/reproduce/robotwin>`_

The HF ``reproduce/memory`` branch preserves its historical layout. The LIBERO
and RoboTwin branches above retain their own resource-loading code; these
links do not establish a newly verified run against the archived HF branch.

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
