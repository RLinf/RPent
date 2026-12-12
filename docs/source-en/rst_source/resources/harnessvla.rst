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

.. figure:: ../../../_static/harnessvla/scheme.png
   :alt: Overview of the Harness VLA framework
   :align: center
   :width: 100%

   Overview of the Harness VLA framework, benchmark results, primitive
   composition, and dual-Franka real-world adaptations. Detailed scores and
   model configurations are listed under Results below.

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

For tasks with a fixed subgoal order, Flash Mode organizes validated execution
workflows into object-anchored task cards (Flash plans), updating relative
waypoints from visual localization at deployment time and replaying the
sequence without online planning.

Results
-------

Harness VLA is evaluated across standard and perturbed tabletop manipulation,
household-kitchen long-horizon tasks, and clean-to-randomized bimanual
manipulation. Representative paper results are summarized below; ongoing model
comparisons and updated reproduction results are in the
:doc:`Leaderboard <../leaderboard/performance>`.

.. list-table:: Representative Harness VLA results
   :header-rows: 1
   :widths: 20 28 52

   * - Benchmark
     - Evaluation setting
     - Reported success rate
   * - LIBERO
     - Standard task suites
     - Harness VLA / Opus-4.7: **96.0%**; π\ :sub:`RLinf`: 95.3%
   * - LIBERO-PRO
     - Perturbed tabletop manipulation
     - Harness VLA / GPT-6 Astra: **92.63%**; Opus-4.7: **82.4%**; GPT-5.5: **72.1%**; π\ :sub:`RLinf`: 50.0%
   * - RoboCasa365
     - Household-kitchen manipulation
     - Harness VLA / GPT-6 Astra: **59.20%**; GPT-5.5: **57.2%**; Opus-4.7: **48.8%**; RLDX-1: 30.0%
   * - RoboTwin C2R
     - Clean-to-randomized bimanual manipulation
     - Harness VLA / Opus-4.7: **58.4%**; GPT-5.5: **58.0%**; LingBot-VLA: 50.4%

Harness VLA / Opus-4.7 reaches 96.0% success on standard LIBERO, comparable to
the 95.3% of π\ :sub:`RLinf`. On LIBERO-PRO, Opus-4.7 reaches 82.4% and GPT-6
Astra (low reasoning) reaches 92.63% (741/800), outperforming π\ :sub:`RLinf`
at 50.0%; Cap-X and RATS report only six suites, and their available suite
scores are shown separately in the Leaderboard's full results table. Replaying
task cards in Flash Mode without online planning reaches 72.63% (581/800) on
LIBERO-PRO. On RoboCasa365 (250 rollouts across five held-out seeds per task),
Harness VLA raises overall success from 30.0% with RLDX-1 to 57.2% with GPT-5.5
and 59.20% (148/250) with GPT-6 Astra, including 42.50% on Composite-Unseen. On
RoboTwin C2R, Harness VLA / Opus-4.7 reaches 58.4%, outperforming LingBot-VLA
at 50.4%. These gains come from three complementary mechanisms: semantic
re-grounding by the planner, sparse and targeted VLA retries after re-staging,
and Analytic Primitives that isolate non-contact execution.

Real-World Deployment
---------------------

Harness VLA is also evaluated on dual-Franka hardware using base and wrist
cameras for policy observations, a calibrated RealSense D455 for 3D
localization, and Codex (GPT-5.5) to orchestrate a frozen π\ :sub:`0.5`
desk-clearing policy trained on a fixed grasp–handoff–basket-placement routine.
Across three online adaptation tasks (three trials per method per task),
running the frozen VLA directly repeats its learned basket-placement routine in
all nine trials, whereas Harness VLA adapts destination, placement order, and
visual sorting rules and recovers from missed grasps using the same frozen
contact skills.

.. list-table:: Dual-Franka online adaptation results
   :header-rows: 1
   :widths: 24 42 34

   * - Task
     - Evaluation setting
     - Successful trials
   * - Target redirection
     - Place bowls into a cardboard box
     - Harness VLA: **3/3**; Frozen VLA: 0/3
   * - Ordered placement
     - Transfer the green plate before the blue plate
     - Harness VLA: **2/3**; Frozen VLA: 0/3
   * - Visual sorting
     - Route marked dirty bowls to the basket and clean bowls to the box
     - Harness VLA: **2/3**; Frozen VLA: 0/3

.. figure:: ../../../_static/harnessvla/dual_franka_online.png
   :alt: Dual-Franka comparison between direct frozen VLA execution and online Harness VLA adaptation
   :align: center
   :width: 100%

   Online adaptation on dual-Franka robots. Direct frozen-VLA execution repeats
   grasp–handoff–basket placement (top row), while Harness VLA redirects bowls
   to a box, transfers the green plate before the blue plate, sorts bowls by a
   visible dirty marker, and inspects and retries a missed grasp.

In Flash Mode, replaying task cards without online planning composes the same
frozen contact skills into bimanual procedures for pouring steel beads into a
receiving bowl and wiping a held plate with a sponge before stowing it.

.. figure:: ../../../_static/harnessvla/dual_franka_flash.png
   :alt: Dual-Franka comparison between direct frozen VLA execution and Flash Mode task-card replay
   :align: center
   :width: 100%

   Flash Mode composition on dual-Franka robots. Direct frozen-VLA execution
   repeats grasp–handoff–bin placement (top row), while Flash Mode replays task
   cards to pour steel beads and wipe a held plate before stowing it.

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
* **Flash Mode:** :doc:`Tutorial <../guides/flash>` — task-card (Flash plan) generation and replay
* **Dual-Arm Franka:** :doc:`Tutorial <../real_world_robots/dual_franka>` — real-robot deployment and :doc:`demos <../real_world_demos/franka>`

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
