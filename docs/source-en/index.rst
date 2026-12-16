.. _home:

Welcome to RPent
================

.. raw:: html

   <div class="rpent-hero">
     <img class="rpent-hero-logo" src="https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png" alt="RPent" />
     <h1 class="rpent-hero-title">Welcome to RPent</h1>
     <p class="rpent-hero-subtitle">Recursive Physical Agent Framework for Continually Evolving Embodied AI</p>
   </div>

RPent (Recursive Physical Agent) is an open-source framework for building embodied agents that continually evolve through recursive interaction with the physical world. It supports different foundation models and integrates perception, reasoning, memory, execution, and self-evolution in a unified agent framework. Through ongoing interaction, agents reflect on and adjust their behavior, accumulate experience, and develop new capabilities beyond their initial design.

Choose Your Path
----------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Quick Start
      :link: rst_source/get_started/quickstart
      :link-type: doc

      Install RPent, run a LIBERO-PRO task, and inspect the result.

   .. grid-item-card:: Introduction to RPent
      :link: rst_source/get_started/overview
      :link-type: doc

      Learn how planning, perception, actions, and memory work together.

   .. grid-item-card:: Memory and Exploration
      :link: rst_source/guides/memory
      :link-type: doc

      Use published experience or build memory through exploration.

   .. grid-item-card:: Leaderboard
      :link: rst_source/leaderboard/index
      :link-type: doc

      Compare reported success rates, runtime, and token costs.

   .. grid-item-card:: Real-World Demos
      :link: rst_source/real_world_demos/franka
      :link-type: doc

      Watch dual-arm Franka tasks and follow the deployment guide.

   .. grid-item-card:: Extend RPent
      :link: rst_source/development/architecture
      :link-type: doc

      Understand the execution flow and add robots, tools, or planners.

Why RPent
---------

.. list-table::
   :header-rows: 1

   * - Strength
     - What it gives you
   * - Model-agnostic
     - Pair any foundation model planner (API, Claude Code, Codex, Gemini CLI, OpenCode, or Flash Mode) with the same robot toolkit.
   * - Unified embodied loop
     - Combine perception, reasoning, action primitives, VLA execution, and task memory across simulators and real-world robots.
   * - Self-evolving
     - Reflect on execution, build persistent task memory through exploration, and turn collected trajectories into stronger policies with the data flywheel.

See :doc:`Installation <rst_source/get_started/installation>` for component setup, or jump to a simulator (:doc:`LIBERO <rst_source/simulators/libero>`, :doc:`RoboCasa365 <rst_source/simulators/robocasa>`, :doc:`RoboTwin <rst_source/simulators/robotwin>`, :doc:`MetaWorld <rst_source/simulators/metaworld>`, :doc:`RoboDojo <rst_source/simulators/robodojo>`, :doc:`RoboLab <rst_source/simulators/robolab>`, :doc:`EFE <rst_source/simulators/efe>`) or real robot (:doc:`Single-Arm Franka <rst_source/real_world_robots/franka>`, :doc:`Dual-Arm Franka <rst_source/real_world_robots/dual_franka>`, :doc:`YAM <rst_source/real_world_robots/yam>`).

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Get Started

   Introduction to RPent <rst_source/get_started/overview>
   Installation <rst_source/get_started/installation>
   Quick Start <rst_source/get_started/quickstart>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Leaderboard

   Performance <rst_source/leaderboard/performance>
   Time & Token Costs <rst_source/leaderboard/time-token-costs>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Real-World Demos

   Dual-Arm Franka <rst_source/real_world_demos/franka>
   YAM <rst_source/real_world_demos/yam>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Guides

   Memory and Exploration <rst_source/guides/memory>
   Planner Configuration <rst_source/guides/configure_planner>
   Command-Line Reference <rst_source/guides/cli>
   Interactive Usage <rst_source/guides/dashboard>
   Flash Mode <rst_source/guides/flash>
   Code as Policy <rst_source/guides/code_as_policy>
   Trajectory Collection and Data Flywheel <rst_source/guides/flywheel>
   Remote Services and Parallel Runs <rst_source/guides/advanced_deployment>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Toolkits

   Action Primitives and Tools <rst_source/toolkits/overview>
   Embodied RGB-D Toolkit <rst_source/toolkits/rgbd>
   External MCP Tools <rst_source/toolkits/mcp>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Simulators

   LIBERO <rst_source/simulators/libero>
   RoboCasa365 <rst_source/simulators/robocasa>
   RoboTwin <rst_source/simulators/robotwin>
   MetaWorld <rst_source/simulators/metaworld>
   RoboDojo <rst_source/simulators/robodojo>
   RoboLab <rst_source/simulators/robolab>
   Embodied First Exam <rst_source/simulators/efe>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Real-World Robots

   Single-Arm Franka <rst_source/real_world_robots/franka>
   Dual-Arm Franka <rst_source/real_world_robots/dual_franka>
   YAM <rst_source/real_world_robots/yam>
   SO-101 <rst_source/real_world_robots/so101>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Concepts & Development

   Architecture and Execution <rst_source/development/architecture>
   Core Interfaces <rst_source/development/interfaces>
   Memory Design <rst_source/development/memory>
   Add a Robot or Simulator <rst_source/development/add_robot>
   Add an Action Primitive <rst_source/development/add_primitive>
   Add an Action Model <rst_source/development/add_action_model>
   Add a Planner <rst_source/development/add_planner>
   Testing and CI <rst_source/development/testing>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Resources

   Harness VLA <rst_source/resources/harnessvla>
   Lento 1.0 <rst_source/resources/lento>
   Contributing <rst_source/resources/contributing>
   v0.1 Release Notes <rst_source/resources/release_v0.1>
