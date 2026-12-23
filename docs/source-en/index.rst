.. _home:

Welcome to RPent
================

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_logo.png
   :alt: RPent
   :class: rpent-home-logo

RPent (Recursive Physical Agent) is an open-source framework for building embodied agents that continually evolve through recursive interaction with the physical world. It supports different foundation models and integrates perception, reasoning, memory, execution, and self-evolution in a unified agent framework. Through ongoing interaction, agents reflect on and adjust their behavior, accumulate experience, and develop new capabilities beyond their initial design.

.. grid:: 1 1 2 2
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

      Explore real-world demos for Franka, YAM and ARX5.

   .. grid-item-card:: Extend RPent
      :link: rst_source/development/architecture
      :link-type: doc

      Understand the execution flow and add robots, tools, or planners.

See :doc:`Installation <rst_source/get_started/installation>` for component setup, or jump to a simulator (:doc:`LIBERO <rst_source/simulators/libero>`, :doc:`RoboCasa365 <rst_source/simulators/robocasa>`, :doc:`RoboTwin <rst_source/simulators/robotwin>`, :doc:`RoboDojo <rst_source/simulators/robodojo>`, :doc:`RoboLab <rst_source/simulators/robolab>`, :doc:`EFE <rst_source/simulators/efe>`, :doc:`RoboPaint <rst_source/simulators/robopaint>`, :doc:`VLABench <rst_source/simulators/vlabench>`, :doc:`RoboColiseum <rst_source/simulators/robocoliseum>`) or real robot (:doc:`Single-Arm Franka <rst_source/real_world_robots/franka>`, :doc:`Dual-Arm Franka <rst_source/real_world_robots/dual_franka>`, :doc:`YAM <rst_source/real_world_robots/yam>`, :doc:`ARX5 <rst_source/real_world_robots/arx5>`).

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

   Single-Arm Franka <rst_source/real_world_demos/single_franka>
   Dual-Arm Franka <rst_source/real_world_demos/franka>
   YAM <rst_source/real_world_demos/yam>
   ARX5 <rst_source/real_world_demos/arx5>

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
   PyRUA Mode <rst_source/guides/pyrua>
   Lento Mode <rst_source/guides/lento>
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
   RoboDojo <rst_source/simulators/robodojo>
   RoboLab <rst_source/simulators/robolab>
   Embodied First Exam <rst_source/simulators/efe>
   RoboPaint <rst_source/simulators/robopaint>
   VLABench <rst_source/simulators/vlabench>
   RoboColiseum <rst_source/simulators/robocoliseum>

.. toctree::
   :maxdepth: 2
   :includehidden:
   :titlesonly:
   :hidden:
   :caption: Real-World Robots

   Single-Arm Franka <rst_source/real_world_robots/franka>
   Single-Arm Franka (Native FR3) <rst_source/real_world_robots/franka_lento>
   Dual-Arm Franka <rst_source/real_world_robots/dual_franka>
   YAM <rst_source/real_world_robots/yam>
   Dual-Arm ARX5 <rst_source/real_world_robots/arx5>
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
   Contributing <rst_source/resources/contributing>
   v0.1 Release Notes <rst_source/resources/release_v0.1>
