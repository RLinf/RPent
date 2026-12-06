BEHAVIOR-1K
===========

Run the BEHAVIOR-1K radio task in RPent with the R1Pro robot and the released
RLinf Pi0.5 checkpoint.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: Planners

      Vision-capable API planner for this example

   .. grid-item-card:: Tasks

      Household manipulation from cached 2026 challenge instances

   .. grid-item-card:: Hardware

      Linux, NVIDIA RTX GPU, Python 3.11, Isaac Sim 5.1

Tasks
~~~~~

The 2026 BEHAVIOR Challenge covers 100 household tasks across seven scenes.
It includes 50 tasks from 2025 and 50 added in 2026. The
`official task catalog <https://behavior.stanford.edu/challenge/tasks/index.html>`_
lists the task descriptions, rooms, and demonstration videos.

.. list-table::
   :header-rows: 1

   * - Scene model
     - Task count
   * - ``house_single_floor``
     - 34
   * - ``house_double_floor_lower``
     - 32
   * - ``house_double_floor_upper``
     - 10
   * - ``restaurant_diner``
     - 8
   * - ``Rs_int``
     - 6
   * - ``hotel_suite_large``
     - 5
   * - ``office_cubicles_right``
     - 5

These examples use the lower floor of the two-story house.

.. list-table::
   :header-rows: 1

   * - Official task
     - Activity name
     - Goal
   * - `0 · Turn on the radio <https://behavior.stanford.edu/challenge/tasks/00_turning_on_radio.html>`_
     - ``turning_on_radio``
     - Switch on the radio on the living-room table.
   * - `1 · Pick up trash <https://behavior.stanford.edu/challenge/tasks/01_picking_up_trash.html>`_
     - ``picking_up_trash``
     - Collect three soda cans from the living room and put them in the kitchen trash can.
   * - `40 · Make microwave popcorn <https://behavior.stanford.edu/challenge/tasks/40_make_microwave_popcorn.html>`_
     - ``make_microwave_popcorn``
     - Move the bag from the kitchen counter into the microwave and heat it until the bag contains cooked popcorn.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Head and both wrist RGB views, 61 robot state values for Pi0.5, and scene queries for the planner.
   * - Action
     - ``vla_act`` predicts and executes a block of 23-value whole-body actions. ``move_to`` makes a wrist correction, and ``--enable-navigate-to`` exposes base navigation.
   * - Reward / success
     - The environment reports task success. The ``success`` field in ``result.json`` records that result when available.
   * - Task prompt
     - The environment supplies the task text. The planner may pass a subtask in ``vla_act``.

Installation and Resources
--------------------------

Run the steps in one Bash session from the RPent checkout. The example clones
RLinf under ``$HOME/rpent-behavior``. Use a dedicated RTX GPU and check the `Isaac Sim 5.1 requirements <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_
before installing. Install the CUDA toolkit and a C++ compiler for cuRobo.
The RPent environment runs the planner. The
`pinned RLinf checkout <https://github.com/Forging-ahead/RLinf/tree/4895b9f4aa770db516ed48f741d07e57894d9d0b>`_
provides the Python runtime for OmniGibson and the OpenPI worker.

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-install
   :end-before: .. behavior-assets

Download the robot models, scenes, cached task instances, and
`Pi0.5 checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_.
The dataset download can prompt for license acceptance.

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-assets
   :end-before: .. behavior-config

Run a Task
----------

Create a single-environment YAML from the RLinf preset and select cached
radio instance 303. For another activity, use its task YAML and a cached
instance for that task.

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-config
   :end-before: .. behavior-run

Set your API credentials and export ``RPENT_BEHAVIOR_PLANNER_MODEL`` to the
provider-prefixed name of an image-capable model, following
:doc:`../guides/configure_planner`. Run RPent from the same checkout and shell.
The example selects GPU 0. Change ``CUDA_VISIBLE_DEVICES`` to use another
dedicated GPU.

.. include:: ../../../_behavior_first_run.rst
   :start-after: .. behavior-run
   :end-before: .. behavior-end

View Results
------------

Check ``$RPENT_BEHAVIOR_WORK/radio303/states.json`` for a recorded ``vla_act``
with a positive ``executed_actions`` count and saved camera views. This
confirms that the model sent an action and the simulator stepped.

Open ``result.json`` to check the task result. ``success: true`` records
native environment success. An episode can also reach its time limit and
report ``truncated: true``. If the run stops before an environment outcome
is available, ``success`` is ``null``. Inspect ``run.log``,
``env_server.log``, and ``vla_server.log`` for early failures.
