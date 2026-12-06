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

.. list-table::
   :header-rows: 1

   * - Task
     - Goal
   * - Turn on the radio
     - Turn on the radio in the living room. The steps below use instance 303.
   * - Other evaluation tasks
     - Make microwave popcorn or collect soda cans into a trash bin using the corresponding task YAML and cached instances.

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

Create a single-environment radio YAML from the RLinf preset and select the
official cached instance.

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
