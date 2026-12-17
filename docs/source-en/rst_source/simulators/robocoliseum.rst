RoboColiseum
============

Run dual-arm Genie Sim G2 tabletop manipulation tasks in Isaac Sim 6.2 with Molmo 3D grounding.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      None. The planner controls both arms, grippers, and waist yaw with Python.
   .. grid-item-card:: Planners

      ``stateless`` (``api`` or ``codex`` backend).
   .. grid-item-card:: Tasks

      Genie Sim G2 tabletop manipulation configs (default ``g2op_if_pick_block_color``).
   .. grid-item-card:: Hardware

      Linux, an NVIDIA GPU for Isaac Sim 6.2 (``--sim-gpu``), ``nono``, and a Molmo GPU endpoint.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Suite
     - Description
   * - Genie Sim G2 tabletop
     - Select a task config (``--robocoliseum-task``), layout instance (``--robocoliseum-instance``), instruction index (``--robocoliseum-episode``), and seed (``--seed``).

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Native RGB images from three calibrated cameras (``head``, ``left_wrist``, ``right_wrist``). ``data.state()`` and ``data.read(ref)`` provide arm/waist state, waist-aligned base axes, reference grasp orientations, depth maps, and calibration. G2 exposes no finger-contact sensors, so each arm's ``contact`` entry reports ``available: false``; that does not mean the gripper is empty. The semantic map is enabled by default.
   * - Action
     - ``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``, ``robo.move_torso``, ``robo.parallel``, ``robo.ground`` (Molmo), and ``robo.finish``.
   * - Reward / success
     - Genie Sim evaluates the ``E2E`` score on the paused frame after the action. RPent accepts ``robo.finish(status="success")`` only if ``task_success`` is true and records the final verdict in ``result.json`` as ``environment_success``.
   * - Task prompt
     - Loaded from the selected Genie Sim task's ``instructions.json`` entry.

Installation and Resources
--------------------------

Use Linux with Python 3.12. Install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`) or start a RUAInfer server (`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_), and install the RoboColiseum robot component from the RPent checkout.

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum
   source .venv-robocoliseum/bin/activate

Prepare a separate Genie Sim runtime with Isaac Sim 6.2 and the task assets; its Python interpreter must be able to import ``geniesim_benchmark``, or the environment server stops at startup. Point ``ROBOCOLISEUM_PYTHON`` (the default for ``--robocoliseum-python``) at that interpreter; RPent launches the environment server with it. Genie Sim reads the assets from ``GENIESIM_ASSETS_PATH``.

.. code-block:: bash

   export ROBOCOLISEUM_PYTHON=/path/to/geniesim/bin/python
   export GENIESIM_ASSETS_PATH=/path/to/geniesim/assets

Run a Task
----------

Start the RUAInfer services for the API planner, async observer, Molmo grounder and FastPerception segmenter, then pass each endpoint URL to run the default task:

.. code-block:: bash

   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --planner-url http://127.0.0.1:18000/v1 --planner-model Qwen3.8-27B \
     --observer-url http://127.0.0.1:18000/v1 --observer-model Qwen3.8-27B \
     --grounder-url http://127.0.0.1:18001 --segmenter-url http://127.0.0.1:18002 \
     --async-observer --pointing-mode molmo --map \
     --robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

Molmo grounding (``--pointing-mode molmo``) is always on, since ``--pointing-mode`` accepts only ``molmo``, and the semantic map (``--map``) is on by default. The run stops at startup if no grounder is configured, or if the map is on and no segmenter is configured. Exploration mode (``--explore``) is not supported. Adjust the run with these flags:

- **Planner backend**: use ``--stateless-backend codex`` for Codex instead of the API backend.
- **Observer**: to disable the async observer, replace ``--async-observer`` with ``--no-async-observer`` (or omit ``--observer-url`` and ``--observer-model``).
- **Semantic map**: replace ``--map`` with ``--no-map`` and omit ``--segmenter-url`` to run without the semantic map.
- **Arm and step budget**: ``--arm`` sets the arm for single-arm actions that omit ``arm`` (default ``right``), and ``--max-episode-steps`` caps the episode at 6000 control steps by default.

.. dropdown:: Optional: Running Environment Server
   - **Running environment server**: to reuse a RoboColiseum HTTP service that is already running at ``<url>``, replace ``--robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0`` with ``--env-endpoint <url>``. The GPU is the one chosen when that server was started, and RPent stops at startup unless the server was launched with the same task config, layout instance, instruction index, seed and step budget.

View Results
------------

The default output directory is ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/``, named by start time, task config, layout instance, instruction index and random seed:

- ``result.json``: ``environment_success`` holds the native Genie Sim verdict, with its status fields in ``metrics.native_task_status``. It is ``null`` when the run stops uncleanly or no verdict was recorded.
- ``stateless/report.json``, ``code_policy/`` and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
- ``robocoliseum_env_server.log``: environment server log, written when RPent launches the server itself.
