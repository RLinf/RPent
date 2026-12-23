RoboColiseum
============

Run dual-arm Genie Sim G2 tabletop manipulation tasks in Isaac Sim 6.2 in :doc:`Lento Mode <../guides/lento>`, with Molmo 3D grounding.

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

Use Linux with Python 3.12. Prepare the sandbox and inference services as described in :ref:`lento-prepare`, then install the RoboColiseum robot component from the RPent checkout.

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum
   source .venv-robocoliseum/bin/activate

Prepare a separate Genie Sim runtime with Isaac Sim 6.2 and the task assets; its Python interpreter must be able to import ``geniesim_benchmark``, or the environment server stops at startup. Point ``ROBOCOLISEUM_PYTHON`` (the default for ``--robocoliseum-python``) at that interpreter; RPent launches the environment server with it. Genie Sim reads the assets from ``GENIESIM_ASSETS_PATH``.

.. code-block:: bash

   export ROBOCOLISEUM_PYTHON=/path/to/geniesim/bin/python
   export GENIESIM_ASSETS_PATH=/path/to/geniesim/assets

Run a Task
----------

Run the default task against a RUAInfer server that offers the planner, observer, grounder and segmenter roles:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

RoboColiseum accepts only ``--pointing-mode molmo``. To change the planner backend, observer, semantic map or endpoints, see :ref:`lento-flags`. RoboColiseum also takes these flags:

- **Arm and step budget**: ``--arm`` sets the arm for single-arm actions that omit ``arm`` (default ``right``), and ``--max-episode-steps`` caps the episode at 6000 control steps by default.

.. dropdown:: Optional: A Running Environment Server

   To reuse a RoboColiseum HTTP service that is already running at ``<url>``, replace ``--robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0`` with ``--env-endpoint <url>``. The GPU is the one chosen when that server was started, and RPent stops at startup unless the server was launched with the same task config, layout instance, instruction index, seed and step budget.

View Results
------------

The default output directory is ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/``, named by start time, task config, layout instance, instruction index and random seed:

- ``result.json``: ``environment_success`` holds the native Genie Sim verdict, with its status fields in ``metrics.native_task_status``. It is ``null`` when the run stops uncleanly or no verdict was recorded.
- ``robocoliseum_env_server.log``: environment server log, written when RPent launches the server itself.

For the planner and cell records, see :ref:`lento-results`.
