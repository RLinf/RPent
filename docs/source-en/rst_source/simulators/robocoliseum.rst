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
      Linux with an Isaac Sim 6.2 NVIDIA GPU (``--sim-gpu``), ``nono``, and a Molmo GPU endpoint.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Suite
     - Description
   * - Genie Sim G2 tabletop
     - Select a task config (``--robocoliseum-task``), layout instance (``--robocoliseum-instance``), instruction index (``--robocoliseum-episode``), and seed (``--seed``), such as ``g2op_if_pick_block_color``.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Native RGB images from three calibrated cameras (``head``, ``left_wrist``, ``right_wrist``); ``data.state()`` and ``data.read(ref)`` provide arm/waist state, waist-aligned base axes, reference grasp orientations, depth maps, and calibration.
   * - Action
     - ``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``, ``robo.move_torso``, ``robo.parallel``, ``robo.ground`` (Molmo), and ``robo.finish``.
   * - Reward / success
     - Native Genie Sim ``E2E`` score evaluated on the paused post-action frame; ``finish(status="success")`` is rejected unless native ``task_success`` is true, and ``result.json`` records the sealed ``environment_success``.
   * - Task prompt
     - Loaded from the selected Genie Sim task's ``instructions.json`` entry.

Installation and Resources
--------------------------

Use Linux with Python 3.12, install ``nono`` (:ref:`pyrua-sandbox`), and prepare a Genie Sim / Isaac Sim 6.2 Python runtime (set ``ROBOCOLISEUM_PYTHON`` or pass ``--robocoliseum-python``) along with the Genie Sim task assets.

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum && source .venv-robocoliseum/bin/activate

Run a Task
----------

Unset ``CUDA_VISIBLE_DEVICES`` before launching so Isaac Sim selects the physical GPU from ``--sim-gpu``.

.. code-block:: bash

   unset CUDA_VISIBLE_DEVICES
   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --pointing-mode molmo --ruainfer-url "$RUAINFER_URL" --async-observer \
     --robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

Pass ``--env-endpoint`` instead of ``--robocoliseum-python`` to reuse a running RoboColiseum HTTP service. Adjust ``--arm`` (default ``right``) and ``--max-episode-steps`` (default ``6000``) as needed, or pass ``--no-map`` to disable the semantic map. To disable the observer, replace ``--ruainfer-url`` and ``--async-observer`` with ``--planner-url``, ``--planner-model``, and ``--grounder-url`` (plus ``--segmenter-url`` when ``--map`` is enabled). Exploration mode is unsupported.

View Results
------------

Open ``result.json`` in ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/`` and check ``environment_success`` (``null`` on unclean stops) and ``metrics.native_task_status``. Planner traces and server logs live in ``stateless/report.json``, ``code_policy/``, ``robocoliseum_env_server.log``, and ``run.log``.
