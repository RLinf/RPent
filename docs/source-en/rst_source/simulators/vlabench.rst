VLABench
========

Run RPent on VLABench Franka manipulation tasks with four RGB-D views, optional Molmo grounding, and an optional semantic map.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models
      None. The planner controls the Franka arm with Python.
   .. grid-item-card:: Planners
      ``stateless`` (``codex`` or ``api`` backend).
   .. grid-item-card:: Tasks
      Official tracks (such as ``select_painting`` and ``select_fruit``).
   .. grid-item-card:: Hardware
      Linux with ``nono``, an NVIDIA EGL GPU, and optional Molmo / FastPerception.

Tasks
~~~~~

Select a task with ``--task-name`` and track with ``--track`` (default ``track_1_in_distribution``); pass ``--eval-unseen`` for unseen objects. Task prompts load from ``env.task.get_instruction()``.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Four 512 × 512 calibrated RGB-D views (``agentview``, ``left``, ``right``, ``wrist``); ``data.state()`` and ``data.read(ref)`` expose pose, joints, MuJoCo contacts, step budget, optional semantic map, and arrays.
   * - Action & grading
     - ``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``, ``robo.ground`` (Molmo), and ``robo.finish``. Native ``should_terminate_episode`` determines ``environment_success``.

Installation and Resources
--------------------------

Use Linux with Python 3.10–3.12, install ``nono`` (:ref:`pyrua-sandbox`), and symlink ``$VLABENCH_ROOT/assets/{obj,scenes}`` to ``$VLABENCH_ASSET_ROOT/{obj,scenes}``.

.. code-block:: bash

   ./rpent-install.sh install robot-vlabench --venv .venv-vlabench && source .venv-vlabench/bin/activate

Run a Task
----------

.. code-block:: bash

   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --task-name select_painting --vlabench-root "$VLABENCH_ROOT" --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

Pass ``--vlabench-python`` for a separate Python 3.10 sim venv or ``--env-endpoint`` for an existing server. Without the observer, pass ``--planner-url``, ``--planner-model``, ``--grounder-url``, and ``--segmenter-url``. Use ``--pointing-mode none`` (without ``--grounder-url``) to disable Molmo, and ``--no-map`` to disable the semantic map.

View Results
------------

Inspect ``result.json`` (``valid``, ``environment_success``), ``stateless/report.json``, ``code_policy/``, ``vlabench_env_server.log``, and ``run.log`` under ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/``.
