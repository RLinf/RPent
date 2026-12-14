RoboPaint
=========

Connect RPent's stateless code planner directly to a running RoboPaint HTTP service to copy a reference image with a simulated brush (unlike :doc:`efe`, which launches EFE suites through Harbor).

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      None. The planner controls the brush tip with Python.

   .. grid-item-card:: Planners

      ``stateless`` (``codex`` or ``api`` backend).

   .. grid-item-card:: Tasks

      Calligraphy (such as ``kaishu``) and painting tasks.

   .. grid-item-card:: Hardware

      Linux with ``nono``, a Vulkan RoboPaint service, and optional Molmo GPU.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Suite
     - Description
   * - Calligraphy and painting
     - Calligraphy (such as ``kaishu``) and painting tasks over a running ``eai-standard/2.x`` or ``rcb-limited/2.x`` service (``--env-endpoint``) that reproduce a reference PNG (``--target-image``).

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Four 512 × 512 live previews (canvas, scene, side, practice) plus the original target image; ``data.state()`` and ``data.read(ref)`` expose pose, native RGB, depth, and calibration.
   * - Action
     - ``robo.move_pose``, ``robo.move_delta``, ``robo.ground`` (Molmo), and ``robo.finish`` (no gripper).
   * - Reward / success
     - When local grading flags are passed, deferred live grading scores the sheet after a clean stop and writes ``environment_success`` to ``result.json``; planner ``finish`` alone never establishes success.
   * - Task prompt
     - Read from ``/spec`` ``task_text`` unless overridden by ``--task-instruction``.

Installation and Resources
--------------------------

Use Linux with Python 3.10–3.12, install ``nono`` (:ref:`pyrua-sandbox`), configure an OpenAI-compatible planner/observer service (:doc:`../guides/configure_planner`) and optional Molmo service (if you serve models with RUAInfer, run the optional ``python -m components.models.ruainfer.server`` bridge to expose standard RPent endpoints), and start a Vulkan RoboPaint ``eai-standard/2.x`` service from `Embodied First Exam <https://github.com/mll-lab-nu/embodied-first-exam>`_ with a fresh episode data directory.

.. code-block:: bash

   export EFE_ROOT=/path/to/embodied-first-exam
   export ROBOPAINT_URL=http://127.0.0.1:8000
   export TARGET_IMAGE=/path/to/task/target.png
   export RCB_DATA=/path/to/fresh-robopaint-data
   export PLANNER_BASE_URL=http://127.0.0.1:8001/v1
   export PLANNER_MODEL="openai-chat:<planner-model-id>"
   export OBSERVER_MODEL="<observer-model-id>"
   export MOLMO_URL=http://127.0.0.1:20703
   export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

   mkdir -p "$RCB_DATA"
   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint && source .venv-robopaint/bin/activate
   export PYTHONPATH="$EFE_ROOT/embodied_first_exam/standard${PYTHONPATH:+:$PYTHONPATH}"

Run a Task
----------

Attach RPent to the running RoboPaint service with Molmo grounding, the async observer, and deferred local grading:

.. code-block:: bash

   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --base-url "$PLANNER_BASE_URL" --model "$PLANNER_MODEL" \
     --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$PLANNER_BASE_URL" \
     --pointing-mode molmo --molmo-endpoint "$MOLMO_URL" \
     --env-endpoint "$ROBOPAINT_URL" --target-image "$TARGET_IMAGE" \
     --robopaint-collect-script "$EFE_ROOT/embodied_first_exam/standard/rcb_limited.py" --robopaint-data-dir "$RCB_DATA"

- **Local grading**: pass ``--robopaint-collect-script`` and ``--robopaint-data-dir`` together; ``RCB_DATA`` must exist and contain no finalized ``final.json`` from an earlier run. Pass ``--robopaint-collect-python`` if grading needs a separate venv, or omit both flags to skip local grading.
- **Backend and budget**: use ``--stateless-backend codex`` for Codex instead of the API backend (and omit ``--base-url``); adjust the cell cap with ``--max-cells`` (default ``800``).
- **Observer and grounding**: omit ``--async-observer``, ``--observer-model``, and ``--observer-base-url`` (or pass ``--no-async-observer``) to disable the async observer; omit ``--observer-base-url`` when the observer shares ``--base-url``. Pass ``--pointing-mode none`` (without ``--molmo-endpoint``) to run without Molmo. Semantic maps, exploration, and Dashboard are unsupported.

View Results
------------

Each run writes to ``logs/<timestamp>_<task-name>/`` (where ``<task-name>`` comes from ``--task-name`` or the target image's parent directory, and also sets ``<recipe_tag>``):

- ``result.json``: check ``valid`` and ``environment_success`` (``null`` means no score).
- ``native-verdict.json``: live grader metrics (such as ``live.iou``).
- ``episode.mp4`` and ``native-collect.log``: copied replay video (when generated) and local grader log.
- ``transcript_<recipe_tag>.json``: written before deferred grading and not backfilled (``environment_success`` stays ``null``; ``result.json`` holds the graded verdict).
- ``stateless/report.json``, ``code_policy/``, and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
