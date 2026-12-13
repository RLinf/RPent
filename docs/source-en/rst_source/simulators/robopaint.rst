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

Use Linux with Python 3.10–3.12, install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`) or a RUAInfer endpoint (:doc:`../guides/pyrua`), and start a Vulkan RoboPaint ``eai-standard/2.x`` or ``rcb-limited/2.x`` service from `Embodied First Exam <https://github.com/mll-lab-nu/embodied-first-exam>`_ with a fresh episode data directory.

.. code-block:: bash

   export EFE_ROOT=/path/to/embodied-first-exam
   export ROBOPAINT_URL=http://127.0.0.1:8000
   export TARGET_IMAGE=/path/to/task/target.png
   export RCB_DATA=/path/to/fresh-robopaint-data
   export RUAINFER_URL=http://127.0.0.1:18080

   mkdir -p "$RCB_DATA"
   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint && source .venv-robopaint/bin/activate
   curl -fsS "$ROBOPAINT_URL/spec" | python -m json.tool
   export PYTHONPATH="$EFE_ROOT/embodied_first_exam/standard${PYTHONPATH:+:$PYTHONPATH}"

Run a Task
----------

Attach RPent to the running RoboPaint service with Molmo grounding, the async observer, and deferred local grading:

.. code-block:: bash

   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --env-endpoint "$ROBOPAINT_URL" --target-image "$TARGET_IMAGE" \
     --robopaint-collect-script "$EFE_ROOT/embodied_first_exam/standard/rcb_limited.py" --robopaint-data-dir "$RCB_DATA"

- **Local grading**: pass ``--robopaint-collect-script`` and ``--robopaint-data-dir`` together; ``RCB_DATA`` must exist and contain no finalized ``final.json`` from an earlier run. Pass ``--robopaint-collect-python`` if grading needs a separate venv, or omit both flags to skip local grading.
- **Backend and budget**: use ``--stateless-backend codex`` for Codex instead of the API backend; adjust the cell cap with ``--max-cells`` (default ``800``).
- **Observer and grounding**: to disable the async observer while keeping ``--ruainfer-url``, replace ``--async-observer`` with ``--no-async-observer`` (omitting ``--async-observer`` alone leaves it enabled whenever RUAInfer advertises an observer role). To run without RUAInfer, replace ``--ruainfer-url "$RUAINFER_URL"`` and ``--async-observer`` with ``--planner-url``, ``--planner-model``, and ``--grounder-url`` (omitting ``--async-observer`` keeps it disabled unless ``--observer-url`` and ``--observer-model`` are also set). Pass ``--pointing-mode none`` (without ``--grounder-url``) to run without Molmo.
- **Limitations**: semantic maps, exploration, and Dashboard are unsupported.

View Results
------------

Each run writes to ``logs/<timestamp>_<task-name>/`` under the repository root (unless ``--output-dir`` overrides it; ``<task-name>`` comes from ``--task-name`` or the target image's parent directory, and also sets ``<recipe_tag>``):

- ``result.json``: check ``valid`` and ``environment_success`` (``null`` means no score). Deferred local grading runs only on a clean stop when both ``--robopaint-collect-script`` and ``--robopaint-data-dir`` are set, within ``--robopaint-collect-timeout``.
- ``native-verdict.json``: live grader metrics (such as ``live.iou``).
- ``episode.mp4`` and ``native-collect.log``: copied replay video (when generated) and local grader log.
- ``transcript_<recipe_tag>.json``: written before deferred grading and not backfilled (``environment_success`` stays ``null``; ``result.json`` holds the graded verdict).
- ``stateless/report.json``, ``code_policy/``, and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).

.. dropdown:: Troubleshooting

   - ``final.json`` already exists in ``RCB_DATA``: point ``RCB_DATA`` to a new empty directory for each episode before launching.
   - ``/spec`` check fails: confirm the RoboPaint HTTP service is running and ``ROBOPAINT_URL`` matches its host and port.
   - Grounding or role errors: verify ``RUAINFER_URL`` (or ``--planner-url`` / ``--grounder-url``) is reachable with ``rpent check-inference``.
