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

      Linux with ``nono``, a Vulkan-capable NVIDIA GPU, and optional Molmo GPU.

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

Use Linux with Python 3.10–3.12 and a Vulkan-capable NVIDIA GPU. Install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`) or start a RUAInfer server (`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_), and install ``robot-robopaint``:

.. code-block:: bash

   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint
   source .venv-robopaint/bin/activate

Download a task's ``instance.json`` from `RLinf/embodied-first-exam <https://github.com/RLinf/embodied-first-exam/tree/rpent/tasks/robopaint>`_ and its ``target.png`` from `MLL-Lab/embodied-first-exam-public <https://huggingface.co/datasets/MLL-Lab/embodied-first-exam-public>`_ into the same directory:

.. code-block:: bash

   export ROBOPAINT_TASK_DIR=/path/to/robopaint-kaishu-linfengguilong-i00-standard
   mkdir -p "$ROBOPAINT_TASK_DIR"
   curl -fsSL https://raw.githubusercontent.com/RLinf/embodied-first-exam/rpent/tasks/robopaint/robopaint-kaishu-linfengguilong-i00-standard/environment/sim/instance.json \
     -o "$ROBOPAINT_TASK_DIR/instance.json"
   curl -fsSL https://huggingface.co/datasets/MLL-Lab/embodied-first-exam-public/resolve/main/robopaint/kaishu-linfengguilong-i00/target.png \
     -o "$ROBOPAINT_TASK_DIR/target.png"

Start the local server with a fresh episode data directory (listens on port ``8000`` by default; set ``RCB_PORT`` to override):

.. code-block:: bash

   export RCB_DATA=/path/to/fresh-robopaint-data
   mkdir -p "$RCB_DATA"
   RCB_TASK=robopaint_kaishu_linfengguilong \
     RCB_INSTANCE="$ROBOPAINT_TASK_DIR/instance.json" \
     python -m rpent_robopaint_server

.. note::

   ``rpent_robopaint_server`` runs the 22 calligraphy and pointed-pen tasks locally. The 21 MyPaint oil and acrylic tasks need the ``environment/sim/Dockerfile`` under `tasks/robopaint <https://github.com/RLinf/embodied-first-exam/tree/rpent/tasks/robopaint>`_.

Run a Task
----------

In a second shell with ``.venv-robopaint`` active, attach RPent to the running RoboPaint service via RUAInfer (for the planner, async observer, and Molmo grounding) with deferred local grading:

.. code-block:: bash

   export ROBOPAINT_TASK_DIR=/path/to/robopaint-kaishu-linfengguilong-i00-standard
   export RCB_DATA=/path/to/fresh-robopaint-data
   export ROBOPAINT_URL=http://127.0.0.1:8000
   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo \
     --env-endpoint "$ROBOPAINT_URL" --target-image "$ROBOPAINT_TASK_DIR/target.png" \
     --robopaint-collect-script "$(python -c 'import rcb_limited; print(rcb_limited.__file__)')" \
     --robopaint-data-dir "$RCB_DATA"

- **Local grading**: pass ``--robopaint-collect-script`` (the inline ``python -c`` command resolves the packaged grader script path) and ``--robopaint-data-dir`` together; ``RCB_DATA`` must exist and contain no finalized ``final.json`` from an earlier run. Pass ``--robopaint-collect-python`` if grading needs a separate venv, or omit both flags to skip local grading.
- **Backend and budget**: use ``--stateless-backend codex`` for Codex instead of the API backend; adjust the cell cap with ``--max-cells`` (default ``800``).
- **Observer and grounding**: to disable the async observer while keeping ``--ruainfer-url``, replace ``--async-observer`` with ``--no-async-observer`` (omitting ``--async-observer`` alone leaves it enabled whenever RUAInfer advertises an observer role). To run without RUAInfer, replace ``--ruainfer-url "$RUAINFER_URL"`` and ``--async-observer`` with ``--planner-url``, ``--planner-model``, and ``--grounder-url`` (omitting ``--async-observer`` keeps it disabled unless ``--observer-url`` and ``--observer-model`` are also set). Pass ``--pointing-mode none`` (without ``--grounder-url``) to run without Molmo. Semantic maps, exploration, and Dashboard are unsupported.

View Results
------------

Each run writes to ``logs/<timestamp>_<task-name>/`` (where ``<task-name>`` comes from ``--task-name`` or the target image's parent directory, and also sets ``<recipe_tag>``):

- ``result.json``: check ``valid`` and ``environment_success`` (``null`` means no score).
- ``native-verdict.json``: live grader metrics (such as ``live.iou``).
- ``episode.mp4`` and ``native-collect.log``: copied replay video (when generated) and local grader log.
- ``transcript_<recipe_tag>.json``: written before deferred grading and not backfilled (``environment_success`` stays ``null``; ``result.json`` holds the graded verdict).
- ``stateless/report.json``, ``code_policy/``, and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
