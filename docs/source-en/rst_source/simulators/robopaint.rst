RoboPaint
=========

Connect RPent to a running RoboPaint episode to copy a reference image with a simulated brush.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models
      None. The planner controls the brush tip with Python.
   .. grid-item-card:: Planners
      ``stateless`` (``codex`` or ``api`` backend).
   .. grid-item-card:: Tasks
      Calligraphy (such as ``kaishu``) and painting episodes.
   .. grid-item-card:: Hardware
      Linux with ``nono``, a Vulkan RoboPaint service, and optional Molmo GPU.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Suite
     - Description
   * - Calligraphy and painting
     - Connect to a running ``eai-standard/2.x`` or ``rcb-limited/2.x`` service (``--env-endpoint``) to reproduce a reference PNG (``--target-image``), such as ``kaishu``.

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
     - Deferred local live grading scores the sheet after a clean stop and writes ``environment_success`` to ``result.json``; planner ``finish`` alone never establishes success.
   * - Task prompt
     - Read from ``/spec`` ``task_text`` unless overridden by ``--task-instruction``.

Installation and Resources
--------------------------

Use Linux with Python 3.10–3.12, install ``nono`` (:ref:`pyrua-sandbox`), and set ``EFE_ROOT`` to your `Embodied First Exam <https://github.com/mll-lab-nu/embodied-first-exam>`_ checkout.

.. code-block:: bash

   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint && source .venv-robopaint/bin/activate
   export PYTHONPATH="$EFE_ROOT/embodied_first_exam/standard${PYTHONPATH:+:$PYTHONPATH}"

Run a Task
----------

.. code-block:: bash

   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --env-endpoint "$ROBOPAINT_URL" --target-image "$TARGET_IMAGE" \
     --robopaint-collect-script "$EFE_ROOT/embodied_first_exam/standard/rcb_limited.py" --robopaint-data-dir "$RCB_DATA"

Use ``--robopaint-collect-python`` for a separate grader venv, or omit both grading flags to run without local grading. To disable the observer, replace ``--ruainfer-url`` and ``--async-observer`` with ``--planner-url``, ``--planner-model``, and ``--grounder-url``. Pass ``--pointing-mode none`` (without ``--grounder-url``) to avoid Molmo. Default limit is 800 cells; semantic maps, exploration, and Dashboard are unsupported.

View Results
------------

Open ``result.json`` in ``logs/<timestamp>_<task-name>/`` and check ``valid`` and ``environment_success`` (``null`` means no score). ``native-verdict.json`` stores grader details (such as ``live.iou``), ``transcript_<recipe_tag>.json`` keeps ``environment_success`` as ``null`` before grading, and ``stateless/report.json``, ``code_policy/``, and ``run.log`` store planner traces.
