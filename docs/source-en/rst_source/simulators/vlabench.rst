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

      Franka tabletop manipulation.

   .. grid-item-card:: Hardware

      Linux and an NVIDIA GPU with EGL support.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Track
     - Task selection
   * - ``track_1_in_distribution`` (default)
     - Choose a task such as ``select_painting`` or ``select_fruit`` with ``--task-name``. Set ``--track`` and ``--episode-index`` to select another track and episode. Use ``--eval-unseen`` for unseen objects.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Four calibrated 960 × 960 RGB-D views by default (``agentview``, ``left``, ``right``, ``wrist``; planner images are selectively downsampled per camera). Use ``data.state()`` for pose, joints, anonymized finger-pad force contacts and non-finger arm obstacles, step budget and the optional semantic map, and ``data.read(ref)`` for arrays.
   * - Action
     - ``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``, ``robo.ground`` (Molmo), and ``robo.finish``.
   * - Reward / success
     - VLABench checks the task conditions in the simulator. Neither calling ``robo.finish`` nor exhausting the step budget establishes success.
   * - Task prompt
     - VLABench supplies the instruction for the selected episode.

Installation and Resources
--------------------------

Use Linux with an NVIDIA GPU that supports EGL and Python 3.10, which VLABench requires. Install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`) or start a RUAInfer server (`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_), and install the VLABench robot component from the RPent checkout.

.. code-block:: bash

   ./rpent-install.sh install robot-vlabench --venv .venv-vlabench
   source .venv-vlabench/bin/activate

``rpent-install`` installs the ``rpent-vlabench`` package and its runtime dependencies. The object and scene assets are downloaded separately. Set ``VLABENCH_ASSET_ROOT`` to the directory that should hold them, install ``gdown``, and run `scripts/download_assets.py <https://github.com/RLinf/VLABench/blob/rpent/scripts/download_assets.py>`_ from RLinf/VLABench. The script fills that directory with ``obj/`` and ``scenes/``:

.. code-block:: bash

   export VLABENCH_ASSET_ROOT=/path/to/vlabench-assets
   uv pip install gdown
   curl -fsSL https://raw.githubusercontent.com/RLinf/VLABench/rpent/scripts/download_assets.py -o download_assets.py
   python download_assets.py

Run a Task
----------

Start a RUAInfer server that serves the API planner, async observer, Molmo grounder and FastPerception segmenter, then run ``select_painting``:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --task-name select_painting --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

Molmo grounding (``--pointing-mode molmo``) and the semantic map (``--map``) are on by default, and the run stops at startup if no grounder or segmenter is configured. Adjust the run with these flags:

- **Planner backend**: use ``--stateless-backend codex`` for Codex instead of the API backend.
- **Observer**: to disable the async observer while keeping ``--ruainfer-url``, replace ``--async-observer`` with ``--no-async-observer``. Omitting ``--async-observer`` alone leaves it enabled whenever RUAInfer serves an observer.
- **Grounding and map**: replace ``--pointing-mode molmo`` with ``--pointing-mode none`` to run without Molmo, and ``--map`` with ``--no-map`` to run without the semantic map.

.. dropdown:: Optional: Direct Endpoints, a Separate Planner Environment, a Local Checkout, or a Running Server

   - **Direct endpoints**: replace ``--ruainfer-url "$RUAINFER_URL"`` with ``--planner-url``, ``--planner-model``, ``--grounder-url`` and ``--segmenter-url``. With ``--async-observer``, also pass ``--observer-url`` and ``--observer-model``. Omit ``--grounder-url`` with ``--pointing-mode none``.
   - **Separate planner environment**: if the planner runs on Python 3.11 or 3.12, set ``--vlabench-python`` to the Python 3.10 interpreter of the environment prepared above. RPent launches the environment server with that interpreter.
   - **Local VLABench checkout**: pass ``--vlabench-root /path/to/VLABench/VLABench`` (the inner package directory that contains ``configs/``) to use a local checkout of `RLinf/VLABench <https://github.com/RLinf/VLABench>`_ instead of the installed package.
   - **Running environment server**: pass ``--env-endpoint <url>`` to connect to a VLABench environment server that is already running at ``<url>``, and omit ``--vlabench-asset-root``. RPent stops at startup unless the server was launched with the same task, track, episode, seed and seen or unseen split.

View Results
------------

The default output directory is ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/``, named by start time, task name, episode index and random seed:

- ``result.json``: the run succeeds only when both ``valid`` and ``environment_success`` are ``true``. ``environment_success`` is ``null`` when the run has no score.
- ``stateless/report.json``, ``code_policy/`` and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
- ``vlabench_env_server.log``: environment server log, written when RPent launches the server itself.
