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
     - Four calibrated 512 × 512 RGB-D views (``agentview``, ``left``, ``right``, ``wrist``). Use ``data.state()`` for pose, joints, raw MuJoCo geometric contacts (not a finger-pad force sensor), step budget and the optional semantic map, and ``data.read(ref)`` for arrays.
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

``rpent-install`` installs the simulator's runtime dependencies. Install VLABench and its motion planner, rrt-algorithms, from pinned checkouts in the same environment, then download the VLABench assets into the checkout:

.. code-block:: bash

   git clone https://github.com/OpenMOSS/VLABench.git /path/to/VLABench
   git -C /path/to/VLABench checkout cf588fe60c0c7282174fe979f5913170cfe69017
   git clone https://github.com/motion-planning/rrt-algorithms.git /path/to/rrt-algorithms
   git -C /path/to/rrt-algorithms checkout 14e47963780affe3ff3bb9fc33a4b14e1a733e85
   uv pip install --no-deps -e /path/to/VLABench -e /path/to/rrt-algorithms
   uv pip install gdown
   (cd /path/to/VLABench && python scripts/download_assets.py)

Both packages need editable installations because their published packaging leaves out subpackages. Keep both checkouts after installation; the runtime still uses them. Then point RPent at the inner package directory that contains ``configs/`` and at its ``assets/`` directory.

.. code-block:: bash

   export VLABENCH_ROOT=/path/to/VLABench/VLABench
   export VLABENCH_ASSET_ROOT="$VLABENCH_ROOT/assets"

To share one asset copy across checkouts, set ``VLABENCH_ASSET_ROOT`` to the shared directory and replace ``$VLABENCH_ROOT/assets/obj`` and ``$VLABENCH_ROOT/assets/scenes`` with symbolic links to its ``obj/`` and ``scenes/``.

Run a Task
----------

Start a RUAInfer server that serves the API planner, async observer, Molmo grounder and FastPerception segmenter, then run ``select_painting``:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --task-name select_painting --vlabench-root "$VLABENCH_ROOT" --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

Molmo grounding (``--pointing-mode molmo``) and the semantic map (``--map``) are on by default, and the run stops at startup if no grounder or segmenter is configured. Adjust the run with these flags:

- **Planner backend**: use ``--stateless-backend codex`` for Codex instead of the API backend.
- **Observer**: to disable the async observer while keeping ``--ruainfer-url``, replace ``--async-observer`` with ``--no-async-observer``. Omitting ``--async-observer`` alone leaves it enabled whenever RUAInfer serves an observer.
- **Grounding and map**: replace ``--pointing-mode molmo`` with ``--pointing-mode none`` to run without Molmo, and ``--map`` with ``--no-map`` to run without the semantic map.

.. dropdown:: Optional: Direct Endpoints, a Separate Planner Environment, or a Running Server

   - **Direct endpoints**: replace ``--ruainfer-url "$RUAINFER_URL"`` with ``--planner-url``, ``--planner-model``, ``--grounder-url`` and ``--segmenter-url``. With ``--async-observer``, also pass ``--observer-url`` and ``--observer-model``. Omit ``--grounder-url`` with ``--pointing-mode none``.
   - **Separate planner environment**: if the planner runs on Python 3.11 or 3.12, set ``--vlabench-python`` to the Python 3.10 interpreter of the environment prepared above. RPent launches the environment server with that interpreter.
   - **Running environment server**: pass ``--env-endpoint <url>`` to connect to a VLABench environment server that is already running at ``<url>``, and omit ``--vlabench-root`` and ``--vlabench-asset-root``. RPent stops at startup unless the server was launched with the same task, track, episode, seed and seen or unseen split.

View Results
------------

The default output directory is ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/``, named by start time, task name, episode index and random seed:

- ``result.json``: the run succeeds only when both ``valid`` and ``environment_success`` are ``true``. ``environment_success`` is ``null`` when the run has no score.
- ``stateless/report.json``, ``code_policy/`` and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
- ``vlabench_env_server.log``: environment server log, written when RPent launches the server itself.
