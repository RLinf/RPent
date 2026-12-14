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

Use Linux with an NVIDIA GPU that supports EGL and Python 3.10, which VLABench requires. Install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`), prepare the Molmo and FastPerception services (if you serve models with RUAInfer, run the optional ``python -m components.models.ruainfer.server`` bridge to expose standard RPent endpoints), and install the VLABench robot component from the RPent checkout.

.. code-block:: bash

   ./rpent-install.sh install robot-vlabench --venv .venv-vlabench
   source .venv-vlabench/bin/activate

Follow the `VLABench installation instructions <https://github.com/OpenMOSS/VLABench#installation>`_ to clone the simulator, install its dependencies in the activated environment and download the assets. Then point RPent at the inner package directory that contains ``configs/`` and at its ``assets/`` directory.

.. code-block:: bash

   export VLABENCH_ROOT=/path/to/VLABench/VLABench
   export VLABENCH_ASSET_ROOT="$VLABENCH_ROOT/assets"

To share one asset copy across checkouts, set ``VLABENCH_ASSET_ROOT`` to the shared directory and replace ``$VLABENCH_ROOT/assets/obj`` and ``$VLABENCH_ROOT/assets/scenes`` with symbolic links to its ``obj/`` and ``scenes/``.

Run a Task
----------

Start an OpenAI-compatible planner/observer service, a Molmo grounder, and a FastPerception segmenter, then run ``select_painting``:

.. code-block:: bash

   export PLANNER_BASE_URL=http://127.0.0.1:8000/v1
   export PLANNER_MODEL="openai-chat:<planner-model-id>"
   export OBSERVER_MODEL="<observer-model-id>"
   export MOLMO_URL=http://127.0.0.1:20703
   export FAST_PERCEPTION_URL=http://127.0.0.1:20704
   export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --base-url "$PLANNER_BASE_URL" --model "$PLANNER_MODEL" \
     --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$PLANNER_BASE_URL" \
     --pointing-mode molmo --molmo-endpoint "$MOLMO_URL" \
     --map --fast-perception-endpoint "$FAST_PERCEPTION_URL" \
     --task-name select_painting --vlabench-root "$VLABENCH_ROOT" --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

Molmo grounding (``--pointing-mode molmo``) and the semantic map (``--map``) are on by default, and the run stops at startup if no grounder or segmenter is configured. Adjust the run with these flags:

- **Planner backend**: use ``--stateless-backend codex`` for Codex instead of the API backend (and omit ``--base-url``).
- **Observer**: omit ``--async-observer``, ``--observer-model``, and ``--observer-base-url`` (or pass ``--no-async-observer``) to disable the async observer; omit ``--observer-base-url`` when the observer shares ``--base-url``.
- **Grounding and map**: replace ``--pointing-mode molmo`` with ``--pointing-mode none`` (and omit ``--molmo-endpoint``) to run without Molmo, and ``--map`` with ``--no-map`` (and omit ``--fast-perception-endpoint``) to run without the semantic map.

.. dropdown:: Optional: Separate Observer, RUAInfer Bridge, a Separate Planner Environment, or a Running Server

   - **Separate observer or RUAInfer bridge**: pass a distinct ``--observer-base-url`` when the observer runs on its own server. To bridge a RUAInfer stack, start ``python -m components.models.ruainfer.server`` and pass the exposed standard RPent endpoints above.
   - **Separate planner environment**: if the planner runs on Python 3.11 or 3.12, set ``--vlabench-python`` to the Python 3.10 interpreter of the environment prepared above. RPent launches the environment server with that interpreter.
   - **Running environment server**: pass ``--env-endpoint <url>`` to connect to a VLABench environment server that is already running at ``<url>``, and omit ``--vlabench-root`` and ``--vlabench-asset-root``. RPent stops at startup unless the server was launched with the same task, track, episode, seed and seen or unseen split.

View Results
------------

The default output directory is ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/``, named by start time, task name, episode index and random seed:

- ``result.json``: the run succeeds only when both ``valid`` and ``environment_success`` are ``true``. ``environment_success`` is ``null`` when the run has no score.
- ``stateless/report.json``, ``code_policy/`` and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
- ``vlabench_env_server.log``: environment server log, written when RPent launches the server itself.
