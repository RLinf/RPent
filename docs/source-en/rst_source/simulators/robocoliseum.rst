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

Use Linux with an NVIDIA GPU, Python 3.12 and glibc 2.35 or newer. Install ``nono`` (:ref:`pyrua-sandbox`), configure planner credentials (:doc:`../guides/configure_planner`) or start a RUAInfer server (`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_), and install the RoboColiseum robot component from the RPent checkout:

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum
   source .venv-robocoliseum/bin/activate

``rpent-install`` installs ``geniesim_benchmark`` together with Isaac Sim 6.2 and its runtime dependencies into this environment. Download the task assets separately: set ``GENIESIM_ASSETS_PATH`` to the directory that will hold them, install ``geniesim_cli``, and download the default task:

.. code-block:: bash

   export GENIESIM_ASSETS_PATH=/path/to/geniesim-assets
   uv pip install "geniesim_cli @ git+https://github.com/RLinf/genie_sim.git@rpent#subdirectory=source/geniesim_cli"
   geniesim assets download g2op_if_pick_block_color --dest "$GENIESIM_ASSETS_PATH"

The download comes from ModelScope by default; add ``--source huggingface`` to use `agibot-world/GenieSimAssets <https://huggingface.co/datasets/agibot-world/GenieSimAssets>`_. Replace ``g2op_if_pick_block_color`` with ``g2op_if`` to download all ten ``g2op_if`` tasks.

Run a Task
----------

Start a RUAInfer server that serves the API planner, async observer, Molmo grounder and FastPerception segmenter, then run the default task:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   export OMNI_KIT_ACCEPT_EULA=YES  # Required on the first non-interactive start; omit once accepted
   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --robocoliseum-asset-root "$GENIESIM_ASSETS_PATH" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

Molmo grounding (``--pointing-mode molmo``) is always on, since ``--pointing-mode`` accepts only ``molmo``, and the semantic map (``--map``) is on by default. The run stops at startup if no grounder is configured, or if the map is on and no segmenter is configured. Exploration mode (``--explore``) is not supported. Adjust the run with these flags:

- **Planner backend**: use ``--stateless-backend codex`` for Codex instead of the API backend.
- **Observer**: to disable the async observer while keeping ``--ruainfer-url``, replace ``--async-observer`` with ``--no-async-observer``. Omitting ``--async-observer`` alone leaves it enabled whenever RUAInfer serves an observer.
- **Semantic map**: replace ``--map`` with ``--no-map`` to run without the semantic map.
- **Arm and step budget**: ``--arm`` sets the arm for single-arm actions that omit ``arm`` (default ``right``), and ``--max-episode-steps`` caps the episode at 6000 control steps by default.

.. dropdown:: Optional: Direct Endpoints, a Separate Environment, or a Running Server

   - **Direct endpoints**: replace ``--ruainfer-url "$RUAINFER_URL"`` with ``--planner-url``, ``--planner-model``, ``--grounder-url`` and ``--segmenter-url``. With ``--async-observer``, also pass ``--observer-url`` and ``--observer-model``. Omit ``--segmenter-url`` with ``--no-map``.
   - **Separate simulator environment**: pass ``--robocoliseum-python /path/to/python`` (or export ``ROBOCOLISEUM_PYTHON``) to launch the environment server with another Python 3.12 interpreter instead of the active environment. That environment must also have ``geniesim_benchmark`` and Isaac Sim 6.2 installed.
   - **Running environment server**: to reuse a RoboColiseum HTTP service that is already running at ``<url>``, pass ``--env-endpoint <url>`` and omit ``--robocoliseum-asset-root`` and ``--sim-gpu``. The GPU is the one chosen when that server was started, and RPent stops at startup unless the server was launched with the same task config, layout instance, instruction index, seed and step budget.

View Results
------------

The default output directory is ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/``, named by start time, task config, layout instance, instruction index and random seed:

- ``result.json``: ``environment_success`` holds the native Genie Sim verdict, with its status fields in ``metrics.native_task_status``. It is ``null`` when the run stops uncleanly or no verdict was recorded.
- ``stateless/report.json``, ``code_policy/`` and ``run.log``: planner and cell execution records (see :ref:`pyrua-run-records`).
- ``robocoliseum_env_server.log``: environment server log, written when RPent launches the server itself.
