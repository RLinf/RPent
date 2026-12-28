RoboCasa365
============

.. figure:: https://raw.githubusercontent.com/robocasa/robocasa/main/docs/images/readme.webp
   :alt: RoboCasa365 environment overview
   :width: 90%
   :align: center

   Kitchen scenes, objects, and tasks in RoboCasa365. Source: `RoboCasa365 project <https://github.com/robocasa/robocasa>`_.

Run kitchen manipulation tasks with RPent in RoboCasa365, then reproduce Target50 experiments. Use ``--robot robocasa`` to control the PandaOmron mobile manipulator with RLDX-1 or Lento.

.. _robocasa-overview:

Overview
------------

Check the model, task, and runtime requirements before following the installation and run steps.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      RLDX-1; none with Lento, where the planner controls the robot with Python.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``, ``stateless``

   .. grid-item-card:: Tasks

      Target50 kitchen tasks

   .. grid-item-card:: Hardware

      Linux, NVIDIA GPU; CUDA and EGL. Python 3.10 for the simulator and RLDX-1; Python 3.11 or 3.12 for the Lento planner.

Tasks
~~~~~~~~~~~~

Target50 covers the following categories. The reproduction section lists the complete task/seed matrix and run limits.

.. list-table::
   :header-rows: 1

   * - Category
     - Tasks
     - Scope
   * - Atomic
     - 18
     - Individual kitchen operations.
   * - Composite-Seen
     - 16
     - Composite tasks in seen categories.
   * - Composite-Unseen
     - 16
     - Composite tasks in unseen categories.

.. _robocasa-observation-action:

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

The table distinguishes planner tools, model inputs, and the environment’s success criterion.

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Camera views, depth/world coordinates, and mobile-base, end-effector, and gripper state. RLDX-1 receives three camera histories plus state and task text. With Lento, the planner reads RGB-D views and robot state from Python (see :ref:`robocasa-lento`).
   * - Action
     - The planner calls ``rldx_skill`` and motion primitives. RLDX-1 predicts end-effector, gripper, base-motion, and control-mode commands. With Lento, the planner calls ``robo.*`` motion primitives from Python.
   * - Reward / success
     - Evaluate success using the environment’s ``_check_success()`` result. RLDX-1 exposes it as ``state.success``; Lento exposes it as ``task_success`` in ``data.state()``.
   * - Task prompt
     - Use the current environment’s complete ``task_language``; historical memory does not replace it.

Installation and Resources
--------------------------

Use Linux, an NVIDIA GPU, working CUDA/EGL, ``git``, and
`uv <https://docs.astral.sh/uv/getting-started/installation/>`_. RoboCasa needs
Python 3.10, which ``rpent-install`` selects from the component's declared
range:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-robocasa --venv .venv-robocasa
   source .venv-robocasa/bin/activate

This command installs a CUDA-enabled Torch and torchvision pair; RLDX
requires Torch >= 2.7 and torchvision >= 0.22. If your driver needs a different
build, pass ``--torch-backend`` (see :doc:`../get_started/installation`) or
reinstall the matching pair with ``uv pip install`` using the
`PyTorch instructions <https://pytorch.org/get-started/locally/>`_.

The command installs the ``rpent_v0.2`` source branches of RoboCasa, RLDX, and
Robosuite. Do not also install ``rlinf-robocasa365``, which provides the same
import package.

Check dependencies, download the kitchen assets (~10 GB) outside the Python
package directory, and set their path in the shell used to launch RPent:

.. code-block:: bash

   uv pip check
   robocasa-download-assets --assets-path ~/.robocasa/assets --no-macros -y
   export ROBOCASA_ASSETS_PATH=~/.robocasa/assets

Target50 does not need dataset or teleoperation setup, so use ``--no-macros``.
Assets include downloaded collections and bundled scene files. Add
``--skip-existing`` when rerunning to check existing downloads. Prepare model
files in the next section.

.. dropdown:: Optional Dependencies and Version Records

   ``flash-attn`` is optional; RLDX uses PyTorch SDPA when it is absent. See the
   `FlashAttention instructions <https://github.com/Dao-AILab/flash-attention#installation-and-features>`_
   if you need it.

   The reference run used Torch 2.7.0, torchvision 0.22.0 and CUDA 12.6; choose
   versions compatible with your machine. Record the resolved dependencies and
   checkout revision for reproduction:

   .. code-block:: bash

      uv pip freeze > installed-requirements.txt
      git rev-parse HEAD > rpent-revision.txt

.. _robocasa-vla-configuration:

VLA Configuration
-----------------

.. note::

   Skip this section if you use Lento (:ref:`robocasa-lento`), which does not use RLDX-1.

RLDX-1 needs both fine-tuned weights and base-model support files. Download both
below. Model and asset licenses apply separately.

Model Weights
~~~~~~~~~~~~~

Download ``RLDX-1-FT-RC365``, the RoboCasa365 fine-tune, and set
``--am-checkpoint`` to this directory when running a task:

.. code-block:: bash

   hf download RLWRLD/RLDX-1-FT-RC365 \
      --revision 587e9ecdcc5e7184fcc17f58713908edff5af041 \
      --local-dir ./checkpoints/rldx-1-ft-rc365

Base-Model Support Files
~~~~~~~~~~~~~~~~~~~~~~~~

The fine-tuned weights also need architecture, image-processing and tokenizer
configuration from ``RLWRLD/RLDX-1-VLM``. This command downloads support files
only; base-model weights are not required:

.. code-block:: bash

   export HF_HOME="$PWD/.cache/huggingface"
   export HF_HUB_CACHE="$HF_HOME/hub"
   hf download RLWRLD/RLDX-1-VLM \
      --revision 4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7 \
      --include "*.json" "*.txt" "*.jinja" "*.md" "*.png" ".gitattributes" \
      --exclude "*.safetensors.index.json"

Keep these cache variables in the launch shell and avoid pointing
``TRANSFORMERS_CACHE`` at another empty directory. Ordinary runs, Target50 and
separately started RPent VLA servers automatically use this support revision;
``--am-checkpoint`` still selects the fine-tuned weights. The support download
contains 15 configuration, documentation and image files, about 16.4 MB.

Run a Task
----------

Configure your model service with :doc:`../guides/configure_planner` and check it using ``rpent-check-llm``. Run ``OpenDrawer`` with seed 1:

.. code-block:: bash

   rpent --robot robocasa \
         --task-name OpenDrawer \
         --split target \
         --seed 1 \
         --am-checkpoint ./checkpoints/rldx-1-ft-rc365 \
         --planner claude_code \
         --model claude-opus-4-8

You can also use ``--planner api``, ``--planner codex``, ``--planner gemini_cli``, or ``--planner opencode``; see the planner guide above.

.. _robocasa-lento:

Run a Task with Lento
~~~~~~~~~~~~~~~~~~~~~

With ``--code-api lento``, the planner controls the arm, base and torso through
Python calls, without RLDX-1 weights or task memory. The default
``--code-api default`` keeps the RLDX-1 workflow.

The planner reads the ``agentview``, ``wrist`` and ``navview`` RGB-D views and
robot state through ``data.state()`` and ``data.read(ref)``. It calls
``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``, ``robo.move_base``,
``robo.navigate_to``, ``robo.move_torso``, ``robo.ground`` (Molmo) and
``robo.finish``; ``robo.parallel`` moves two or three of the arm, base and torso
together.

On the 50 Target50 tasks, the planner also gets RoboCasa's success conditions.
The prompt lists the conditions with short hints, and ``data.state()`` reports
which ones hold after each action. They follow the task's ``_check_success()``
and do not include object coordinates. Other tasks run without this feedback.
If the code of a task's ``_check_success()`` method in the installed RoboCasa
differs from the version RPent supports, that task also runs without it, and the
environment server logs an error: in its own terminal when you start it
yourself, and in ``env_server.log`` when RPent starts it. The check does not
cover the helper functions that the method calls. The final verdict is still
``task_success``.

The simulator runs on Python 3.10 and the stateless API planner needs Python
3.11 or 3.12, so the run uses two terminals: the first runs the simulator and
the second runs the planner. Install ``nono`` (:ref:`pyrua-sandbox`) and start a
RUAInfer server
(`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_)
that serves the planner model, Molmo for grounding and FastPerception for the
semantic map. RUAInfer runs separately, on a remote host or in a third terminal.

In the first terminal, start the environment server from the Python 3.10
environment created during installation:

.. code-block:: bash

   export ROBOCASA_ASSETS_PATH=~/.robocasa/assets
   MUJOCO_GL=egl .venv-robocasa/bin/python -m components.sim.robocasa.env_server \
     --task-name OpenDrawer --split target --seed 1 --deterministic-reset --port 8765

``--deterministic-reset`` is optional; it reapplies the seed on each reset.
To limit the episode length, pass ``--max-episode-steps <N>``, in control steps,
to both this command and the ``rpent`` command below; the connection fails if the
two values differ. The flag works only with Lento, and ``result.json`` records it
as ``runtime.max_episode_steps``.

In the second terminal, install Lento in Python 3.12, check that RUAInfer
serves the planner, grounder and segmenter, and connect to the server with
``--env-endpoint``, using the same task, split and seed:

.. code-block:: bash

   ./rpent-install.sh install tool-lento --python 3.12 --venv .venv-lento
   source .venv-lento/bin/activate
   rpent check-inference --ruainfer-url http://127.0.0.1:18080 --roles planner grounder segmenter
   rpent --robot robocasa --planner stateless --stateless-backend api \
     --policy-mode code --code-api lento --pointing-mode molmo --map \
     --ruainfer-url http://127.0.0.1:18080 --no-async-observer \
     --env-endpoint http://127.0.0.1:8765 --task-name OpenDrawer --split target --seed 1

Molmo grounding (``--pointing-mode molmo``) and the semantic map (``--map``) are
on by default. Whenever RUAInfer serves an observer, the async observer is on
unless you pass ``--no-async-observer``; it watches the run in the background and
can interrupt a cell to trigger a replan. The example turns it off. Adjust the run
with these flags:

- **RUAInfer server**: replace ``http://127.0.0.1:18080`` in both commands with your server's URL.
- **Semantic map**: replace ``--map`` with ``--no-map`` to run without FastPerception, and remove ``segmenter`` from the ``--roles`` of ``rpent check-inference``.

Stop the environment server in the first terminal after the run.

.. dropdown:: Optional: Direct Endpoints

   Replace ``--ruainfer-url`` with ``--planner-url``, ``--planner-model``,
   ``--grounder-url`` and ``--segmenter-url``. Omit ``--segmenter-url`` with
   ``--no-map``.

.. _inspect-the-result:

View Results
------------

The default output directory is ``logs/<timestamp>_<task_name>_<split>_s<seed>/``; pass ``--output-dir`` to choose another one.

Task success comes from the environment’s ``_check_success()`` result. RLDX-1 exposes it as ``state.success``; Lento exposes it as ``task_success`` in ``data.state()``. The planner’s ``finish`` status ends its conversation and is not an evaluation label. Inspect ``result.json``, ``transcript_*.json``, and ``run.log`` in the output directory; service startup errors are in ``env_server.log`` and ``vla_server.log``.

For Lento runs, ``success`` in ``result.json`` holds the same native verdict, with ``success_source: "task_success"``. A cancelled run or an unconfirmed control step leaves ``success`` at ``null`` and ``valid`` at ``false``; ``stop_info`` gives the reason. ``stateless/report.json`` and ``code_policy/`` hold the planner and cell execution records (see :ref:`pyrua-run-records`).

Use ``--dashboard`` to watch cameras and planner output; see :doc:`../guides/dashboard` for the shared workflow.

Task Memory
-----------

This workflow applies only to the default RLDX-1 mode (``--code-api default``).

CLI and Dashboard select HF memory by planner model: ``gpt-5.5`` uses
``robocasa/GPT_5.5_xhigh/`` and ``gpt-6-astra`` uses
``robocasa/GPT_6_astra_high/``. Other models use GPT-5.5 memory with a warning.
The default HF branch is ``main``. Selection does not change the model's
reasoning effort. Override the corpus with ``--memory-version``:

.. code-block:: bash

   rpent --robot robocasa --task-name OpenDrawer --seed 1 \
     --am-checkpoint /path/to/rldx --planner codex --model gpt-6-astra \
     --memory-profile hf --memory-version GPT_5.5_xhigh

.. code-block:: text

   robocasa/<memory-version>/
   ├── task-specific/
   └── global/

Global memory is required. Task JSON and recipe must both exist or both be
absent; task Markdown is optional. RPent file tools expose only the memory
allowed for the current task.

.. _custom-memory-sources:

To evaluate with a fixed local copy, use
``--memory-profile local --memory-dir <directory>``; download and run commands
are in :ref:`reproduce-target50`. Expand the details below for filenames,
local exploration output and custom sources.

.. dropdown:: Memory File Selection and Custom Sources

   .. _robocasa-memory-selection:

   HF mode uses the selected ``robocasa/<memory-version>/`` subtree. It provides
   ``<Task>_s0.json``, ``<Task>_s0_recipe.jsonl``, optional ``<Task>.md`` and
   ``global/GLOBAL_MEMORY.md``. The evaluation ``--seed`` changes the scene;
   reference memory still uses ``_s0``.

   Local evaluation uses ``--memory-profile local --memory-dir <directory>`` and
   supports two task file conventions:

   - Published corpus: ``task-specific/<Task>_s0.json`` and ``<Task>_s0_recipe.jsonl``.
   - Exploration output: ``task-specific/<Task>_<split>_s0.json`` and ``<Task>_<split>_s0_recipe.jsonl``.

   JSON and recipe must both exist or both be absent. If absent, the planner uses
   global guidance and live observations. If both conventions exist for the same
   task, separate them with different ``--memory-dir`` directories. ``<Task>.md``
   is optional; its absence is logged.

   Local evaluation also exposes ``global/*.md`` and ``task-family/*.md`` whose
   YAML frontmatter matches all of ``suite: robocasa``, ``regime: <split>`` and
   ``task_id: <Task>``. At least one readable global file is required.

   Prompts and RPent file tools share the selected file list. The tools deny
   other tasks, other splits, the root ``MEMORY.md`` index and ``_internal/``;
   this restriction applies only to RPent tools. CLI checks memory before starting
   services. Dashboard selects and validates HF memory for each task after its model is
   known; shared services may already be running. Local mode checks the directory
   and global layer before shared startup, then validates each task.

   The planner reads memory as needed. Live task language, RGB-D, progress and
   tool results take precedence. Continue VLA calls while contact, a held object
   or visible progress persists; after two consecutive calls without contact or
   progress, re-ground and make a bounded pose adjustment. Each call uses the
   full live task language. Historical ``vla_act`` describes strategy; historical
   coordinates must not be replayed.

   Each run starts a fresh record of selected files, missing layers and actual
   reads, even when reusing an output directory. Zero or partial reads can produce
   valid environment results; missing or corrupt audits are reported separately.
   Results record the profile and task-family identity for boundary checks.

   .. rubric:: Custom Memory Sources

   For another HF dataset with the same layout, set
   ``RPENT_MEMORY_HF_REPO=<owner>/<dataset>`` and use ``--memory-profile hf``.
   The variable takes a repository ID.

   For a custom subtree or branch, download into a fresh directory and use local
   mode. Add ``--revision <branch>`` to select a branch:

   .. code-block:: bash

      hf download <owner>/<dataset> --repo-type dataset \
         --include '<subpath>/**' --local-dir ./custom-memory

      # Add to the RPent run command:
      # --memory-profile local --memory-dir ./custom-memory/<subpath>

   The selected directory should contain ``task-specific/`` and ``global/`` and
   meet the file-selection rules above.

.. _exploration:

Exploration Mode
----------------

This workflow applies only to the default RLDX-1 mode (``--code-api default``).

Add ``--explore`` to let the planner reset, retry and save local memory. The
directory may start empty. Each run allows up to three planner sessions, with
at most five attempts per session by default:

.. code-block:: bash

   rpent --robot robocasa --task-name OpenDrawer --split target --seed 0 \
     --am-checkpoint /path/to/rldx \
     --planner codex --reasoning-effort high --planner-timeout-s 7200 \
     --explore --explore-sessions 3 --explore-attempts-per-session 5 \
     --memory-dir /path/to/robocasa-memory

- **Drafts:** notes go to the current task's inbox; exploration can read the root
  ``MEMORY.md`` index.
- **Merging:** when the run ends normally without an agent execution error,
  accepted proposals are merged into ``task-family/`` and ``global/``, the successful
  audit/recipe pair goes into ``task-specific/``, and the index is updated. Use
  ``--no-auto-merge-memory`` to disable automatic merging.
- **Evaluation:** use seed-0 exploration output with ``--memory-profile local``
  pointing to the same directory. Global memory must be published first;
  evaluation exposes only memory for the current task and split.

.. _reproduce-target50:

Experiment Reproduction (Target50)
----------------------------------

This workflow applies only to the default RLDX-1 mode (``--code-api default``).

Target50 covers 50 kitchen tasks and 340 runs. The example below uses Codex,
GPT-5.5 and xhigh with task-specific and global memory.

.. _run-and-check-results:

1. Prepare Memory and Settings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Complete the installation, resource downloads and Codex login above. Download
memory into a fresh directory and keep it unchanged throughout the evaluation:

.. code-block:: bash

   hf download RLinf/RPent-memory --repo-type dataset \
      --include 'robocasa/GPT_5.5_xhigh/**' --local-dir ./target50-memory

Set the action parameters and clear any legacy environment override for ``--seed``:

.. code-block:: bash

   export RLDX_MAX_CHUNKS=40
   export RLDX_SETTLE_PATIENCE=999
   export RLDX_ACTION_STEPS_PER_CHUNK=8
   unset RLDX_RESET_SEED

2. Run Each Task and Seed
~~~~~~~~~~~~~~~~~~~~~~~~~

Start with ``OpenDrawer`` at seed 1:

.. code-block:: bash

   rpent --robot robocasa \
         --task-name OpenDrawer --split target --seed 1 \
         --am-checkpoint ./checkpoints/rldx-1-ft-rc365 \
         --env-cuda-device 0 --am-cuda-device 0 \
         --planner codex --model gpt-5.5 --reasoning-effort xhigh \
         --max-turns 100 --planner-timeout-s 1800 \
         --memory-profile local \
         --memory-dir ./target50-memory/robocasa/GPT_5.5_xhigh \
         --output-dir ./runs/target50/atomic/OpenDrawer_s1

Repeat for every task and seed in the matrix below. Task names are listed in
:ref:`Full Task List <robocasa-task-list>`; the manifest is ``robots/robocasa/eval/target50.json``.

.. list-table:: RoboCasa Target50 matrix
   :header-rows: 1
   :widths: 30 15 20 20 15

   * - Split
     - Tasks
     - Seed range per task
     - Run timeout
     - Runs
   * - Atomic
     - 18
     - 1--10
     - 1800 s
     - 180
   * - Composite-Seen
     - 16
     - 1--5
     - 3600 s
     - 80
   * - Composite-Unseen
     - 16
     - 1--5
     - 3600 s
     - 80
   * - **Total**
     - **50**
     -
     -
     - **340**

Run Atomic, then Composite-Seen, then Composite-Unseen. For both composite
groups, use ``--planner-timeout-s 3600`` and output directories
``composite_seen/<Task>_s<seed>`` or ``composite_unseen/<Task>_s<seed>`` under
``./runs/target50/``.

Do not reset the environment during evaluation. Keep task failures and planner
timeouts as results; retry infrastructure failures only when they produced no
valid environment result.

3. Check Results
~~~~~~~~~~~~~~~~~

Each run saves ``result.json`` in its output directory. Success comes from the
environment's ``state.success``. Check and summarize the results with:

.. code-block:: bash

   python -m robots.robocasa.eval.validate_target50 ./runs/target50

A complete evaluation reports ``valid_cells=340`` and ``expected_cells=340``,
with no validation errors and exit code 0. Partial evaluations list missing
results and return a nonzero exit code. Overall success weights all 50 tasks
equally.

.. _task-matrix:

.. _evaluation-protocol:

.. _leaderboard-and-historical-compatibility:

.. _reported-and-historical-target50-results:

.. _historical-codex-reproduction:

Published scores are on the :doc:`leaderboard <../leaderboard/performance>`.
Expand the details below for task names, evaluation settings and score references.

.. dropdown:: Full Task List

   .. _robocasa-task-list:

   Seen/unseen describes whether tasks occur in the pretraining data; target kitchens
   form a separate held-out scene split. See the `RoboCasa dataset definitions
   <https://robocasa.ai/docs/build/html/datasets/datasets_overview.html>`_.
   The tasks split into three groups:

   - **Atomic (18)** — single-primitive articulation and pick-place
     tasks: ``CloseBlenderLid``, ``CloseFridge``,
     ``CloseToasterOvenDoor``, ``CoffeeSetupMug``, ``NavigateKitchen``,
     ``OpenCabinet``, ``OpenDrawer``, ``OpenStandMixerHead``,
     ``PickPlaceCounterToCabinet``, ``PickPlaceCounterToStove``,
     ``PickPlaceDrawerToCounter``, ``PickPlaceSinkToCounter``,
     ``PickPlaceToasterToCounter``, ``SlideDishwasherRack``,
     ``TurnOffStove``, ``TurnOnElectricKettle``, ``TurnOnMicrowave``,
     ``TurnOnSinkFaucet``.
   - **Composite seen (16)** — multi-step tasks represented in the pretraining data: ``ScrubCuttingBoard``, ``StackBowlsCabinet``,
     ``WashLettuce``, ``RinseSinkBasin``, ``PreSoakPan``,
     ``StirVegetables``, ``LoadDishwasher``, ``SteamInMicrowave``,
     ``SetUpCuttingStation``, ``GetToastedBread``, ``DeliverStraw``,
     ``KettleBoiling``, ``PrepareCoffee``, ``StoreLeftoversInBowl``,
     ``SearingMeat``, ``PackIdenticalLunches``.
   - **Composite unseen (16)** — multi-step tasks absent from the pretraining data: ``ArrangeBreadBasket``,
     ``ArrangeTea``, ``BreadSelection``, ``CategorizeCondiments``,
     ``CuttingToolSelection``, ``GarnishPancake``, ``GatherTableware``,
     ``HeatKebabSandwich``, ``MakeIceLemonade``, ``PanTransfer``,
     ``PortionHotDogs``, ``RecycleBottlesByType``,
     ``SeparateFreezerRack``, ``WaffleReheat``, ``WashFruitColander``,
     ``WeighIngredients``.

   Pass any of these to ``--task-name``. The full RoboCasa catalog is
   larger; see the `RoboCasa <https://robocasa.ai>`_ upstream.

.. dropdown:: Action Settings

   .. _robocasa-action-settings:

   The three Target50 settings apply to each RLDX tool call:

   .. list-table:: Target50 RLDX settings
      :header-rows: 1
      :widths: 42 12 46

      * - Environment variable
        - Value
        - Meaning
      * - ``RLDX_MAX_CHUNKS``
        - 40
        - Maximum prediction chunks per call; ordinary RoboCasa uses 70.
      * - ``RLDX_SETTLE_PATIENCE``
        - 999
        - Consecutive chunks with little end-effector and gripper motion before stopping as settled. This exceeds the 40-chunk cap.
      * - ``RLDX_ACTION_STEPS_PER_CHUNK``
        - 8
        - Actions executed from each prediction chunk.

.. dropdown:: Evaluation Protocol

   .. _robocasa-protocol-history:
   .. _robocasa-evaluation-protocol:

   The current evaluation uses task-specific and global memory together.
   ``target50.json`` uses protocol ``robocasa-harness-vla-v2`` and
   result schema ``1.1``, with GPT-5.5 as the reference configuration. Installation
   dependencies are declared in the RoboCasa component manifests (``robot-robocasa``,
   ``sim-robocasa``, ``model-rldx``). For custom tasks, seeds or planner
   settings, pass a manifest using the current protocol:

   .. code-block:: bash

      python -m robots.robocasa.eval.validate_target50 /path/to/results \
         --manifest /path/to/manifest.json

   For comparisons, keep a copy of the memory and record its HF commit or file
   hashes locally, alongside the resolved commits of source dependencies on their
   ``rpent_v0.2`` branches. Memory is not version-pinned; the validator does not compare
   its contents across runs.

.. dropdown:: Published Target50 Scores

   .. _robocasa-reported-results:

   See the :doc:`leaderboard <../leaderboard/performance>` for RPent scores
   and model configurations.
   Overall weights all 50 tasks equally; it is not the fraction of successful
   cells among 340.

   Harness VLA's GPT-5.5 reference results are in
   `paper Table 4 <https://arxiv.org/html/2607.08448v4#S3.T4>`_.

.. _environment-smoke-tests:

Environment Checks
------------------

Run the end-to-end GPU check to verify both the simulator and VLA inference. It
needs test tools from ``infra-dev`` and working GPU/EGL; create
``.venv-robocasa-dev`` once with
``./rpent-install.sh install robot-robocasa infra-dev --venv .venv-robocasa-dev``
and activate it before running the command below. Skipped tests are not passes,
and this check does not produce leaderboard scores.

End-to-End GPU Check
~~~~~~~~~~~~~~~~~~~~

After installing dependencies, kitchen assets, and the RLDX-1 checkpoint, select
an available GPU and a fresh output directory, then run the declarative RoboCasa
suite (which exercises every advertised tool through the public CLI without a
planner API key):

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 \
   MUJOCO_GL=egl \
   PYOPENGL_PLATFORM=egl \
   ROBOCASA_ASSETS_PATH=~/.robocasa/assets \
   RLDX_CHECKPOINT_PATH="$PWD/checkpoints/rldx-1-ft-rc365" \
   RPENT_E2E_SUITE=robocasa \
   RPENT_E2E_OUTPUT_DIR="$PWD/e2e-robocasa" \
   python -m pytest tests/e2e_tests/test_suites.py -v

To run the same check in a clean virtual environment created from scratch, use
``bash tests/e2e_tests/run_gpu_suite.sh robocasa /path/to/new-output-dir /path/to/new-venv-root``.
See :doc:`../development/testing` for suite configuration and :ref:`add-robot-testing` for ``tool-coverage.json`` output.

.. _robocasa-troubleshooting:

Troubleshooting
---------------

Start with the output directory's logs: ``env_server.log`` for environment
startup, ``vla_server.log`` for VLA startup, and ``run.log`` for task execution.

Downloads and Assets
~~~~~~~~~~~~~~~~~~~~

- **Slow or interrupted downloads:** set ``UV_HTTP_TIMEOUT=600`` for packages;
  retry model downloads or use the mirror below. Keep TLS verification enabled
  and check completeness rather than file size alone.
- **Insufficient disk space:** caches and temporary directories need room for
  ZIP archives and unpacked files, plus existing assets during replacement.
  The asset filesystem must support hard links.
- **Missing or conflicting assets:** rerun the asset download with
  ``--skip-existing`` to check files. Use ``--overwrite`` below only when you
  intend to replace existing files.

.. dropdown:: Asset Replacement and Model Download Mirror

   The asset root needs downloaded collections and bundled scene, arena and
   fixture files, including attribution files. Conflicting files are preserved
   by default; to replace them intentionally, run:

   .. code-block:: bash

      robocasa-download-assets --assets-path ~/.robocasa/assets --no-macros --overwrite -y

   ``--overwrite`` takes precedence over ``--skip-existing`` and replaces only
   files in the installation scope. Rerun interrupted downloads.

   For slow model downloads, use the mirror with the same revision:

   .. code-block:: bash

      HF_ENDPOINT=https://hf-mirror.com hf download RLWRLD/RLDX-1-FT-RC365 \
         --revision 587e9ecdcc5e7184fcc17f58713908edff5af041 \
         --local-dir ./checkpoints/rldx-1-ft-rc365

Startup and Inference
~~~~~~~~~~~~~~~~~~~~~

- **Missing RLDX interfaces in an old environment:** rebuild the environment
  with ``./rpent-install.sh install robot-robocasa --venv .venv-robocasa --force``
  so ``rlinf-rldx`` is reinstalled from the current branch. Older PyPI wheels
  can lack required interfaces even with the same version number.
- **Missing navigation camera:** if the error names ``mobilebase0_navview``,
  rebuild with ``./rpent-install.sh install robot-robocasa --venv .venv-robocasa --force``
  to update Robosuite rather than patching XML.
- **Directory permission errors:** use the source dependencies installed by
  ``robot-robocasa``; XML conversion should write temporary files. Set
  ``NUMBA_CACHE_DIR`` to a writable directory without changing package permissions.
- **CUDA/EGL unavailable:** select Torch/torchvision for your machine, then run
  the :ref:`environment checks <environment-smoke-tests>` to verify GPU operations
  and rendering. The driver version alone does not confirm a working setup.
- **Missing offline model files:** check the :ref:`support files and cache paths
  <robocasa-vla-configuration>`. ``NO_ALBUMENTATIONS_UPDATE=1`` only disables an
  update check; keep image processing and geometry fallback settings unchanged.
- **Proxies interfere with RPC:** ``127.0.0.1`` and ``localhost`` bypass proxies
  automatically. For other services that need a direct connection, add their
  exact hostname to ``NO_PROXY`` and ``no_proxy``. Keep remote planner proxies.

Memory Reads
~~~~~~~~~~~~

If ``read_text_file`` cannot find current-task memory, check
the selected corpus's ``task-specific/`` directory and the task name.
See :ref:`memory file selection <robocasa-memory-selection>` for naming rules.
Atomic tasks have no published optional ``<Task>.md``; another task's memory
is never used as a substitute.

Implementation Notes
--------------------

See :doc:`../development/add_robot` for integration guidance. RoboCasa-specific
observation and session details are below.

.. dropdown:: Observations, Sessions and Exploration Details

   - **Environment tools:** the toolkit provides actions, state reads and
     ``finish``. Grasp checks and action assembly run in the environment service.
     The skill uses the environment client for rendering/actions and the model
     client for RLDX-1 inference.
   - **Model inputs:** three camera video tensors have shape ``(1, T, H, W, 3)``,
     where ``T`` is the history length, alongside ``state.*`` and ``annotation.*``.
   - **Session isolation:** ``RpcClient`` registers a private ``rpc_`` + UUID hex
     ID during ``wait_for_ready``. The server passes it to ``predict`` /
     ``reset_session`` to isolate each client's RLDX memory and RTC state. The ID
     is outside observations; ``rldx_skill`` / ``vla_client`` do not handle it.
   - **Session cleanup:** the server periodically removes idle sessions, with a
     default timeout of 3600 seconds. Clients send ``session.close`` via ``atexit``.
   - **Exploration prompts:** ``robots/robocasa/prompts/explore.py`` covers mobile
     base use, ``task_progress``, RLDX continuity and failure notes. ``reset`` uses
     the native episode reset; only the winning commands after the final reset
     are exported.
