RoboDojo
========

.. figure:: https://media.luminis-sim.com/media/home/teaser.png
   :alt: RoboDojo simulation and real-world benchmark overview
   :width: 90%
   :align: center

   RoboDojo simulation and real-world benchmark overview. Source: `RoboDojo project <https://robodojo-benchmark.com/>`_.

Run bimanual tabletop tasks with RPent on RoboDojo's dual ARX-X5 arms in Isaac Sim.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      Analytical primitives, VPP2 (default), and Awomo05

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``

   .. grid-item-card:: Tasks

      Bottle disposal, pen-holder filling, bowl stacking, and other tabletop tasks.

   .. grid-item-card:: Hardware

      Linux, NVIDIA GPU; Python 3.11; Isaac Sim 5.1.

Tasks
~~~~~

The `RoboDojo simulation task catalog <https://robodojo-benchmark.com/doc/sim-tasks/>`_
groups 42 benchmark tasks into five capability categories:

.. list-table::
   :header-rows: 1

   * - Category
     - Tasks
     - Focus
   * - Generalization
     - 12
     - Varied objects and layouts, including random variants.
   * - Memory
     - 6
     - State tracking and sequence recall.
   * - Precision
     - 8
     - Manipulation with tight spatial constraints.
   * - Long-Horizon
     - 8
     - Multi-step tasks with several subgoals.
   * - Open
     - 8
     - Open-ended or language- and image-conditioned tasks.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - The planner can inspect head and wrist RGB-D images, calibration and arm state. Both action models use three RGB views. VPP2 also uses image history and end-effector state, and Awomo05 uses joint state.
   * - Action
     - Use motion and gripper primitives with either backend. VPP2 executes planner subtasks with ``vpp2_act``. Awomo05 executes the full task instruction with ``awomo05_act``.
   * - Reward / success
     - RoboDojo's native environment determines task success, recorded in the ``success`` field of ``result.json``.
   * - Task prompt
     - The current scene's RoboDojo task description, read through ``view_env_state``.

For tool coordinates, grasp poses and motion constraints, see the `robot operation guide <https://github.com/RLinf/RPent/blob/main/robots/robodojo/guides/GUIDE_RPENT.md>`_.

Installation and Resources
--------------------------

RoboDojo requires Python 3.11, an NVIDIA driver compatible with `Isaac Sim 5.1 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_, the CUDA toolkit (including NVCC), and a compiler for cuRobo. Make sure the ``rpent`` launcher is installed (``uv tool install ./cli``; see :doc:`../get_started/installation`), then install the simulator and model workers:

.. code-block:: bash

   rpent install --robot robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

.. dropdown:: Blackwell GPU installation

   On Blackwell GPUs, add ``--torch-backend cu128`` to the installer command above. If the environment already has the CUDA 12.6 build, replace it with the CUDA 12.8 build.

   .. code-block:: bash

      UV_TORCH_BACKEND=cu128 uv pip install --python .venv-robodojo/bin/python \
        --override components/sim/robodojo/requirements/robodojo-override.txt \
        --reinstall-package torch --reinstall-package torchvision \
        torch==2.7.0 torchvision

Install the pinned IsaacLab revision in editable mode and keep its checkout for the runtime.

.. code-block:: bash

   git clone --no-checkout https://github.com/yuechen0614/IsaacLab.git /path/to/IsaacLab
   git -C /path/to/IsaacLab checkout afca7b09d60d8beb9c1cb28b43066499940b969b
   uv pip install --no-deps \
     -e /path/to/IsaacLab/source/isaaclab \
     -e /path/to/IsaacLab/source/isaaclab_assets \
     -e /path/to/IsaacLab/source/isaaclab_tasks

Download Simulator Resources
----------------------------

Download the robot, object, material, and layout files from the
`RoboDojo dataset <https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo>`_
and set the resource directory:

.. code-block:: bash

   hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
     --include 'Assets/**' --local-dir /path/to/robodojo
   export ROBODOJO_ASSETS_ROOT=/path/to/robodojo

For a read-only asset mount, start the simulator once with write access at the final mount path so cuRobo can save the correct absolute paths. For offline scene assets, see :ref:`offline assets <robodojo-local-nvidia-assets>`.

VLA Configuration
-----------------

RoboDojo supports two action-model backends: VPP2 (default) and Awomo05 (selected with ``--am-backend awomo05``). Configure the backend you plan to run.

.. _vpp2-setup:

VPP2 Backend (Default)
~~~~~~~~~~~~~~~~~~~~~~

RPent starts VPP2 in the active environment by default. Use the official `VPP2 RoboDojo implementation <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_
and the paired 100k weights from `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_.
Replace ``/path/to/vpp2`` with your local resource directory:

.. code-block:: bash

   export VPP2_MODEL_PATH=/path/to/vpp2
   git clone --no-checkout https://github.com/roboterax/video-prediction-policy-2.git \
     "$VPP2_MODEL_PATH/policy"
   git -C "$VPP2_MODEL_PATH/policy" checkout 72c17acf022494ff63617be86079bb92e92f5bf8
   hf download Haodong082399/VPP2 --local-dir "$VPP2_MODEL_PATH" \
     --include 'checkpoints/joint2b_s100000/**' \
     --include 'checkpoints/Wan2.1-I2V-14B-480P/**'

Install the model dependencies using the pinned project's
`inference environment instructions
<https://github.com/roboterax/video-prediction-policy-2/blob/72c17acf022494ff63617be86079bb92e92f5bf8/docs/robodojo.md#policy-environment>`_.
Same-environment runs read ``VPP2_MODEL_PATH`` automatically (or pass ``--am-checkpoint``).

For a separate VPP2 environment, add ``--am-python /path/to/vpp2-env/bin/python``
and ``--am-checkpoint /path/to/vpp2`` to the RPent task command. Use the model
environment's Python executable and the VPP2 resource root, respectively.

VPP2's default ``auto`` offload mode keeps some weights in CPU memory on GPUs below 60 GiB (requires ``accelerate`` in the VPP2 environment). Set ``RPENT_VPP2_OFFLOAD`` to ``cpu`` or ``none`` to force or disable offload; a standalone server's ``--offload {auto,cpu,none}`` takes precedence.

.. dropdown:: Start a standalone VPP2 service (required for leaderboard reproduction, optional for ``rpent``)

   To manage the service yourself, install the policy dependencies and RPent's
   core package in the model environment, then start the service from the RPent
   checkout:

   .. code-block:: bash

      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

   Add ``--am-endpoint socket://127.0.0.1:9201`` to the task command.

.. _awomo05-setup:

Awomo05 Backend (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~

Download the Awomo05 adapter and its matching `RoboDojo weights <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_, then select it with ``--am-backend awomo05``:

.. code-block:: bash

   export AWOMO05_MODEL_PATH=/path/to/awomo05
   git clone --no-checkout https://github.com/RoboDojo-Benchmark/RoboDojo.git \
     "$AWOMO05_MODEL_PATH/policy"
   git -C "$AWOMO05_MODEL_PATH/policy" checkout 2184bf8844ea9d205382c4aefa3a694311418251
   git -C "$AWOMO05_MODEL_PATH/policy" submodule update --init XPolicyLab
   git -C "$AWOMO05_MODEL_PATH/policy/XPolicyLab" fetch origin 562c14cf08b9e6e411e7d76f192740afced77160
   git -C "$AWOMO05_MODEL_PATH/policy/XPolicyLab" checkout 562c14cf08b9e6e411e7d76f192740afced77160
   export AWOMO05_WEIGHTS="$AWOMO05_MODEL_PATH/checkpoints"
   bash "$AWOMO05_MODEL_PATH/policy/XPolicyLab/policy/Awomo05/download_weights.sh"

Install the model dependencies using the pinned project's
`inference environment instructions <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__.
Same-environment runs read ``AWOMO05_MODEL_PATH`` automatically (or pass ``--am-checkpoint``).

.. dropdown:: Start a standalone Awomo05 service (optional)

   To manage the service yourself, install the policy dependencies and RPent's
   core package in the model environment, then start the service from the RPent
   checkout:

   .. code-block:: bash

      python -m components.models.awomo05.server --model-path /path/to/awomo05 \
        --host 127.0.0.1 --port 9205

   Add ``--am-endpoint socket://127.0.0.1:9205`` to the task command.

SAM3 Configuration
------------------

SAM3 provides object segmentation. Request access on the
`facebook/sam3 model page <https://huggingface.co/facebook/sam3>`_, then
download ``sam3.pt`` and set its path:

.. code-block:: bash

   hf download facebook/sam3 sam3.pt --local-dir /path/to/sam3
   export SAM3_CHECKPOINT_PATH=/path/to/sam3/sam3.pt

Alternatively, download the same file from
`ModelScope <https://modelscope.cn/models/facebook/sam3>`_ and set
``SAM3_CHECKPOINT_PATH`` to the local file.

.. dropdown:: Start a standalone SAM3 service (required for leaderboard reproduction, optional for ``rpent``)

   Export ``SAM3_CHECKPOINT_PATH`` in the SAM3 Python environment, then start
   the SAM3 RPC service when running the XPolicyLab runner or sharing one SAM3
   process across runs:

   .. code-block:: bash

      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200

   Add ``--sam3-endpoint socket://127.0.0.1:9200`` to ``rpent`` or
   ``python -m robots.robodojo.xpolicylab``.

Run a Task
----------

Set up VPP2 and SAM3 and configure Codex with :doc:`../guides/configure_planner`. From the active environment, check the connection and run the bottle-disposal task at seed 0, layout 0 (replace ``--model`` if your planner uses another model; the first Isaac Sim launch can take tens of seconds while compiling shaders).

.. code-block:: bash

   rpent check-llm --planner codex --model gpt-6.2-astra
   export ROBODOJO_PLACEMENT_SETTLE_STEPS=1000  # Recommended: let objects settle; the default is 20 steps
   export OMNI_KIT_ACCEPT_EULA=YES  # Recommended for the first non-interactive start; omit if the Kit license is already accepted
   rpent --robot robodojo --am-backend vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model gpt-6.2-astra --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir ./runs/bottle-disposal

View Results
------------

Open ``runs/bottle-disposal/result.json`` (or ``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/result.json`` when ``--output-dir`` is omitted). Check that ``environment_result_available=true`` and ``agent_error_present=false``, then read ``success`` for RoboDojo's verdict; a planner call to ``finish`` only ends the planning loop and does not mark the task successful. Open ``videos/`` to replay the head and left/right wrist camera recordings.

``score`` reports task progress on a 0–100 scale (unreadable by the planner): successful episodes score 100, while failed episodes receive partial credit for completed stages or 0 when a task has no stage scores. When a score is missing (``score_available=false`` and ``score=null``), check ``score_error`` for read failures; in ``eval-fair`` mode (fair-evaluation mode, which blocks access to environment evaluation results), no progress score is recorded.

Inspect ``states.json`` and the corresponding images for observations, ``transcript_*.json`` for tool calls, ``run.log`` for planner errors, and ``robodojo_env_server.log`` for local simulator server logs. For live monitoring, see :doc:`../guides/dashboard`.

Common Options
--------------

Use ``--task`` to select the task, ``--seed`` for its layout group and ``--layout`` for a layout within that group. Both numbers default to 0. With ``--random``, RoboDojo generates a new scene and ignores ``--layout``.

Use ``--source-root`` for a local RoboDojo checkout and ``--sim-python`` for a separate simulator environment. Child services inherit the current shell environment (the CLI does not auto-load ``config/runtime.env``). For GPU allocation and full options, see :doc:`../guides/cli` or run ``rpent --robot robodojo --help``; for remote/shared services, see :doc:`../guides/advanced_deployment`.

Task Memory and Exploration Mode
--------------------------------

Evaluation reads Hugging Face memory by default. Standard and ``*_random`` task variants each use their own reference from seed 0, layout 0. To record local memory for ``stack_blocks``, run:

.. code-block:: bash

   rpent --robot robodojo --task stack_blocks --seed 0 --layout 0 --explore \
     --planner codex --model gpt-6.2-astra --memory-dir ./memory/robodojo-local

Exploration requires a fixed layout and cannot be combined with ``--random``; to explore a saved randomized layout variant, use ``--task stack_blocks_random``. To evaluate the same task with the saved memory, use seed 1 and replace ``--explore`` with ``--memory-profile local``. See :doc:`../guides/memory` for memory revisions and exploration limits.

.. _robodojo-experiment-reproduction:

Experiment Reproduction
-----------------------

Use ``rpent --robot robodojo`` to test a single task and layout. To reproduce the :doc:`leaderboard <../leaderboard/performance>`, run the XPolicyLab runner (``python -m robots.robodojo.xpolicylab``), which connects RPent through the `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ policy interface to RoboDojo's official evaluation client so the client advances the simulation, ends each episode, and scores it. Leaderboard reproduction uses VPP2 as its only action model with frozen 100k weights, requires SAM3 for segmentation, and downloads the pinned Hugging Face memory by default. The published seed-1 run achieved 74.44% overall success (equal-weight mean across the four dimensions; 1,236/1,700 pooled episodes) and a mean progress score of 79.83 across 1,700 episodes.

Leaderboard Results
~~~~~~~~~~~~~~~~~~~

The published run covers 34 base tasks (46 task variants total: 12 Generalization tasks in both standard and randomized variants, plus 22 tasks across Precision, Memory, and Long-Horizon) at their native action limits and excludes the eight Open tasks. Each Generalization variant has 25 layouts (50 per task), and all other tasks have 50 layouts each. Generalization pools both variants, and Overall weights the four dimensions equally.

.. list-table::
   :header-rows: 1

   * - Split
     - Episodes
     - Success rate
     - Mean progress score
   * - Overall
     - 1,700
     - 74.44%
     - 79.83
   * - Generalization
     - 600
     - 69.00%
     - 73.22
   * - Gen-Standard
     - 300
     - 79.67%
     - 82.88
   * - Gen-Random
     - 300
     - 58.33%
     - 63.55
   * - Precision
     - 400
     - 75.75%
     - 79.44
   * - Memory
     - 300
     - 93.00%
     - 93.05
   * - Long-Horizon
     - 400
     - 60.00%
     - 73.61

Single-Episode Verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Prepare the environment and planner.** From your RPent ``main`` checkout, follow
   `Installation and Resources`_ to activate the ``.venv-robodojo`` environment.
   Make sure ``ffmpeg`` is on ``PATH`` for recording. Follow
   :doc:`../guides/configure_planner` to set up Codex, then run
   ``rpent check-llm --planner codex --model gpt-6.2-astra``. Before the first
   unattended Isaac Sim launch, run ``export OMNI_KIT_ACCEPT_EULA=YES``.
2. **Prepare the simulator assets and evaluation client.** Follow
   `Download Simulator Resources`_ to download the assets and set ``ROBODOJO_ASSETS_ROOT``. Complete
   the one-time checkout, cuRobo configuration, and camera setup below.

   .. dropdown:: Required on first use: prepare the RoboDojo evaluation client
      :open:

      Set ``ROBODOJO_ROOT`` to a new source directory. The following commands check out
      RoboDojo and its XPolicyLab submodule and link the assets you downloaded.

      .. code-block:: bash

         export ROBODOJO_ROOT=/path/to/RoboDojo
         git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_ROOT"
         git -C "$ROBODOJO_ROOT" fetch origin pull/87/head:pr-87
         git -C "$ROBODOJO_ROOT" checkout 688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5
         git -C "$ROBODOJO_ROOT" submodule update --init XPolicyLab
         git -C "$ROBODOJO_ROOT/XPolicyLab" fetch origin 5d0be1499634d3176258c8f2e31f5fe816497b0a
         git -C "$ROBODOJO_ROOT/XPolicyLab" checkout 5d0be1499634d3176258c8f2e31f5fe816497b0a
         ln -sfn "$ROBODOJO_ASSETS_ROOT/Assets" "$ROBODOJO_ROOT/Assets"

      While the assets are writable at their final mount path, generate
      ``Assets/Robots/x5/curobo.yml`` for local motion planning.

      .. code-block:: bash

         (cd "$ROBODOJO_ASSETS_ROOT" && \
           python "$ROBODOJO_ROOT/utils/update_embodiment_config_path.py")

      Enable depth and calibration outputs in the RoboDojo checkout.

      - In ``env_cfg/arx_x5.yml``, set ``depth``, ``intrinsic_matrix``, and
        ``extrinsic_matrix`` to ``true`` under ``observation.vision``. Keep
        ``approximate_depth: false``.
      - In ``env_cfg/camera/camera_config.yml``, find ``cam_head``,
        ``cam_left_wrist``, and ``cam_right_wrist`` under ``annotator``. Set
        ``enabled: true`` for each camera and uncomment its
        ``distance_to_image_plane_capture`` block. Keep
        ``type: distance_to_image_plane`` and ``device: cpu`` in all three blocks.

3. **Start VPP2 and SAM3.** In separate terminals (see `VLA Configuration`_ and
   `SAM3 Configuration`_ for environment setup), start the VPP2 action-model
   service on port 9201 and the SAM3 perception service on port 9200, and leave
   both running:

   .. code-block:: bash

      # Terminal A (VPP2 environment)
      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

      # Terminal B (SAM3 environment, with SAM3_CHECKPOINT_PATH exported)
      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200
4. **Run one episode.** Return to the terminal from step 1 and test the evaluation
   setup on layout 0 of ``stack_bowls``. Use a new output directory.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task stack_bowls --seed 1 --layouts 0 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/stack-bowls-s1-l0

   Open ``./runs/stack-bowls-s1-l0/result-check.json`` and check that ``videos_complete`` is ``true`` for the three camera recordings.

Full Evaluation and Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Run the full evaluation.** After the single-episode check passes, evaluate all four dimensions. In this example, ``--worker 0:0`` assigns both the evaluation client and local motion planning to GPU 0.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" \
        --dimensions generalization precision memory long-horizon --seed 1 \
        --worker 0:0 --am-endpoint socket://127.0.0.1:9201 \
        --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra --reasoning-effort high \
        --timeout 4800 --output-dir ./runs/robodojo-s1

2. **View the results.** When the batch finishes, open ``official-results/_summary.md`` in the batch output directory for the official scores. Single-task runs (such as ``runs/stack-bowls-s1-l0/``) and each task subdirectory inside a batch (``runs/robodojo-s1/<task>/``) share the same per-task layout:

   .. code-block:: text

      # Per-task output (single-task run or runs/robodojo-s1/<task>/)
      runs/stack-bowls-s1-l0/
      ├── result-check.json
      ├── manifest.json              # Records result_dir below
      └── episodes/<tag>/<attempt>/report.json

      # Official client output (path recorded in manifest.json -> result_dir)
      <result_dir>/
      └── _result.json

      # Full batch summary
      runs/robodojo-s1/
      ├── <task>/                    # Per-task layout above
      └── official-results/_summary.md

   .. list-table::
      :header-rows: 1

      * - Path
        - What to check
      * - ``result-check.json``
        - Verified layouts, scores and recordings.
      * - ``manifest.json``
        - Follow ``result_dir`` to the official results and videos.
      * - ``<result_dir>/_result.json``
        - Official verdict and progress per episode.
      * - ``episodes/<tag>/<attempt>/report.json``
        - Planner outcome for one attempt.
      * - ``official-results/_summary.md``
        - Aggregate scores across the four dimensions.

3. **Regenerate the summary if needed.** For a completed batch, run the following command.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --summarize --output-dir ./runs/robodojo-s1

   For an incomplete batch, see the rerun and merge procedure below.

.. dropdown:: Episode Selection and ``deposit_coin`` Reserve Layouts

   An episode scored as unsuccessful still counts toward the leaderboard.
   The XPolicyLab runner does not auto-retry failed runs. If a run fails
   without producing a native result, retry it once manually in a new
   ``--output-dir`` and count one final episode per task variant, seed, and
   layout. If an infrastructure error still prevents a native result on retry,
   use the next published reserve layout. The 1,700 selected episodes contain
   1,236 successes (72.71% pooled across episodes; the 74.44% Overall rate in
   the table above is the equal-weight mean of the four dimensions), 464 task
   failures, 0 planner timeouts, and 0 infrastructure errors.

   In the published run, ``deposit_coin`` layouts 4, 10, and 23 failed
   the stability check during initialization (``UnStableError``) and
   produced no native result on retry. The command below replaces those three
   layouts with 50, 51, and 52 to run the 50 layouts used for the leaderboard.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task deposit_coin --seed 1 \
        --layouts 0-3,5-9,11-22,24-52 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/deposit-coin-s1-50

   The layouts that fail can vary by environment. The simulator assets include
   reserve layouts 50–59 for this task at seed 1.
   If a layout still produces no native result on retry, select the next unused
   reserve layout in ID order and update ``--layouts``.

   The example selects 50 layouts, so the default ``eval_nums: 50`` is
   sufficient. To evaluate 53 layouts in one run, temporarily raise the
   episode limit under ``tasks`` in ``$ROBODOJO_ROOT/task/RoboDojo/config/_task.yml``
   as shown below. Restore the original setting after the run.

   .. code-block:: yaml

      deposit_coin:
        eval_nums: 53

   To summarize all 46 task variants (24 standard/randomized Generalization
   variants plus the 22 remaining tasks), start with a new, empty directory such
   as ``./runs/combined``. For each task, open its manifest
   (``./runs/robodojo-s1/<task>/manifest.json`` for the main batch, or the
   rerun manifest such as ``./runs/deposit-coin-s1-50/manifest.json`` for a task
   rerun separately) and symlink the official result directory recorded in
   ``result_dir`` (the directory containing ``_result.json``) to
   ``./runs/combined/<task>``, then run:

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab --runtime-root "$ROBODOJO_ROOT" \
        --summarize --seed 1 --output-dir ./runs/combined

.. dropdown:: XPolicyLab Runner Options

   .. list-table::
      :header-rows: 1
      :widths: 28 18 54

      * - Option
        - Default
        - Description and modes
      * - ``--runtime-root PATH``
        - Required
        - Path to the patched RoboDojo checkout containing ``XPolicyLab/`` and ``Assets/`` (all modes).
      * - ``--task TASK`` / ``--dimensions ...`` / ``--summarize``
        - Required (one)
        - Mutually exclusive mode selector: single task, batch across one or more dimensions (``generalization``, ``memory``, ``long-horizon``, ``precision``), or summary recomputation.
      * - ``--tasks TASK [...]``
        - All in dimensions
        - Restrict the tasks selected by ``--dimensions`` (batch mode only).
      * - ``--seed N``
        - ``1``
        - Layout seed group (defaults to ``1``, or the saved batch seed in ``--summarize`` mode).
      * - ``--layouts SPEC`` / ``--episodes N``
        - Official default
        - Mutually exclusive layout selectors: explicit IDs/ranges (``all``, ``0-9``, ``2,7``) or the first ``N`` official layouts.
      * - ``--am-endpoint URI``
        - Required for eval
        - Running VPP2 RPC endpoint (required for ``--task`` and ``--dimensions``, omit in ``--summarize`` mode; VPP2 only).
      * - ``--sam3-endpoint URI``
        - Unset
        - Running SAM3 RPC endpoint (optional for the runner; required for object segmentation and leaderboard reproduction).
      * - ``--memory-dir PATH`` / ``--memory-revision SHA``
        - Pinned HF snapshot
        - Use the ``robodojo/`` directory from a local memory checkout, or override the 40-character ``RLinf/RPent-memory`` commit SHA when auto-fetching.
      * - ``--output-dir PATH``
        - Required
        - Output directory for planner artifacts, manifests, and summaries (must not exist for a fresh run).
      * - ``--planner`` / ``--model`` / ``--reasoning-effort``
        - ``codex`` / ``gpt-6.2-astra`` / ``high``
        - Planner backend (``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``), model name, and reasoning effort. Effort defaults to ``high`` for ``codex`` and ``api`` and ``none`` for the other three backends.
      * - ``--timeout N`` / ``--max-turns N``
        - ``4800`` / ``10000``
        - Per-episode planner time limit (seconds) and tool-call turn limit.
      * - ``--record-trajectory``
        - ``false``
        - Record planner capture artifacts alongside episode reports.
      * - ``--env-cuda-device`` / ``--policy-cuda-device``
        - First GPU in ``CUDA_VISIBLE_DEVICES`` (or ``0``)
        - GPUs for the official evaluation client and local cuRobo motion planning in single-task or single-worker runs.
      * - ``--worker ENV_GPU:POLICY_GPU``
        - Single worker
        - Batch only. Assign GPUs to the official evaluation client and local cuRobo planner, respectively. Repeat for parallel workers.
      * - ``--dry-run``
        - ``false``
        - Batch only. Check the environment and batch configuration without creating an output directory. Omitting ``--memory-dir`` still fetches task memory.
      * - ``--resume``
        - ``false``
        - Batch only. Verify completed tasks and run pending ones. Rerun failed or interrupted tasks in a new output directory.

.. dropdown:: Published configuration and revisions

   Each task's ``manifest.json`` records the RPent, RoboDojo, and XPolicyLab commits used for that run. Patch files in the same directory capture local changes such as camera settings.

   .. list-table::
      :header-rows: 1
      :widths: 26 74

      * - Component
        - Configuration or revision
      * - Planner and model
        - Codex with GPT-6.2 Astra at ``high`` reasoning effort
      * - Action and perception
        - VPP2 (frozen 100k weights) and SAM3 on ARX-X5
      * - Published memory
        - ``RLinf/RPent-memory`` at ``da70381c8b105a191d353acf9f5fcb095f89b5c8``
      * - RoboDojo base
        - ``RoboDojo-Benchmark/RoboDojo`` ``main`` at ``f57e1633ffed59761bc8e568cfe7530c4b33381c``
      * - RoboDojo patched checkout
        - ``688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5`` from `RoboDojo PR #87 <https://github.com/RoboDojo-Benchmark/RoboDojo/pull/87>`_, built on the base commit above
      * - Policy interface (XPolicyLab)
        - ``XPolicyLab`` submodule from ``XPolicyLab/XPolicyLab`` at ``5d0be1499634d3176258c8f2e31f5fe816497b0a``
      * - XPolicyLab runner
        - ``python -m robots.robodojo.xpolicylab`` on ``main``
      * - Published November 2026 run
        - `RPent PR #360 <https://github.com/RLinf/RPent/pull/360>`_, commit ``442aeac55821f50410de422c3dc1d7e56fa0ba07``

Troubleshooting
---------------

If ``robodojo_env_server.log`` reports an NVIDIA scene asset download failure, check the network or prepare a local copy.

.. dropdown:: Prepare offline assets
   :name: robodojo-local-nvidia-assets

   On a connected machine, download all three parts of the Isaac 5.0 asset pack (about 150 GB total). Allow extra space for extraction. Copy the extracted ``Assets/`` directory to the offline machine so its final path is ``/path/to/nvidia-assets/Assets/``.

   .. code-block:: bash

      mkdir -p /path/to/nvidia-assets
      cd /path/to/nvidia-assets
      wget -c https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.{001,002,003}
      cat isaac-sim-assets-complete-5.0.0.zip.{001,002,003} > isaac-sim-assets-complete-5.0.0.zip
      unzip isaac-sim-assets-complete-5.0.0.zip
      test -d Assets/Isaac/5.0/Isaac && test -d Assets/Isaac/5.0/NVIDIA

   In the terminal that launches RPent, point ``ROBODOJO_USD_ASSET_PREFIX`` to the directory containing ``Assets/``, for example with ``export ROBODOJO_USD_ASSET_PREFIX=/path/to/nvidia-assets``. RoboDojo loads matching 5.0 scene assets from this directory. For other versions, see the `NVIDIA local asset instructions <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`_.

.. dropdown:: Missing libXt.so.6 in a minimal Ubuntu container

   If the environment log reports ``libXt.so.6: cannot open shared object file``, install the missing library in the container image.

   .. code-block:: bash

      apt-get update && apt-get install -y libxt6
