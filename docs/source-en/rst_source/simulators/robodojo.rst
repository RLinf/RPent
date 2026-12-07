RoboDojo
========

.. figure:: https://media.luminis-sim.com/media/home/teaser.png
   :alt: RoboDojo simulation and real-world benchmark overview
   :width: 90%
   :align: center

   RoboDojo simulation and real-world benchmark overview. Source: `RoboDojo project <https://robodojo-benchmark.com/>`_.

Run bimanual tabletop tasks with RPent in the RoboDojo simulator. The simulator
uses Isaac Sim / IsaacLab with dual ARX-X5 arms. RPent supports VPP2 and Awomo05
action models and provides motion primitives and SAM3 object segmentation tools.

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
     - Head and left/right wrist RGB-D images, camera calibration, and joint states, end-effector poses, and gripper states for both arms.
   * - Action
     - ``move_to``, ``rotate_wrist``, ``set_gripper``, ``release``, ``vpp2_act``, and ``awomo05_act``.
   * - Reward / success
     - RoboDojo's native environment determines task success, recorded in the ``success`` field of ``result.json``.
   * - Task prompt
     - The current scene's RoboDojo task description, read through ``view_env_state``.

Installation and Resources
--------------------------

For NVIDIA driver recommendations, see the `Isaac Sim 5.1 system requirements
<https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_.
The host also needs the CUDA toolkit/NVCC and a compiler toolchain to build
cuRobo. Create the ``robot-robodojo`` environment:

.. code-block:: bash

   ./rpent-install.sh install robot-robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

This command installs the RoboDojo simulator runtime, SAM3, and the
built-in VPP2 and Awomo05 action-model workers.

.. dropdown:: Blackwell GPU installation

   Blackwell GPUs need the CUDA 12.8 build of PyTorch. The pinned PyTorch 2.7.0
   also has a CUDA 12.6 build, but that build does not support Blackwell. For an
   initial install on these GPUs, pass ``--torch-backend cu128`` (or export
   ``UV_TORCH_BACKEND=cu128``):

   .. code-block:: bash

      ./rpent-install.sh install robot-robodojo --venv .venv-robodojo --torch-backend cu128

   If ``torch==2.7.0+cu126`` is already installed, uv considers it compatible
   with the version requirement and keeps it. In that case, replace it in the
   environment explicitly:

   .. code-block:: bash

      UV_TORCH_BACKEND=cu128 uv pip install --python .venv-robodojo/bin/python \
        --override components/sim/robodojo/requirements/robodojo-override.txt \
        --reinstall-package torch --reinstall-package torchvision \
        torch==2.7.0 torchvision

The pinned IsaacLab revision needs an editable installation to locate its
extension configuration. Clone it into a writable directory and install it
in the same environment:

.. code-block:: bash

   git clone --no-checkout https://github.com/yuechen0614/IsaacLab.git /path/to/IsaacLab
   git -C /path/to/IsaacLab checkout afca7b09d60d8beb9c1cb28b43066499940b969b
   uv pip install --no-deps \
     -e /path/to/IsaacLab/source/isaaclab \
     -e /path/to/IsaacLab/source/isaaclab_assets \
     -e /path/to/IsaacLab/source/isaaclab_tasks

Keep this checkout after installation; the runtime still uses it.

Download Simulator Resources
----------------------------

Download the robot, object, material, and layout files from the
`RoboDojo dataset <https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo>`_
and set the resource directory:

.. code-block:: bash

   hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
     --include 'Assets/**' --local-dir /path/to/robodojo
   export ROBODOJO_ASSETS_ROOT=/path/to/robodojo

The download should contain ``Assets/Robots``, ``Assets/Object``,
``Assets/Material``, and ``Assets/Eval_Layout``.

When ``ROBODOJO_ASSETS_ROOT`` is writable, ``rpent --robot robodojo`` uses
the ``curobo_tmp.yml`` templates to regenerate missing or stale
``Assets/Robots/*/curobo.yml`` files and keeps valid configurations. For a
read-only mount, start the simulator once while the final mount
path is writable, then mount it read-only. The absolute paths stored in
the configurations will match the paths used at runtime.

Some NVIDIA resources referenced by the scene load online by default.
For offline use or repeated resource-loading failures, see
:ref:`robodojo-local-nvidia-assets` at the end of this page.

VLA Configuration
-----------------

Configure one action model. The first-run example below uses VPP2, the default.
To use Awomo05, add ``--am-backend awomo05`` to your run command.
The model implementations and weights are available here:

- VPP2: the official `VPP2 RoboDojo implementation <https://github.com/roboterax/video-prediction-policy-2/tree/72c17acf022494ff63617be86079bb92e92f5bf8>`_
  and the paired 100k weights from `Haodong082399/VPP2 <https://huggingface.co/Haodong082399/VPP2>`_.
- Awomo05: the `official author implementation <https://github.com/Awomo-WestlakeDI/Awomo-0.5>`_,
  the `XPolicyLab RoboDojo evaluation adapter <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__
  and the `Auwomo/Awomo-0.5-Robodojo weights and matching statistics <https://huggingface.co/Auwomo/Awomo-0.5-Robodojo>`_.

Install model dependencies separately using the corresponding inference
environment instructions. RPent starts and stops the model service using its
current Python environment by default.
If the model is installed in a separate Python environment, add ``--am-python``
to the ``rpent`` task command to specify that environment's Python executable,
and use ``--am-checkpoint`` to specify the model directory. See the complete
example under Run a Task below.

VPP2 Setup
~~~~~~~~~~

Prepare the VPP2 implementation and paired weights above. Choose a resource
directory and replace ``/path/to/vpp2`` with your own directory:

.. code-block:: bash

   export VPP2_MODEL_PATH=/path/to/vpp2
   git clone --no-checkout https://github.com/roboterax/video-prediction-policy-2.git \
     "$VPP2_MODEL_PATH/policy"
   git -C "$VPP2_MODEL_PATH/policy" checkout 72c17acf022494ff63617be86079bb92e92f5bf8
   hf download Haodong082399/VPP2 --local-dir "$VPP2_MODEL_PATH" \
     --include 'checkpoints/joint2b_s100000/**' \
     --include 'checkpoints/Wan2.1-I2V-14B-480P/**'

The resource root has the following layout. Subdirectories may be symbolic
links to existing resources:

.. code-block:: text

   vpp2/
   ├── policy/src/vpp2/policy.py
   └── checkpoints/
       ├── joint2b_s100000/
       │   ├── action.pt
       │   ├── video.pt
       │   └── dataset_stats.json
       └── Wan2.1-I2V-14B-480P/

Install the model dependencies using the pinned project's
`inference environment instructions
<https://github.com/roboterax/video-prediction-policy-2/blob/72c17acf022494ff63617be86079bb92e92f5bf8/docs/robodojo.md#policy-environment>`_.
Set ``VPP2_MODEL_PATH`` to start this model automatically when running a task.

CPU offload reduces peak GPU memory use by keeping weights in system RAM
and moving them to the GPU as needed for inference. In the default
``auto`` mode, VPP2 enables offload on GPUs with less than 60 GiB of total
memory. Offload requires ``accelerate`` in the VPP2 environment.

Set ``RPENT_VPP2_OFFLOAD`` to ``cpu`` to force offload or ``none`` to disable it.
For a standalone server, ``--offload {auto,cpu,none}`` overrides the environment
variable.

.. dropdown:: Start a standalone VPP2 service (required for :ref:`robodojo-experiment-reproduction`, optional for ``rpent``)

   To manage the service yourself, install the policy dependencies and RPent's
   core package in the model environment, then start the service from the RPent
   checkout:

   .. code-block:: bash

      python -m components.models.vpp2.server --model-path /path/to/vpp2 \
        --host 127.0.0.1 --port 9201

   Add ``--am-endpoint socket://127.0.0.1:9201`` to the task command in the
   RPent/simulator environment. RPent starts and stops its own model process;
   independently started services remain under their operator's control.
   For remote deployment, see :doc:`../guides/advanced_deployment`.

Awomo05 Setup
~~~~~~~~~~~~~

Prepare the Awomo05 evaluation implementation and paired weights above.
Choose a resource directory and replace ``/path/to/awomo05`` with your own directory:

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

The resource root has the following layout. Subdirectories may be symbolic
links to existing resources:

.. code-block:: text

   awomo05/
   ├── policy/
   │   ├── env_cfg/arx_x5.yml
   │   └── XPolicyLab/policy/Awomo05/model.py
   └── checkpoints/
       ├── model.pt
       ├── dataset_stats.json
       ├── flux2-klein-base-4b/
       ├── flux2-dev/
       └── Qwen3-VL-4B-Instruct/

Install the model dependencies using the pinned project's
`inference environment instructions <https://github.com/XPolicyLab/XPolicyLab/blob/562c14cf08b9e6e411e7d76f192740afced77160/policy/Awomo05/README.md>`__.
Set ``AWOMO05_MODEL_PATH`` to start this model automatically when running a task.

.. dropdown:: Start a standalone Awomo05 service (optional)

   To manage the service yourself, install the policy dependencies and RPent's
   core package in the model environment, then start the service from the RPent
   checkout:

   .. code-block:: bash

      python -m components.models.awomo05.server --model-path /path/to/awomo05 \
        --host 127.0.0.1 --port 9205

   Add ``--am-endpoint socket://127.0.0.1:9205`` to the task command in the
   RPent/simulator environment. RPent starts and stops its own model process;
   independently started services remain under their operator's control.
   For remote deployment, see :doc:`../guides/advanced_deployment`.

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

.. dropdown:: Start a standalone SAM3 service (required for :ref:`robodojo-experiment-reproduction`, optional for ``rpent``)

   Export ``SAM3_CHECKPOINT_PATH`` in the SAM3 Python environment, then start
   the SAM3 RPC service when running XPolicyLab or sharing one SAM3 process
   across runs:

   .. code-block:: bash

      python -m components.models.sam3.server --transport socket \
        --host 127.0.0.1 --port 9200

   Add ``--sam3-endpoint socket://127.0.0.1:9200`` to ``rpent`` or
   ``python -m robots.robodojo.xpolicylab``. Start and stop standalone services
   yourself; RPent does not shut them down.

Run a Task
----------

Follow :doc:`../guides/configure_planner` to choose and configure the planner
and model you want to use. The following Codex example checks connectivity in
the terminal that will run the task:

.. code-block:: bash

   rpent-check-llm --planner codex --model <planner-model> --json

Replace ``<planner-model>`` with the selected model. After configuring VPP2
and SAM3, run the bottle-disposal task at seed group 0, layout 0:

.. code-block:: bash

   export ROBODOJO_PLACEMENT_SETTLE_STEPS=1000  # Recommended: let objects settle; the default is 20 steps
   export OMNI_KIT_ACCEPT_EULA=YES  # Recommended for the first non-interactive start; omit if the Kit license is already accepted
   # Isaac Sim takes tens of seconds to start; the first run also compiles shaders
   rpent --robot robodojo --am-backend vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir /path/to/run-output

The command above uses Hugging Face memory by default. To use local memory,
see Task Memory and Exploration Mode below.

If VPP2 is installed in a separate Python environment, run the following command
after setting the environment variables above. Replace
``/path/to/vpp2-env/bin/python`` with the model environment's Python executable
and ``/path/to/vpp2`` with the VPP2 resource root prepared earlier:

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --am-python /path/to/vpp2-env/bin/python \
     --am-checkpoint /path/to/vpp2 \
     --task put_bottles_into_dustbin --seed 0 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort medium \
     --max-turns 10000 --planner-timeout-s 1500 \
     --output-dir /path/to/run-output

View Results
------------

The terminal shows service startup, planner output, and tool calls. After the
run, inspect these files in the directory selected by ``--output-dir``:

- ``result.json``: the environment's task verdict and run error status.
- ``states.json``: commands, execution results and synchronized observation records.
- Per-step RGB, metric depth, calibration and world-xyz artifacts for available cameras.
- ``videos/``: head, left-wrist, and right-wrist camera videos.
- ``robodojo_env_server.log``, ``sam3_server.log``, and ``robodojo_vpp2_server.log``
  or ``robodojo_awomo05_server.log``: locally owned service startup and error logs.
- ``run.log`` and ``transcript_*.json``: main-process logs, planner conversations,
  and errors.

Check ``environment_result_available=true`` and
``agent_error_present=false`` first, then inspect whether ``success`` is
``true``. This field records RoboDojo's native task verdict; ``finish`` ends
the planner loop.

``score`` records the native task-progress score on a 0–100 scale. Successful
episodes receive 100; failed episodes use the native partial score, or 0 for
tasks without partial scoring. The score is used for reporting, not planner feedback.
``score_available=false`` and ``score=null`` indicate that no score was
collected; a read failure also records ``score_error``. Score is unavailable
in ``eval-fair`` mode, which blocks access to evaluator results.

Without ``--output-dir``, results go to
``logs/<timestamp>_robodojo_<task>_s<seed>_l<layout>/``. Use different directories for
concurrent runs. For live monitoring, see :doc:`../guides/dashboard`.

Task Memory and Exploration Mode
--------------------------------

For instructions on using memory and exploration mode, see :doc:`../guides/memory`.

During evaluation, the planner reads the memory corpus without modifying it.
The planner references
the JSON task record and JSONL action sequence for the exact task variant at
seed 0 and layout 0, together with its task-family note and relevant global
lessons. Standard and ``*_random``
references remain separate; missing references are reported, and the planner
continues from current observations. Other exploration cells remain available
as evidence but are not the evaluation prompt's default reference.

To evaluate with a prepared local corpus:

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --task stack_blocks --seed 1 --layout 0 \
     --planner codex --model <planner-model> --reasoning-effort low \
     --memory-profile local --memory-dir /path/to/robodojo-memory \
     --max-turns 10000 --max-episode-steps 10000 --planner-timeout-s 4800 \
     --output-dir /path/to/eval-output

For a published Hugging Face corpus, use ``--memory-profile hf`` and
``--memory-repo RLinf/RPent-memory@COMMIT_SHA`` instead of the local memory
arguments. RPent loads memory from the ``robodojo/`` directory at the specified
dataset revision. Replace ``COMMIT_SHA`` with the dataset commit SHA to use. See
:doc:`../guides/memory` for source selection and
:doc:`../development/memory` for publication.

Exploration retries the same task, seed group and layout, with up to three
planner sessions and five attempts per session by default. Working notes and
draft lessons are saved locally. Once the environment confirms task success,
no further sessions are started. Configure the services as described above,
then run:

.. code-block:: bash

   rpent --robot robodojo --am-backend vpp2 \
     --task stack_blocks --seed 0 --layout 0 --explore \
     --planner codex --model <planner-model> --reasoning-effort low \
     --memory-dir /path/to/robodojo-memory \
     --explore-sessions 3 --explore-attempts-per-session 5 \
     --max-turns 10000 --max-episode-steps 10000 --planner-timeout-s 4800 \
     --output-dir /path/to/explore-output

Use ``--task stack_blocks_random`` to explore the saved randomized variant.
The ``--random`` flag generates a new scene and is unavailable in exploration.
In both examples, ``--max-episode-steps 10000`` does not increase the task's
native action limit. ``--planner-timeout-s`` limits the total duration of each
planner session, including reasoning and tool calls.

After exploration, inspect these local artifacts:

- ``task-specific/``: the successful attempt's JSON task record and matching
  JSONL action sequence, including SAM3 calls that returned a mask without an error.
  Check the overlay to confirm the intended object; a returned mask alone does
  not establish that the correct object was selected.
- ``task-family/``, ``global/`` and ``MEMORY.md``: validated and merged task
  lessons, general lessons and their index.
- Failed-attempt records in the run output and working notes under
  ``_internal/inbox/<cell>/wip/``. When a draft is merged, the notes move to
  ``_internal/merged/<cell>/wip/``.

Memory is merged automatically after exploration ends normally with no agent
execution error. Use ``--no-auto-merge-memory`` to keep drafts and working notes
in the inbox for manual review. Merging updates local files; it does not upload
them to Hugging Face. Then point the evaluation command above at the same memory
directory. See :doc:`../guides/memory` for using memory and
:doc:`../development/memory` for publication and the full file layout.

Common Options
--------------

These options apply to ``rpent --robot robodojo``. By default, RPent starts the
simulator, SAM3, and selected VLA model services in the current Python
environment. For a simulator or action model installed in a separate
environment, use ``--sim-python`` or ``--am-python``, respectively, to specify
that environment's Python executable.

Use ``--task`` to select a task. For a fixed scene, ``--seed`` selects an
official layout group and ``--layout`` selects a layout within that group;
both default to ``0``. For example,
``--task stack_blocks --seed 0 --layout 2`` uses layout 2 from group 0.
Add ``--random`` to generate a random scene instead; ``--layout`` has no effect
in this mode.

- ``--env-cuda-device``, ``--am-cuda-device`` and ``--sam3-cuda-device`` select
  GPUs for the corresponding local services. If omitted, services fall back
  to ``--cuda-device``, then inherit ``CUDA_VISIBLE_DEVICES``.
- ``--am-backend`` accepts ``vpp2`` (default) or ``awomo05``.
- ``--am-checkpoint`` selects the resource root containing ``policy/`` and
  ``checkpoints/``, overriding ``VPP2_MODEL_PATH`` or ``AWOMO05_MODEL_PATH``
  for the selected backend.
- ``--env-endpoint``, ``--sam3-endpoint`` and ``--am-endpoint`` connect to
  existing RPent RPC services; the VLA protocol must match the selected backend.
- ``--source-root`` selects a local RoboDojo checkout instead of the packaged code.

Child services inherit the current shell environment. The CLI does not load
``config/runtime.env`` automatically. Run ``rpent --robot robodojo --help``
for the full option list.

Tools
-----

The planner selects tools and checks fresh observations after each action.
Choose the action model with ``--am-backend`` and inspect actual tool calls
in ``transcript_*.json``.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Tool
     - Purpose
   * - ``vpp2_act``
     - Execute a planner-supplied subtask with VPP2, such as grasping a specified object.
   * - ``awomo05_act``
     - Execute the environment's full task instruction with Awomo05; rewritten subtasks are not supported.
   * - ``view_env_state``, ``render``
     - Read saved images and state, or capture a fresh observation.
   * - ``segment``, ``back_project``
     - Segment an object with SAM3, then convert a selected pixel to a 3D position.
   * - ``sample_world_xyz``, ``query_world_map``
     - Query 3D surface positions for image pixels or regions.
   * - ``move_to``, ``rotate_wrist``
     - Move one arm to a target pose, or rotate it about world Z.
   * - ``set_gripper``, ``release``
     - Adjust gripper opening or release an object. 0 is closed and 1 is open; intermediate values are normalized targets, not physical widths.

Both backends support observations and motion primitives; only the selected
backend's policy tool is exposed. Evaluation has no ``reset``; exploration can
reset and retry the same scene.

To investigate a task result, start with ``result.json`` and the video,
then use the tool-call log to identify the problem:

- Budget exhausted: ``episode_status.remaining_steps`` is the action budget
  left at observation time; ``step_limit`` is the total allowance. The top-level
  ``step`` is only an observation index. Reading and querying observations do
  not consume action steps.
- Ineffective motion: ``completed`` only means the commands finished, not that
  the grasp held or the target was reached. Check images, ``executed_steps``,
  and ``stop_reason``; tool completion is not task success.
- Service failure: if execution is uncertain, inspect logs and fresh
  observations before repeating a motion. Invalid policy history requires
  ``reset`` in exploration or a new episode in evaluation before policy calls
  can resume.

For custom actions, see the parameters and return values in the
`motion tools <https://github.com/RLinf/RPent/blob/main/robots/robodojo/primitives.py>`_
and `perception tools <https://github.com/RLinf/RPent/blob/main/robots/robodojo/tools.py>`_.
The `robot operation guide <https://github.com/RLinf/RPent/blob/main/robots/robodojo/guides/GUIDE_RPENT.md>`_
covers coordinate frames, grasp geometry, and motion constraints.

.. _robodojo-experiment-reproduction:

Experiment Reproduction
-----------------------

The RoboDojo run on the :doc:`RPent leaderboard <../leaderboard/performance>`
achieved 74.44% overall success and a mean progress score of 79.83 across
1,700 episodes with seed 1.
When debugging a policy on a specific task and layout, you can usually run
``rpent --robot robodojo`` directly. The leaderboard run used the official
RoboDojo evaluation client for scoring. To reproduce the results, connect RPent
to that client through the unified `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_
policy interface, then use the official summary script to aggregate scores
across the four dimensions.

Reproduction uses VPP2 and SAM3 (Awomo05 is unsupported) and fetches the
pinned task memory from Hugging Face by default.

Single-Episode Verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Prepare the environment and planner.** In the RPent checkout, follow
   `Installation and Resources`_ to activate the ``robot-robodojo`` environment.
   Make sure ``ffmpeg`` is on ``PATH`` for recording. Follow
   :doc:`../guides/configure_planner` to set up Codex, then run
   ``rpent-check-llm --planner codex --model gpt-6.2-astra``. Before the first
   unattended Isaac Sim launch, run ``export OMNI_KIT_ACCEPT_EULA=YES``.
2. **Prepare the simulator assets and evaluation client.** Follow
   `Download Simulator Resources`_ to download the assets and set ``ROBODOJO_ASSETS_ROOT``. Complete
   the one-time checkout, cuRobo configuration, and camera setup below.

   .. dropdown:: Set up the RoboDojo evaluation client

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
         ln -s "$ROBODOJO_ASSETS_ROOT/Assets" "$ROBODOJO_ROOT/Assets"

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

3. **Start VPP2 and SAM3.** In separate terminals, follow `VPP2 Setup`_ to
   start the action model on port 9201 and `SAM3 Configuration`_ to start the
   perception service on port 9200. Leave both services running.
4. **Run one episode.** Return to the terminal from step 1 and run
   ``stack_bowls`` with a new output directory.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab \
        --runtime-root "$ROBODOJO_ROOT" --task stack_bowls --seed 1 --layouts 0 \
        --am-endpoint socket://127.0.0.1:9201 --sam3-endpoint socket://127.0.0.1:9200 \
        --planner codex --model gpt-6.2-astra \
        --reasoning-effort high --timeout 4800 --output-dir ./runs/stack-bowls-s1-l0

Before starting a batch, open ``result-check.json`` in the output directory.
A ``videos_complete`` value of ``true`` confirms that the single-episode check
found all three camera recordings.

Full Batch Run
~~~~~~~~~~~~~~

After the single-episode check passes, run all four dimensions. In this
example, ``--worker 0:0`` assigns both the evaluation client and local motion
planning to GPU 0.

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root "$ROBODOJO_ROOT" \
     --dimensions generalization precision memory long-horizon --seed 1 \
     --worker 0:0 --am-endpoint socket://127.0.0.1:9201 \
     --sam3-endpoint socket://127.0.0.1:9200 \
     --planner codex --model gpt-6.2-astra --reasoning-effort high \
     --timeout 4800 --output-dir ./runs/robodojo-s1

Summarize Results
~~~~~~~~~~~~~~~~~

A completed batch writes ``official-results/_summary.md`` under its output
directory. Use the following files to check individual episodes and the batch
result.

.. code-block:: text

   runs/stack-bowls-s1-l0/
   ├── result-check.json
   ├── manifest.json
   └── episodes/<tag>/<attempt>/report.json

   <result_dir>/
   └── _result.json

   # After a full batch
   runs/robodojo-s1/
   └── official-results/_summary.md

.. list-table::
   :header-rows: 1

   * - File
     - What to check
   * - ``result-check.json``
     - Verified layouts and episode results. ``"videos_complete": true`` confirms all three camera recordings are present.
   * - ``manifest.json``
     - Follow ``result_dir`` to the official results and camera recordings.
   * - ``_result.json``
     - Official verdict and progress score for each episode.
   * - ``report.json``
     - Planner outcome for one episode attempt.
   * - ``_summary.md``
     - Official table for a completed batch.

To regenerate the summary for a completed batch, run this command.

.. code-block:: bash

   python -m robots.robodojo.xpolicylab \
     --runtime-root "$ROBODOJO_ROOT" --summarize --output-dir ./runs/robodojo-s1

The batch skips the summary if a task stops early or its episode records are
incomplete or inconsistent. See the example below to rerun the task and combine
its results.

.. dropdown:: Episode Selection and ``deposit_coin`` Reserve Layouts

   An episode scored as unsuccessful still counts toward the leaderboard.
   The XPolicyLab runner does not auto-retry failed runs. If a run fails
   without producing a native result, retry it once manually in a new
   ``--output-dir`` and count one final episode per task variant, seed, and
   layout. If an infrastructure error still prevents a native result on retry,
   use the next published reserve layout. The 1,700 selected episodes contain
   1,236 successes, 464 task failures, 0 planner timeouts, and 0 infrastructure
   errors.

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

   To summarize all 46 task variants, start with a new, empty directory such
   as ``./runs/combined``. Each task's manifest is at
   ``./runs/robodojo-s1/<task>/manifest.json``. For a task you reran separately,
   use the manifest from that run, such as ``./runs/deposit-coin-s1-50/manifest.json``
   for the ``deposit_coin`` example above.
   Each manifest's ``result_dir`` points to the directory
   containing ``_result.json``. Link that entire directory as ``./runs/combined/<task>``.

   .. code-block:: bash

      python -m robots.robodojo.xpolicylab --runtime-root "$ROBODOJO_ROOT" \
        --summarize --seed 1 --output-dir ./runs/combined

Seed-1 Leaderboard Results
~~~~~~~~~~~~~~~~~~~~~~~~~~

The published run covers 34 base tasks and excludes the eight Open tasks.
Each of the 12 Generalization tasks has a standard and a randomized variant,
with 25 layouts per variant. Precision, Memory and Long-Horizon cover eight,
six and eight tasks respectively, with 50 layouts per task. Each task keeps
its native action limit.

The official evaluator reports a binary verdict and a progress score from 0 to
100. Generalization pools both variants. Overall gives equal weight to the
four dimensions.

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

.. dropdown:: XPolicyLab Runner Options

   - In ``--worker ENV_GPU:POLICY_GPU``, the value before the colon selects the GPU
     for the official evaluator and the value after it selects the GPU for local
     cuRobo motion planning.
     VPP2 uses the GPU assigned when starting its server. Repeat ``--worker`` for
     parallel workers.
   - ``--dry-run`` checks the batch without launching episodes or creating the output
     directory. It still fetches task memory if you omit ``--memory-dir``.
   - ``--resume`` verifies completed tasks and runs pending tasks. Rerun failed
     or interrupted tasks in a new output directory.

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
        - Running VPP2 RPC endpoint (required for ``--task`` and ``--dimensions``; VPP2 only).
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
        - GPUs for the official evaluator and local cuRobo motion planning in single-task or single-worker runs.
      * - ``--worker ENV_GPU:POLICY_GPU`` / ``--dry-run`` / ``--resume``
        - Single worker / ``false``
        - Batch-only scheduling, preflight validation, and pending-task resumption flags.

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

.. _robodojo-local-nvidia-assets:

Scene Assets Fail to Load
~~~~~~~~~~~~~~~~~~~~~~~~~

Some NVIDIA scene assets load over the network. If ``robodojo_env_server.log``
shows asset download failures, check connectivity first. For offline use,
prepare local assets as described below. Skip this if scenes load normally.

.. dropdown:: Prepare offline assets

   The steps below prepare local resources for ``Assets/Isaac/5.0`` paths.
   The three parts of the complete asset pack total about 150 GB; this is not
   the download size for a single RoboDojo scene. Allow extra space for merging
   and extraction. For an offline machine, download the parts on a connected
   machine first, then copy them to ``/path/to/nvidia-assets``.

   .. code-block:: bash

      mkdir -p /path/to/nvidia-assets

      # Download all three parts; interrupted downloads can resume
      wget -c -P /path/to/nvidia-assets \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.001 \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.002 \
        https://download.isaacsim.omniverse.nvidia.com/isaac-sim-assets-complete-5.0.0.zip.003

      # Merge and extract, preserving the Assets/Isaac/5.0 directory structure
      cat /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.001 \
          /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.002 \
          /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip.003 \
        > /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip
      unzip /path/to/nvidia-assets/isaac-sim-assets-complete-5.0.0.zip -d /path/to/nvidia-assets

      test -d /path/to/nvidia-assets/Assets/Isaac/5.0/Isaac
      test -d /path/to/nvidia-assets/Assets/Isaac/5.0/NVIDIA

   Set this variable in the terminal that will run RPent, then run the task:

   .. code-block:: bash

      export ROBODOJO_USD_ASSET_PREFIX=/path/to/nvidia-assets

   This changes the matching RoboDojo 5.0 resource URLs to local paths. It does
   not make every Isaac Sim resource available offline. If other online resources
   still fail to load, such as ``Assets/Isaac/5.1`` paths, prepare assets for that
   version and configure local loading separately. See the
   `NVIDIA local asset instructions
   <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html#isaac-sim-setup-assets-content-pack>`_.

Missing libXt.so.6 in Minimal Linux Containers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In minimal Ubuntu or Docker containers, ``robodojo_env_server.log`` may report
``libXt.so.6: cannot open shared object file`` when loading Isaac Sim MaterialX
plugins (``libMaterialXRenderHw.so``, ``libMaterialXRenderGlsl.so``,
``libusd_usdBakeMtlx.so``). Install ``libxt6`` on the host or container image
before starting the environment server:

.. code-block:: bash

   apt-get update && apt-get install -y libxt6
