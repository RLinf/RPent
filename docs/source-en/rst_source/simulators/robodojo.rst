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

      Analytical primitives, VPP2 (default), and Awomo05. Lento needs no action model.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``, ``stateless`` (Lento)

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

.. note::

   In :ref:`Lento mode <robodojo-lento>`, the code planner calls
   ``robo.move_pose``, ``robo.move_delta``, ``robo.set_gripper``,
   ``robo.ground``, ``robo.parallel`` and ``robo.finish`` instead of an action
   model. As with an action model, success follows RoboDojo's native success
   check. Lento runs the check after each motion, when ``robo.finish`` is
   called, and again when the run ends.

Installation and Resources
--------------------------

For NVIDIA driver recommendations, see the `Isaac Sim 5.1 system requirements
<https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_.
The host also needs the CUDA toolkit/NVCC and a compiler toolchain to build
cuRobo. Create the ``robot-robodojo`` environment:

.. code-block:: bash

   ./rpent-install.sh install robot-robodojo --venv .venv-robodojo
   source .venv-robodojo/bin/activate

This command installs the RoboDojo simulator runtime, SAM3, and the action-model
client dependencies (including VPP2 and Awomo05 clients and Pi0.5 VLA support).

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

Generate robot configurations pointing to your local resource directory:

.. code-block:: bash

   python - <<'PY'
   import os
   import runpy
   from robodojo_runtime import source_root

   script = source_root() / "utils/update_embodiment_config_path.py"
   os.chdir(os.environ["ROBODOJO_ASSETS_ROOT"])
   runpy.run_path(str(script), run_name="__main__")
   PY
   test -s "$ROBODOJO_ASSETS_ROOT/Assets/Robots/x5/curobo.yml"

Run this once after downloading or moving the resources. It regenerates
``*.yml`` files from ``*_tmp.yml`` templates, overwriting existing configurations.

Some NVIDIA resources referenced by the scene load online by default.
For offline use or repeated resource-loading failures, see
:ref:`robodojo-local-nvidia-assets` at the end of this page.

VLA Configuration
-----------------

.. note::

   Lento needs no action model or SAM3; skip the setup below and go to
   :ref:`robodojo-lento`.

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
current Python environment by default, loading the full model on one GPU.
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

.. dropdown:: Start a standalone VPP2 service (optional)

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

   # Use the RLinf integration installed in the active environment.
   export RPENT_RLINF_ROOT="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"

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

.. _robodojo-lento:

Control the X5 Arms with Lento
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lento lets the planner control both X5 arms with Python code, so it does not
need VPP2, Awomo05 or SAM3. Use the RoboDojo environment and scene assets
prepared above, keep ``ROBODOJO_ASSETS_ROOT`` set to the directory containing
``Assets/``, and install ``nono`` (:ref:`pyrua-sandbox`). Start a RUAInfer
server (`RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_)
that serves the API planner, Molmo grounder and FastPerception segmenter, then
run ``general_pickup``:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   # Use the RLinf integration installed in the active environment.
   export RPENT_RLINF_ROOT="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
   export OMNI_KIT_ACCEPT_EULA=YES  # Recommended for the first non-interactive start
   rpent --robot robodojo --task general_pickup --seed 0 --layout 0 \
     --planner stateless --stateless-backend api --policy-mode code \
     --code-api lento --no-am --pointing-mode molmo --map \
     --ruainfer-url "$RUAINFER_URL" \
     --arm right --max-turns 30 \
     --output-dir logs/robodojo-lento

The simulator checks the X5 wrist links and finger geometry at startup. Molmo
grounding (``--pointing-mode molmo``) and the semantic map (``--map``) are on
by default. Adjust the run with these flags:

- **Observer**: RPent enables the async observer whenever RUAInfer serves
  one. To disable it while keeping ``--ruainfer-url``, add
  ``--no-async-observer``.
- **Semantic map**: replace ``--map`` with ``--no-map`` to run without
  FastPerception.
- **Default arm**: single-arm actions use the right arm by default. Replace
  ``--arm right`` with ``--arm left`` to use the left arm.

.. dropdown:: Optional: Direct Endpoints or a Separate Simulator Environment

   - **Direct endpoints**: replace ``--ruainfer-url "$RUAINFER_URL"`` with
     ``--planner-url``, ``--planner-model``, ``--grounder-url`` and, with
     ``--map``, ``--segmenter-url``. To use the async observer, also pass
     ``--async-observer``, ``--observer-url`` and ``--observer-model``.
   - **Separate simulator environment**: if Isaac Sim and RoboDojo are
     installed in another environment, pass that environment's Python
     executable with ``--sim-python``.

Lento poses refer to the center between the fingers, 145 mm ahead of the
wrist. Molmo locates visible surfaces in the head and wrist views. The X5 has
no contact sensors, so the planner judges a grasp from the images and the
measured finger positions.

The Lento Python API also provides ``robo.parallel``, which runs one action
per arm in a single control stream. Both paths are planned before either arm
moves, and the arm with the shorter path holds its final target. The motion
planner does not check for collisions between the two arms.

View Results
------------

The terminal shows service startup, planner output, and tool calls. After the
run, inspect these files in the directory selected by ``--output-dir``:

- ``result.json``: the environment's task verdict and run error status.
- ``states.json``: commands, execution results and synchronized observation records.
- Per-step RGB images. Standard VLA runs also save depth, calibration and
  world coordinates; Lento keeps depth and calibration in memory.
- ``videos/``: head, left-wrist, and right-wrist camera videos.
- ``robodojo_env_server.log``, ``sam3_server.log``, and ``robodojo_vpp2_server.log``
  or ``robodojo_awomo05_server.log``: locally owned service startup and error logs.
  Lento runs write only ``robodojo_env_server.log``.
- ``run.log`` and ``transcript_*.json``: main-process logs, planner conversations,
  and errors.

Check ``environment_result_available=true`` and
``agent_error_present=false`` first, then inspect whether ``success`` is
``true``. This field records RoboDojo's native task verdict; ``finish`` ends
the planner loop.

In Lento mode, cancellation or an unconfirmed action leaves ``success`` as
``null`` and ``environment_result_available`` as ``false``.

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

Task memory and exploration mode apply only to the standard VLA workflow.
Lento runs do not read memory and do not accept ``--explore``.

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

RPent starts the simulator, SAM3 and selected VLA model services in the current
Python environment by default. For a simulator or action model installed in a
separate environment, use ``--sim-python`` or ``--am-python``, respectively, to
specify that environment's Python executable.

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
