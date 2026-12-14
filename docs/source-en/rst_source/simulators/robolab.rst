RoboLab
=======

Run a RoboLab benchmark task in Isaac Lab through RPent's observation and
action tools.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      Pi0.5 DROID joint-position policy, or native actions without a model.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``.

   .. grid-item-card:: Tasks

      RoboLab-120, 120 tasks from the installed RoboLab version.

   .. grid-item-card:: Hardware

      Ubuntu 22.04+, an NVIDIA GPU with a working Vulkan driver (48 GB+ GPU memory
      recommended), Python 3.11, Isaac Sim 5.0 / Isaac Lab 2.2.0.

Tasks
~~~~~

Choose a class name from the `RoboLab task catalog <https://github.com/NVlabs/RoboLab/blob/main/robolab/tasks/README.md>`_, for example ``--task BananaInBowlTask``. Each task sets its own time limit.

.. list-table::
   :header-rows: 1

   * - Suite
     - Tasks
     - Episode limit
     - Task types
   * - RoboLab-120
     - 120
     - 20–300 seconds
     - Pick and place, stacking, rearrangement, tool use

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - External and wrist RGB images, seven arm joint positions and one gripper state. Pi0.5 receives 224×224 images. The planner sees the original camera resolution.
   * - Action
     - ``pi05_act`` executes 1–15 actions per prediction (default 5). ``execute_action`` sends one target for each of the seven joints and the gripper.
   * - Reward / success
     - RoboLab determines success. The planner's ``finish`` call ends its attempt. See :ref:`robolab-view-results`.
   * - Task prompt
     - The task instruction also goes to Pi0.5.

Installation and Resources
--------------------------

Pi0.5 and Isaac Sim require different PyTorch versions. Use two Python 3.11 environments, one for RPent and Pi0.5 and one for Isaac Sim 5.0 and Isaac Lab 2.2.0.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Requirement
     - Value
   * - Operating system
     - Ubuntu 22.04 or later.
   * - GPU and driver
     - Use an NVIDIA GPU with Vulkan support. RoboLab recommends an RTX GPU with at least 48 GB of GPU memory. RLinf tested an A800 80 GB with driver 570.172.08.
   * - Disk
     - About 8 GB including about 7 GB of assets, excluding Isaac Sim and the
       two environments.
   * - Software
     - Python 3.11, ``uv``, Git LFS, ffmpeg, and the EGL, GLU, OpenGL, and
       Vulkan runtime libraries.

On Ubuntu, install the system packages and `uv
<https://docs.astral.sh/uv/getting-started/installation/>`_:

.. code-block:: bash

   sudo apt update
   sudo apt install -y git-lfs ffmpeg \
     libegl1 libglu1-mesa libgl1 libvulkan1 vulkan-tools
   git lfs install
   curl -LsSf https://astral.sh/uv/install.sh | sh

Install NVIDIA's proprietary driver following the Isaac Sim 5.0 requirements
linked from the `RLinf RoboLab guide
<https://rlinf.readthedocs.io/en/latest/rst_source/evaluations/guides/robolab.html>`_.

Install RPent and the Policy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the RPent repository root, install the ``robot-robolab`` component to create the policy environment with RPent and Pi0.5.

.. code-block:: bash

   ./rpent-install.sh install robot-robolab --venv .venv-robolab-policy
   source .venv-robolab-policy/bin/activate

.. dropdown:: Reuse an Existing Simulator Environment

   If you already have a working RLinf RoboLab environment, set ``SIM_PYTHON`` to its interpreter and skip to :ref:`robolab-model-weights`. Replace the example path with yours.

   .. code-block:: bash

      export SIM_PYTHON=/path/to/robolab-env/bin/python

Install the Simulator
~~~~~~~~~~~~~~~~~~~~~

RLinf's installer creates ``.venv`` in the RLinf checkout and installs RoboLab at a pinned revision. If you already have the RoboLab source, export its absolute path as ``ROBOLAB_PATH`` before running the installer. This skips the clone and version selection. You still need the installer to create the environment.

Run ``git lfs pull`` to download scene assets. The final import check exits with code 0 and prints nothing on success.

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   cd "$HOME/RLinf"
   bash requirements/install.sh embodied --env robolab --install-rlinf
   ROBOLAB_DIR="${ROBOLAB_PATH:-$PWD/.venv/robolab}"
   git -C "$ROBOLAB_DIR" lfs pull
   export SIM_PYTHON="$PWD/.venv/bin/python"
   cd -
   "$SIM_PYTHON" -c 'from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv'

.. _robolab-model-weights:

Model Weights
-------------

In the activated policy environment, download the public
`RLinf-Pi05-RoboLab-droid-jointpos checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-RoboLab-droid-jointpos>`_
from Hugging Face:

.. code-block:: bash

   export PI05_CHECKPOINT_PATH="$HOME/.cache/rpent/checkpoints/RLinf-Pi05-RoboLab-droid-jointpos"
   hf download RLinf/RLinf-Pi05-RoboLab-droid-jointpos \
     --local-dir "$PI05_CHECKPOINT_PATH"

Check that ``$PI05_CHECKPOINT_PATH`` contains ``model.safetensors``, ``config.json`` and ``assets/droid/norm_stats.json``. Use the PyTorch weights converted by RLinf. The loader cannot read JAX checkpoints. In each new shell, export the path again or pass it with ``--am-checkpoint``.

Run a Task
----------

Follow :doc:`../guides/configure_planner` to set up your planner. This example uses a local Codex login without an API key. From the RPent root, run these commands in the shell where you set ``SIM_PYTHON`` and ``PI05_CHECKPOINT_PATH``.

.. code-block:: bash

   source .venv-robolab-policy/bin/activate
   rpent-check-llm --planner codex
   rpent --robot robolab --task BananaInBowlTask --seed 0 \
     --sim-python "$SIM_PYTHON" \
     --cuda-device 0 --planner codex \
     --output-dir ./logs/first-robolab

Check that ``rpent-check-llm`` exits with code 0 before starting the task. If it shows ``FAILED``, check your planner configuration.

Isaac Sim can take several minutes to initialize rendering on first launch. RPent waits up to 900 seconds for the simulator and 1800 seconds for Pi0.5. A timeout names the service that failed to connect. See :doc:`../guides/cli` for all options.

.. list-table::
   :header-rows: 1

   * - Option
     - Purpose
   * - ``--task`` / ``--seed``
     - Task class and simulator seed (default ``0``). Whether the seed changes the layout depends on the task.
   * - ``--sim-python``
     - Python interpreter in the RLinf simulator environment.
   * - ``--output-dir``
     - Defaults to ``<repo>/logs/<timestamp>_robolab_<task>_s<seed>``.
   * - ``--device``
     - Isaac device (default ``cuda:0``). Explicit GPU selection runs Isaac on ``cuda:0`` within its GPU mask.
   * - ``--cuda-device`` / ``--env-cuda-device``
     - Use ``--cuda-device 0 --env-cuda-device 1`` to run the model on GPU 0 and the simulator on GPU 1.

.. dropdown:: External Services, Direct Actions and Dashboard

   - Connect to a simulator with ``--env-endpoint`` using the same task and seed. To reuse a model worker, pass ``--am-endpoint`` and omit local options (``--am-checkpoint``, ``--am-python``, ``--am-root`` and ``--am-cuda-device``).
   - Use ``--policy-backend none`` to run without a checkpoint. You can use ``execute_action`` and ``view_env_state``. This disables ``pi05_act``.
   - For :doc:`../guides/dashboard`, replace ``--task BananaInBowlTask --seed 0`` with ``--dashboard`` and enter ``/rpent-task BananaInBowlTask 0``. Dashboard shares Pi0.5 across tasks and starts a fresh simulator for each task. With ``--policy-backend none`` it starts only the simulator.

.. _robolab-view-results:

View Results
------------

Open ``result.json`` under ``--output-dir`` (``./logs/first-robolab`` in this example). Check ``environment_result_available`` for a native result and ``agent_error_present`` for a planner error.

Only ``success: true`` indicates success. A failure gives ``false`` and a missing outcome gives ``null``. Reaching the step limit or exiting cleanly does not establish success. During the run, check ``state.success`` in ``view_env_state``.

.. list-table::
   :header-rows: 1

   * - Path
     - Contents
   * - ``result.json``
     - Task, seed, outcome, elapsed time and planner settings.
   * - ``states.json``
     - Tool calls and results by step.
   * - ``main.png/`` and ``wrist.png/``
     - External and wrist camera images by step.
   * - ``native/``
     - Local RoboLab episode output.
   * - ``env_server.log`` and ``vla_server.log``
     - Logs for locally launched simulator and model services, respectively.
   * - ``run.log`` and ``transcript_*.json``
     - Run log and planner transcripts.

Task Memory
-----------

RoboLab has no published task memory, so RPent starts with an empty ``memory/robolab/`` in the repository. Use ``--memory-profile local --memory-dir /path/to/memory`` for your notes or ``--memory-repo owner/repo@revision`` for the ``robolab/`` subtree of a Hugging Face dataset. Choose one source. See :doc:`../guides/memory` for the file layout. RoboLab does not support exploration mode.

Troubleshooting
---------------

- **Simulator startup fails.** Check ``env_server.log`` and repeat the import check with the interpreter passed to ``--sim-python``.
- **Model startup fails.** Check ``vla_server.log`` and verify ``PI05_CHECKPOINT_PATH`` or ``--am-checkpoint``.
- **Vulkan error or missing** ``libGLU.so.1``. Check the NVIDIA driver and graphics libraries listed above. Under a scheduler or in a container, omit ``--cuda-device 0`` to inherit the assigned GPUs.
- **Download timeout.** Retry ``./rpent-install.sh install robot-robolab --venv .venv-robolab-policy`` from RPent or ``bash requirements/install.sh embodied --env robolab --install-rlinf`` from RLinf. Add ``--no-root`` to the RLinf command if system dependencies are installed.
- **Dependency conflicts.** Run ``uv pip check`` in each environment.
