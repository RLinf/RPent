BEHAVIOR-1K
===========

Use RPent to control the R1Pro robot on `BEHAVIOR-1K <https://behavior.stanford.edu/>`_ household tasks in OmniGibson on Isaac Sim 5.1. The example runs the released RLinf Pi0.5 checkpoint on public radio instance 303.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: Planners

      Planner backends: ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``

   .. grid-item-card:: Tasks

      Household manipulation from cached 2026 challenge instances

   .. grid-item-card:: Hardware

      Linux, NVIDIA RTX GPU, Python 3.11, Isaac Sim 5.1

Tasks
~~~~~

The 2026 BEHAVIOR Challenge covers 100 household tasks across seven scenes.
It includes 50 tasks from 2025 and 50 added in 2026. The
`official task catalog <https://behavior.stanford.edu/challenge/tasks/index.html>`_
lists the task descriptions, rooms, and demonstration videos.

These three examples share the downstairs scene, ``house_double_floor_lower``. The default preset runs ``turning_on_radio``.

.. list-table::
   :header-rows: 1

   * - Official task
     - Task identifier
     - Goal
   * - `0 · Turn on the radio <https://behavior.stanford.edu/challenge/tasks/00_turning_on_radio.html>`_
     - ``turning_on_radio``
     - Switch on the radio on the living-room table.
   * - `1 · Pick up trash <https://behavior.stanford.edu/challenge/tasks/01_picking_up_trash.html>`_
     - ``picking_up_trash``
     - Collect three soda cans from the living room and put them in the kitchen trash can.
   * - `40 · Make microwave popcorn <https://behavior.stanford.edu/challenge/tasks/40_make_microwave_popcorn.html>`_
     - ``make_microwave_popcorn``
     - Move the bag from the kitchen counter into the microwave and heat the bag until the kernels pop.

.. dropdown:: Task counts by scene

   ========================   =====
   Scene model                Tasks
   ========================   =====
   house_single_floor         34
   house_double_floor_lower   32
   house_double_floor_upper   10
   restaurant_diner           8
   Rs_int                     6
   hotel_suite_large          5
   office_cubicles_right      5
   ========================   =====

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Head and both wrist RGB views, 61 robot state values for Pi0.5, and scene queries for the planner.
   * - Action tools
     - * ``vla_act`` uses Pi0.5 to predict a block of 23-dimensional whole-body actions from the current observation and instruction, then executes it.
       * ``move_to`` uses cuRobo inverse kinematics to move the selected arm's tool center point (TCP) to a world-frame target pose, then opens, closes, or holds the gripper as requested.
       * ``navigate_to`` drives the base toward a target object or turns it in place to face the target.
   * - Reward / success
     - Only the simulator's native ``success: true`` confirms the goal. The planner uses ``finish`` to end planning.
   * - Task prompt
     - The environment supplies the task text. The planner may pass a subtask in ``vla_act``.

Installation and Resources
--------------------------

Before installing, follow :doc:`../get_started/installation` to install ``uv`` and check your RTX GPU and driver against the `Isaac Sim 5.1 requirements <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_. The `core asset archive <https://huggingface.co/datasets/behavior-1k/zipped-datasets/tree/main>`_ is about 32 GB. Allow additional space for the extracted files, model weights, and two Python environments.

1. **Install the RPent planner**

   Open Bash in the RPent checkout, in the directory containing ``rpent-install.sh``. The planner selects the next tool to call from the robot’s observations. The installer puts it in a dedicated Python 3.11 environment named ``.venv-behavior``. This example stores RLinf, simulation assets, and model weights under ``~/rpent-behavior``. Keep this terminal open for the remaining steps so the paths stay set.

   .. code-block:: bash

      export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
      mkdir -p "$RPENT_BEHAVIOR_WORK"
      ./rpent-install.sh install robot-behavior --venv .venv-behavior

2. **Download the RLinf version used in this example**

   RLinf provides the BEHAVIOR simulator installer and the radio evaluation preset. Fetch the `revision used in this guide <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ into the working directory and set ``RPENT_RLINF_ROOT`` to the checkout path.

   .. code-block:: bash

      export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
      git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_RLINF_ROOT"
      git -C "$RPENT_RLINF_ROOT" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
      git -C "$RPENT_RLINF_ROOT" checkout --detach FETCH_HEAD

3. **Install the simulator and action model service**

   Run the installer from the RLinf checkout to create a second Python 3.11 environment. OmniGibson uses it to simulate the robot and scene. OpenPI uses it to run Pi0.5 and predict actions. Set ``BEHAVIOR_PY`` to this environment’s Python executable for the asset downloads and service launch.

   .. code-block:: bash

      # YES accepts the NVIDIA Omniverse Kit license.
      export OMNI_KIT_ACCEPT_EULA=YES
      # Clear settings inherited from another Isaac Sim installation.
      unset ISAAC_PATH EXP_PATH CARB_APP_PATH
      (
        cd "$RPENT_RLINF_ROOT" &&
          bash requirements/install.sh embodied --model openpi --env behavior2026
      )
      BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv-behavior2026/bin/python"

4. **Download the robot models, scenes, and task instances**

   The three downloads provide the robot models, the rooms and objects in each scene, and the initial layout for each public task instance. All three use the ``assets/`` directory in your workspace. You may be asked to accept the dataset license on the first download.

   .. code-block:: bash

      export OMNIGIBSON_DATA_PATH="$RPENT_BEHAVIOR_WORK/assets"
      export OMNIGIBSON_DATASET_PATH="$OMNIGIBSON_DATA_PATH/behavior-1k-assets"
      export OMNIGIBSON_KEY_PATH="$OMNIGIBSON_DATA_PATH/omnigibson.key"
      export OMNIGIBSON_ASSET_PATH="$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets"
      mkdir -p "$OMNIGIBSON_DATA_PATH"

      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()'
      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets()'
      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()'

5. **Download the Pi0.5 checkpoint**

   Use the simulator environment’s ``hf`` command to download the `Pi0.5 checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_. When you start RPent in the next section, ``--am-checkpoint`` will load the weights from ``MODEL_DIR``.

   .. code-block:: bash

      MODEL_DIR="$RPENT_BEHAVIOR_WORK/pi05-b1kpt50-cs32"
      "$RPENT_RLINF_ROOT/.venv-behavior2026/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
        --local-dir "$MODEL_DIR"

6. **Verify the simulator installation**

   Use ``BEHAVIOR_PY`` to import OmniGibson and the RLinf BEHAVIOR environment. When the command prints ``BEHAVIOR imports OK``, continue to the next section to run the radio example.

   .. code-block:: bash

      "$BEHAVIOR_PY" -c 'import omnigibson; from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv; print("BEHAVIOR imports OK")'

Run a Task
----------

Run public instance 303 of ``turning_on_radio`` with RLinf's default 2026 preset.

Set the API credentials for an image-capable model as described in :doc:`../guides/configure_planner`. Replace the example model with one available to your provider and check access before launching on GPU 0.

.. code-block:: bash

   export RPENT_BEHAVIOR_PLANNER_MODEL=openai:gpt-5.5
   .venv-behavior/bin/rpent-check-llm --planner api --model "$RPENT_BEHAVIOR_PLANNER_MODEL"

   CUDA_VISIBLE_DEVICES=0 .venv-behavior/bin/rpent --robot behavior --planner api \
     --model "$RPENT_BEHAVIOR_PLANNER_MODEL" \
     --instance-id 303 \
     --sim-python "$BEHAVIOR_PY" --am-backend pi05 --am-python "$BEHAVIOR_PY" \
     --am-checkpoint "$MODEL_DIR" --disable-move-to \
     --pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos" \
     --max-turns 768 --record-trajectory --output-dir "$RPENT_BEHAVIOR_WORK/radio303"

View Results
------------

Open ``$RPENT_BEHAVIOR_WORK/radio303/result.json``. A planner call to ``finish`` ends planning. Only native ``success: true`` confirms the task goal. Reaching the simulator's step limit sets ``truncated: true``. If RPent exits before the simulator reports an outcome, ``success`` is ``null``.

RPent saves RGB frames and ``states.json`` under ``--output-dir``. For each ``vla_act`` step, ``steps[].result.executed_actions`` in ``states.json`` gives the number of actions the simulator executed. With ``--record-trajectory``, the ``api``, ``claude_code`` and ``codex`` planners also save task and tool records under ``trajectories/<task_id>/``.

Common Options
--------------

* To switch tasks, copy ``$RPENT_RLINF_ROOT/evaluations/behavior/behavior_openpi_pi05_eval_2026.yaml`` and set ``env.eval.omni_config.task.activity_name`` in the copy (for example, ``picking_up_trash``). Pass its path with ``--env-config`` and select a public instance of that task with ``--instance-id``. For a different scene, also set ``env.eval.omni_config.scene.scene_model``.
* To run radio instance 303 in the Dashboard, copy the default RLinf preset to ``DIR/turning_on_radio.yaml``, start RPent with ``--dashboard --env-config-dir DIR``, then enter ``/rpent-task radio 303`` in the Dashboard. See the :doc:`Dashboard guide <../guides/dashboard>`.
* Add ``--enable-navigate-to`` to the launch command to enable ``navigate_to``.
* ``--max-turns 768`` limits planner tool calls. The preset sets ``max_episode_steps`` to ``null`` so RLinf derives the simulator's action budget from the selected task's 2026 metadata at startup. See :doc:`../guides/cli` for shared planner and output options.
* ``--pi05-norm-stats-path`` points to ``2025-challenge-demos`` because the checkpoint uses normalization statistics from its 2025 training demonstrations, including when evaluating 2026 instances.
* To evaluate instances 301–310, repeat the run command with each ``--instance-id`` and give each run its own ``--output-dir``.

.. dropdown:: Enable inverse kinematics for motion and grasp queries

   Install the CUDA toolkit and a C++ compiler compatible with PyTorch in the simulator environment. Run the commands below to enable grasp queries, then remove ``--disable-move-to`` from the launch command to enable TCP motion.

   .. code-block:: bash

      uv pip install --python "$BEHAVIOR_PY" --no-build-isolation 'nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@v0.7.8'
      "$BEHAVIOR_PY" -c 'from curobo.wrap.reacher.ik_solver import IKSolver'

.. dropdown:: Resume in a new terminal

   From the RPent checkout, restore the paths below and the API credentials from :doc:`../guides/configure_planner`, then repeat the run command with your model.

   .. code-block:: bash

      export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
      export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
      export BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv-behavior2026/bin/python"
      export MODEL_DIR="$RPENT_BEHAVIOR_WORK/pi05-b1kpt50-cs32"
      export OMNI_KIT_ACCEPT_EULA=YES
      export OMNIGIBSON_DATA_PATH="$RPENT_BEHAVIOR_WORK/assets"
      export OMNIGIBSON_DATASET_PATH="$OMNIGIBSON_DATA_PATH/behavior-1k-assets"
      export OMNIGIBSON_KEY_PATH="$OMNIGIBSON_DATA_PATH/omnigibson.key"
      export OMNIGIBSON_ASSET_PATH="$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets"

Task Memory
-----------

In tool mode the planner can read notes from ``memory/behavior/``, which starts empty. To use your own notes, pass ``--memory-profile local --memory-dir PATH`` (see :doc:`../guides/memory`). Code mode (``--policy-mode code``) runs without task memory. See :doc:`../guides/pyrua`.

Troubleshooting
---------------

* If a cached instance is missing, check for the selected instance under ``$OMNIGIBSON_DATA_PATH/2026-challenge-task-instances/scene_test/public/``. See the `RLinf BEHAVIOR evaluation guide <https://github.com/RLinf/RLinf/blob/929abafb223cd058a88e9fe5066c8c4114eecd3e/docs/source-en/rst_source/evaluations/guides/behavior.rst>`_ for task and instance settings.
* For a startup or inference failure, check the logs under ``--output-dir``. Use ``run.log`` for the planner, ``env_server.log`` for simulator imports and assets, and ``vla_server.log`` for the checkpoint and normalization statistics.
