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

The three tasks below use the downstairs scene, ``house_double_floor_lower``.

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
   * - Action
     - ``vla_act`` predicts and executes a block of 23-value whole-body actions. ``move_to`` controls the tool center point (TCP) pose in world coordinates and the gripper opening. The CLI option ``--enable-navigate-to`` exposes the ``navigate_to`` base navigation tool.
   * - Reward / success
     - The simulator evaluates the task goal. RPent records the native outcome in ``result.json`` when the episode ends.
   * - Task prompt
     - The environment supplies the task text. The planner may pass a subtask in ``vla_act``.

Installation and Resources
--------------------------

RPent runs the planner in its own Python 3.11 environment. The `pinned RLinf revision <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ provides a second Python 3.11 environment for OmniGibson (``--sim-python``) and OpenPI inference (``--am-python``).

Before installing, check your dedicated RTX GPU and driver against the `Isaac Sim 5.1 requirements <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_.
The `core asset archive <https://huggingface.co/datasets/behavior-1k/zipped-datasets/tree/main>`_ alone is about 32 GB. Allow extra space for extraction, the checkpoint and both environments.

Run the following commands in one Bash session from the RPent checkout. The setup accepts the NVIDIA Omniverse Kit EULA noninteractively. Review the `license <https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html>`_ before continuing.

.. code-block:: bash

   export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
   mkdir -p "$RPENT_BEHAVIOR_WORK"
   ./rpent-install.sh install robot-behavior --venv .venv-behavior

   git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_BEHAVIOR_WORK/RLinf"
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" checkout --detach FETCH_HEAD
   # Clear settings inherited from another Isaac Sim installation.
   export OMNI_KIT_ACCEPT_EULA=YES
   unset ISAAC_PATH EXP_PATH CARB_APP_PATH
   (
     cd "$RPENT_BEHAVIOR_WORK/RLinf"
     bash requirements/install.sh embodied --model openpi --env behavior2026
   )
   export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
   BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv-behavior2026/bin/python"

Download the robot models, scenes, cached task instances, and
`Pi0.5 checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_.
The dataset download can prompt for license acceptance.

.. code-block:: bash

   export OMNIGIBSON_DATA_PATH="$RPENT_BEHAVIOR_WORK/assets"
   export OMNIGIBSON_DATASET_PATH="$OMNIGIBSON_DATA_PATH/behavior-1k-assets"
   export OMNIGIBSON_KEY_PATH="$OMNIGIBSON_DATA_PATH/omnigibson.key"
   export OMNIGIBSON_ASSET_PATH="$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets"

   mkdir -p "$OMNIGIBSON_DATA_PATH"
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()'
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets()'
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()'

   MODEL_DIR="$RPENT_BEHAVIOR_WORK/pi05-b1kpt50-cs32"
   "$RPENT_BEHAVIOR_WORK/RLinf/.venv-behavior2026/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
     --local-dir "$MODEL_DIR"
   "$BEHAVIOR_PY" -c 'import omnigibson; from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv'

Run a Task
----------

Generate a single-environment YAML for public radio instance 303. The script checks that its cached scene file exists.

.. code-block:: bash

   "$BEHAVIOR_PY" - <<'PY'
   from os import environ
   from pathlib import Path

   from omegaconf import OmegaConf

   work = Path(environ["RPENT_BEHAVIOR_WORK"])
   preset = work / "RLinf/examples/embodiment/config/env/behavior_r1pro.yaml"
   cfg = OmegaConf.load(preset)
   cfg.total_num_envs = 1
   cfg.is_eval = True
   cfg.env_type = "behavior2026"
   cfg.max_episode_steps = 3225
   cfg.max_steps_per_rollout_epoch = 3232
   cfg.omni_config.env.physics_frequency = 60
   cfg.video_cfg.video_base_dir = str(work / "video")
   scene = "house_double_floor_lower"
   task = "turning_on_radio"
   instance_id = 303
   cfg.omni_config.task.activity_name = task
   cfg.omni_config.scene.scene_model = scene
   cfg.omni_config.scene.scene_instance = f"{scene}_task_{task}_0_0_template"
   instances = (
       Path(environ["OMNIGIBSON_DATA_PATH"])
       / f"2026-challenge-task-instances/scene_test/public/{scene}/json"
       / f"{scene}_task_{task}_instances"
   )
   instance = instances / f"{scene}_task_{task}_0_{instance_id}_template-tro_state.json"
   if not instance.is_file():
       raise FileNotFoundError(instance)
   cfg.omni_config.task.activity_instance_dir = str(instances)
   cfg.omni_config.task.activity_instance_id = instance_id
   OmegaConf.save(cfg, work / f"{task}.yaml")
   PY

Set the API credentials for an image-capable model as described in :doc:`../guides/configure_planner`. Replace the example model with one available to your provider and check access before launching on GPU 0.

.. code-block:: bash

   export RPENT_BEHAVIOR_PLANNER_MODEL=openai:gpt-5.5
   .venv-behavior/bin/rpent-check-llm --planner api --model "$RPENT_BEHAVIOR_PLANNER_MODEL"

   CUDA_VISIBLE_DEVICES=0 .venv-behavior/bin/rpent --robot behavior --planner api \
     --model "$RPENT_BEHAVIOR_PLANNER_MODEL" \
     --env-config "$RPENT_BEHAVIOR_WORK/turning_on_radio.yaml" --instance-id 303 \
     --sim-python "$BEHAVIOR_PY" --am-backend pi05 --am-python "$BEHAVIOR_PY" \
     --am-checkpoint "$MODEL_DIR" --disable-move-to \
     --pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos" \
     --max-turns 768 --record-trajectory --output-dir "$RPENT_BEHAVIOR_WORK/radio303"

Common options
~~~~~~~~~~~~~~

* ``--max-turns 768`` budgets 768 planner tool calls across the task. The simulator counts executed actions separately against ``max_episode_steps``.
* ``--disable-move-to`` hides TCP motion for this Pi0.5 example. For ``move_to`` or explicit grasp-candidate queries, install cuRobo in the simulator environment (see below). Use ``--enable-navigate-to`` to offer the planner base waypoints.
* In Dashboard mode, point ``--env-config-dir`` to the directory containing the generated task YAMLs. Enter ``/rpent-task radio 303`` to select the example. For shared options see :doc:`../guides/cli`.

.. dropdown:: Enable inverse kinematics for motion and grasp queries

   Install the CUDA toolkit and a C++ compiler compatible with the RLinf environment's PyTorch build. The solver uses the downloaded R1Pro robot assets.

   .. code-block:: bash

      uv pip install --python "$BEHAVIOR_PY" --no-build-isolation 'nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@v0.7.8'
      "$BEHAVIOR_PY" -c 'from curobo.wrap.reacher.ik_solver import IKSolver'

.. dropdown:: Switch to popcorn or trash

   Set ``task`` to ``make_microwave_popcorn`` or ``picking_up_trash``. Find public instance IDs in filenames under the ``instances`` directory constructed in the script. Use a matching ``scene`` and ``instance_id``.
   The `challenge evaluator <https://github.com/StanfordVL/BEHAVIOR-1K/blob/v3.9.4/OmniGibson/omnigibson/eval/evaluator.py>`_ sets the step limit to ``int(1.5 * length)``, using the task's mean demonstration length from ``$OMNIGIBSON_DATA_PATH/2026-challenge-task-instances/metadata/task.jsonl``.
   Set ``max_episode_steps`` to that limit and round it up to the next multiple of 32 for ``max_steps_per_rollout_epoch`` (32 actions per checkpoint prediction). Generate the YAML again, then update ``--env-config``, ``--instance-id`` and ``--output-dir`` together.

.. dropdown:: Resume in a new terminal

   From the RPent checkout, restore ``RPENT_BEHAVIOR_WORK``, ``RPENT_RLINF_ROOT``, ``BEHAVIOR_PY``, the four ``OMNIGIBSON_*`` paths, ``OMNI_KIT_ACCEPT_EULA``, ``MODEL_DIR`` and the planner settings using the assignments above. Reuse the downloaded assets and generated YAML.

Task Memory
-----------

In tool mode the planner can list and read notes from ``memory/behavior/`` when available. To use your own directory, pass ``--memory-profile local --memory-dir PATH``. Code mode runs without task memory.

View Results
------------

Open ``$RPENT_BEHAVIOR_WORK/radio303/result.json``. A planner call to ``finish`` ends planning. Only native ``success: true`` confirms the task goal. Reaching the simulator's step limit sets ``truncated: true``. If RPent exits before the simulator reports an outcome, ``success`` is ``null``.

In the same directory, ``states.json`` and the saved RGB views show what the robot did. A positive ``executed_actions`` in a ``vla_act`` result confirms that the simulator executed actions. With ``--record-trajectory``, supported planners (``api``, ``claude_code`` and ``codex``) also write task and planner/tool records under ``trajectories/<task_id>/``. The YAML's ``video_cfg.video_base_dir`` selects the destination when using RLinf's video recorder. The direct RPent run above saves camera frames.

Troubleshooting
---------------

* A missing scene file at YAML generation time means the selected task, scene or ID does not match a downloaded public instance. Compare the printed path with the available filenames.
* For a startup or inference failure, use ``run.log`` for the planner, ``env_server.log`` for simulator imports and assets, and ``vla_server.log`` for the checkpoint and its normalization statistics.
