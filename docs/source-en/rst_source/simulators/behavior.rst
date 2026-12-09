BEHAVIOR-1K
===========

Run the BEHAVIOR-1K radio task in RPent with the R1Pro robot and the released
RLinf Pi0.5 checkpoint.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: Planners

      Vision-capable API planner for this example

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

.. list-table::
   :header-rows: 1

   * - Scene model
     - Task count
   * - ``house_single_floor``
     - 34
   * - ``house_double_floor_lower``
     - 32
   * - ``house_double_floor_upper``
     - 10
   * - ``restaurant_diner``
     - 8
   * - ``Rs_int``
     - 6
   * - ``hotel_suite_large``
     - 5
   * - ``office_cubicles_right``
     - 5

These examples use the lower floor of the two-story house.

.. list-table::
   :header-rows: 1

   * - Official task
     - Activity name
     - Goal
   * - `0 · Turn on the radio <https://behavior.stanford.edu/challenge/tasks/00_turning_on_radio.html>`_
     - ``turning_on_radio``
     - Switch on the radio on the living-room table.
   * - `1 · Pick up trash <https://behavior.stanford.edu/challenge/tasks/01_picking_up_trash.html>`_
     - ``picking_up_trash``
     - Collect three soda cans from the living room and put them in the kitchen trash can.
   * - `40 · Make microwave popcorn <https://behavior.stanford.edu/challenge/tasks/40_make_microwave_popcorn.html>`_
     - ``make_microwave_popcorn``
     - Move the bag from the kitchen counter into the microwave and heat it until the bag contains cooked popcorn.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - Head and both wrist RGB views, 61 robot state values for Pi0.5, and scene queries for the planner.
   * - Action
     - ``vla_act`` predicts and executes a block of 23-value whole-body actions. ``move_to`` makes a wrist correction, and ``--enable-navigate-to`` exposes base navigation.
   * - Reward / success
     - The environment reports task success. The ``success`` field in ``result.json`` records that result when available.
   * - Task prompt
     - The environment supplies the task text. The planner may pass a subtask in ``vla_act``.

Installation and Resources
--------------------------

Run the steps in one Bash session from the RPent checkout. The example clones
RLinf under ``$HOME/rpent-behavior``. Use a dedicated RTX GPU and check the `Isaac Sim 5.1 requirements <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_
before installing. Install the CUDA toolkit and a C++ compiler for cuRobo.
The RPent environment runs the planner. The
`RLinf evaluation revision <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_
provides the Python runtime for OmniGibson and the OpenPI worker.

.. code-block:: bash

   export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
   mkdir -p "$RPENT_BEHAVIOR_WORK"
   ./rpent-install.sh install robot-behavior --venv .venv-behavior

   git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_BEHAVIOR_WORK/RLinf"
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" checkout --detach FETCH_HEAD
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
   export OMNI_KIT_ACCEPT_EULA=YES

   mkdir -p "$OMNIGIBSON_DATA_PATH"
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()'
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets()'
   "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()'

   MODEL_DIR="$RPENT_BEHAVIOR_WORK/pi05-b1kpt50-cs32"
   "$RPENT_BEHAVIOR_WORK/RLinf/.venv-behavior2026/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
     --local-dir "$MODEL_DIR"

Run a Task
----------

Generate a single-environment YAML for public radio instance 303.
For popcorn or trash, match ``task``, ``scene``, and ``instance_id`` to the cached instance.
Set ``max_episode_steps`` to the task's action limit and round it up to a multiple of 32 for
``max_steps_per_rollout_epoch``. In the launch command, use the generated YAML for
``--env-config``, pass the same ``--instance-id``, and choose a separate ``--output-dir``.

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

Set your API credentials and export ``RPENT_BEHAVIOR_PLANNER_MODEL`` to the
provider-prefixed name of an image-capable model, following
:doc:`../guides/configure_planner`. Run RPent from the same checkout and shell.
The example selects GPU 0. Change ``CUDA_VISIBLE_DEVICES`` to use another
dedicated GPU.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 .venv-behavior/bin/rpent --robot behavior --planner api \
     --model "${RPENT_BEHAVIOR_PLANNER_MODEL:?Set the vision planner model}" \
     --env-config "$RPENT_BEHAVIOR_WORK/turning_on_radio.yaml" --instance-id 303 \
     --sim-python "$BEHAVIOR_PY" --am-backend pi05 --am-python "$BEHAVIOR_PY" \
     --am-checkpoint "$MODEL_DIR" \
     --pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos" \
     --max-turns 768 --record-trajectory --output-dir "$RPENT_BEHAVIOR_WORK/radio303"

View Results
------------

Check ``$RPENT_BEHAVIOR_WORK/radio303/states.json`` for a recorded ``vla_act``
with a positive ``executed_actions`` count and saved camera views. This
confirms that the model sent an action and the simulator stepped.

Open ``result.json`` to check the task result. ``success: true`` records
native environment success. An episode can also reach its time limit and
report ``truncated: true``. If the run stops before an environment outcome
is available, ``success`` is ``null``. Inspect ``run.log``,
``env_server.log``, and ``vla_server.log`` for early failures.
