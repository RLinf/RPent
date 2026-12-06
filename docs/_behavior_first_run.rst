.. behavior-install

.. code-block:: bash

   export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
   mkdir -p "$RPENT_BEHAVIOR_WORK"
   ./rpent-install.sh install robot-behavior --venv .venv-behavior

   git clone --filter=blob:none --no-checkout https://github.com/Forging-ahead/RLinf.git "$RPENT_BEHAVIOR_WORK/RLinf"
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" checkout --detach 4895b9f4aa770db516ed48f741d07e57894d9d0b
   unset ISAAC_PATH EXP_PATH CARB_APP_PATH
   (
     cd "$RPENT_BEHAVIOR_WORK/RLinf"
     bash requirements/install.sh embodied --model openpi --env behavior
   )
   export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
   BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv/bin/python"

.. behavior-assets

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
   "$RPENT_BEHAVIOR_WORK/RLinf/.venv/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
     --local-dir "$MODEL_DIR"

.. behavior-config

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
   cfg.use_2026_eval_proprio_and_rooms = True
   cfg.max_episode_steps = 3225
   cfg.max_steps_per_rollout_epoch = 3232
   cfg.omni_config.env.physics_frequency = 60
   cfg.video_cfg.video_base_dir = str(work / "video")
   scene = "house_double_floor_lower"
   task = "turning_on_radio"
   cfg.omni_config.scene.scene_instance = f"{scene}_task_{task}_0_0_template"
   instances = (
       Path(environ["OMNIGIBSON_DATA_PATH"])
       / f"2026-challenge-task-instances/scene_test/public/{scene}/json"
       / f"{scene}_task_{task}_instances"
   )
   instance = instances / f"{scene}_task_{task}_0_303_template-tro_state.json"
   if not instance.is_file():
       raise FileNotFoundError(instance)
   cfg.omni_config.task.activity_instance_dir = str(instances)
   cfg.omni_config.task.activity_instance_id = 303
   OmegaConf.save(cfg, work / "turning_on_radio.yaml")
   PY

.. behavior-run

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 .venv-behavior/bin/rpent --robot behavior --planner api \
     --model "${RPENT_BEHAVIOR_PLANNER_MODEL:?Set the vision planner model}" \
     --env-config "$RPENT_BEHAVIOR_WORK/turning_on_radio.yaml" --instance-id 303 \
     --sim-python "$BEHAVIOR_PY" --am-backend pi05 --am-python "$BEHAVIOR_PY" \
     --am-checkpoint "$MODEL_DIR" \
     --pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos" \
     --max-turns 768 --record-trajectory --output-dir "$RPENT_BEHAVIOR_WORK/radio303"

.. behavior-end
