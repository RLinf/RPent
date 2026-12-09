BEHAVIOR-1K
===========

使用 RPent 和 RLinf 发布的 Pi0.5 权重，在 BEHAVIOR-1K 中运行 R1Pro 打开收音机的任务。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: 规划器

      本例使用支持图像输入的 API 规划器

   .. grid-item-card:: 任务

      2026 挑战赛缓存实例中的家务操作

   .. grid-item-card:: 硬件

      Linux、NVIDIA RTX GPU、Python 3.11、Isaac Sim 5.1

任务
~~~~

2026 年 BEHAVIOR 挑战赛共有 100 项家务任务，分布在 7 个场景。其中 50 项沿用 2025 年的任务，另有 50 项为本届新增。各任务的目标、涉及的房间和演示视频见 `官方任务目录 <https://behavior.stanford.edu/challenge/tasks/index.html>`_\ 。

.. list-table::
   :header-rows: 1

   * - 场景模型
     - 任务数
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

以下是双层住宅下层的三个任务示例。

.. list-table::
   :header-rows: 1

   * - 官方任务
     - 活动名称
     - 目标
   * - `0 · 打开收音机 <https://behavior.stanford.edu/challenge/tasks/00_turning_on_radio.html>`_
     - ``turning_on_radio``
     - 打开客厅桌上的收音机。
   * - `1 · 捡垃圾 <https://behavior.stanford.edu/challenge/tasks/01_picking_up_trash.html>`_
     - ``picking_up_trash``
     - 把客厅里的三个汽水罐收进厨房的垃圾桶。
   * - `40 · 制作微波炉爆米花 <https://behavior.stanford.edu/challenge/tasks/40_make_microwave_popcorn.html>`_
     - ``make_microwave_popcorn``
     - 把厨房台面上的爆米花袋放进微波炉，加热至袋内的爆米花熟了。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 头部和双腕 RGB 图像、Pi0.5 使用的 61 维机器人状态，以及供规划器查询的场景状态。
   * - 动作
     - ``vla_act`` 预测并执行一段 23 维全身动作。``move_to`` 用于微调夹爪位姿，``--enable-navigate-to`` 启用底盘导航。
   * - 奖励与成功判定
     - 任务成败由环境判定。环境给出结果后，RPent 将其写入 ``result.json`` 的 ``success`` 字段。
   * - 任务指令
     - 原始任务指令由环境提供。规划器也可以通过 ``vla_act`` 传入子任务。

安装与资源准备
--------------

在同一个 Bash 终端中从 RPent 仓库根目录执行以下步骤。示例会把 RLinf 克隆到 ``$HOME/rpent-behavior`` 下。启动前预留一张独占的 RTX GPU，并查看 `Isaac Sim 5.1 硬件和驱动要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_\ 。

cuRobo 安装需要 CUDA 工具链和 C++ 编译器。RPent 环境运行规划器，`RLinf 测评版本 <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ 提供 OmniGibson 和 OpenPI 的 Python 运行环境。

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

下载机器人模型、场景、缓存任务实例和 `Pi0.5 权重 <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_\ 。首次下载场景数据可能需要确认数据集许可。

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

运行一个任务
------------

生成收音机任务的单环境 YAML，选择公开实例 303。切换到爆米花或捡垃圾任务时，按缓存实例填写 ``task``、``scene`` 和 ``instance_id``。将 ``max_episode_steps`` 设为该任务的动作步数上限，向上取 32 的倍数后填入 ``max_steps_per_rollout_epoch``。启动时，用 ``--env-config`` 指定生成的 YAML，用 ``--instance-id`` 传入同一个实例编号，并用 ``--output-dir`` 指定单独的结果目录。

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

按 :doc:`../guides/configure_planner` 配置 API 凭据，将 ``RPENT_BEHAVIOR_PLANNER_MODEL`` 导出为支持图像输入、带供应商前缀的模型名。继续在 RPent 仓库根目录运行。示例使用 GPU 0，使用其他独占显卡时调整 ``CUDA_VISIBLE_DEVICES``。

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 .venv-behavior/bin/rpent --robot behavior --planner api \
     --model "${RPENT_BEHAVIOR_PLANNER_MODEL:?Set the vision planner model}" \
     --env-config "$RPENT_BEHAVIOR_WORK/turning_on_radio.yaml" --instance-id 303 \
     --sim-python "$BEHAVIOR_PY" --am-backend pi05 --am-python "$BEHAVIOR_PY" \
     --am-checkpoint "$MODEL_DIR" \
     --pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos" \
     --max-turns 768 --record-trajectory --output-dir "$RPENT_BEHAVIOR_WORK/radio303"

查看结果
--------

查看 ``$RPENT_BEHAVIOR_WORK/radio303/states.json``。若 ``vla_act`` 的 ``executed_actions`` 大于零，并且相机图像已保存，就可以确认模型发出了动作，仿真也完成了步进。

打开 ``result.json`` 查看任务结果。``success: true`` 表示环境判定任务成功。达到环境步数上限会记录 ``truncated: true``。如果程序在取得环境结果前退出，``success`` 为 ``null``。提前退出的原因可查阅 ``run.log``、``env_server.log`` 和 ``vla_server.log``。
