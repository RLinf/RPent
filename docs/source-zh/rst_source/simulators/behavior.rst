BEHAVIOR-1K
===========

RPent 使用 RLinf 发布的 Pi0.5 权重控制 R1Pro，在基于 Isaac Sim 5.1 的 OmniGibson 中执行 `BEHAVIOR-1K <https://behavior.stanford.edu/>`_ 家务任务。下文以打开收音机的公开实例 303 为例。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      RLinf Pi0.5 BEHAVIOR-1K PT50 CS32

   .. grid-item-card:: 规划器

      支持 ``api``、``claude_code``、``codex``、``gemini_cli`` 和 ``opencode``

   .. grid-item-card:: 任务

      2026 挑战赛缓存实例中的家务操作

   .. grid-item-card:: 硬件

      Linux、NVIDIA RTX GPU、Python 3.11、Isaac Sim 5.1

任务
~~~~

2026 年 BEHAVIOR 挑战赛共有 100 项家务任务，分布在 7 个场景。其中 50 项沿用 2025 年的任务，另有 50 项为本届新增。各任务的目标、涉及的房间和演示视频见 `官方任务目录 <https://behavior.stanford.edu/challenge/tasks/index.html>`_\ 。

下列三个任务均位于双层住宅的下层，对应场景 ``house_double_floor_lower``。

.. list-table::
   :header-rows: 1

   * - 官方任务
     - 任务标识
     - 目标
   * - `0 · 打开收音机 <https://behavior.stanford.edu/challenge/tasks/00_turning_on_radio.html>`_
     - ``turning_on_radio``
     - 打开客厅桌上的收音机。
   * - `1 · 捡垃圾 <https://behavior.stanford.edu/challenge/tasks/01_picking_up_trash.html>`_
     - ``picking_up_trash``
     - 把客厅里的三个汽水罐收进厨房的垃圾桶。
   * - `40 · 制作微波炉爆米花 <https://behavior.stanford.edu/challenge/tasks/40_make_microwave_popcorn.html>`_
     - ``make_microwave_popcorn``
     - 把厨房台面上的爆米花袋放进微波炉，加热至袋中的玉米粒爆开。

.. dropdown:: 各场景的任务数量

   ========================   ======
   场景模型                   任务数
   ========================   ======
   house_single_floor         34
   house_double_floor_lower   32
   house_double_floor_upper   10
   restaurant_diner           8
   Rs_int                     6
   hotel_suite_large          5
   office_cubicles_right      5
   ========================   ======

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 头部和双腕 RGB 图像、Pi0.5 使用的 61 维机器人状态，以及供规划器查询的场景状态。
   * - 动作
     - ``vla_act`` 预测并执行一段 23 维全身动作。``move_to`` 控制工具中心点（TCP）在世界坐标系中的位姿和夹爪开合。命令行参数 ``--enable-navigate-to`` 向规划器提供底盘导航工具 ``navigate_to``。
   * - 奖励与成功判定
     - 仿真器判定任务目标是否达成。回合结束且取得原生结果后，RPent 将其写入 ``result.json``。
   * - 任务指令
     - 原始任务指令由环境提供。规划器也可以通过 ``vla_act`` 传入子任务。

安装与资源准备
--------------

RPent 在独立的 Python 3.11 虚拟环境中运行规划器。`指定版本的 RLinf <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ 提供第二套 Python 3.11 虚拟环境，供 OmniGibson 仿真器（``--sim-python``）与 OpenPI 推理服务（``--am-python``）使用。

安装前，请对照 `Isaac Sim 5.1 硬件和驱动要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_ 核对独占的 RTX GPU 及驱动版本。仅 `核心资产压缩包 <https://huggingface.co/datasets/behavior-1k/zipped-datasets/tree/main>`_ 就约为 32 GB，还需为解压文件、模型权重和两套虚拟环境预留磁盘空间。

以下命令均在 RPent 仓库根目录的同一个 Bash 终端中执行。安装过程将以非交互方式接受 NVIDIA Omniverse Kit 许可，请先阅读 `许可条款 <https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html>`_ 再继续。

.. code-block:: bash

   export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
   mkdir -p "$RPENT_BEHAVIOR_WORK"
   ./rpent-install.sh install robot-behavior --venv .venv-behavior

   git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_BEHAVIOR_WORK/RLinf"
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" checkout --detach FETCH_HEAD
   # 清除从其他 Isaac Sim 安装继承的环境变量。
   export OMNI_KIT_ACCEPT_EULA=YES
   unset ISAAC_PATH EXP_PATH CARB_APP_PATH
   (
     cd "$RPENT_BEHAVIOR_WORK/RLinf"
     bash requirements/install.sh embodied --model openpi --env behavior2026
   )
   export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
   BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv-behavior2026/bin/python"

下载机器人模型、场景、缓存任务实例和 `Pi0.5 权重 <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_\ 。首次下载数据集时可能需要确认数据集许可。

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

运行一个任务
------------

下面的脚本为打开收音机的公开实例 303 生成单环境 YAML，并检查所需的缓存场景文件是否存在。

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
   cfg.max_episode_steps = 3224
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

按照 :doc:`../guides/configure_planner` 配置支持图像输入的模型及其 API 凭据。将以下示例模型名换成账户可用的模型，验证连接后即可在 GPU 0 上启动任务。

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

常用参数
~~~~~~~~

* ``--max-turns 768`` 将整个任务的规划器工具调用总数限制为 768 次。仿真器根据 ``max_episode_steps`` 单独统计已执行的动作步数。
* 本例通过 ``--disable-move-to`` 隐藏 TCP 运动工具，使用 Pi0.5 执行动作。使用 ``move_to`` 或主动查询候选抓取位姿时，需要在仿真器的 Python 环境中安装 cuRobo（见下文）。如需底盘导航，可以通过 ``--enable-navigate-to`` 启用。
* 在 Dashboard 模式中，用 ``--env-config-dir`` 指定生成任务 YAML 的目录，然后输入 ``/rpent-task radio 303`` 选择示例任务。通用参数见 :doc:`../guides/cli`。

.. dropdown:: 为运动和抓取查询启用逆运动学

   请先安装与 RLinf 环境中的 PyTorch 版本兼容的 CUDA 工具链和 C++ 编译器。求解器使用已下载的 R1Pro 机器人资产。

   .. code-block:: bash

      uv pip install --python "$BEHAVIOR_PY" --no-build-isolation 'nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@v0.7.8'
      "$BEHAVIOR_PY" -c 'from curobo.wrap.reacher.ik_solver import IKSolver'

.. dropdown:: 切换到制作爆米花或捡垃圾任务

   将 ``task`` 改为 ``make_microwave_popcorn`` 或 ``picking_up_trash``。公开实例编号可从脚本拼出的 ``instances`` 目录内的文件名中读取，据此填写 ``scene`` 和 ``instance_id``。

   `挑战赛评测器 <https://github.com/StanfordVL/BEHAVIOR-1K/blob/v3.9.4/OmniGibson/omnigibson/eval/evaluator.py>`_ 使用 ``$OMNIGIBSON_DATA_PATH/2026-challenge-task-instances/metadata/task.jsonl`` 中该任务的平均演示长度 ``length``，按 ``int(1.5 * length)`` 计算步数上限。将该上限填入 ``max_episode_steps``。Pi0.5 每次预测 32 步动作，因此将上限向上取整到 32 的倍数后填入 ``max_steps_per_rollout_epoch``。重新生成 YAML，并相应修改启动命令中的 ``--env-config``、``--instance-id`` 和 ``--output-dir``。

.. dropdown:: 在新终端中继续运行

   回到 RPent 仓库根目录，按上文重新设置 ``RPENT_BEHAVIOR_WORK``、``RPENT_RLINF_ROOT``、``BEHAVIOR_PY``、四个 ``OMNIGIBSON_*`` 路径、``OMNI_KIT_ACCEPT_EULA``、``MODEL_DIR`` 以及规划器凭据和模型名。可直接复用已下载的资产和生成的 YAML。

任务记忆
--------

在工具模式下，规划器可按需列出和读取 ``memory/behavior/`` 中已有的笔记。使用自定义目录时传入 ``--memory-profile local --memory-dir PATH``。代码模式不使用任务记忆。

查看结果
--------

运行结果位于 ``$RPENT_BEHAVIOR_WORK/radio303/result.json``。规划器调用 ``finish`` 会结束规划循环，任务是否达成由仿真器判定，成功时记录 ``success: true``。达到仿真步数上限会记录 ``truncated: true``。若 RPent 在取得原生结果前退出，``success`` 为 ``null``。

同目录下的 ``states.json`` 和保存的 RGB 图像可用于回看机器人动作。若 ``vla_act`` 返回的 ``executed_actions`` 大于零，说明仿真器已执行动作。``api``、``claude_code`` 和 ``codex`` 规划器启用 ``--record-trajectory`` 后，还会在 ``trajectories/<task_id>/`` 下保存任务、规划器和工具调用记录。YAML 的 ``video_cfg.video_base_dir`` 指定 RLinf 视频录制器的输出目录。以上直接运行 RPent 的示例保存相机图像。

问题排查
--------

* 生成 YAML 时若提示缺少场景文件，可对照报错路径与已下载的公开实例文件名，核查任务、场景和实例编号。
* 启动或推理失败时，规划器日志见 ``run.log``，仿真器导入与资产加载日志见 ``env_server.log``，模型权重及归一化统计加载日志见 ``vla_server.log``。
