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

下表以双层住宅下层（``house_double_floor_lower``）的三个任务为例。默认评测配置运行第一项 ``turning_on_radio``。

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
   * - 动作工具
     - * ``vla_act`` 使用 Pi0.5 根据当前观测和指令预测并执行一段 23 维全身动作。
       * ``move_to`` 通过 cuRobo 逆运动学将指定手臂的工具中心点（TCP）移到世界坐标系中的目标位姿，到位后按指令打开、闭合或保持夹爪。
       * ``navigate_to`` 控制底盘靠近目标物体，或原地转向该物体。
   * - 奖励与成功判定
     - 只有仿真环境给出的原生 ``success: true`` 才表示任务达成。规划器调用 ``finish`` 结束规划。
   * - 任务指令
     - 原始任务指令由环境提供。规划器也可以通过 ``vla_act`` 传入子任务。

安装与资源准备
--------------

RPent 在独立的 Python 3.11 虚拟环境中运行规划器。`指定版本的 RLinf <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ 提供第二套 Python 3.11 虚拟环境，供 OmniGibson 仿真环境（``--sim-python``）与 OpenPI 推理服务（``--am-python``）使用。

安装前，请对照 `Isaac Sim 5.1 硬件和驱动要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_ 核对独占的 RTX GPU 及驱动版本。仅 `核心资产压缩包 <https://huggingface.co/datasets/behavior-1k/zipped-datasets/tree/main>`_ 就约为 32 GB，还需为解压文件、模型权重和两套虚拟环境预留磁盘空间。

以下命令均在 RPent 仓库根目录的同一个 Bash 终端中执行。安装过程将以非交互方式接受 NVIDIA Omniverse Kit 许可，请先阅读 `许可条款 <https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html>`_ 再继续。

.. code-block:: bash

   export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
   mkdir -p "$RPENT_BEHAVIOR_WORK"
   ./rpent-install.sh install robot-behavior --venv .venv-behavior

   git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_BEHAVIOR_WORK/RLinf"
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
   git -C "$RPENT_BEHAVIOR_WORK/RLinf" checkout --detach FETCH_HEAD
   export OMNI_KIT_ACCEPT_EULA=YES
   # 清除从其他 Isaac Sim 安装继承的环境变量。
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
   "$RPENT_RLINF_ROOT/.venv-behavior2026/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
     --local-dir "$MODEL_DIR"

启动 RPent 前，先确认仿真环境的 Python 能导入 OmniGibson 和 RLinf 的 BEHAVIOR 环境。

.. code-block:: bash

   "$BEHAVIOR_PY" -c 'import omnigibson; from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv'

运行一个任务
------------

下方命令使用 RLinf 默认的 2026 评测配置，运行打开收音机任务的公开实例 303。

按照 :doc:`../guides/configure_planner` 设置支持图像输入的模型及其 API 凭据。将示例模型名换成账户可用的模型，验证连接后即可在 GPU 0 上启动任务。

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

查看结果
--------

打开 ``$RPENT_BEHAVIOR_WORK/radio303/result.json``。只有仿真环境给出的原生 ``success: true`` 才表示任务达成。达到仿真步数上限时记录 ``truncated: true``。若 RPent 在取得原生结果前退出，``success`` 为 ``null``。

RPent 将相机图像和 ``states.json`` 保存在 ``--output-dir`` 下。查看 ``states.json`` 中每次 ``vla_act`` 的 ``steps[].result.executed_actions``，即可得知仿真环境实际执行了多少步。启用 ``--record-trajectory`` 后，``api``、``claude_code`` 和 ``codex`` 还会在 ``trajectories/<task_id>/`` 下保存任务与工具调用记录。

常用参数
--------

* 如需切换任务，复制 ``$RPENT_RLINF_ROOT/evaluations/behavior/behavior_openpi_pi05_eval_2026.yaml``，在副本中把 ``env.eval.omni_config.task.activity_name`` 改为目标任务（如 ``picking_up_trash``）。用 ``--env-config`` 指定副本路径，用 ``--instance-id`` 选取该任务的公开实例。切换场景时还需设置 ``env.eval.omni_config.scene.scene_model``。
* 在 Dashboard 中运行收音机实例 303 时，先将 RLinf 默认评测配置复制为 ``DIR/turning_on_radio.yaml``，使用 ``--dashboard --env-config-dir DIR`` 启动 RPent，再在 Dashboard 中输入 ``/rpent-task radio 303``。详见 :doc:`Dashboard 指南 <../guides/dashboard>`\ 。
* 在启动命令中加入 ``--enable-navigate-to`` 即可启用 ``navigate_to``。
* ``--max-turns 768`` 限制规划器的工具调用次数。默认配置中 ``max_episode_steps`` 为 ``null``，RLinf 启动时根据所选任务的 2026 年元数据计算仿真步数上限。通用参数见 :doc:`../guides/cli`\ 。
* Pi0.5 权重使用 2025 年训练演示的归一化统计，因此评测 2026 年实例时，``--pi05-norm-stats-path`` 也指向 ``2025-challenge-demos``。
* 评测 301 至 310 时，逐次更换 ``--instance-id``，并为每个实例指定独立的 ``--output-dir``。

.. dropdown:: 为运动和抓取查询启用逆运动学

   先安装与仿真环境中的 PyTorch 版本兼容的 CUDA 工具链和 C++ 编译器。执行下方命令后即可查询候选抓取位姿。移除启动命令中的 ``--disable-move-to`` 可启用 TCP 运动工具。

   .. code-block:: bash

      uv pip install --python "$BEHAVIOR_PY" --no-build-isolation 'nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@v0.7.8'
      "$BEHAVIOR_PY" -c 'from curobo.wrap.reacher.ik_solver import IKSolver'

.. dropdown:: 在新终端中继续运行

   回到 RPent 仓库根目录，恢复以下路径，按 :doc:`../guides/configure_planner` 设置 API 凭据，再用原来的模型运行任务。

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

任务记忆
--------

工具模式下，规划器从 ``memory/behavior/`` 读取笔记。该目录初始为空。使用自己的笔记时，传入 ``--memory-profile local --memory-dir PATH``，详见 :doc:`../guides/memory`。代码模式（``--policy-mode code``）不使用任务记忆，详见 :doc:`../guides/pyrua`。

问题排查
--------

* 若提示缺少缓存实例，请检查 ``$OMNIGIBSON_DATA_PATH/2026-challenge-task-instances/scene_test/public/`` 下是否有对应任务和编号的实例文件。任务与实例的配置方式见 `RLinf 的 BEHAVIOR 评测指南 <https://github.com/RLinf/RLinf/blob/929abafb223cd058a88e9fe5066c8c4114eecd3e/docs/source-zh/rst_source/evaluations/guides/behavior.rst>`_\ 。
* 启动或推理失败时，在 ``--output-dir`` 中查看日志。``run.log`` 记录规划过程，``env_server.log`` 记录仿真环境导入和资产加载，``vla_server.log`` 记录模型权重与归一化统计加载。
