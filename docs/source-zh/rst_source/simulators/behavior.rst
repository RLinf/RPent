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

开始前，按 :doc:`../get_started/installation` 安装 ``uv``，并对照 `Isaac Sim 5.1 硬件要求 <https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html>`_ 检查 RTX GPU 和驱动。`核心资产压缩包 <https://huggingface.co/datasets/behavior-1k/zipped-datasets/tree/main>`_ 约为 32 GB，还需为解压后的文件、模型权重和两个 Python 环境预留空间。

1. **安装 RPent 规划器**

   在包含 ``rpent-install.sh`` 的 RPent 仓库目录打开 Bash。规划器根据观测选择下一步要调用的工具。安装脚本会把它装在独立的 Python 3.11 环境 ``.venv-behavior`` 中。下面用 ``~/rpent-behavior`` 存放 RLinf、仿真资源和模型权重，后续步骤会沿用这个终端里设置的路径。

   .. code-block:: bash

      export RPENT_BEHAVIOR_WORK="$HOME/rpent-behavior"
      mkdir -p "$RPENT_BEHAVIOR_WORK"
      ./rpent-install.sh install robot-behavior --venv .venv-behavior

2. **下载本例使用的 RLinf 版本**

   RLinf 提供 BEHAVIOR 仿真环境的安装脚本和收音机评测配置。将 `本例使用的版本 <https://github.com/RLinf/RLinf/tree/929abafb223cd058a88e9fe5066c8c4114eecd3e>`_ 下载到工作目录，并用 ``RPENT_RLINF_ROOT`` 记录它的位置。

   .. code-block:: bash

      export RPENT_RLINF_ROOT="$RPENT_BEHAVIOR_WORK/RLinf"
      git clone --filter=blob:none --no-checkout https://github.com/RLinf/RLinf.git "$RPENT_RLINF_ROOT"
      git -C "$RPENT_RLINF_ROOT" fetch --depth 1 origin 929abafb223cd058a88e9fe5066c8c4114eecd3e
      git -C "$RPENT_RLINF_ROOT" checkout --detach FETCH_HEAD

3. **安装仿真环境和动作模型服务**

   运行上一步下载的安装脚本，创建第二个 Python 3.11 环境。OmniGibson 用它模拟机器人和场景，OpenPI 用它运行 Pi0.5 来预测动作。将这个环境的 Python 路径记为 ``BEHAVIOR_PY``，后面下载资源和启动服务时都会用到。

   .. code-block:: bash

      # YES 表示接受 NVIDIA Omniverse Kit 许可。
      export OMNI_KIT_ACCEPT_EULA=YES
      # 清除从其他 Isaac Sim 安装继承的环境变量。
      unset ISAAC_PATH EXP_PATH CARB_APP_PATH
      (
        cd "$RPENT_RLINF_ROOT" &&
          bash requirements/install.sh embodied --model openpi --env behavior2026
      )
      BEHAVIOR_PY="$RPENT_RLINF_ROOT/.venv-behavior2026/bin/python"

4. **下载机器人模型、场景和任务实例**

   三条下载命令依次获取机器人模型、场景中的房间与物体，以及各个公开任务实例的初始布局。文件都保存在工作目录的 ``assets/`` 下。首次下载时可能会提示确认数据集许可。

   .. code-block:: bash

      export OMNIGIBSON_DATA_PATH="$RPENT_BEHAVIOR_WORK/assets"
      export OMNIGIBSON_DATASET_PATH="$OMNIGIBSON_DATA_PATH/behavior-1k-assets"
      export OMNIGIBSON_KEY_PATH="$OMNIGIBSON_DATA_PATH/omnigibson.key"
      export OMNIGIBSON_ASSET_PATH="$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets"
      mkdir -p "$OMNIGIBSON_DATA_PATH"

      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_omnigibson_robot_assets; download_omnigibson_robot_assets()'
      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_behavior_1k_assets; download_behavior_1k_assets()'
      "$BEHAVIOR_PY" -c 'from omnigibson.utils.asset_utils import download_2026_challenge_task_instances; download_2026_challenge_task_instances()'

5. **下载 Pi0.5 模型权重**

   使用仿真环境中的 ``hf`` 将 `Pi0.5 权重 <https://huggingface.co/RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32>`_ 下载到 ``MODEL_DIR``。下一节启动 RPent 时，通过 ``--am-checkpoint`` 指定这个目录。

   .. code-block:: bash

      MODEL_DIR="$RPENT_BEHAVIOR_WORK/pi05-b1kpt50-cs32"
      "$RPENT_RLINF_ROOT/.venv-behavior2026/bin/hf" download RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 \
        --local-dir "$MODEL_DIR"

6. **验证仿真环境**

   用 ``BEHAVIOR_PY`` 导入 OmniGibson 和 RLinf 的 BEHAVIOR 环境。看到 ``BEHAVIOR imports OK`` 后，即可进入下一节运行收音机示例。

   .. code-block:: bash

      "$BEHAVIOR_PY" -c 'import omnigibson; from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv; print("BEHAVIOR imports OK")'

运行一个任务
------------

1. **选择规划器模型**

   按照 :doc:`规划器配置指南 <../guides/configure_planner>` 设置 API 凭据。把下面的 ``openai:gpt-5.5`` 换成你的账号可用、支持图像输入和工具调用的模型。后面两条命令会使用这里设置的模型名。

   .. code-block:: bash

      export RPENT_BEHAVIOR_PLANNER_MODEL=openai:gpt-5.5

2. **检查模型 API 能否连接**

   这条命令向所选模型发送一条简短的文本请求。终端显示 ``OK`` 表示模型已响应，可以继续启动仿真。

   .. code-block:: bash

      .venv-behavior/bin/rpent-check-llm --planner api --model "$RPENT_BEHAVIOR_PLANNER_MODEL"

3. **运行“打开收音机”的公开实例 303**

   这条命令使用 RLinf 默认的 2026 评测配置，在 GPU 0 上启动收音机仿真，并从 ``$MODEL_DIR`` 加载 Pi0.5。规划器根据相机画面选择工具，调用 Pi0.5 时由模型预测机器人动作。运行结束后，在 ``$RPENT_BEHAVIOR_WORK/radio303/result.json`` 查看结果。

   .. code-block:: bash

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

**启动命令参数**

* ``--instance-id 303`` — 选择收音机任务的公开实例 303。要评测 301 至 310，请逐次更换编号。
* ``--output-dir "$RPENT_BEHAVIOR_WORK/radio303"`` — 将本次结果保存到指定目录。每个实例使用单独的目录，例如实例 304 使用 ``radio304``。
* ``--record-trajectory`` — 为本例的 API 规划器保存任务轨迹，包括规划器消息和工具调用。
* ``--max-turns 768`` — 将本次任务中规划器调用工具的总次数限制为 768 次。一次动作工具调用可以执行多个仿真步。
* ``--enable-navigate-to`` — 允许规划器调用 ``navigate_to`` 移动底盘。
* ``--disable-move-to`` — 关闭机械臂定位工具 ``move_to``。安装 cuRobo 后，可以移除此参数以启用该工具。
* ``--pi05-norm-stats-path "$MODEL_DIR/assets/behavior-1k/2025-challenge-demos"`` — 指定 Pi0.5 推理使用的归一化统计文件目录。此模型使用 2025 年演示数据训练，评测 2026 年实例时也使用这份统计。
* ``--env-config "$RPENT_BEHAVIOR_WORK/trash.yaml"`` — 加载自定义评测配置。要改跑“捡垃圾”，先把 ``$RPENT_RLINF_ROOT/evaluations/behavior/behavior_openpi_pi05_eval_2026.yaml`` 复制为这里的 ``trash.yaml``，再按下方说明修改任务字段。

**评测 YAML 中的字段**

* ``env.eval.omni_config.task.activity_name`` — 选择任务。例如，在配置副本中填入 ``picking_up_trash`` 即可选择“捡垃圾”。
* ``env.eval.omni_config.scene.scene_model`` — 选择场景。切换到另一个场景时，在配置副本中填写目标场景的标识。
* ``env.eval.max_episode_steps`` — 设置单个实例最多运行多少个仿真步。默认值为 ``null``，RLinf 会在启动时根据该任务的 2026 年元数据计算上限。

**在 Dashboard 中运行**

* ``--dashboard`` — 启动交互面板。在上面的启动命令中，用此参数替换 ``--instance-id 303``，再在面板中选择实例。
* ``--env-config-dir "$RPENT_BEHAVIOR_WORK"`` — 指定 Dashboard 查找任务配置的目录。运行收音机任务前，将 RLinf 默认评测配置复制到该目录，并命名为 ``turning_on_radio.yaml``。
* ``/rpent-task radio 303`` — 在 Dashboard 的输入框中运行收音机实例 303。详见 :doc:`Dashboard 指南 <../guides/dashboard>`\ 。

更多通用启动参数见 :doc:`../guides/cli`\ 。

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
