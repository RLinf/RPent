RoboColiseum
============

在 Isaac Sim 6.2 中运行智元 Genie Sim G2 双臂桌面操作任务，结合 Molmo 三维定位完成规划与控制。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型
      无。规划器用 Python 原语控制双臂、夹爪和腰部旋转。
   .. grid-item-card:: 规划器
      ``stateless``\ （``api`` 或 ``codex`` 后端）。
   .. grid-item-card:: 任务
      Genie Sim G2 桌面操作配置（默认 ``g2op_if_pick_block_color``\ ）。
   .. grid-item-card:: 硬件
      Linux、支持 Isaac Sim 6.2 的 NVIDIA GPU（``--sim-gpu``\ ）、``nono`` 沙箱与 Molmo GPU 服务。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 任务类型
     - 说明
   * - Genie Sim G2 桌面操作
     - 通过 ``--robocoliseum-task``、``--robocoliseum-instance``、``--robocoliseum-episode`` 和 ``--seed`` 指定任务配置、场景布局、指令序号与随机种子（如 ``g2op_if_pick_block_color``\ ）。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - ``head``、``left_wrist``、``right_wrist`` 三路标定相机的原始彩色图；``data.state()`` 与 ``data.read(ref)`` 提供双臂与腰部状态、随腰旋转的基座坐标轴、参考抓取姿态、深度图和标定矩阵。
   * - 动作
     - ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.move_torso``、``robo.parallel``、``robo.ground``\ （Molmo）与 ``robo.finish``\ 。
   * - 奖励与成功判定
     - 动作结束后在暂停帧上按 Genie Sim 原生 ``E2E`` 评分判定；原生 ``task_success`` 为假时拒绝 ``finish(status="success")``\ ，最终封存成绩写入 ``result.json`` 的 ``environment_success``\ 。
   * - 任务指令
     - 从所选 Genie Sim 任务的 ``instructions.json`` 读取。

安装与资源准备
--------------

在 Linux 上使用 Python 3.12，按 :ref:`pyrua-sandbox` 安装 ``nono``\ ，并准备好 Genie Sim / Isaac Sim 6.2 Python 运行环境（配置 ``ROBOCOLISEUM_PYTHON`` 或传入 ``--robocoliseum-python``\ ）与对应任务资产。

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum && source .venv-robocoliseum/bin/activate

运行一个任务
------------

启动前先清除 ``CUDA_VISIBLE_DEVICES``\ ，让 Isaac Sim 按 ``--sim-gpu`` 指定物理显卡。

.. code-block:: bash

   unset CUDA_VISIBLE_DEVICES
   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --pointing-mode molmo --ruainfer-url "$RUAINFER_URL" --async-observer \
     --robocoliseum-python "$ROBOCOLISEUM_PYTHON" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

复用已运行的 RoboColiseum HTTP 服务时，用 ``--env-endpoint`` 替代 ``--robocoliseum-python``\ 。可按需调整 ``--arm``\ （默认 ``right``\ ）与 ``--max-episode-steps``\ （默认 ``6000``\ ），或传 ``--no-map`` 关闭语义地图。关闭异步观察器时，改用 ``--planner-url``、``--planner-model`` 与 ``--grounder-url``\ （开启 ``--map`` 时补充 ``--segmenter-url``\ ）。暂不支持探索模式。

查看结果
--------

在 ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/`` 中打开 ``result.json``\ ，查看 ``environment_success``\ （异常中止时为 ``null``\ ）和 ``metrics.native_task_status``\ 。规划轨迹与服务日志保存在 ``stateless/report.json``、``code_policy/``、``robocoliseum_env_server.log`` 与 ``run.log``\ 。
