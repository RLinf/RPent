VLABench
========

在 VLABench Franka 桌面操作基准上运行 RPent，提供四路标定 RGB-D 视角、可选 Molmo 定位与可选语义地图。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型
      无。规划器用 Python 代码控制 Franka 机械臂。
   .. grid-item-card:: 规划器
      ``stateless``\ （``codex`` 或 ``api`` 后端）。
   .. grid-item-card:: 任务
      官方评测赛道（如 ``select_painting``、``select_fruit``）。
   .. grid-item-card:: 硬件
      Linux、``nono`` 沙箱、NVIDIA EGL GPU 及可选 Molmo / FastPerception。

任务
~~~~

用 ``--task-name`` 指定任务、``--track`` 指定赛道（默认 ``track_1_in_distribution``），加 ``--eval-unseen`` 切到未见物体集；任务指令从 ``env.task.get_instruction()`` 读取。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 四路 512 × 512 标定 RGB-D 视角（``agentview``、``left``、``right``、``wrist``）；``data.state()`` 与 ``data.read(ref)`` 提供位姿、关节角、MuJoCo 接触、步数预算、可选语义地图和数组。
   * - 动作与判定
     - ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.ground``\ （Molmo）和 ``robo.finish``；由原生 ``should_terminate_episode`` 决定 ``environment_success``。

安装与资源准备
--------------

在 Linux 上使用 Python 3.10–3.12，按 :ref:`pyrua-sandbox` 安装 ``nono``，并将 ``$VLABENCH_ROOT/assets/{obj,scenes}`` 软链到 ``$VLABENCH_ASSET_ROOT/{obj,scenes}``。

.. code-block:: bash

   ./rpent-install.sh install robot-vlabench --venv .venv-vlabench && source .venv-vlabench/bin/activate

运行一个任务
------------

.. code-block:: bash

   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --task-name select_painting --vlabench-root "$VLABENCH_ROOT" --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

仿真端使用独立 Python 3.10 环境时传 ``--vlabench-python``，连接已有服务则传 ``--env-endpoint``。关闭观察器时改用 ``--planner-url``、``--planner-model``、``--grounder-url`` 和 ``--segmenter-url``。用 ``--pointing-mode none``\ （省略 ``--grounder-url``）关闭 Molmo，用 ``--no-map`` 关闭语义地图。

查看结果
--------

在 ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/`` 下查看 ``result.json``\ （``valid`` 与 ``environment_success``）、``stateless/report.json``、``code_policy/``、``vlabench_env_server.log`` 及 ``run.log``。
