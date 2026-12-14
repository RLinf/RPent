VLABench
========

用 RPent 控制 VLABench 中的 Franka 机械臂完成桌面操作任务。仿真环境提供四路 RGB-D 观测，可选用 Molmo 定位和语义地图。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      无。规划器用 Python 代码控制 Franka 机械臂。

   .. grid-item-card:: 规划器

      ``stateless``\ （``codex`` 或 ``api`` 后端）。

   .. grid-item-card:: 任务

      Franka 桌面操作任务。

   .. grid-item-card:: 硬件

      Linux 和支持 EGL 的 NVIDIA GPU。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 评测赛道
     - 任务选择
   * - ``track_1_in_distribution``\ （默认）
     - 用 ``--task-name`` 指定任务，如 ``select_painting`` 或 ``select_fruit``。用 ``--track`` 选择赛道，``--episode-index`` 指定回合编号。要评测未见物体，传入 ``--eval-unseen``。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 四路已标定的 512 × 512 RGB-D 图像（``agentview``、``left``、``right``、``wrist``）。用 ``data.state()`` 查看位姿、关节角、步数预算、可选的语义地图和 MuJoCo 原始几何接触（不是指尖力传感器读数），用 ``data.read(ref)`` 读取数组。
   * - 动作
     - ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.ground``\ （Molmo）和 ``robo.finish``。
   * - 奖励与成功判定
     - VLABench 根据仿真环境中的任务条件判定是否成功。调用 ``robo.finish`` 或耗尽步数预算都不能作为成功依据。
   * - 任务指令
     - VLABench 提供所选回合的任务指令。

安装与资源准备
--------------

需要 Linux、支持 EGL 的 NVIDIA GPU 和 Python 3.10（VLABench 的要求）。按 :ref:`pyrua-sandbox` 安装 ``nono``，按 :doc:`../guides/configure_planner` 配置规划器凭据，并准备 Molmo 和 FastPerception 服务（若通过 RUAInfer 部署推理栈，可运行可选的 ``python -m components.models.ruainfer.server`` 桥接服务将其暴露为标准 RPent 端点）。然后在 RPent 仓库根目录安装 VLABench 机器人组件：

.. code-block:: bash

   ./rpent-install.sh install robot-vlabench --venv .venv-vlabench
   source .venv-vlabench/bin/activate

按 `VLABench 安装说明 <https://github.com/OpenMOSS/VLABench#installation>`_ 克隆仓库，在已激活的环境中安装仿真依赖并下载资源。再设置两个路径：``VLABENCH_ROOT`` 指向包含 ``configs/`` 的内层包目录，``VLABENCH_ASSET_ROOT`` 指向其中的 ``assets/``。

.. code-block:: bash

   export VLABENCH_ROOT=/path/to/VLABench/VLABench
   export VLABENCH_ASSET_ROOT="$VLABENCH_ROOT/assets"

多个仓库共用一份资源时，把 ``VLABENCH_ASSET_ROOT`` 设为共享目录，并把 ``$VLABENCH_ROOT/assets/obj`` 和 ``$VLABENCH_ROOT/assets/scenes`` 换成指向共享目录下 ``obj/``、``scenes/`` 的符号链接。

运行一个任务
------------

先启动 OpenAI 兼容的规划器/观察器服务、Molmo 定位服务和 FastPerception 分割服务，再运行 ``select_painting`` 任务：

.. code-block:: bash

   export PLANNER_BASE_URL=http://127.0.0.1:8000/v1
   export PLANNER_MODEL="openai-chat:<planner-model-id>"
   export OBSERVER_MODEL="<observer-model-id>"
   export MOLMO_URL=http://127.0.0.1:20703
   export FAST_PERCEPTION_URL=http://127.0.0.1:20704
   export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
   rpent --robot vlabench --planner stateless --stateless-backend api --policy-mode code --code-api lento \
     --base-url "$PLANNER_BASE_URL" --model "$PLANNER_MODEL" \
     --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$PLANNER_BASE_URL" \
     --pointing-mode molmo --molmo-endpoint "$MOLMO_URL" \
     --map --fast-perception-endpoint "$FAST_PERCEPTION_URL" \
     --task-name select_painting --vlabench-root "$VLABENCH_ROOT" --vlabench-asset-root "$VLABENCH_ASSET_ROOT"

Molmo 定位（``--pointing-mode molmo``）和语义地图（``--map``）默认开启；没有配置定位或分割服务时，运行会在启动阶段报错退出。常用的调整如下：

- **规划器后端**：改用 Codex 时，传入 ``--stateless-backend codex``\ （并省略 ``--base-url``）。
- **观察器**：省略 ``--async-observer``、``--observer-model`` 和 ``--observer-base-url``\ （或传入 ``--no-async-observer``）即可关闭异步观察器；观察器与规划器共用服务时可省略 ``--observer-base-url``。
- **定位与地图**：不用 Molmo 时，把 ``--pointing-mode molmo`` 换成 ``--pointing-mode none``\ （并省略 ``--molmo-endpoint``）；不用语义地图时，把 ``--map`` 换成 ``--no-map``\ （并省略 ``--fast-perception-endpoint``）。

.. dropdown:: 可选：独立观察器、RUAInfer 桥接、独立规划器环境或连接已有仿真服务

   - **独立观察器或 RUAInfer 桥接**：观察器运行在独立服务上时，传入对应的 ``--observer-base-url``。如需接入 RUAInfer，可启动可选的 ``python -m components.models.ruainfer.server`` 桥接服务并传入暴露出的标准 RPent 端点。
   - **独立规划器环境**：规划器运行在 Python 3.11 或 3.12 环境中时，用 ``--vlabench-python`` 指定上面准备的 Python 3.10 解释器，RPent 会用它启动仿真服务。
   - **连接已有仿真服务**：VLABench 仿真服务已在 ``<url>`` 运行时，传入 ``--env-endpoint <url>``，不再需要 ``--vlabench-root`` 和 ``--vlabench-asset-root``。该服务启动时的任务、赛道、回合、种子和已见/未见物体划分必须与本次运行一致，否则 RPent 在启动阶段报错。

查看结果
--------

默认输出目录为 ``logs/<timestamp>_vlabench_<task>_e<ep>_s<seed>/``，各字段依次为启动时间、任务名、回合编号和随机种子：

- ``result.json``：``valid`` 和 ``environment_success`` 都为 ``true`` 才算成功；``environment_success`` 为 ``null`` 表示本次运行没有成绩。
- ``stateless/report.json``、``code_policy/`` 和 ``run.log``：规划与代码片段的执行记录（见 :ref:`pyrua-run-records`）。
- ``vlabench_env_server.log``：仿真服务日志，仅在 RPent 自行启动仿真服务时生成。
