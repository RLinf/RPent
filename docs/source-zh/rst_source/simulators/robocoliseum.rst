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
     - 通过 ``--robocoliseum-task``、``--robocoliseum-instance``、``--robocoliseum-episode`` 和 ``--seed`` 指定任务配置、场景布局、指令序号与随机种子。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - ``head``、``left_wrist``、``right_wrist`` 三路标定相机的原始彩色图；``data.state()`` 与 ``data.read(ref)`` 提供双臂与腰部状态、随腰旋转的基座坐标轴、参考抓取姿态、深度图和标定矩阵。G2 没有指尖接触传感器，每条手臂的 ``contact`` 都报告 ``available: false``\ ，这不代表夹爪是空的。默认启用语义地图。
   * - 动作
     - ``robo.move_pose``、``robo.move_delta``、``robo.set_gripper``、``robo.move_torso``、``robo.parallel``、``robo.ground``\ （Molmo）与 ``robo.finish``\ 。
   * - 奖励与成功判定
     - 动作结束后，Genie Sim 根据暂停时的画面计算 ``E2E`` 分数。只有 ``task_success`` 为真，RPent 才接受 ``robo.finish(status="success")``\ 。最终结果写入 ``result.json`` 的 ``environment_success`` 字段。
   * - 任务指令
     - 从所选 Genie Sim 任务的 ``instructions.json`` 读取。

安装与资源准备
--------------

需要 Linux（glibc 2.35 及以上）、NVIDIA GPU 和 Python 3.12。按 :ref:`pyrua-sandbox` 安装 ``nono``\ ，按 :doc:`../guides/configure_planner` 配置规划器凭据，或按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 部署推理服务。然后在 RPent 仓库根目录安装 RoboColiseum 机器人组件：

.. code-block:: bash

   ./rpent-install.sh install robot-robocoliseum --venv .venv-robocoliseum
   source .venv-robocoliseum/bin/activate

``rpent-install`` 会把 ``geniesim_benchmark``\ 、Isaac Sim 6.2 及其运行依赖一起装进当前环境。任务资产需要单独下载：把 ``GENIESIM_ASSETS_PATH`` 设为资产存放目录，安装 ``geniesim_cli``\ ，再下载默认任务：

.. code-block:: bash

   export GENIESIM_ASSETS_PATH=/path/to/geniesim-assets
   uv pip install "geniesim_cli @ git+https://github.com/RLinf/genie_sim.git@rpent#subdirectory=source/geniesim_cli"
   geniesim assets download g2op_if_pick_block_color --dest "$GENIESIM_ASSETS_PATH"

资产默认从 ModelScope 下载，加 ``--source huggingface`` 可改从 `agibot-world/GenieSimAssets <https://huggingface.co/datasets/agibot-world/GenieSimAssets>`_ 下载。把 ``g2op_if_pick_block_color`` 换成 ``g2op_if`` 可下载全部 10 个 ``g2op_if`` 任务。

运行一个任务
------------

先启动 RUAInfer，确保它提供 API 规划器、异步观察器、Molmo 定位和 FastPerception 分割服务，再运行默认任务：

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   export OMNI_KIT_ACCEPT_EULA=YES  # 首次非交互启动时必须设置；接受 Kit 许可后可省略
   rpent --robot robocoliseum --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --map \
     --robocoliseum-asset-root "$GENIESIM_ASSETS_PATH" --sim-gpu 0 \
     --robocoliseum-task g2op_if_pick_block_color --robocoliseum-instance 0 --robocoliseum-episode 0 --seed 1

``--pointing-mode`` 只接受 ``molmo``\ ，所以 Molmo 定位始终开启；语义地图（``--map``\ ）默认开启。没有配置定位服务，或开启地图却没有配置分割服务时，运行会在启动阶段报错退出。RoboColiseum 不支持探索模式（``--explore``\ ）。常用的调整如下：

- **规划器后端**：改用 Codex 时，传入 ``--stateless-backend codex``\ 。
- **观察器**：保留 ``--ruainfer-url`` 又想关闭异步观察器时，要把 ``--async-observer`` 换成 ``--no-async-observer``\ 。只删掉 ``--async-observer`` 不够，只要 RUAInfer 提供观察器，它仍会自动开启。
- **语义地图**：不用语义地图时，把 ``--map`` 换成 ``--no-map``\ 。
- **手臂与步数上限**：单臂动作没有指定 ``arm`` 时，使用 ``--arm`` 选定的手臂，默认为右臂（``right``\ ）。``--max-episode-steps`` 限制每次运行的控制步数，默认 6000 步。

.. dropdown:: 可选：直连服务、独立仿真环境或连接已有仿真服务

   - **直连服务**：用 ``--planner-url``、``--planner-model``、``--grounder-url`` 和 ``--segmenter-url`` 替换 ``--ruainfer-url "$RUAINFER_URL"``\ 。保留 ``--async-observer`` 时，还要传入 ``--observer-url`` 和 ``--observer-model``\ 。使用 ``--no-map`` 时不要传 ``--segmenter-url``\ 。
   - **独立仿真环境**：如需用其他 Python 3.12 解释器启动仿真服务，传入 ``--robocoliseum-python /path/to/python``\ （或设置 ``ROBOCOLISEUM_PYTHON``\ ）。独立环境必须安装 ``geniesim_benchmark`` 和 Isaac Sim 6.2。
   - **连接已有仿真服务**：RoboColiseum HTTP 服务已在 ``<url>`` 运行时，传入 ``--env-endpoint <url>``\ ，省略 ``--robocoliseum-asset-root`` 和 ``--sim-gpu``\ 。显卡沿用该服务启动时的设置。服务启动时的任务配置、场景布局、指令序号、随机种子和步数上限必须与本次运行一致，否则 RPent 在启动阶段报错。

查看结果
--------

默认输出目录为 ``logs/<timestamp>_robocoliseum_<task>_i<instance>_e<episode>_s<seed>/``\ ，各字段依次为启动时间、任务配置、场景布局、指令序号和随机种子：

- ``result.json``\ ：``environment_success`` 记录 Genie Sim 原生判定结果，对应的状态字段在 ``metrics.native_task_status`` 中。运行异常中止或没有记录判定结果时，该字段为 ``null``\ 。
- ``stateless/report.json``、``code_policy/`` 和 ``run.log``\ ：规划与代码片段的执行记录（见 :ref:`pyrua-run-records`\ ）。
- ``robocoliseum_env_server.log``\ ：仿真服务日志，仅在 RPent 自行启动仿真服务时生成。
