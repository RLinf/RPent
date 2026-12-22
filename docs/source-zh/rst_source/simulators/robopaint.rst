RoboPaint
=========

将 RPent 无状态代码规划器直接连接到运行中的 RoboPaint HTTP 服务，让机械臂持笔临摹目标图（不同于通过 Harbor 调度任务的 :doc:`efe`）。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      无。规划器用 Python 代码控制笔尖。

   .. grid-item-card:: 规划器

      ``stateless``\ （``codex`` 或 ``api`` 后端）。

   .. grid-item-card:: 任务

      书法（如 ``kaishu``）与绘画任务。

   .. grid-item-card:: 硬件

      Linux、``nono`` 沙箱、支持 Vulkan 的 NVIDIA GPU 及可选 Molmo GPU。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 任务类型
     - 说明
   * - 书法与绘画
     - 书法（如 ``kaishu``）与绘画任务；通过 ``--env-endpoint`` 连接已运行的 ``eai-standard/2.x`` 或 ``rcb-limited/2.x`` 服务，临摹 ``--target-image`` 指定的参考 PNG。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 画布、场景、侧面与练习区四张 512 × 512 预览图及目标原图；``data.state()`` 与 ``data.read(ref)`` 提供位姿、原始彩色图、深度图和标定矩阵。
   * - 动作
     - ``robo.move_pose``、``robo.move_delta``、``robo.ground``\ （Molmo）和 ``robo.finish``\ （无夹爪工具）。
   * - 奖励与成功判定
     - 传入本地判分参数且正常结束时，收尾阶段评分并把 ``environment_success`` 写入 ``result.json``；仅调用 ``finish`` 不代表任务成功。
   * - 任务指令
     - 默认取自 ``/spec`` 的 ``task_text``，可用 ``--task-instruction`` 覆盖。

安装与资源准备
--------------

需要 Linux、Python 3.10–3.12 和支持 Vulkan 的 NVIDIA GPU。按 :ref:`pyrua-sandbox` 安装 ``nono``，按 :doc:`../guides/configure_planner` 配置规划器凭据或按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 部署推理服务，然后安装 ``robot-robopaint``：

.. code-block:: bash

   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint
   source .venv-robopaint/bin/activate

从 `RLinf/embodied-first-exam <https://github.com/RLinf/embodied-first-exam/tree/rpent/tasks/robopaint>`_ 下载任务的 ``instance.json``，从 `MLL-Lab/embodied-first-exam-public <https://huggingface.co/datasets/MLL-Lab/embodied-first-exam-public>`_ 下载对应的 ``target.png`` 并放在同一目录：

.. code-block:: bash

   export ROBOPAINT_TASK_DIR=/path/to/robopaint-kaishu-linfengguilong-i00-standard
   mkdir -p "$ROBOPAINT_TASK_DIR"
   curl -fsSL https://raw.githubusercontent.com/RLinf/embodied-first-exam/rpent/tasks/robopaint/robopaint-kaishu-linfengguilong-i00-standard/environment/sim/instance.json \
     -o "$ROBOPAINT_TASK_DIR/instance.json"
   curl -fsSL https://huggingface.co/datasets/MLL-Lab/embodied-first-exam-public/resolve/main/robopaint/kaishu-linfengguilong-i00/target.png \
     -o "$ROBOPAINT_TASK_DIR/target.png"

为本次任务运行创建空数据目录并启动本地服务（默认监听 ``8000`` 端口，需改端口时设 ``RCB_PORT``）：

.. code-block:: bash

   export RCB_DATA=/path/to/fresh-robopaint-data
   mkdir -p "$RCB_DATA"
   RCB_TASK=robopaint_kaishu_linfengguilong \
     RCB_INSTANCE="$ROBOPAINT_TASK_DIR/instance.json" \
     python -m rpent_robopaint_server

.. note::

   ``rpent_robopaint_server`` 可在本地运行 22 个书法与钢笔任务；其余 21 个 MyPaint 油画与丙烯任务需使用 `tasks/robopaint <https://github.com/RLinf/embodied-first-exam/tree/rpent/tasks/robopaint>`_ 下对应任务的 ``environment/sim/Dockerfile``。

运行一个任务
------------

在另一个激活 ``.venv-robopaint`` 的终端中，通过 RUAInfer（提供规划模型、异步观察器与 Molmo 定位）连接运行中的 RoboPaint 服务并启用本地判分：

.. code-block:: bash

   export ROBOPAINT_TASK_DIR=/path/to/robopaint-kaishu-linfengguilong-i00-standard
   export RCB_DATA=/path/to/fresh-robopaint-data
   export ROBOPAINT_URL=http://127.0.0.1:8000
   export RUAINFER_URL=http://127.0.0.1:18080
   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo \
     --env-endpoint "$ROBOPAINT_URL" --target-image "$ROBOPAINT_TASK_DIR/target.png" \
     --robopaint-collect-script "$(python -c 'import rcb_limited; print(rcb_limited.__file__)')" \
     --robopaint-data-dir "$RCB_DATA"

- **本地判分**：``--robopaint-collect-script``\ （其中 ``python -c`` 子命令用于获取随包安装的判分脚本路径）与 ``--robopaint-data-dir`` 必须同时传入；``RCB_DATA`` 须已存在且不含上一轮已完结的 ``final.json``。判分需独立虚拟环境时传入 ``--robopaint-collect-python``，不判分则同时省略两个参数。
- **后端与步数上限**：使用 Codex 后端时改为 ``--stateless-backend codex``；用 ``--max-cells`` 调整代码片段上限（默认 ``800``）。
- **观察器与定位**：保持使用 ``--ruainfer-url`` 时，需将 ``--async-observer`` 替换为 ``--no-async-observer`` 才能关闭异步观察器（仅省略 ``--async-observer`` 时，只要 RUAInfer 提供 ``observer`` 角色仍会自动开启）。不通过 RUAInfer 时，可将 ``--ruainfer-url "$RUAINFER_URL"`` 与 ``--async-observer`` 替换为 ``--planner-url``、``--planner-model`` 与 ``--grounder-url``\ （此时省略 ``--async-observer`` 即保持关闭，除非同时配置了 ``--observer-url`` 与 ``--observer-model``）。不用 Molmo 时传入 ``--pointing-mode none`` 并省略 ``--grounder-url``。暂不支持语义地图、探索模式与 Dashboard。

查看结果
--------

结果保存在 ``logs/<timestamp>_<task-name>/``\ （``<task-name>`` 取自 ``--task-name`` 或目标图所在目录名，同时用作 ``<recipe_tag>``）：

- ``result.json``：查看 ``valid`` 与 ``environment_success``\ （``null`` 表示无成绩）。
- ``native-verdict.json``：实时判分详情（如 ``live.iou``）。
- ``episode.mp4`` 与 ``native-collect.log``：回放视频（生成时复制）及本地判分日志。
- ``transcript_<recipe_tag>.json``：在延迟判分前写入且不回填（``environment_success`` 保持 ``null``，最终成绩以 ``result.json`` 为准）。
- ``stateless/report.json``、``code_policy/`` 与 ``run.log``：规划与代码片段执行记录（见 :ref:`pyrua-run-records`）。
