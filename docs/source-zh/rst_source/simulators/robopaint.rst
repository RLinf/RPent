RoboPaint
=========

将 RPent 无状态代码规划器直接连接到已运行的 RoboPaint HTTP 服务，让机械臂持笔临摹目标图（不同于通过 Harbor 调度任务的 :doc:`efe`）。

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

      Linux、``nono`` 沙箱、Vulkan RoboPaint 服务及可选 Molmo GPU。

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

在 Linux 上使用 Python 3.10–3.12，按 :ref:`pyrua-sandbox` 安装 ``nono``，按 :doc:`../guides/configure_planner` 配置 OpenAI 兼容的规划器/观察器服务与可选的 Molmo 服务（若通过 RUAInfer 部署，可运行可选的 ``python -m components.models.ruainfer.server`` 桥接服务将其暴露为标准 RPent 端点），并从 `Embodied First Exam <https://github.com/mll-lab-nu/embodied-first-exam>`_ 启动 Vulkan RoboPaint ``eai-standard/2.x`` 服务及全新的回合数据目录。

.. code-block:: bash

   export EFE_ROOT=/path/to/embodied-first-exam
   export ROBOPAINT_URL=http://127.0.0.1:8000
   export TARGET_IMAGE=/path/to/task/target.png
   export RCB_DATA=/path/to/fresh-robopaint-data
   export PLANNER_BASE_URL=http://127.0.0.1:8001/v1
   export PLANNER_MODEL="openai-chat:<planner-model-id>"
   export OBSERVER_MODEL="<observer-model-id>"
   export MOLMO_URL=http://127.0.0.1:20703
   export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

   mkdir -p "$RCB_DATA"
   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint && source .venv-robopaint/bin/activate
   export PYTHONPATH="$EFE_ROOT/embodied_first_exam/standard${PYTHONPATH:+:$PYTHONPATH}"

运行一个任务
------------

以下命令将 RPent 连接到运行中的 RoboPaint 服务，启用 Molmo 定位、异步观察器与本地判分：

.. code-block:: bash

   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --base-url "$PLANNER_BASE_URL" --model "$PLANNER_MODEL" \
     --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$PLANNER_BASE_URL" \
     --pointing-mode molmo --molmo-endpoint "$MOLMO_URL" \
     --env-endpoint "$ROBOPAINT_URL" --target-image "$TARGET_IMAGE" \
     --robopaint-collect-script "$EFE_ROOT/embodied_first_exam/standard/rcb_limited.py" --robopaint-data-dir "$RCB_DATA"

- **本地判分**：``--robopaint-collect-script`` 与 ``--robopaint-data-dir`` 必须同时传入；``RCB_DATA`` 须已存在且不含上一轮已完结的 ``final.json``。判分需独立虚拟环境时传入 ``--robopaint-collect-python``，不判分则同时省略两个参数。
- **后端与步数上限**：使用 Codex 后端时改为 ``--stateless-backend codex``\ （并省略 ``--base-url``）；用 ``--max-cells`` 调整代码片段上限（默认 ``800``）。
- **观察器与定位**：省略 ``--async-observer``、``--observer-model`` 与 ``--observer-base-url``\ （或传入 ``--no-async-observer``）即可关闭异步观察器；观察器与规划器共用服务时可省略 ``--observer-base-url``。不用 Molmo 时传入 ``--pointing-mode none`` 并省略 ``--molmo-endpoint``。暂不支持语义地图、探索模式与 Dashboard。

查看结果
--------

结果保存在 ``logs/<timestamp>_<task-name>/``\ （``<task-name>`` 取自 ``--task-name`` 或目标图所在目录名，同时用作 ``<recipe_tag>``）：

- ``result.json``：查看 ``valid`` 与 ``environment_success``\ （``null`` 表示无成绩）。
- ``native-verdict.json``：实时判分详情（如 ``live.iou``）。
- ``episode.mp4`` 与 ``native-collect.log``：回放视频（生成时复制）及本地判分日志。
- ``transcript_<recipe_tag>.json``：在延迟判分前写入且不回填（``environment_success`` 保持 ``null``，最终成绩以 ``result.json`` 为准）。
- ``stateless/report.json``、``code_policy/`` 与 ``run.log``：规划与代码片段执行记录（见 :ref:`pyrua-run-records`）。
