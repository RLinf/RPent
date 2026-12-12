RoboPaint
=========

连接正在运行的 RoboPaint 仿真服务，让机械臂用笔临摹目标图。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型
      无。规划器用 Python 代码控制笔尖。
   .. grid-item-card:: 规划器
      ``stateless``\ （``codex`` 或 ``api`` 后端）。
   .. grid-item-card:: 任务
      书法（如 ``kaishu``）与绘画回合。
   .. grid-item-card:: 硬件
      Linux、``nono`` 沙箱、Vulkan RoboPaint 服务及可选 Molmo GPU。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 任务类型
     - 说明
   * - 书法与绘画
     - 通过 ``--env-endpoint`` 连接已运行的 ``eai-standard/2.x`` 或 ``rcb-limited/2.x`` 服务，临摹 ``--target-image`` 指定的参考 PNG（如 ``kaishu``）。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 项目
     - 说明
   * - 观测
     - 画布、全景、侧面与练习区四张 512 × 512 预览图及目标原图；``data.state()`` 与 ``data.read(ref)`` 提供位姿、原始彩色图、深度图和标定矩阵。
   * - 动作
     - ``robo.move_pose``、``robo.move_delta``、``robo.ground``\ （Molmo）和 ``robo.finish``\ （无夹爪工具）。
   * - 奖励与成功判定
     - 传入本地判分参数且正常结束时，收尾阶段评分并把 ``environment_success`` 写入 ``result.json``；仅调用 ``finish`` 不代表任务成功。
   * - 任务指令
     - 默认取自 ``/spec`` 的 ``task_text``，可用 ``--task-instruction`` 覆盖。

安装与资源准备
--------------

在 Linux 上使用 Python 3.10–3.12，按 :ref:`pyrua-sandbox` 安装 ``nono``，并将 ``EFE_ROOT`` 设为 `Embodied First Exam <https://github.com/mll-lab-nu/embodied-first-exam>`_ 源码根目录。

.. code-block:: bash

   ./rpent-install.sh install robot-robopaint --venv .venv-robopaint && source .venv-robopaint/bin/activate
   export PYTHONPATH="$EFE_ROOT/embodied_first_exam/standard${PYTHONPATH:+:$PYTHONPATH}"

运行一个任务
------------

.. code-block:: bash

   rpent --robot robopaint --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am --no-map \
     --ruainfer-url "$RUAINFER_URL" --async-observer --pointing-mode molmo --env-endpoint "$ROBOPAINT_URL" --target-image "$TARGET_IMAGE" \
     --robopaint-collect-script "$EFE_ROOT/embodied_first_exam/standard/rcb_limited.py" --robopaint-data-dir "$RCB_DATA"

判分需独立环境时传入 ``--robopaint-collect-python``，不判分则省略两个判分参数。关闭观察器时改用 ``--planner-url``、``--planner-model`` 和 ``--grounder-url``。使用 ``--pointing-mode none`` 时省略 ``--grounder-url``。默认上限 800 个代码块，暂不支持语义地图、探索模式与 Dashboard。

查看结果
--------

在 ``logs/<timestamp>_<task-name>/`` 中查看 ``result.json`` 的 ``valid`` 与 ``environment_success``\ （``null`` 表示无成绩）。``native-verdict.json`` 记录判分详情（如 ``live.iou``），``transcript_<recipe_tag>.json`` 在判分前保持 ``environment_success`` 为 ``null``，``stateless/report.json``、``code_policy/`` 与 ``run.log`` 保存规划记录。
