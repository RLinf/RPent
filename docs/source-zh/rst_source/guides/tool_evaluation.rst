工具评测
========

RPent 可以从轨迹中导出工具调用作为评测用例。修改工具后，无需重新运行规划器，就能用同一组用例检查原先失败的调用能否通过、原先成功的调用是否仍能通过。

支持的工具
----------

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - 工具
     - 评测目标
     - 支持的环境
   * - ``move_to``
     - 检查工具是否报告末端执行器已到达目标
     - LIBERO、RoboCasa365、RoboTwin、RoboDojo

只安装核心 wheel 即可用 ``rpent tool-eval --help`` 查看可评测的工具，用 ``rpent tool-cases move_to --help`` 查看导出参数。

导出或回放用例前，请按 :doc:`安装指南 <../get_started/installation>` 从 RPent 源码仓库创建对应的机器人环境。其他机器人如何接入工具评测，见 :ref:`add-robot-tool-evaluation`。

运行下文的 LIBERO 示例前，先用 ``source .rpent/venvs/robot-libero/bin/activate`` 激活默认环境，也可在 ``rpent tool-cases`` 或 ``rpent tool-eval`` 后紧跟 ``--venv <目录>`` 指定环境。

导出用例
--------

以 LIBERO 的 ``move_to`` 为例，在评测模式下 :doc:`录制轨迹 <flywheel>`。运行任务时加上 ``--record-trajectory --output-dir outputs/``，确保轨迹中有 ``move_to`` 调用。

用 ``rpent tool-cases`` 从 ``outputs/`` 下的 LIBERO 轨迹中离线导出失败用例，保存到 ``cases.json``。若有成功调用，下面的命令还会抽取一条做回归测试。

.. code-block:: bash

   rpent tool-cases move_to --robot libero --input outputs/ \
       --good-sample 1 --output cases.json

运行评测
--------

先按 :doc:`LIBERO <../simulators/libero>` 指南配置仿真器和场景资源。``rpent tool-eval`` 读取 ``cases.json`` 中的用例，评测 ``move_to``，并将结果写入 ``report.json``。

.. code-block:: bash

   rpent tool-eval move_to --cases cases.json --output report.json

评测每条用例时，RPent 先重置环境，按实际执行顺序回放动作，恢复到原调用前的状态。随后，RPent 构造机器人的工具包，用原参数调用其中注册的 ``move_to``。

回放从最近一次已完成的环境重置之后开始。若此前没有重置，就从轨迹开头开始。回放在原调用的第一个动作前停止。若原调用没有产生动作，RPent 根据工具调用的时间戳确定回放终点。无法确定应回放哪些动作时，导出器会跳过该用例。

解读报告
--------

``report.json`` 记录每条用例的评测结果。``move_to`` 调用正常完成、返回 ``reached=True`` 且运动状态为 ``reached``，用例才算通过。整项任务的成败由环境另行判定。

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 字段
     - 含义
   * - ``tool_name``、``metadata.robot``
     - 本次评测的工具和机器人。
   * - ``total``、``succeeded``、``failed``
     - 用例总数、通过数和失败数。
   * - ``success_rate``
     - 通过用例占全部用例的比例。
   * - ``failure_breakdown``
     - 按失败原因统计的用例数。
   * - ``by_tag.bucket``
     - 按组统计本次评测的用例数、通过数和通过率。``bad_case`` 是原先失败的调用，``regression_pass`` 是从原先成功的调用中抽取的样本。
   * - ``metrics_summary``
     - 每项数值指标的样本数、平均值、中位数、第 95 百分位数和最大值。
   * - ``cases[].success``
     - 单条用例是否通过。
   * - ``cases[].failure_reason``
     - 单条用例的失败原因。通过时为 ``null``。
   * - ``cases[].metrics``
     - 单条用例的指标，具体字段取决于工具。

若用例记录的 ``action_contract`` 与当前工具声明的动作契约不一致，RPent 会跳过本次 ``move_to`` 调用，并将失败原因记为 ``action_contract_mismatch``。若用例报错 ``exception:ToolValidationError``，可在 ``cases[].details.errors`` 中查看出错参数的路径（``loc``）和错误信息（``msg``）。

排查 ``move_to`` 失败用例时，若有位置数据，先看 ``cases[].metrics`` 中的 ``replay_before_error_m``，检查调用前的末端位置与原记录相差多少米。再看 ``position_error_m``，了解调用结束后末端距目标还有多少米。

若评测因环境重置失败等服务故障中止，命令会以退出码 ``1`` 结束。指定 ``--output report.json`` 时，RPent 会保留已有的 ``report.json``，仅在至少完成一条用例时写入 ``report.partial.json``。

在 ``report.partial.json`` 中，``planned_total`` 是计划评测的用例总数，``report.total`` 是已完成的用例数。``report`` 只统计已完成的用例。``aborted_case_id`` 和 ``error`` 分别记录中止时的用例 ID 和中止原因。

用例筛选规则
------------

每个用例文件只对应一种机器人。若输入目录下有多种机器人的轨迹，用 ``--robot`` 分别导出。导出时会跳过所有用 ``--explore`` 录制的轨迹。导出 RoboDojo 用例时，还会跳过用 ``--random`` 录制的轨迹。

- 评测 ``move_to`` 时，默认只导出归为 ``not_reached``、``plan_failed``、``degenerate_orientation`` 或 ``call_failed`` 的失败调用。
- ``--good-sample`` 指定抽取多少条成功调用，默认为 ``0``。对同一批轨迹使用相同的 ``--seed`` 值（默认 ``0``）可以复现抽样结果。
- 导出时会跳过已取消、未执行或未完成的调用，以及运动状态为 ``episode_ended`` 的调用。
- 若无法确认环境是否执行了某个动作，导出器会跳过后续调用，直到环境完成下一次重置。只要能恢复到这次调用前的状态，该调用本身仍可导出。用例文件 ``cases.json`` 中的 ``summary.ignored_breakdown.unconfirmed_execution`` 记录因此跳过的调用数。
- 在 LIBERO、RoboTwin 和 RoboDojo 中，如果某个动作结束了回合，回放就无法继续。导出时会跳过此后的调用，直到环境完成下一次重置。RoboCasa365 允许在任务成功后继续执行动作，因此后续调用仍可导出。
