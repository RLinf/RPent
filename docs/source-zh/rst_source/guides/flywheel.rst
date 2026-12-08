.. _libero-data-flywheel:

采集轨迹与数据飞轮
========================

RPent 数据飞轮用于记录从任务规划到动作执行的轨迹，并将其转化为 VLA 训练数据或工具用例。

使用 ``api``、``claude_code`` 或 ``codex`` 规划器时，开启 ``--record-trajectory`` 可记录视觉语言模型（VLM）的请求、回复、工具调用及其结果。在支持动作采集的环境中，还会记录视觉语言动作模型（VLA）的子任务指令、实际执行的动作及对应的观测。

``rpent-flywheel`` 支持两类导出：一是将成功轨迹中的 VLA 样本导出为 LeRobot 数据集供 RLinf 微调，二是通过 ``rpent-flywheel tool-cases`` 导出工具失败用例与成功样本，交给 ``rpent-tool-eval`` 评测（见 :ref:`flywheel-tool-cases`）。

安装
----

以下示例使用 LIBERO-PRO。环境准备见 :doc:`../get_started/installation`，仿真资源下载见 :doc:`../get_started/quickstart`，API 认证配置见 :doc:`configure_planner`。``robot-libero`` 已包含 ``tool-flywheel``，按安装页安装的 LIBERO 环境自带导出器。

若只需在无仿真环境的机器上导出已有轨迹，可用 ``./rpent-install.sh install tool-flywheel --venv .venv-flywheel`` 创建仅含导出器的独立环境。

采集轨迹
--------

采集默认关闭。用 ``--planner claude_code`` 采集轨迹时，需要 ``claude-agent-sdk 0.2.154+`` 和 ``Claude Code 2.1.274+``。LIBERO、RoboCasa365、RoboTwin 和 RoboDojo 仅在评测模式下采集实际执行的动作及观测。

开启采集并指定运行目录：

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

- ``--record-trajectory``：开启上述轨迹采集。
- ``--output-dir /path/to/run``：指定本次运行的输出根目录，请将 ``/path/to/run`` 替换为实际保存路径。

上述评测示例的轨迹保存在 ``/path/to/run/trajectories/<task_id>/`` 下，附件存放在轨迹目录中的 ``artifacts/`` 子目录。

轨迹数据格式
------------

以下是轨迹的目录结构及相关文件的数据格式

.. code-block:: text

   /path/to/run/trajectories/<task_id>/
   ├── task.json
   ├── planners.jsonl
   ├── predictions.jsonl
   ├── actions.jsonl
   └── artifacts/

.. list-table:: ``task.json`` 记录一次任务运行的指令、配置和结果
   :header-rows: 1

   * - 字段
     - 含义
   * - ``task.task_id``
     - 本次运行的唯一编号，对应轨迹目录名 ``<task_id>``。
   * - ``task.instruction``
     - 本次运行的任务指令。
   * - ``task.config``
     - 本次运行的配置，具体内容保存在 ``task.config.data`` 中。
   * - ``task.result``
     - 任务运行的结果。 ``task.result.data.environment_success`` 表示任务是否成功。

.. list-table:: ``planners.jsonl`` 每行记录一次模型调用
   :header-rows: 1

   * - 字段
     - 含义
   * - ``planner_id``
     - 本次模型调用在轨迹内的唯一标识。
   * - ``backend``
     - 发起调用的规划器后端，取值为 ``api``、``claude_code`` 或 ``codex``。
   * - ``status``
     - 本次模型调用的状态，取值为 ``open``、``completed``、``failed`` 或 ``cancelled``。
   * - ``request``
     - 发给模型的请求，包含对话上下文和可用工具，具体结构取决于后端。
   * - ``response``
     - 本次调用的模型输出，可包含文本回复或工具调用请求。

.. list-table:: ``predictions.jsonl`` 每行记录一次 VLA 预测
   :header-rows: 1

   * - 字段
     - 含义
   * - ``prediction_id``
     - 本次预测在轨迹内的唯一标识。
   * - ``instruction``
     - VLA 在本次预测中使用的指令。
   * - ``action_ids``
     - 本次预测中实际执行的动作 ID，按执行顺序排列，对应 ``actions.jsonl`` 中的 ``action_id``。

.. list-table:: ``actions.jsonl`` 每行记录一步实际执行的环境动作
   :header-rows: 1

   * - 字段
     - 含义
   * - ``action_id``
     - 这一步动作在轨迹内的唯一标识。
   * - ``source``
     - 策略预测的动作记为 ``vla``，工具自行计算并执行的动作记为 ``tool_computed``，通过直接动作工具提交的控制量记为 ``direct``。
   * - ``action.format``
     - 机器人使用的动作格式。
   * - ``action.data``
     - 环境在这一步执行的控制指令。
   * - ``before_observation``
     - 执行动作前的环境观测。

导出训练数据
------------

将同一机器人的轨迹导出到新目录：

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

``--vla`` 表示仅导出 VLA 训练数据；不加该参数时也默认导出 VLA 数据。

导出程序默认逐张压缩并保存图像（``--image-writer-threads 0``）。要并行写入图像，可在上面的命令中指定线程数，例如 ``--image-writer-threads 4``。

``--input-root`` 可以指向包含 ``task.json`` 的单条轨迹目录，也可以指向包含多次运行的上级目录。不同机器人应分别导出；``--output-dir`` 必须不存在。

如果多次运行分别保存在下面的目录中，可以一起导出：

.. code-block:: text

   /path/to/
   ├── run_001/trajectories/<task_id_1>/
   └── run_002/trajectories/<task_id_2>/

将 ``--input-root`` 设为共同的上级目录，用 ``--pattern`` 选择以 ``run_`` 开头的运行目录：

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to \
     --pattern 'run_*' \
     --output-dir /path/to/lerobot/combined

程序会查找这些运行目录及其子目录中的轨迹，按下文规则筛选后，统一导出到 ``/path/to/lerobot/combined/train/``。请保留命令中 ``run_*`` 两侧的引号。

导出程序按以下规则筛选和组织训练数据：

- 成功判定：任务结果中的 ``environment_success`` 必须明确为 ``true``；失败、结果缺失或无法确认成功的任务均不导出。
- 动作来源：只保留实际执行、且能唯一关联到有效 VLA 预测记录的动作。预测记录必须包含非空指令，并与动作属于同一次工具调用。非 VLA 动作（如工具自行计算并执行的动作）和未执行的预测动作均不参与导出。
- 数据组织：每个连续片段保存为独立的 LeRobot episode，每个实际执行的动作对应一帧，包含执行前观测、动作和对应的 VLA 指令。

数据集保存在 ``--output-dir`` 指定目录下的 ``train/`` 子目录中，不会自动划分验证集。输出目录中的 ``report.json`` 记录导出数量和排除原因；没有符合条件的动作时，只生成报告。原始记录不会被修改。

使用 RLinf 训练
---------------

对于上述 LIBERO 示例，可使用导出的 LeRobot 数据集，在独立的 RLinf 环境中进行 Pi0.5 监督微调。RPent 负责采集和导出；模型训练、日志和权重保存由 RLinf 管理。

环境安装和训练配置请参考 `RLinf OpenPI 监督微调指南 <https://rlinf.readthedocs.io/zh-cn/latest/rst_source/examples/embodied/sft_openpi.html>`_。将 ``data.train_data_paths`` 设为导出目录下的 ``train/`` 子目录，其中包含 ``meta/info.json``。

先准备支持 LIBERO LeRobot 数据加载的 RLinf 环境，并将 Pi0.5 LIBERO SFT 配置保存为 ``/path/to/sft-config/libero_pi05_sft.yaml``，再运行：

.. code-block:: bash

   cd /path/to/RLinf
   unset PYTHONPATH
   export PYTHONPATH="$PWD"
   export EMBODIED_PATH="$PWD/examples/sft"

   .venv/bin/python examples/sft/train_vla_sft.py \
     --config-path /path/to/sft-config \
     --config-name libero_pi05_sft \
     data.train_data_paths=/path/to/lerobot/goal-task-00/train \
     actor.model.model_path=/path/to/pi05-checkpoint \
     runner.logger.log_path=/path/to/new-training-output

根据可用 GPU 设置配置中的资源分配和 batch size，并使用与所选模型和数据集相匹配的 checkpoint 及归一化设置。

SFT 实验结果
------------

LIBERO-PRO VLA 微调结果
~~~~~~~~~~~~~~~~~~~~~~~

使用 RPent 采集的成功轨迹，对 ``RLinf-Pi05-LIBERO-130-fullshot-SFT`` 进行微调，并在 RPent 中替换 VLA 模型进行对比评测。

评测使用 ``libero_goal_swap`` 的 task 0–9、seed 25–34，每组共 100 场。两组使用相同的 DeepSeek-V4.1-Flash-1017 规划器（reasoning effort 为 ``none``）并加载 Hugging Face 数据集 ``RLinf/RPent-memory`` 中的 ``libero/GPT_5.5_xhigh`` 任务记忆。

成功率如下：

.. list-table::
   :header-rows: 1

   * - 模型
     - 成功数 / 场次
     - 成功率
   * - 原模型
     - 70/100
     - 70%
   * - SFT 模型（step 300）
     - 73/100
     - 73%

本次评测中，SFT 后的模型多成功 3 场，成功率提高 3 个百分点。

RoboTwin VLA 微调结果
~~~~~~~~~~~~~~~~~~~~~

使用 RPent 采集的成功轨迹，对 ``LingBot-VLA-RoboTwin-EEF-ckpt1500`` 进行微调，并在 RPent 中替换 VLA 模型进行对比评测。

评测覆盖 RoboTwin ``demo_randomized`` 中与训练相同的 10 个任务，每任务 5 个固定测试场景，每组共 50 场。两组使用相同的 DeepSeek-V4.1-Flash-1017 规划器（reasoning effort 为 ``none``）并加载 Hugging Face 数据集 ``RLinf/RPent-memory`` 中的 ``robotwin/`` 任务记忆（GPT-5.5 生成，推理强度为 ``xhigh``）。

成功率如下：

.. list-table::
   :header-rows: 1

   * - 模型
     - 成功数 / 场次
     - 成功率
   * - 原模型
     - 24/50
     - 48%
   * - SFT 模型（step 500）
     - 36/50
     - 72%

本次评测中，SFT 后的模型多成功 12 场，任务成功率从 48% 提升至 72%，提高 24 个百分点。

.. _flywheel-tool-cases:

导出并评测工具用例
------------------

在仿真环境中直接复现并测试失败的 ``move_to`` 调用，无需重跑规划器或 VLA，支持 LIBERO、RoboCasa365、RoboTwin 和 RoboDojo。

``rpent-flywheel tool-cases`` 不依赖 LeRobot，无需安装 ``tool-flywheel``，在从源码创建的任意 RPent 虚拟环境中均可直接运行；``rpent-tool-eval`` 需要目标机器人的仿真环境及对应资源。

从一个或多个运行目录导出 ``move_to`` 失败用例，按需抽取成功样本：

.. code-block:: bash

   rpent-flywheel tool-cases move_to \
     --input-root /path/to/run \
     --robot libero \
     --good-sample 20 \
     --output /path/to/libero_move_to_cases.json

- ``--input-root``：轨迹目录或上级目录。可重复指定，也可配合 ``--pattern`` 过滤子目录。
- ``--robot``：只保留指定机器人的轨迹；输入目录包含多个机器人时必填。
- ``--good-sample``：从成功的 ``move_to`` 调用中随机抽取的样本数量，默认 ``0``。传入 ``--seed`` 可固定抽样结果。
- ``--output``：导出用例集的保存路径。

在仿真环境中评测导出的用例集：

.. code-block:: bash

   rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
     --output /path/to/libero_move_to_report.json

``rpent-tool-eval`` 从用例集读取工具名和机器人类型，自动启停本地仿真环境。每条用例执行前，先重放前置动作（最近一次环境重置到本次调用前的动作序列），还原状态后再调用 ``move_to``。

评测结束后会在终端输出汇总 JSON；指定 ``--output`` 时，还会将包含每条用例明细的完整报告写入目标文件。汇总结果包含成功率、失败分布、位置与姿态误差，以及前置动作复现偏差。以下为关键字段示例：

.. code-block:: json

   {
     "tool": "move_to",
     "robot": "libero",
     "total": 25,
     "succeeded": 21,
     "failed": 4,
     "success_rate": 0.84,
     "failure_breakdown": {
       "not_reached": 4
     },
     "metrics_summary": {
       "position_error_m": {
         "count": 25,
         "mean": 0.0112,
         "median": 0.0085,
         "p95": 0.0314,
         "max": 0.0421
       },
       "replay_before_error_m": {
         "count": 25,
         "mean": 0.0004,
         "median": 0.0002,
         "p95": 0.0011,
         "max": 0.0018
       }
     },
     "by_tag": {
       "bucket": {
         "bad_case": {"total": 5, "succeeded": 1, "success_rate": 0.2},
         "regression_pass": {"total": 20, "succeeded": 20, "success_rate": 1.0}
       }
     }
   }

.. dropdown:: 用例筛选规则与用例集内容

   ``rpent-flywheel tool-cases move_to`` 会把以下几类调用归为失败用例（``bad_case``）：未在误差范围内到达目标（``not_reached``）、运动规划失败（``plan_failed``）、目标姿态无效或退化（``degenerate_orientation``），以及调用异常。

   导出程序会跳过已取消或因轨迹结束而中止的调用，也会跳过 ``move_to`` 结果缺少 ``move_status`` 字段的历史轨迹。

   每条用例都会保存场景参数（如任务名和随机种子）与前置动作，用于还原 ``move_to`` 调用前的机械臂状态。

.. dropdown:: 运行参数与外部仿真服务

   运行 ``rpent-tool-eval`` 时，可同时传入评测参数和目标机器人的环境参数。例如，用 ``--no-progress`` 关闭进度条，用 ``--env-cuda-device`` 指定仿真环境使用的 GPU：

   .. code-block:: bash

      rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
        --env-cuda-device 0 \
        --no-progress \
        --output /path/to/libero_move_to_report.json

   ``rpent-tool-eval`` 默认按需自动启停本地仿真环境。如果用例集包含多条轨迹，每切换一条轨迹都需要重启环境；RoboCasa365 为保证确定性，每条用例都需要重启环境。这两种情况无法复用固定的外部仿真服务，均不支持传入 ``--env-endpoint``；只有用例集中的所有用例都来自同一条轨迹、且不是 RoboCasa365 时，才支持传入 ``--env-endpoint`` 复用外部服务。
