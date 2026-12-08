.. _libero-data-flywheel:

采集轨迹与数据飞轮
========================

RPent 数据飞轮用于记录从任务规划到动作执行的轨迹，并将其转化为 VLA/VLM 训练数据与工具用例。

使用 ``api``、``claude_code`` 或 ``codex`` 规划器时，开启 ``--record-trajectory`` 可记录视觉语言模型（VLM）的请求、回复、工具调用及其结果。在支持动作采集的环境中，还会记录视觉语言动作模型（VLA）的子任务指令、实际执行的动作及对应的观测。

``rpent-flywheel`` 支持两种训练数据导出模式（``--vla`` 与 ``--vlm``）以及 ``tool-cases`` 子命令：

- ``--vla``\ （默认）：从确认成功的轨迹中导出 VLA 动作片段，保存为 LeRobot 数据集供 RLinf 监督微调（SFT）。
- ``--vlm``：将 ``api`` 规划器（Pydantic AI）记录的模型调用导出为 ``samples.jsonl`` 与去重后的 ``images/`` 目录，用于 VLM 训练。该功能暂不支持 ``claude_code`` 和 ``codex``。
- ``rpent-flywheel tool-cases`` 子命令：导出工具失败用例与成功样本，交给 ``rpent-tool-eval`` 在仿真环境中回放评测（见 :ref:`flywheel-tool-cases`）。

在对照评测中，使用导出数据微调后的任务成功率提升如下（完整配置与结果见 :ref:`flywheel-sft-results`）：

- **VLA 微调**：固定 DeepSeek-V4.1-Flash-1017 规划器，微调 Pi0.5 后在 LIBERO-PRO 中的成功率从 70% 升至 73%，微调 LingBot-VLA 后在 RoboTwin 中的成功率从 48% 升至 72%。
- **VLM 微调**：固定原版 LingBot-VLA，微调 Qwen3.8-27B 规划器后在 RoboTwin 中的成功率从 16% 升至 30%。

.. _flywheel-installation:

安装
----

各类导出的环境要求如下：

- ``--vla``：依赖 LeRobot，需在包含 ``tool-flywheel`` 的环境中运行（如 ``robot-libero``，或下方独立安装的导出环境）。
- ``--vlm`` 与 ``rpent-flywheel tool-cases``：仅依赖 RPent 核心包，在任意从源码安装的 RPent 环境中都可直接运行。

下文以 LIBERO-PRO 为例演示采集与导出流程。按 :doc:`../get_started/installation` 安装好 ``robot-libero`` 后即可同时运行采集与各类导出；仿真资源下载见 :doc:`../get_started/quickstart`，API 认证配置见 :doc:`configure_planner`。

若只需在无仿真环境的机器上导出已有轨迹，可创建独立的 ``tool-flywheel`` 环境：

.. code-block:: bash

   ./rpent-install.sh install tool-flywheel --venv .venv-flywheel
   source .venv-flywheel/bin/activate

采集轨迹
--------

轨迹采集默认关闭，使用时传入 ``--record-trajectory``。各类导出的采集要求如下：

- **VLA 训练数据**：LIBERO、RoboCasa365、RoboTwin 和 RoboDojo 仅在默认的评测模式下（不传 ``--explore``）采集实际执行的动作及观测。
- **VLM 训练数据**：需使用 ``--planner api`` 采集轨迹。
- **工具用例**：需在评测模式下采集，才能记录实际执行的动作用于前置动作重放。

开启采集并指定运行目录：

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

- ``--record-trajectory``：开启上述轨迹采集。
- ``--output-dir /path/to/run``：指定本次运行的输出根目录，请将 ``/path/to/run`` 替换为实际保存路径。

上述评测示例的轨迹保存在 ``/path/to/run/trajectories/<task_id>/`` 下，附件存放在轨迹目录中的 ``artifacts/`` 子目录。目录内各文件的字段格式见 :ref:`trajectory-data-format`。

.. note::

   使用 ``--planner claude_code`` 采集轨迹时，需要 ``claude-agent-sdk 0.2.154+`` 和 ``Claude Code 2.1.274+``。

导出训练数据
------------

导出训练数据时，``rpent-flywheel`` 支持 ``--vla`` 和 ``--vlm`` 两种互斥模式，共用以下输入输出约定：

- ``--input-root`` 可指向包含 ``task.json`` 的单条轨迹目录、单次运行目录（如 ``/path/to/run``），或存放多次运行的上级目录。多目录汇总时，用 ``--pattern`` 筛选匹配的运行目录（通配符需加引号，例如 ``--pattern 'run_*'``）：

  .. code-block:: text

     /path/to/
     ├── run_001/trajectories/<task_id_1>/
     └── run_002/trajectories/<task_id_2>/

- ``--output-dir`` 必须尚未创建。导出过程不会修改原始记录。
- 两种模式都不会自动划分验证集，且都会在 ``--output-dir`` 下生成 ``report.json``，记录导出数量和排除原因。

导出 VLA 训练数据
~~~~~~~~~~~~~~~~~

将同一机器人的轨迹导出到输出目录：

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

不同机器人应分别导出。默认逐张压缩并保存图像（``--image-writer-threads 0``）；要并行写入图像，可指定线程数，例如 ``--image-writer-threads 4``。

合并导出名称以 ``run_`` 开头的多个运行目录：

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to \
     --pattern 'run_*' \
     --output-dir /path/to/lerobot/combined

命令会递归查找匹配目录中的轨迹，统一导出到 ``/path/to/lerobot/combined/train/``。

导出 VLA 数据时按以下规则筛选和组织：

- 成功判定：任务结果中的 ``environment_success`` 必须明确为 ``true``；失败、结果缺失或无法确认成功的轨迹均不导出。
- 动作来源：只保留实际执行、且能唯一关联到有效 VLA 预测记录的动作。预测记录必须包含非空指令，并与动作属于同一次工具调用。非 VLA 动作（如工具自行计算并执行的动作）和未执行的预测动作均不参与导出。
- 数据组织：每个连续片段保存为独立的 LeRobot episode，每个实际执行的动作对应一帧，包含执行前观测、动作和对应的 VLA 指令。

数据集写入 ``<output_dir>/train/``；没有符合条件的动作时，仅生成 ``report.json``。

导出 VLM 训练数据
~~~~~~~~~~~~~~~~~

将轨迹导出为 ``samples.jsonl`` 与去重图像：

.. code-block:: bash

   rpent-flywheel \
     --vlm \
     --input-root /path/to/run \
     --output-dir /path/to/vlm/goal-task-00

导出 VLM 样本时按以下规则筛选和整理：

- 轨迹筛选：默认要求任务结果中的 ``environment_success`` 明确为 ``true``；传入 ``--include-unsuccessful`` 后，失败或缺少环境成功判定的轨迹也会纳入导出。
- 有效性：仅保留已完成的 ``api`` 规划器调用。每条调用的请求与回复必须完整，且正常结束（未因长度截断、内容过滤或报错中止）。工具参数须为合法 JSON 对象，回复中至少包含可见文本或工具调用之一。
- 样本组织与思考过程过滤：每条样本对应一次模型调用，输入为发给模型的对话历史和可用工具定义，监督目标为单条助手回复。导出器会移除思考过程（thinking），使对话历史和监督目标都只保留可见文本与工具调用。
- 图像去重：引用到的不同图像按内容哈希各复制一份到 ``images/``，并将 ``samples.jsonl`` 中的图像路径改写为相对路径，使输出目录可独立迁移。若引用的图像文件缺失，导出器会排除这条调用。

输出目录结构如下：

.. code-block:: text

   /path/to/vlm/goal-task-00/
   ├── samples.jsonl
   ├── images/
   └── report.json

``--vlm`` 支持合并多个机器人的轨迹一起导出；即使没有符合条件的调用，仍会创建空的 ``samples.jsonl`` 和 ``images/`` 目录。

.. dropdown:: ``samples.jsonl`` 主要字段

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``episode_id``
        - 所属轨迹的任务编号（``task.task_id``）。
      * - ``turn_id``
        - 本次模型调用在轨迹内的唯一标识（``planner_id``）。
      * - ``messages``
        - 发给模型的对话历史，按顺序排列 ``system``、``user``、``assistant`` 和 ``tool`` 消息，内含文本、``images/`` 下的图像引用以及历史工具调用。
      * - ``tools``
        - 本次调用提供给模型的工具定义列表。
      * - ``target``
        - 用于监督训练的单条 ``assistant`` 回复，包含可见文本或工具调用。
      * - ``metadata``
        - 本次调用的来源元信息，包含 ``backend``\ （``api``）和 ``model``。

   单条样本示例（``samples.jsonl`` 中每条记录占一行）：

   .. code-block:: json

      {
        "episode_id": "3f8c2a1b4e5d4a6b9c0d1e2f3a4b5c6d",
        "turn_id": "P1",
        "messages": [
          {"role": "system", "content": [{"type": "text", "text": "You control a robot arm."}], "tool_calls": [], "tool_call_id": null},
          {
            "role": "user",
            "content": [
              {"type": "text", "text": "Put the bowl on the plate."},
              {"type": "image", "path": "images/<sha256>.png", "media_type": "image/png"}
            ],
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "tools": [
          {
            "name": "pi0_pick",
            "description": "Execute a VLA subtask instruction.",
            "input_schema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
          }
        ],
        "target": {
          "role": "assistant",
          "content": [{"type": "text", "text": "Picking up the bowl."}],
          "tool_calls": [{"id": "call_1", "name": "pi0_pick", "arguments": {"prompt": "pick up the bowl"}}],
          "tool_call_id": null
        },
        "metadata": {"backend": "api", "model": {"provider": "anthropic", "name": "claude-opus-4-8"}}
      }

.. dropdown:: ``report.json`` 汇总字段与排除原因（``--vlm``）

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``include_unsuccessful``
        - 本次导出是否开启了 ``--include-unsuccessful``。
      * - ``episode_count``
        - 从 ``--input-root`` 读取到的轨迹总数。
      * - ``selected_episode_count``
        - 通过成功筛选的轨迹数（开启 ``--include-unsuccessful`` 时等于 ``episode_count``）。
      * - ``exported_episode_count``
        - 至少导出一条样本的轨迹数。
      * - ``turn_count``
        - 所有轨迹中读取到的模型调用总数。
      * - ``sample_count``
        - 写入 ``samples.jsonl`` 的训练样本数。
      * - ``image_count``
        - 去重后复制到 ``images/`` 的图像文件数。
      * - ``skipped_backend_counts``
        - 选中轨迹中跳过的非 ``api`` 后端调用数，按后端名称分别统计。
      * - ``excluded_episode_counts``
        - 未选中轨迹的计数（键为 ``no_confirmed_environment_success``）。
      * - ``excluded_turn_counts``
        - 按下方 6 种 ``reason`` 汇总的排除调用数。
      * - ``excluded``
        - 逐条排除明细，包含 ``episode_id``、``turn_id``、``reason`` 以及可选排查字段（``backend``、``detail`` 或 ``paths``）。

   排除原因（``reason``）取值：

   .. list-table::
      :header-rows: 1

      * - 原因
        - 含义
      * - ``no_confirmed_environment_success``
        - 轨迹未确认 ``environment_success: true``。未传 ``--include-unsuccessful`` 时，未选中轨迹中的每条调用都会记为此原因。
      * - ``unsupported_backend``
        - 调用来自非 ``api`` 规划器后端。
      * - ``incomplete_response``
        - 调用未正常完成（状态不是 ``completed``、请求或回复不完整、结束原因异常，或回复不含可见文本和工具调用）。
      * - ``invalid_tool_arguments``
        - 工具调用参数不是合法 JSON 对象。
      * - ``missing_images``
        - 引用的一个或多个图像附件文件缺失。
      * - ``invalid_turn``
        - 调用记录结构或内容格式不受支持或损坏。

导出的 ``samples.jsonl`` 和 ``images/`` 可直接用于 RLinf 的 VLM SFT 流程。

.. _train-with-rlinf:

使用 RLinf 训练 VLA
-------------------

上述 LIBERO 示例中，可使用 ``--vla`` 导出的 LeRobot 数据集，在独立的 RLinf 环境中监督微调 Pi0.5。RPent 负责采集和导出；模型训练、日志和权重保存由 RLinf 管理。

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

.. _flywheel-sft-results:

SFT 实验结果
------------

LIBERO-PRO VLA 微调结果
~~~~~~~~~~~~~~~~~~~~~~~

使用 RPent 采集的成功轨迹，微调 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``，并在 RPent 中替换 VLA 模型与原模型对比评测。

评测使用 ``libero_goal_swap`` 的 task 0–9、seed 25–34，每组共 100 场。两组使用相同的 DeepSeek-V4.1-Flash-1017 规划器（推理强度设为 ``none``），并加载 Hugging Face 数据集 ``RLinf/RPent-memory`` 中的 ``libero/GPT_5.5_xhigh`` 任务记忆。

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

RoboTwin VLA 微调结果
~~~~~~~~~~~~~~~~~~~~~

使用 RPent 采集的成功轨迹，微调 ``LingBot-VLA-RoboTwin-EEF-ckpt1500``，并在 RPent 中替换 VLA 模型与原模型对比评测。

评测覆盖 RoboTwin ``demo_randomized`` 中与训练相同的 10 个任务，每任务 5 个 seed（每个 seed 对应一个固定场景），每组共 50 场。两组使用相同的 DeepSeek-V4.1-Flash-1017 规划器（推理强度设为 ``none``），并加载 Hugging Face 数据集 ``RLinf/RPent-memory`` 中的 ``robotwin/`` 任务记忆（GPT-5.5 生成，推理强度为 ``xhigh``）。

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

RoboTwin VLM 微调结果
~~~~~~~~~~~~~~~~~~~~~

使用 RPent 采集的成功轨迹，经 ``rpent-flywheel --vlm`` 导出后微调 ``Qwen3.8-27B``，并在 RPent 中替换 VLM 规划器与原模型对比评测。

评测覆盖 RoboTwin ``demo_randomized`` 中与训练相同的 10 个任务，每任务 5 个 seed（每个 seed 对应一个固定场景），每组共 50 场；其中 10 个任务与 seed 组合与训练轨迹重合，其余 40 个未出现在训练轨迹中。两组均使用 ``LingBot-VLA-RoboTwin-EEF-ckpt1500`` 作为 VLA 模型，规划器推理强度设为 ``medium``，并加载 Hugging Face 数据集 ``RLinf/RPent-memory`` 中的 ``robotwin/`` 任务记忆。

成功率如下：

.. list-table::
   :header-rows: 1

   * - 评测范围
     - 原模型
     - SFT 模型（step 48）
   * - 全部 50 个任务与 seed 组合
     - 8/50（16%）
     - 15/50（30%）
   * - 与训练轨迹重合（10 个）
     - 5/10（50%）
     - 8/10（80%）
   * - 未出现在训练轨迹中（40 个）
     - 3/40（7.5%）
     - 7/40（17.5%）

.. _flywheel-tool-cases:

导出并评测工具用例
------------------

任务中 ``move_to`` 执行失败时，可从 ``--record-trajectory`` 记录的轨迹导出失败用例，在 LIBERO、RoboCasa365、RoboTwin 或 RoboDojo 仿真环境中直接回放评测，无需重跑规划器或 VLA。

导出只需源码安装的 RPent 核心环境（见 :ref:`flywheel-installation`）；后续运行 ``rpent-tool-eval`` 回放评测时，需先按 :doc:`../simulators/index` 准备好目标机器人的仿真环境和资源。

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

评测结束后会在终端输出汇总 JSON；指定 ``--output`` 时，还会将包含每条用例明细的完整报告写入目标文件。汇总结果包含工具到达成功率、失败分布、位置与姿态误差，以及前置动作重放偏差。以下为示意输出（数值仅作说明）：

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

- ``succeeded`` 与 ``success_rate``：按目标机器人 ``move_to`` 的位置与姿态误差容限判定的工具级到达数量与成功率（区别于完整任务是否成功）。修改 ``move_to`` 后，原先导出的 ``bad_case`` 用例回放时也可能通过（例如上例 ``bad_case`` 中的 ``"succeeded": 1``）。
- ``replay_before_error_m``：前置动作重放偏差（单位为米，预期接近 0）。
- ``regression_pass``：由 ``--good-sample`` 抽取的成功样本结果（用于回归检查），与 ``bad_case`` 分别统计。

.. dropdown:: 用例筛选规则与用例集内容

   ``rpent-flywheel tool-cases move_to`` 会把以下几类调用归为失败用例（``bad_case``）：未在误差范围内到达目标（``not_reached``）、运动规划失败（``plan_failed``）、偏航控制时末端姿态处于奇异状态（``degenerate_orientation``），以及调用异常。

   导出器会跳过已取消或因轨迹结束而中止的调用，也会跳过历史轨迹中缺少 ``move_status`` 字段的 ``move_to`` 调用。

   每条用例都会保存场景参数（如任务名和随机种子）与前置动作，用于还原 ``move_to`` 调用前的机械臂状态。

.. dropdown:: 运行参数与外部仿真服务

   运行 ``rpent-tool-eval`` 时，可同时传入评测参数和目标机器人的环境参数。例如，用 ``--no-progress`` 关闭进度条，用 ``--env-cuda-device`` 指定仿真环境使用的 GPU：

   .. code-block:: bash

      rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
        --env-cuda-device 0 \
        --no-progress \
        --output /path/to/libero_move_to_report.json

   只有所有用例都来自同一条轨迹且目标不是 RoboCasa365 时，才支持传入 ``--env-endpoint`` 复用外部服务；其他情况（包括跨多条轨迹的用例集，以及每条用例前都需重启仿真环境以保证确定性的 RoboCasa365）均由 ``rpent-tool-eval`` 自动启停本地仿真环境。

.. _trajectory-data-format:

轨迹数据格式
------------

每条采集到的轨迹目录结构如下：

.. code-block:: text

   /path/to/run/trajectories/<task_id>/
   ├── task.json
   ├── planners.jsonl
   ├── predictions.jsonl
   ├── actions.jsonl
   └── artifacts/

.. dropdown:: ``task.json``：一次任务运行的指令、配置和结果

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``task.task_id``
        - 本次运行的唯一编号，对应轨迹目录名 ``<task_id>``。
      * - ``task.instruction``
        - 本次运行的任务指令。
      * - ``task.config``
        - 本次运行的配置，保存在 ``task.config.data`` 中，包含运行参数、系统提示词和已注册的工具定义。
      * - ``task.result``
        - 任务运行的结果。``task.result.data.environment_success`` 表示任务是否成功。

.. dropdown:: ``planners.jsonl``：每行记录一次模型调用

   .. list-table::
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

.. dropdown:: ``predictions.jsonl``：每行记录一次 VLA 预测

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``prediction_id``
        - 本次预测在轨迹内的唯一标识。
      * - ``instruction``
        - VLA 在本次预测中使用的指令。
      * - ``action_ids``
        - 本次预测中实际执行的动作 ID，按执行顺序排列，对应 ``actions.jsonl`` 中的 ``action_id``。

.. dropdown:: ``actions.jsonl``：每行记录一步实际执行的环境动作

   .. list-table::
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
