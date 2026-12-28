.. _libero-data-flywheel:

采集轨迹与数据飞轮
========================

RPent 数据飞轮用于记录从任务规划到动作执行的轨迹，并从成功轨迹中生成训练数据。

使用 ``api``、``claude_code`` 或 ``codex`` 规划器时，开启 ``--record-trajectory`` 可记录视觉语言模型（VLM）的请求、回复、工具调用及其结果。在支持动作采集的环境中，还会记录视觉语言动作模型（VLA）的子任务指令、实际执行的动作及对应的观测。

``rpent flywheel`` 支持导出 VLA 或 VLM 训练数据：

- ``--vla``\ （默认）：从确认成功的轨迹中导出 VLA 动作片段，保存为 LeRobot 数据集供 RLinf 监督微调（SFT）。
- ``--vlm``：将记录的规划器轮次导出为 VLM 训练样本，保存到 ``samples.jsonl``，图像去重后保存在 ``images/`` 目录中。支持 ``api``\ （Pydantic AI）；``codex`` 仅支持以 :doc:`code_as_policy` 和默认上下文策略（``--policy-mode code --context-strategy default``）采集的轨迹，不支持 ``--context-strategy reconstructed_history``。不支持 ``claude_code``。

在对照评测中，使用导出数据微调后的任务成功率提升如下（完整配置与结果见 :ref:`flywheel-sft-results`）：

- **VLA 微调**：固定 DeepSeek-V4.1-Flash-1017 规划器，微调 Pi0.5 后在 LIBERO-PRO 中的成功率从 70% 升至 73%，微调 LingBot-VLA 后在 RoboTwin 中的成功率从 48% 升至 72%。
- **VLM 微调**：固定原版 LingBot-VLA，微调 Qwen3.8-27B 规划器后在 RoboTwin 中的成功率从 16% 升至 30%。

安装
----

两种导出模式的环境要求如下：

- ``--vla``：依赖 LeRobot，需在已安装 flywheel 工具的环境中运行（如用 ``--robot libero`` 或下方 ``--tool flywheel`` 创建的环境）。
- ``--vlm``：仅依赖 RPent 核心包，在任意从源码安装的 RPent 环境中都可直接运行。

下文以 LIBERO-PRO 为例演示采集与导出流程。按 :doc:`../get_started/installation` 用 ``--robot libero`` 安装环境后，即可同时运行采集与两种导出；仿真资源下载见 :doc:`../get_started/quickstart`，规划器的安装与认证配置见 :doc:`configure_planner`。

若只需在无仿真环境的机器上导出已有轨迹，先在 RPent 仓库根目录执行 ``uv tool install ./cli`` 安装 ``rpent`` 启动器（如已安装可跳过，详见 :doc:`../get_started/installation`），再用 ``--tool flywheel`` 创建独立的导出环境：

.. code-block:: bash

   rpent install --tool flywheel --venv .venv-flywheel
   source .venv-flywheel/bin/activate

采集轨迹
--------

轨迹采集默认关闭，使用时传入 ``--record-trajectory``。不同训练数据的采集要求如下：

- **VLA 训练数据**：LIBERO、RoboCasa365、RoboTwin 和 RoboDojo 仅在默认的评测模式下（不传 ``--explore``）采集实际执行的动作及观测。
- **VLM 训练数据**：可用 ``--planner api`` 或 ``--planner codex --policy-mode code``\ （保持默认的 ``--context-strategy default``）采集。

开启采集并指定运行目录（``api`` 规划器）：

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

下面的 Codex 示例采用 :doc:`code_as_policy`\ （执行限制见 :ref:`code-as-policy-sandbox`\ ）：

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner codex --policy-mode code \
     --record-trajectory \
     --output-dir /path/to/run-codex

- ``--record-trajectory``：开启上述轨迹采集。
- ``--output-dir``：每次运行选择一个新的输出目录，并将示例路径替换为实际保存路径。

上述任一命令的轨迹都会保存在 ``<output_dir>/trajectories/<task_id>/`` 下，附件存放在轨迹目录中的 ``artifacts/`` 子目录。目录内各文件的字段格式见 :ref:`trajectory-data-format`。

.. note::

   使用 ``--planner claude_code`` 采集轨迹时，需要 ``claude-agent-sdk 0.2.154+`` 和 ``Claude Code 2.1.274+``。

导出训练数据
------------

``rpent flywheel`` 支持 ``--vla`` 和 ``--vlm`` 两种互斥模式，共用以下输入输出约定：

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

   rpent flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

不同机器人应分别导出。默认逐张压缩并保存图像（``--image-writer-threads 0``）；要并行写入图像，可指定线程数，例如 ``--image-writer-threads 4``。

合并导出名称以 ``run_`` 开头的多个运行目录：

.. code-block:: bash

   rpent flywheel \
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

   rpent flywheel \
     --vlm \
     --input-root /path/to/run \
     --output-dir /path/to/vlm/goal-task-00

导出 VLM 样本时按以下规则筛选和整理：

- **轨迹筛选**：默认要求任务结果中的 ``environment_success`` 明确为 ``true``。传入 ``--include-unsuccessful`` 后，失败或缺少环境成功判定的轨迹也会纳入导出。
- **样本组织**：每个符合导出条件的规划器轮次生成一条训练样本。输入包括对话历史和工具定义，监督目标是本轮助手回复。Codex 样本根据记录的任务提示词、RPent 工具调用及返回结果重建对话历史。导出器移除本轮及此前助手回复中的思考过程（thinking），保留可见文本和工具调用。Code as Policy 模式下，监督目标保留完整的 ``python`` 工具调用，其 ``code`` 参数保存提交的 Python 代码，包括代码中的多次 ``robo.*`` 调用。
- **轮次筛选**：``api`` 轮次须正常完成，请求和回复完整，工具参数为有效的 JSON 对象，且回复包含可见文本或工具调用。被截断、被内容过滤或出错的回复会被排除。``codex`` 轨迹须以 Code as Policy 模式采集，仅保留调用了 RPent 工具且对话历史完整的轮次。未调用 RPent 工具的轮次（如仅查询可用工具或等待执行结果）会被排除，并计入 ``internal_turn``。
- **图像去重**：导出器按内容哈希去重，每张图像只复制一份到 ``images/``，并将 ``samples.jsonl`` 中的图像路径改写为相对路径，使输出目录可独立迁移。若引用的图像文件缺失，导出器会排除对应轮次。

输出目录结构如下：

.. code-block:: text

   /path/to/vlm/goal-task-00/
   ├── samples.jsonl
   ├── images/
   └── report.json

``--vlm`` 支持合并多个机器人的轨迹一起导出。即使没有符合条件的轮次，仍会创建空的 ``samples.jsonl`` 和 ``images/`` 目录。

导出的 ``samples.jsonl`` 和 ``images/`` 可直接用于 RLinf 的 VLM SFT 流程。

.. dropdown:: 可选：压缩 Codex 对话历史

   使用 Codex 轨迹训练 VLM 时，如果多轮历史使样本过长，可以在导出时设置 ``--context-window``，缩短样本的输入历史。此选项默认关闭，仅适用于 Codex 的 Code as Policy 轨迹；``api`` 样本沿用采集时记录的上下文。

   使用 ``--context-window`` 指定上下文窗口大小，单位为 token，取值须为正整数。以下示例将窗口设为 65536 个 token：

   .. code-block:: bash

      rpent flywheel \
        --vlm \
        --context-window 65536 \
        --input-root /path/to/run-codex \
        --output-dir /path/to/vlm/goal-task-00-64k

   导出器根据对话历史和工具定义估算输入的 token 数，不计入作为监督目标的本轮助手回复。估算值超过窗口的 80% 时，导出器按以下顺序压缩对话历史：

   1. 将最近 6 轮历史之前的工具结果替换为 ``[tool result cleared]``。
   2. 若仍超过阈值，从旧到新替换这 6 轮中的工具结果，保留当前监督目标之前最近一轮历史的完整内容。
   3. 若仍超过阈值，从最早的历史轮次开始整轮删除，至少保留最近一轮历史。

   Code as Policy 模式下，每个代码单元独立执行，局部变量与函数不会跨单元保留，后续代码单元需依赖 ``memo`` 与对话历史中的前序轮次；因此第 3 步可能删掉后续代码参考的早期上下文。``samples.jsonl`` 中 ``metadata.dropped_turns`` 为 ``true`` 表示压缩时删除过整轮历史。

   系统提示词和任务指令始终保留。即使压缩后估算的输入长度仍超过窗口，样本也会导出。训练前，请用目标模型的分词器和图像处理器检查完整样本的长度。

   压缩统计见下方的 ``report.json`` 说明。

.. dropdown:: ``samples.jsonl`` 主要字段

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``episode_id``
        - 所属轨迹的任务编号（``task.task_id``）。
      * - ``turn_id``
        - 该轮次在轨迹内的唯一标识（``planner_id``）。
      * - ``messages``
        - 按对话顺序保存的消息，角色包括 ``system``、``user``、``assistant`` 和 ``tool``。消息可包含文本、``images/`` 下的图像引用或此前的工具调用。
      * - ``tools``
        - 训练样本输入中的工具定义列表。
      * - ``target``
        - 用于监督训练的单条 ``assistant`` 回复，包含可见文本或工具调用。
      * - ``metadata``
        - 本轮的来源信息，包含 ``backend``\ （``api`` 或 ``codex``）和 ``model``。``codex`` 样本还包含布尔字段 ``dropped_turns``，表示压缩过程中是否丢弃过完整的历史轮次。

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
      * - ``context_window``
        - 由 ``--context-window`` 指定的上下文窗口大小，单位为 token，取值须为正整数。仅用于以 Code as Policy 模式运行的 ``codex``，未启用压缩时为 ``null``。
      * - ``episode_count``
        - 从 ``--input-root`` 读取到的轨迹总数。
      * - ``selected_episode_count``
        - 通过成功筛选的轨迹数（开启 ``--include-unsuccessful`` 时等于 ``episode_count``）。
      * - ``exported_episode_count``
        - 至少导出一条样本的轨迹数。
      * - ``turn_count``
        - 所有轨迹中读取到的模型调用记录总数，包含未导出的轮次。
      * - ``sample_count``
        - 写入 ``samples.jsonl`` 的训练样本数。
      * - ``image_count``
        - 去重后复制到 ``images/`` 的图像文件数。
      * - ``skipped_backend_counts``
        - 选中轨迹中，因规划器或运行模式不支持 VLM 导出而跳过的轮次数，按规划器名称统计。因未调用 RPent 工具而排除的 Codex 轮次不计入。
      * - ``excluded_episode_counts``
        - 未选中轨迹的计数（键为 ``no_confirmed_environment_success``）。
      * - ``excluded_turn_counts``
        - 按下表所列原因统计被排除的轮次数。
      * - ``excluded``
        - 逐条排除明细，包含 ``episode_id``、``turn_id``、``reason`` 以及可选排查字段（``backend``、``detail`` 或 ``paths``）。

   若 ``turn_count`` 为 ``0``，先检查 ``planners.jsonl`` 是否包含模型调用记录。使用 ``codex`` 采集时，还可查看 ``task.json`` 中的 ``task.result.data.stats.codex_trace.errors`` 排查轨迹导入错误。

   以下三个字段仅统计已导出的 Codex Code as Policy 样本。未启用 ``--context-window`` 时均为 ``0``。

   .. list-table::
      :header-rows: 1

      * - 字段
        - 含义
      * - ``compacted_sample_count``
        - 输入历史经过压缩的样本数。
      * - ``dropped_turn_sample_count``
        - 输入历史中删除过完整轮次的样本数。
      * - ``over_window_sample_count``
        - 估算输入长度仍超过 ``--context-window`` 指定窗口的样本数。

   排除原因（``reason``）取值：

   .. list-table::
      :header-rows: 1

      * - 原因
        - 含义
      * - ``no_confirmed_environment_success``
        - 轨迹未确认 ``environment_success: true``。未传 ``--include-unsuccessful`` 时，未选中轨迹中的每个轮次都会记为此原因。
      * - ``unsupported_backend``
        - 所用的规划器或运行模式不支持 VLM 导出，例如 ``claude_code``、未启用 Code as Policy 模式的 ``codex``，或启用 ``--context-strategy reconstructed_history`` 的 ``codex``。
      * - ``internal_turn``
        - Codex 本轮没有调用 RPent 工具，因此不生成训练样本，例如仅查询可用工具或等待执行结果。
      * - ``incomplete_response``
        - 模型调用未正常完成（状态不是 ``completed``），或回复缺失、不完整。

          ``api`` 还会排除请求缺失或不完整、回复被截断或过滤、回复出错，以及回复既无可见文本也无工具调用的轮次。

          若 RPent 在接受 ``finish`` 后取消了 ``codex`` 轮次，只要该轮次满足其他导出条件，导出器仍会保留。
      * - ``invalid_tool_arguments``
        - 工具调用参数不是合法 JSON 对象。
      * - ``missing_images``
        - 引用的一个或多个图像附件文件缺失。
      * - ``invalid_turn``
        - 轮次结构或内容格式无效，或导出器无法重建连续的 ``codex`` 对话历史。可能的原因包括缺少工具结果或必要的时间戳、调用非 RPent 工具、Codex rollout、thread 或 turn 标识缺失或变化、用户追加消息。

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

使用 RPent 采集的成功轨迹，经 ``rpent flywheel --vlm`` 导出后微调 ``Qwen3.8-27B``，并在 RPent 中替换 VLM 规划器与原模型对比评测。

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
