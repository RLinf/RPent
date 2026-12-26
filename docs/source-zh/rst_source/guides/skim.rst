使用 SKIM
================

SKIM 在 Codex 向模型发出请求前筛选历史记录。使用固定阈值（SKIM-Zero）无需训练，只需在启动命令中指定各类记录的保留阈值。筛选原理和实验结果见 :doc:`SKIM <../resources/skim>`。

支持范围
----------------

- :doc:`LIBERO <../simulators/libero>`、:doc:`RoboCasa <../simulators/robocasa>` 支持固定阈值和自适应阈值。
- :doc:`Dual-Franka <../real_world_robots/dual_franka>`、:doc:`YAM <../real_world_robots/yam>` 仅支持固定阈值。
- 使用 :ref:`Codex 账号登录 <planner-codex>`，保持 ``CODEX_API_KEY`` 和 ``CODEX_BASE_URL`` 未设置。使用默认的 ``--policy-mode tools`` 和 ``--context-strategy default``，关闭探索模式。

.. _skim-quick-start:

快速开始：固定阈值
------------------

安装组件
~~~~~~~~~~~~~~~~~~

在仓库根目录运行以下命令，在规划器环境中一起安装机器人组件和 ``infra-skim``。使用其他平台时，将 ``robot-libero`` 换成对应的机器人组件。

.. code-block:: bash

   ./rpent-install.sh install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

运行任务
~~~~~~~~~~~~~~~~~~~~~~~~

激活环境后，按 :doc:`LIBERO 指南 <../simulators/libero>` 准备仿真资源。以 LIBERO-PRO Object 任务 1、种子 0 为例。

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --model gpt-6-astra --reasoning-effort low \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

调整固定阈值
~~~~~~~~~~~~~~~~~~

同时指定 ``--rho-image``、``--rho-action`` 和 ``--rho-text``，分别控制历史图像、动作反馈和文本。各阈值取值范围为 ``(0, 1]``。SKIM 对每类候选记录分别按得分从高到低保留，直到累计得分达到该类总分的指定比例。

例如，``--rho-image 0.1`` 表示累计得分达到 10% 即可。若最高分的一张图已达到这一比例，就只保留这一张候选图。要保留更多视觉历史，可单独提高 ``--rho-image``。受保护的图片另行保留。

``--rho-memory`` 默认为 ``1``，保留已读取的经验，并将识别出的经验内容移到固定前缀。调低此值后，只筛选可按二级标题划分的完整 Markdown 经验。索引、JSON、JSONL 和截断的读取结果不拆分。

查看结果
~~~~~~~~~~~~

打开输出目录中的 ``transcript_*.json``，检查 ``stats.skim``。首条记录的 ``warmup_s`` 是编码器预热耗时，``selection_s`` 是每次请求的筛选耗时，单位均为秒。比较 ``selection.images.candidates`` 和 ``selection.images.kept`` 可查看参与筛选和最终保留的候选图片数。

在相同任务、种子、模型和经验配置下，去掉全部 ``--rho-*`` 参数再运行一次，作为完整历史对照。用模型返回的 token 统计比较两次运行，单独记录任务成功与否、总耗时和请求数。即使种子相同，模型也可能选择不同的工具和动作。使用默认提示词时，SKIM 会额外提示 Codex 按顺序分别转发 MCP 图片和文本，避免将图片编码打印为文本。完整历史对照没有这条提示。

在 ``result.json`` 中先检查 ``valid``，再查看 LIBERO 的 ``environment_success`` 或 RoboCasa 的 ``success``。参数详见 :doc:`cli`。

用本地经验对比 RoboCasa 运行结果
----------------------------------------

在同一环境中安装 ``robot-robocasa`` 和 ``infra-skim``，按 :doc:`RoboCasa 指南 <../simulators/robocasa>` 准备仿真环境和 RLDX 权重。在仓库根目录用 Codex 工具模式运行以下示例。

.. code-block:: bash

   rpent --robot robocasa --planner codex --task-name OpenDrawer --seed 0 \
     --model gpt-6-astra --reasoning-effort low --prompt-profile compact \
     --am-checkpoint ./checkpoints/rldx-1-ft-rc365 --cuda-device 0 \
     --memory-profile local --memory-dir examples/skim/robocasa/memory \
     --max-turns 80 --planner-timeout-s 900 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

去掉最后一行和上一行末尾的反斜杠即可运行完整历史对照。两组使用相同的精简提示词，都要求按顺序分别转发 MCP 图片和文本。不指定提示词和经验配置时，仍使用默认提示词和 Hugging Face 经验。

将 ``OpenDrawer`` 换成 ``TurnOnMicrowave``、``PrepareCoffee`` 或 ``WashLettuce`` 即可切换任务。在 ``memory.json`` 中查看可用的全局经验和任务经验，在 ``memory_reads.jsonl`` 中核对实际读取记录。示例只提供 Markdown 文件，日志会提示缺少 JSON 审计文件和 JSONL 操作记录。正式评测请遵循官方 Target50 协议。

可选：自适应阈值
--------------------

在 LIBERO 和 RoboCasa 上，SKIM-Adapt 可用训练好的策略逐轮调整阈值。在 ``skim.json`` 中填写 ``rho_image``、``rho_action``、``rho_text`` 的初值和策略权重路径 ``policy_checkpoint``，再用 ``--skim-config skim.json`` 替换示例中的全部 ``--rho-*`` 参数。
