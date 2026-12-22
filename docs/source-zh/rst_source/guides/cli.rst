命令行参考
==========

``rpent`` 统一提供环境管理、任务运行与配套工具子命令，所有调用统一遵循 ``rpent <command> [options]`` 格式。运行 ``rpent --help`` 查看全部子命令，运行 ``rpent run --robot <name> --help`` 查看所选环境的完整任务参数。

.. code-block:: bash

   rpent --help
   rpent run --robot libero --help
   rpent run --robot robocasa --help
   rpent run --robot robotwin --help

子命令
------

独立命令脚本及顶层命令直接传机器人参数的旧调用方式已移除，请统一使用下方 ``rpent <command> [options]`` 子命令。

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 命令
     - 用途
   * - ``rpent install``
     - 使用正交参数（``--robot``、``--sim``、``--model``、``--tool``、``--infra``）安装组件环境（见 :doc:`../get_started/installation`）。
   * - ``rpent list`` / ``rpent check``
     - 列出可用组件，或校验组件清单与依赖解析（``--use-mirror`` 需配合 ``--resolve`` 使用）。
   * - ``rpent doctor``
     - 检查已安装虚拟环境的依赖与清单一致性。
   * - ``rpent run``
     - 运行机器人任务或 Dashboard。
   * - ``rpent check-llm``
     - 检查规划器 LLM 连通性与凭据（见 :doc:`configure_planner`）。
   * - ``rpent memory``
     - 校验、合并或重建本地任务记忆索引（见 :doc:`memory`）。
   * - ``rpent flywheel``
     - 导出采集轨迹用于 VLA 或 VLM 训练（见 :doc:`flywheel`）。

``--venv`` 与 ``--root`` 语义
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--venv <目录>``\ （用于运行/安装子命令）和 ``--root <目录>``\ （用于环境子命令）均须放在子命令\ **之后**：

.. list-table::
   :header-rows: 1
   :widths: 24 22 54

   * - 子命令
     - ``--venv DIR``
     - 说明
   * - ``install``
     - 支持（目标环境）
     - 创建或更新 ``DIR``\ （默认为 ``.rpent/venvs/<排序去重后的组件名以 + 连接>``），同时支持 ``--root DIR``。
   * - ``doctor``
     - 支持（目标环境）
     - 根据清单检查 ``DIR``，同时支持 ``--root DIR``。
   * - ``list`` / ``check``
     - 不支持
     - 仅操作仓库清单，支持 ``--root DIR``。
   * - ``run``
     - 支持（执行环境）
     - 免手动激活，直接在 ``DIR`` 中运行任务。
   * - ``check-llm``
     - 支持（执行环境）
     - 免手动激活，直接在 ``DIR`` 中检查规划器连通性。
   * - ``memory``
     - 支持（执行环境）
     - 免手动激活，直接在 ``DIR`` 中执行记忆操作。
   * - ``flywheel``
     - 支持（执行环境）
     - 免手动激活，直接在 ``DIR`` 中导出轨迹。

常用参数
------------

这些参数控制规划器、记忆、输出目录和 Dashboard。

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - 参数
     - 默认值
     - 说明
   * - ``--robot``
     - ``—``
     - 选择已发现的机器人或仿真环境。
   * - ``--planner``
     - ``api``
     - 可选 ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode`` 或 ``flash``。见 :doc:`configure_planner`。
   * - ``--model``
     - ``—``
     - ``api`` 要求服务提供方前缀；``claude_code``、``codex``、``gemini_cli`` 和 ``opencode`` 未显式指定时使用各自默认值。
   * - ``--max-turns``
     - ``100``
     - 整个任务的 RPent 工具调用上限，须为正整数（``>= 1``）。优先级从高到低依次为：显式 ``--max-turns`` 参数 > 所选 ``--context-strategy`` 的默认值（``reconstructed_history`` 为 ``120``）> 默认值 ``100``\ 。在 ``code`` 模式下，每个 Python 代码单元计 1 次调用（单元内的机器人工具调用另受 ``--code-max-calls`` 限制）。追加消息和中断均不重置额度。见 :ref:`planner-limits`。
   * - ``--context-strategy``
     - ``default``
     - 搭配 ``--policy-mode code`` 使用的上下文构建策略：``default``\ （由规划器自行维护对话历史）或 ``reconstructed_history``\ （每轮执行一个 Python 代码单元，由 RPent 按结构化历史重建提示词；仅支持 ``api`` 与 ``codex``）。详见 :ref:`code-as-policy-stateless`\ 。
   * - ``--policy-mode``
     - ``tools``
     - 可选 ``tools``\ （直接调用工具）或 ``code``\ （持久化 Python 代码单元，可搭配 ``--context-strategy``）。``code`` 不支持与 ``--explore`` 或 ``--planner flash`` 同用。安装要求和支持的规划器见 :doc:`code_as_policy`\ 。
   * - ``--no-am``
     - ``false``
     - 本次运行跳过动作模型，只提供无需动作模型的工具。须同时指定 ``--policy-mode code``\ （单独传入会报错）。支持的机器人和仿真环境见 :doc:`code_as_policy`\ 。
   * - ``--code-timeout-s``
     - ``120``
     - 适用于 ``--policy-mode code``\ 。每个 Python 代码单元的墙钟时间上限，单位为秒，包含工具调用耗时（``--context-strategy reconstructed_history`` 下默认为 ``600``\ ）。
   * - ``--code-max-calls``
     - ``100``
     - 适用于 ``--policy-mode code``\ 。每个 Python 代码单元最多可调用机器人工具的次数（``--context-strategy reconstructed_history`` 下默认为 ``32``\ ）。
   * - ``--max-tokens``
     - ``8192``
     - 仅 ``api``：每次模型回复的 token 上限。
   * - ``--context-window``
     - ``—``
     - 上下文窗口上限（整数 token 数），适用于 ``api`` 规划器，或 ``--context-strategy reconstructed_history`` 下的 ``codex`` 规划器（其他规划器会拒绝）。默认 ``api`` 模式下用于触发压缩（优先检测模型上下文长度，无法获取时回退至 ``200000``）；``reconstructed_history`` 模式下用作每轮历史预算（``api`` 优先检测模型上下文长度，无法获取时回退至 ``300000``\ ，``codex`` 默认为 ``300000``）。详见 :ref:`planner-api` 和 :ref:`code-as-policy-stateless`\ 。
   * - ``--reasoning-effort``
     - ``api``：``high``；``claude_code``、``codex``、``gemini_cli``、``opencode``：``none``
     - 在线规划器的推理强度（``--context-strategy reconstructed_history`` 下 ``api`` 与 ``codex`` 均默认为 ``high``\ ）：``none``、``low``、``medium``、``high`` 或 ``xhigh``，实际支持取决于后端和模型（Gemini CLI 最高支持 ``high``；对 Gemini CLI 和 OpenCode，``none`` 表示沿用 CLI 配置）。在我们的 LIBERO Pro Long 评测中，关闭 reasoning 将平均运行时间从约 13.2 分钟缩短至 7.9 分钟（约 40%）。较高强度可能提升任务成功率，但也有可能增大任务完成时间。
   * - ``--planner-timeout-s``
     - ``—``
     - 在线规划器整回合墙钟超时（秒；默认终端交互式 API/Claude 会话不受限）。默认按优先级取 ``CODEX_TIMEOUT_S``\ （仅 ``codex``）、``GEMINI_CLI_TIMEOUT_S``\ （仅 ``gemini_cli``）、``CELL_TIMEOUT_S`` 或 ``1200``\ 。在 ``--context-strategy reconstructed_history`` 下，单轮超时默认 ``api`` 为 ``180`` 秒、``codex`` 为 ``300`` 秒，可通过 ``RPENT_TURN_TIMEOUT_S`` 覆盖。
   * - ``--codex-sandbox``
     - ``full-access``
     - Codex Shell 沙箱，可选 ``read-only``、``workspace-write`` 或 ``full-access``\ （``--context-strategy reconstructed_history`` 下默认为 ``read-only``）。其他规划器会忽略此参数。
   * - ``--base-url``
     - ``—``
     - 仅 ``api``：覆盖模型服务地址。``claude_code``、``codex``、``gemini_cli`` 和 ``opencode`` 使用各自已有的后端配置，并拒绝此参数。
   * - ``--mcp-config``
     - ``—``
     - 外部 MCP 配置文件（YAML）路径，其中的 ``mcp_servers`` 会自动注册到当前机器人的 ``toolkit`` 中；支持在线规划器，``flash`` 会拒绝此参数。参见 :ref:`external-mcp-servers`。
   * - ``--no-images``
     - ``false``
     - 使用 ``api`` 规划器时不向模型发送图像；在 ``--policy-mode code`` 下，所有支持的规划器均不会在 Python 代码执行结果中收到工具图像；在 ``--context-strategy reconstructed_history`` 下，``--no-images`` 会在模型请求中省略全部观测图像与工具图像。
   * - ``--claude-code-max-budget-usd``
     - ``—``
     - Claude Code 美元预算；默认取 ``MAX_BUDGET_USD`` 或 10。
   * - ``--output-dir``
     - ``—``
     - 保存本次运行文件的目录；默认目录名由环境生成。
   * - ``--record-trajectory``
     - ``false``
     - 使用 ``api``、``claude_code`` 或 ``codex`` 时，记录任务、模型请求与回复，以及工具调用。评测模式下，支持动作采集的环境还会记录实际执行的动作及其观测。采集和导出方法见 :doc:`flywheel`。
   * - ``--memory-profile``
     - ``—``
     - 评测通常默认使用 ``hf``\ ，探索和 WAM 评测使用 ``local``\ 。指定 ``--policy-mode code`` 后，RPent 忽略所有 ``--memory-*`` 参数。
   * - ``--memory-dir``
     - ``—``
     - 本地记忆目录；与本地模式或探索一起使用。
   * - ``--memory-repo``
     - ``—``
     - HF 数据集 ID 或 URL，可附加 @revision；仅用于评测。
   * - ``--explore``
     - ``false``
     - 在支持的环境中启用探索。
   * - ``--tui``、``-t``
     - ``false``
     - 在终端输入指令，见 :ref:`terminal-interaction`。
   * - ``--dashboard``
     - ``false``
     - 启动 Dashboard 会话。
   * - ``--dashboard-host``
     - ``127.0.0.1``
     - Dashboard 监听地址。
   * - ``--dashboard-port``
     - ``0``
     - 0 表示自动分配可用端口。
   * - ``--dashboard-language``
     - ``en``
     - ``en`` 或 ``zh-cn``。
   * - ``--verbose``
     - ``false``
     - 启用 DEBUG 日志。

环境参数
------------

LIBERO 使用 ``--suite``、``--task``、``--seed`` 和 ``--libero-type`` 选择任务；未指定时优先读取 ``LIBERO_TYPE``，否则按 suite 推断（基础套件为 ``standard``，扰动套件为 ``pro``）。RoboCasa365 和 RoboTwin 使用 ``--task-name``。Franka 使用 ``--task-id`` 和 ``--robot-config``。具体选项见 :doc:`../simulators/libero`、:doc:`../simulators/robocasa`、:doc:`../simulators/robotwin`、:doc:`../real_world_robots/franka` 和 :doc:`../real_world_robots/dual_franka`。

``--env-endpoint``、``--am-endpoint`` 和 LIBERO 的 ``--sam3-endpoint`` 分别连接已有的环境、动作模型（VLA 或 WAM）和 SAM3 服务。RPent RPC 地址格式为 ``[protocol://]host:port``，默认协议为 ``http``；LingBot 使用原生 WebSocket，见 :doc:`../simulators/robotwin`。GPU 分配和远程服务见 :doc:`advanced_deployment`。

``--am-backend`` 选择当前平台支持的一个动作模型；LIBERO 默认使用 ``pi05``，RoboTwin 支持 ``lingbot``\ （默认）、``fast-wam`` 和 ``uniwam``。VLA 和 WAM 共用 ``--am-endpoint`` 连接已有服务，共用 ``--am-checkpoint``、``--am-python``、``--am-root`` 和 ``--am-cuda-device`` 配置本地部署。使用 endpoint 时，显式传入本地部署参数会报错。

``--am-checkpoint`` 按后端要求提供本地权重或服务模型标识；UniWAM 使用 :doc:`../simulators/robotwin` 中说明的资源根目录。``--am-python`` 指定已准备好的模型解释器，VLA 默认使用当前解释器；``--am-root`` 指定工作目录，默认使用 RPent 仓库目录，Cosmos Policy 则要求其源码目录。单臂 Franka 和 YAM 仅支持连接外部 VLA 服务。

Cosmos Policy、Cosmos3 和 Fast-WAM 采用 ``local`` 记忆模式并注册记忆文件工具，默认目录按后端区分，可通过 ``--memory-dir`` 指定目录；目前不支持 HF 记忆、Flash 和探索模式。UniWAM 保留 RoboTwin 的探索和 memory 选择，见 :doc:`../simulators/robotwin`。模型启动参数及支持的组合见 :doc:`../development/add_action_model`。

``--predict-future`` 在本地部署时开启未来状态和价值输出，目前仅 Cosmos Policy 支持，其他后端会拒绝此参数。使用 ``--am-endpoint`` 连接已有服务时，应在启动 worker 时配置。RPent 尚不利用这些输出进行规划。

``--am-cuda-device`` 独立选择本地模型的 GPU。LIBERO、RoboTwin、RoboCasa、RoboDojo 和 dual-Franka 支持本地模型部署；外部模型服务的 GPU 在部署时选择。LIBERO、RoboTwin、RoboCasa、RoboDojo 使用 ``--env-cuda-device`` 选择环境 GPU。LIBERO、RoboDojo 和 dual-Franka 使用 ``--sam3-cuda-device`` 选择本地 SAM3 的 GPU。

显存允许时，各服务可共用同一张 GPU。连接外部 endpoint 时，设备由该服务启动时的配置决定。

RPent CLI 保留原有 ``--cuda-device`` 作为本地服务的共享默认值；各服务专属参数优先，与参数顺序无关，两者均未设置时继承 ``CUDA_VISIBLE_DEVICES``。例如，``--cuda-device 0 --am-cuda-device 1`` 让环境和 SAM3 使用 GPU 0，WAM worker 使用 GPU 1。独立服务的启动命令仍可使用其自身支持的 ``--cuda-device``。

``rpent run --robot libero --am-backend fast-wam --help`` 按连接服务、本地部署和所选模型展示参数。模型专属参数保留模型名前缀，传入其他模型的参数会报错。动作模型接入指南分别介绍一次部署模型服务和反复运行任务，并提供连接外部服务、由 RPent 启动服务两种方式的示例。

以下默认值适用于 LIBERO，其他环境以各自的 ``--help`` 为准。

.. list-table::
   :header-rows: 1

   * - LIBERO 参数
     - 默认值
     - 说明
   * - ``--seed``
     - ``0``
     - 环境随机种子。
   * - ``--memory-version``
     - ``auto``
     - HF 记忆版本：``auto``、``GPT_5.5_xhigh`` 或 ``GPT_6_astra_low``。详见 :doc:`memory`；显式版本不能与本地记忆或探索模式同时使用。
   * - ``--max-episode-steps``
     - ``10000``
     - 环境步数上限，与 ``--max-turns`` 的工具调用额度分开计算。

动作模型参数兼容
~~~~~~~~~~~~~~~~

编写新命令时使用下表左列的当前参数。右列仅作为兼容旧命令的隐藏别名保留，不显示在 ``--help`` 中，并写入与左列相同的配置字段。

通用部署参数统一使用 ``--am-*``。模型专属参数使用 ``--pi05-*``、``--cosmos-*``、``--cosmos3-*``、``--fast-wam-*`` 或 ``--lingbot-*``；其中 ``fast-wam`` 是模型名称，不是旧的通用 ``--wam-*`` 前缀。

.. list-table:: 模型参数名称
   :header-rows: 1

   * - 当前参数
     - 兼容旧参数（隐藏别名）
   * - ``--am-backend``
     - ``--vla-backend``、``--wam-backend``
   * - ``--am-endpoint``
     - ``--vla-endpoint``、``--wam-endpoint``
   * - ``--am-checkpoint``
     - ``--vla-model-path``、``--wam-checkpoint``
   * - ``--am-python``
     - ``--pi05-python``、``--wam-python``
   * - ``--am-root``
     - ``--wam-root``
   * - ``--am-cuda-device``
     - ``--vla-cuda-device``、``--wam-cuda-device``
   * - ``--pi05-repo-id``
     - ``--vla-repo-id``
   * - ``--cosmos-text-embeddings``
     - ``--wam-text-embeddings``
   * - ``--cosmos-cached-instructions-only``
     - ``--wam-cached-instructions-only``
   * - ``--fast-wam-config``
     - ``--wam-config``
   * - ``--fast-wam-dataset-stats``
     - ``--wam-dataset-stats``

CLI 与安装器环境变量
--------------------

以下公开环境变量用于配置 ``rpent`` 启动器与安装器：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 环境变量
     - 用途
   * - ``RPENT_REPO_ROOT``
     - 启动器在所有命令查找源码目录时使用的回退根目录（优先级：``--root > cwd > RPENT_REPO_ROOT``）。在源码目录外，启动器仅对运行子命令（``run``、``check-llm``、``memory``、``flywheel``）通过 ``--venv`` 或 ``VIRTUAL_ENV`` 委派执行。
   * - ``GITHUB_PREFIX``
     - 配合 ``--use-mirror`` 使用的自定义 GitHub 克隆代理地址（默认为 ``https://gh-proxy.com/``）。
   * - ``UV_DEFAULT_INDEX``
     - 透传给 ``uv`` 的默认 PyPI 镜像源地址（优先级低于 ``UV_INDEX_URL`` 与 ``--index-url``）。
   * - ``UV_INDEX_URL``
     - 透传给 ``uv`` 的 PyPI 镜像源地址（覆盖 ``UV_DEFAULT_INDEX``，可被显式 ``--index-url`` 覆盖）。
   * - ``UV_TORCH_BACKEND``
     - 默认 PyTorch 构建后端（如 ``cu126``、``cu128``、``cpu``、``auto``；可被 ``--torch-backend`` 覆盖）。
   * - ``RPENT_UV``
     - 指定调用的 ``uv`` 可执行文件路径或命令名。

模型服务环境变量
------------------------

在启动 RPent 的终端中设置所选规划器的认证信息和服务器地址。

.. list-table::
   :header-rows: 1

   * - 规划器
     - API Key
     - 服务地址
   * - ``api`` / Anthropic; ``claude_code``
     - ``ANTHROPIC_API_KEY``
     - ``ANTHROPIC_BASE_URL``
   * - ``api`` / OpenAI
     - ``OPENAI_API_KEY``
     - ``OPENAI_BASE_URL``
   * - ``api`` / Google
     - ``GOOGLE_API_KEY`` （优先）或 ``GEMINI_API_KEY``
     - ``GEMINI_BASE_URL``
   * - ``codex``
     - ``CODEX_API_KEY``
     - ``CODEX_BASE_URL``

模型选择、地址优先级和本地服务示例见 :doc:`configure_planner`。环境安装与诊断使用 ``rpent install`` 与 ``rpent doctor``\ （见 :doc:`../get_started/installation`），连接检查使用 ``rpent check-llm``，记忆管理使用 ``rpent memory``\ （操作方法见 :doc:`memory`）。

模型与资源路径由各环境读取，例如 LIBERO 的 ``PI05_CHECKPOINT_PATH``、``SAM3_CHECKPOINT_PATH``，RoboCasa365 的 ``ROBOCASA_ASSETS_PATH``，以及 RoboTwin 的 ``ROBOTWIN_ASSETS_PATH``、``LINGBOT_MODEL_PATH``。

使用 ``--mcp-config`` 接入外部 MCP 服务时，环境变量 ``MCP_CALL_TIMEOUT_S``\ （正数，单位为秒，默认 ``60``）用于设置单次工具发现与调用的超时时间；如果 YAML 中已为单个服务配置 ``timeout_s``，则优先以 YAML 为准（见 :ref:`external-mcp-servers`\ ）。

.. _run-output-files:

输出文件
------------

用 ``--output-dir`` 指定本次运行的输出目录。各环境有各自的默认目录，例如 LIBERO 默认写入仓库根目录下的 ``logs/<timestamp>_<suite>_t<task>_s<seed>/``。

下表列出多个环境的输出文件。实际生成哪些文件取决于环境、录制设置和运行结果。

.. list-table::
   :header-rows: 1

   * - 文件或路径
     - 用途
   * - ``result.json``
     - 环境记录的运行结果。成功判定和评测有效性字段的示例见 :doc:`LIBERO <../simulators/libero>`。
   * - ``transcript_*.json``
     - 规划器对话、工具调用及结束信息。
   * - ``code_policy/``
     - Code as Policy 模式保存的代码、执行结果和日志（``--policy-mode code``）。详见 :ref:`code-as-policy-run-records`。
   * - ``trajectories/<task_id>/``
     - ``--record-trajectory`` 保存的任务记录及附件。探索模式的记录位于各 ``sessions/session_*/`` 目录下。详见 :doc:`flywheel`。
   * - ``episode.mp4``
     - 本次任务的录像。
   * - ``run.log``
     - RPent 运行日志。
   * - ``env_server.log`` / ``vla_server.log`` / ``wam_server.log`` / ``sam3_server.log``
     - 由本次运行启动的环境和模型服务器日志。
   * - ``*_recipe.jsonl``
     - 支持此功能的机器人在 ``tools`` 模式下成功完成任务后导出的动作序列；失败运行及 ``--policy-mode code`` 模式下不生成。
   * - ``states.json``
     - ``EnvState`` 的内部状态索引。通过 Dashboard 或 ``view_env_state`` 查看状态，调用方不要直接解析此文件。
   * - ``agentview_depth.npz/00.npz``
     - 逐步保存的观测示例：目录名是逻辑文件名，目录内按步数编号，如 ``00.npz``、``01.npz``。

整次运行的文件保存在输出目录根部，逐步观测保存在各自的子目录中。成功判定以各环境页的原生判定为准；动作序列、录像和规划器总结本身都不能替代该判定。
