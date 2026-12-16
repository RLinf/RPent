.. _pyrua-mode:
.. _code-as-policy-mode:

Code as Policy 模式
===================

**Code as Policy 模式**\ （``--policy-mode code``）让规划器编写 Python 代码控制机器人。每一轮中，规划器可以提交一段 Python 代码（cell），连续调用多个机器人工具，并直接根据返回结果做判断或循环；Python 变量会跨轮保留，直到超时、崩溃或任务取消时才清空。默认的 ``tools`` 模式虽然也能在一轮里发出多个工具调用，但没有持久化状态，也无法在同一轮里根据前一步结果动态调整后续动作。相关代码策略思路可参考 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_\ 。

``--policy-mode code`` 可搭配 ``--context-strategy`` 使用：

- ``--context-strategy native``\ （默认）：有状态 LLM 对话模式，命令行、``--tui`` 和 :doc:`Dashboard <dashboard>` 均支持，适配 ``api``\ 、``claude_code``\ 、``codex``\ 、``gemini_cli`` 和 ``opencode``\ 。
- ``--context-strategy history_first``\ ：每轮执行一个 Python 代码单元，并按确定性历史优先 JSONL 重建上下文，命令行、``--tui`` 和 :doc:`Dashboard <dashboard>` 均支持，适配 ``api``\ 、``codex`` 和实验性的 ``codex-items``\ （详见 :ref:`code-as-policy-stateless`\ ）。
- ``--context-strategy module:Class``\ ：接入自定义的 Python 上下文策略（详见 :doc:`../development/custom_context_strategy`\ ）。

在有状态的 ``native`` 模式下，``api`` 规划器依靠 80% 分级上下文压缩保留完整对话流，适合交互式多轮追问；长程任务中若希望按确定性结构化历史重建提示词，可使用 ``history_first``\ ；若需使用 ``api``\ 、``codex``\ 、``codex-items`` 之外的在线规划器，或需要交互式多轮追问，请选择 ``--context-strategy native``\ 。

``--policy-mode code``\ （无论搭配哪种 ``--context-strategy``\ ）均不支持任务记忆、动作序列导出、``--explore`` 和 ``--planner flash``\ ，这些场景请使用默认的 ``tools`` 模式。

在 ``native`` 代码模式下，代码执行结果默认附带工具返回的图像，传入 ``--no-images`` 可关闭；在非 ``native`` 的 ``--context-strategy``\ （如 ``history_first``\ ，历史本身不含工具图像）下，``--no-images`` 还会跳过每轮附带的当前观测图像。完整参数见 :doc:`命令行参考 <cli>`\ 。

.. _pyrua-sandbox:
.. _code-as-policy-sandbox:

配置沙箱
--------

Code as Policy 模式在 RPent 主机上使用 ``nono`` 沙箱，限制 Python 代码访问宿主机文件和网络；宿主机需启用 Linux Landlock 和 seccomp。

在 x86-64 Ubuntu 上，按以下命令将 ``nono`` 安装到用户目录并验证版本：

.. code-block:: bash

   sudo apt install libseccomp2
   curl -fLO https://github.com/nolabs-ai/nono/releases/download/v0.82.0/nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz &&
   echo '2d81384d9025c7ff9c9e29b8f5e83d39cc6739ba37ba8a0c50fe50ceea4653de  nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz' | sha256sum --check &&
   tar -xzf nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz nono &&
   install -Dm755 nono "$HOME/.local/bin/nono" &&
   export PATH="$HOME/.local/bin:$PATH" &&
   nono --version

``export PATH`` 只对当前终端生效；若要长期生效，将 ``export PATH="$HOME/.local/bin:$PATH"`` 加入 ``~/.bashrc``\ （或对应 shell 配置文件）。

其他 Linux 发行版请先安装包含 ``libseccomp.so.2`` 的系统包，再按 CPU 架构从 `nono v0.82.0 发布页 <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_ 下载对应压缩包。

运行任务（以 LIBERO-PRO 为例）
------------------------------

Code as Policy 模式适用于 RPent 支持的任意仿真环境或真实机器人，在原有运行命令中加上 ``--policy-mode code`` 即可启用。下面以 LIBERO-PRO 为例演示完整流程。

先查看 :doc:`../get_started/quickstart` 中的 GPU 要求，按前两步安装 LIBERO-PRO 并下载仿真资源和模型权重；接着在同一个虚拟环境中配置 :ref:`Codex <planner-codex>`\ ，运行 ``rpent-check-llm --planner codex`` 确认连通。

以下命令运行 Object Swap 套件的任务 2（seed 0）。运行后，RPent 会自动启动 LIBERO-PRO、Pi0.5 和 SAM3 服务，并把规划器提交的代码与工具调用记录保存到 ``./runs/code-as-policy/code_policy/``\ 。每次运行请用 ``--output-dir`` 指定新的输出目录。

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/code-as-policy

.. _pyrua-run-records:
.. _code-as-policy-run-records:

查看运行记录
------------

查看输出目录下的 ``transcript_*.json``\ ，其中 ``environment_success`` 为 ``true`` 即表示 LIBERO 判定任务成功。

Python 代码的执行记录存放在 ``code_policy/`` 目录中：

- ``cell_*.py`` 保存规划器提交的源码；``cell_*.json`` 记录对应的输出、异常信息与耗时。
- ``calls.jsonl`` 记录每次机器人工具调用、返回结果和耗时。
- ``scratch/`` 存放 Python 代码执行期间写入的文件。

.. dropdown:: 代码示例（\ ``code_policy/cell_000001.py``\ ）

   .. code-block:: python

      state = robo.view_env_state(step=-1)
      pos = robo.segment(prompt="alphabet soup", camera="agentview")["world_xyz"]
      result = robo.move_to(xyz=[pos[0], pos[1], pos[2] + 0.08])
      if result.get("terminated"):
          robo.finish(status="success", summary="Task completed.")

如需记录模型请求、回复与工具调用，可使用 ``--record-trajectory``\ （自定义上下文策略调试产物的保存方式见 :doc:`../development/custom_context_strategy`\ ）。

.. _pyrua-stateless:
.. _code-as-policy-stateless:

历史优先上下文策略
==================

启用 ``--policy-mode code --context-strategy history_first`` 后，系统会在 ``nono`` 沙箱中跨轮保留同一个 Python 命名空间，每轮仅执行一个 Python 代码单元，并按结构化执行历史从零重建 LLM 提示词。

与 ``--context-strategy native`` 的主要差异：

- **适用规划器与交互模式：** 仅限 ``api``\ 、``codex`` 和实验性的 ``codex-items``\ 。将非 ``native`` 策略传给 ``claude_code``\ 、``gemini_cli``\ 、``opencode`` 或 ``flash`` 会报错。可搭配 ``--tui`` 和 ``--dashboard`` 启动并中断初始任务，但不接受运行中追加消息或任务结束后的多轮追问。
- **每轮单个 Python 代码单元与操作员工具：** 每轮最多接受一次 ``python(code=...)`` 调用，同轮多余调用会被拒绝。若当前机器人注册了操作员工具（如 ``request_scene_reset`` 和 ``request_operator_verdict``），``--planner api`` 会将其作为顶层工具与 ``python`` 一并暴露（并要求每轮必须调用工具，而非强制选择 ``python``），而 ``codex`` 和 ``codex-items`` 不支持操作员工具并会在启动时报错（需改用 ``--planner api``）。使用 ``codex`` 或 ``codex-items`` 时，每轮在临时线程中运行，并禁用客户端内置工具与宿主机 skills（详见 :ref:`planner-codex-isolation`\ ）。
- **按结构化历史重建提示词与上下文预算：** 每轮按任务说明、历史 Python 代码单元与结构化工具调用结果、最新观测从零拼装提示词，不携带原始 ``stdout``/``stderr`` 日志和历史图像。``history_first`` 策略每轮重建有界的历史优先请求并采用严格失败关闭策略：重建后的提示词超出 ``--context-window`` 时，直接以 ``token_window_exceeded``\ （预算耗尽）终止，从而保证提示词前缀与 KV cache 永不被修改（详见下方《提示词结构与上下文预算》，内部策略接口见 :doc:`../development/custom_context_strategy`\ ）。
- **命名空间保留与重置：** 普通 Python 异常不会清空命名空间，变量会在下一轮继续保留。但若 Python 代码单元超时、进程崩溃或被取消，worker 会重启并重建 Python 命名空间（清空已有变量），已执行的机器人物理动作则不会回滚。

在 LIBERO-PRO 上使用 Codex 的示例命令：

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --policy-mode code --context-strategy history_first \
     --output-dir ./runs/history-first

使用 ``api`` 规划器时，还可配合 ``--model-settings``\ （例如 endpoint 不支持强制工具选择时传入 ``{"tool_choice": "auto"}``），详见 :ref:`planner-api-model-settings`\ 。

.. dropdown:: ``history_first`` 默认参数覆盖

   ``--context-strategy history_first`` 会调整以下默认参数（用户显式传入的 CLI 参数始终优先）：

   .. list-table:: ``history_first`` 默认参数覆盖
      :header-rows: 1
      :widths: 30 25 45

      * - 参数
        - 常规默认值
        - ``--context-strategy history_first`` 默认值
      * - ``--max-turns``
        - ``100``
        - ``120``
      * - ``--code-timeout-s``
        - ``120``
        - ``600``
      * - ``--code-max-calls``
        - ``100``
        - ``32``
      * - ``--planner-timeout-s``
        - 整回合超时：``CODEX_TIMEOUT_S``\ （``codex``）、``GEMINI_CLI_TIMEOUT_S``\ （``gemini_cli``）、``CELL_TIMEOUT_S`` 或 ``1200``
        - 默认无整回合墙钟上限（显式传入仍生效）；单轮超时取 ``CELL_TIMEOUT_S``\ （``api`` 默认 ``600`` 秒）或 ``CODEX_TIMEOUT_S``\ （``codex`` 与 ``codex-items`` 默认 ``1800`` 秒，不读取 ``CELL_TIMEOUT_S``）
      * - ``--reasoning-effort``
        - ``high``\ （``api``），``none``\ （``codex``）
        - ``high``\ （``api``\ 、``codex`` 与 ``codex-items`` 均为 ``high``）
      * - ``--codex-sandbox``
        - ``full-access``
        - ``read-only``
      * - ``--context-window``
        - 模型上下文长度 / 200K（仅 ``api``）
        - ``api`` 优先模型长度 / 回退 ``300000``；``codex`` 与 ``codex-items`` 默认 ``300000``

.. dropdown:: 提示词结构与上下文预算

   每轮从零拼装提示词，按顺序包含以下三部分：

   - ``TASK``\ ：当前任务说明。
   - 历史代码单元与结果摘要：按执行顺序保留所有历史 Python 代码单元，以及每次 ``robo.*`` 工具调用的结构化返回结果（不含图像）。历史记录不重复写入环境状态，也不附带原始 ``stdout``/``stderr`` 日志。
   - ``CURRENT_CONTEXT``\ ：最新环境观测、当前 Python 命名空间重置计数、执行限制、剩余代码单元额度，以及未指定 ``--no-images`` 时的当前观测图像。

   提示词大小按 ``UTF-8 字节数 // 3`` 加每张附带图像 ``1200`` token 估算。``history_first`` 策略每轮重建有界的历史优先提示词并采用失败关闭策略：重建后的提示词超出 ``--context-window``\ （默认值见上方《默认参数覆盖》）时，直接以 ``token_window_exceeded``\ （预算耗尽）终止，确保提示词前缀与 KV cache 永不被修改（内部策略接口见 :doc:`../development/custom_context_strategy`\ ）。

.. _pyrua-no-am:
.. _code-as-policy-no-am:

不使用动作模型运行任务
----------------------

加上 ``--policy-mode code --no-am``\ （也可搭配 ``--context-strategy history_first``）后，RPent 不会启动动作模型服务，也会自动隐藏依赖动作模型的工具（例如 LIBERO 中的 ``pi0_pick`` 和 ``pi0_doubled``），只保留感知和原生控制工具。

``--no-am`` 适用于 RPent 支持的多个仿真环境和真实机器人（各后端的环境、感知、操作员与安全说明请见对应指南）：

- **仿真环境：** :doc:`标准 LIBERO <../simulators/libero>`\ 、:doc:`RoboDojo <../simulators/robodojo>`\ 、:doc:`RoboCasa365 <../simulators/robocasa>`\ 、:doc:`RoboTwin <../simulators/robotwin>`\ 、:doc:`RoboLab <../simulators/robolab>` 和 :doc:`EFE <../simulators/efe>`\ 。其中 LIBERO 仅标准版支持 ``--no-am``\ （可显式指定 ``--libero-type standard``\ ，或省略该参数并配合标准套件自动识别；``pro`` 和 ``plus`` 会报错）。
- **真实机器人：** :doc:`单臂 Franka <../real_world_robots/franka>`\ 、:doc:`双臂 Franka <../real_world_robots/dual_franka>` 和 :doc:`YAM <../real_world_robots/yam>` 均可用任务 0 验证直接控制。单臂 Franka 和双臂 Franka 的任务 1 在启动时会拦截 ``--no-am``\ ；双臂 Franka 任务 2 允许直接控制，可不加载动作模型；YAM 任务 1–2 在 ``--no-am`` 下启动不报错，但实际完成任务仍需依赖动作模型。

下面以标准 LIBERO 为例演示无动作模型运行。如果已按上文为 LIBERO-PRO 安装了 ``robot-libero``\ ，直接沿用该环境即可；如果尚未配置环境，先按 :doc:`../get_started/quickstart` 第一步安装 ``robot-libero``\ ，再完成 :ref:`沙箱 <code-as-policy-sandbox>`\ 、:ref:`SAM3 <libero-sam3>` 和 :ref:`Codex <planner-codex>` 配置。

下载标准 LIBERO 仿真资源后，运行 Object 套件的任务 0（seed 0）：

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/code-as-policy-no-am

在标准 LIBERO 上启用 ``--no-am`` 后，动作工具只返回状态数据，不附带图像；规划器需要确认画面时，会主动调用 ``view_env_state``\ 。

.. _pyrua-troubleshooting:
.. _code-as-policy-troubleshooting:

排查运行问题
------------

常见问题排查如下：

- **Python 沙箱启动失败。** 查看 ``code_policy/worker.stderr.log`` 中的报错，并在 RPent 主机上执行 ``nono --version``\ ，确认 ``nono`` 已正确安装且在 ``PATH`` 中。
- **代码执行超时或调用次数超限。** 查看对应的 ``code_policy/cell_*.json`` 与 ``code_policy/calls.jsonl``\ 。``native`` 代码模式下每个 Python 代码单元默认限时 120 秒、最多调用 100 次机器人工具，``--context-strategy history_first`` 下默认限时 600 秒、最多调用 32 次机器人工具（均包含工具调用耗时），可通过 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整上限。
- **非 native 策略下 Codex 因宿主机 MCP 配置拒绝启动。** 在非 ``native`` 的 ``--context-strategy`` 下，``codex`` 与 ``codex-items`` 会拦截宿主机或项目 ``config.toml`` 中声明的 ``[mcp_servers.rpent]`` 以及任何未关闭的额外 ``mcp_servers``\ 。请删除或禁用冲突项，或使用独立 ``CODEX_HOME`` 隔离用户级配置（注意项目 ``.codex/config.toml`` 与 ``/etc/codex/*.toml`` 仍会被检查，见 :ref:`planner-codex-isolation`\ ）。
- **运行触及上下文窗口预算**\ （``token_window_exceeded``）。重建后的提示词超出了 token 预算（``history_first`` 采用失败关闭策略以保证提示词前缀与 KV cache 不被修改，估算与默认窗口规则见 :ref:`code-as-policy-stateless` 中的《提示词结构与上下文预算》）。若模型支持更大上下文，可调高 ``--context-window``\ ，或传入 ``--no-images`` 减少每轮图像 token 占用。
- **运行未返回代码或多余工具调用被拒**\ （``no_code_budget`` / ``model_returned_without_code``）。非 ``native`` 上下文策略每轮最多接受一次 ``python(code=...)`` 调用，同轮多余调用会被拒绝。非法工具提交重试耗尽会以 ``model_returned_without_code``\ （错误）终止，连续纯文本无代码回复重试耗尽则会以 ``no_code_budget``\ （预算耗尽）终止。
- **API endpoint 拒绝强制工具选择。** 在非 ``native`` 的 ``--context-strategy`` 下，``api`` 默认启用强制工具选择（强制选择 ``python``\ ，或注册了操作员工具时设为 ``"required"``）。当 Anthropic 开启思考模式，或模型配置已标明不支持强制工具选择时，RPent 会自动回退到 ``"auto"``\ ；仅对未自动识别且拒绝强制工具选择的自定义 endpoint，需手动传入 ``--model-settings '{"tool_choice": "auto"}'``\ （见 :ref:`planner-api-model-settings`\ ）。

代码执行超时、进程崩溃或被取消后，RPent 会终止 Python 进程、清空所有变量，并等待正在执行中的机器人工具调用返回。已完成的动作仍然生效，继续操作前请先检查机器人当前状态。

.. warning::

   终止 Python 进程无法立即停住实体机器人。遇紧急情况需要马上停止运动时，请按下硬件急停。

LIBERO-PRO 评测结果
-------------------

Code as Policy 模式（``--policy-mode code``）在 LIBERO-PRO 全部 800 个回合中成功 668 次（83.50%），更多对比见 :doc:`评测成绩 <../leaderboard/performance>` 和 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`\ 。

.. dropdown:: 评测协议与各套件明细

   评测覆盖 Spatial、Object、Goal 和 Long 四个场景的 task 与 swap 共 8 个套件，每个套件运行任务 0–9、seed 1–10。

   每个回合仅取最后一次尝试，成功率以全部 800 回合为分母：``environment_success`` 为 ``true`` 计为成功，未完成回合（含超时）均计为失败。

   平均耗时与平均总 Token 数基于 795 条完整记录计算（668 条成功、127 条失败）；另有 5 个回合因达到单回合超时上限而未生成完整统计，不纳入这两项均值。耗时从服务就绪后开始计时，包含结束清理时间；输入 Token 已包含缓存命中部分。

   评测配置：API 规划器搭配 DeepSeek V4.1 Flash（``deepseek-v4.1-flash-1017``，推理强度 ``high``，不加载任务记忆），动作模型使用冻结的 Pi0.5 权重 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``\ 。单回合上限为 100 轮规划、1800 秒超时（``--planner-timeout-s 1800``）；每个 Python 代码单元限时 120 秒，最多调用 100 次机器人工具。

   说明：本次评测未记录精确复跑所需的 RPent commit 和 Pi0.5 权重版本。

   .. list-table:: Code as Policy 模式在 LIBERO-PRO 上的 800 回合评测
      :header-rows: 1

      * - 任务套件
        - 成功率（成功/总数）
        - 平均总 Token（输入＋输出）
        - 平均耗时（秒）
        - 完整记录数（不含超时）
      * - Spatial Task
        - 96.00%（96/100）
        - 1,101,432.73
        - 568.99
        - 100
      * - Spatial Swap
        - 88.00%（88/100）
        - 1,589,221.57
        - 694.12
        - 97
      * - Object Task
        - 100.00%（100/100）
        - 435,436.86
        - 217.44
        - 100
      * - Object Swap
        - 98.00%（98/100）
        - 527,173.55
        - 263.90
        - 100
      * - Goal Task
        - 82.00%（82/100）
        - 1,860,923.92
        - 814.53
        - 98
      * - Goal Swap
        - 90.00%（90/100）
        - 1,951,382.73
        - 861.88
        - 100
      * - Long Task
        - 60.00%（60/100）
        - 3,345,833.40
        - 1,387.30
        - 100
      * - Long Swap
        - 54.00%（54/100）
        - 3,621,965.83
        - 1,515.42
        - 100
      * - 总体
        - 83.50%（668/800）
        - 1,804,839.68
        - 790.75
        - 795
