.. _pyrua-mode:
.. _code-as-policy-mode:

Code as Policy 模式
===================

**Code as Policy 模式**\ （``--policy-mode code``）让规划器编写 Python 代码控制机器人。每一轮中，规划器可以提交一段 Python 代码（cell），连续调用多个机器人工具，并直接根据返回结果做判断或循环；Python 变量会跨轮保留，直到超时或任务取消时才清空。默认的 ``tools`` 模式虽然也能在一轮里发出多个工具调用，但没有持久化状态，也无法在同一轮里根据前一步结果动态调整后续动作。相关代码策略思路可参考 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_\ 。

命令行和 :doc:`Dashboard <dashboard>` 均支持 Code as Policy 模式：``--policy-mode code`` 适配 ``api``\ 、``claude_code``\ 、``codex``\ 、``gemini_cli`` 和 ``opencode`` 规划器；:ref:`--policy-mode stateless <code-as-policy-stateless>` 适配 ``api`` 规划器。

Code as Policy 模式不支持任务记忆、动作序列导出、``--explore`` 和 ``--planner flash``\ ，这些场景请使用默认的 ``tools`` 模式。

代码执行结果默认附带工具返回的图像，传入 ``--no-images`` 可关闭；完整参数见 :doc:`命令行参考 <cli>`\ 。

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

.. _pyrua-no-am:
.. _code-as-policy-no-am:

不使用动作模型运行任务
----------------------

加上 ``--policy-mode code --no-am``\ （或 ``--policy-mode stateless --no-am``）后，RPent 不会启动动作模型服务，也会自动隐藏依赖动作模型的工具（例如 LIBERO 中的 ``pi0_pick`` 和 ``pi0_doubled``），只保留感知和原生控制工具。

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

.. _code-as-policy-stateless:

使用无状态模式运行任务
----------------------

``--policy-mode code`` 在一段持续对话中运行，由模型自行决定何时调用 ``python`` 工具；**无状态模式**\ （``--policy-mode stateless``）每轮都会向模型发起一次全新请求。每次请求包含任务说明、之前各段代码及其执行结果，以及最新观测（当前状态和相机图像）；模型每轮只提交一段 Python 代码，沙箱中的变量仍会跨段保留。

无状态模式适合上下文长度有限的模型，或按“单轮输入生成一段代码”方式训练的模型。无状态模式仅支持 ``--planner api``\ （其他规划器会报错拒绝）：

.. code-block:: bash

   export OPENAI_API_KEY="your-api-key"
   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner api --model openai-chat:glm-5.2 \
     --policy-mode stateless \
     --output-dir ./runs/code-as-policy-stateless

无状态模式的默认参数与限制如下：

- 默认启用 ``--max-turns 120``\ （整局可提交的代码段上限）、``--code-timeout-s 600``\ 、``--code-max-calls 32`` 和 ``--reasoning-effort high``\ 。
- ``--planner-timeout-s`` 默认不设整局时限；设置后，超时不再开始新一轮，正在执行的代码段由 ``--code-timeout-s`` 单独限时。
- 每轮模型请求的超时由环境变量 ``CELL_TIMEOUT_S`` 控制，默认 ``600`` 秒。
- ``--context-window`` 设置每轮输入的文本 token 估值上限（UTF-8 字节数除以 3，不含图像和工具 schema；默认 ``300000``），超出上限时本次运行会以 ``budget`` 结束（``stop_detail`` 记录 ``token_window_exceeded``）。

无状态模式默认使用 ``--reasoning-effort high``\ 。需要关闭模型思考时（例如模型按不带思考的方式训练），有两种做法：

- 服务端支持 OpenAI ``reasoning_effort`` 设为 ``none`` 时，直接传入 ``--reasoning-effort none``\ 。
- 服务端通过聊天模板开关控制思考时（例如 vLLM 或 SGLang 部署），传入 ``--model-settings '{"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'``\ 。``enable_thinking`` 为 ``false`` 时，RPent 会自动省略 ``reasoning_effort``\ 。

无状态模式默认强制模型每轮调用 ``python`` 工具。在 vLLM 或 SGLang 部署下，如果强制调用工具会破坏多行代码格式，可在 ``--model-settings`` 中设置 ``"tool_choice": "auto"``\ （仅无状态模式可用）。设为 ``"auto"`` 后，模型自行决定是否调用 ``python`` 工具，同时 RPent 会在系统提示词末尾补充 Python 工具调用格式说明：

.. code-block:: bash

   export OPENAI_API_KEY="EMPTY"
   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner api --model openai-chat:Qwen/Qwen3.8-27B \
     --base-url http://127.0.0.1:8000/v1 \
     --policy-mode stateless --no-am \
     --model-settings '{"tool_choice":"auto","extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
     --output-dir ./runs/code-as-policy-stateless-auto

无状态模式的运行记录保存在输出目录的 ``stateless/`` 下（沙箱执行日志仍位于 ``code_policy/``）：

- ``system_prompt.txt``：实际发送给模型的系统提示词。
- ``turn_*.json``：逐轮记录，包含 token 用量、提交尝试与代码段执行摘要。
- ``submissions/turn_*.py`` 和 ``submissions/turn_*.json``：每轮获准执行的 Python 源码与提交回执。
- ``report.json``：整局运行汇总，记录停止原因、代码段和工具调用计数、token 总量与耗时。

.. _pyrua-troubleshooting:
.. _code-as-policy-troubleshooting:

排查运行问题
------------

常见问题排查如下：

- **Python 沙箱启动失败。** 查看 ``code_policy/worker.stderr.log`` 中的报错，并在 RPent 主机上执行 ``nono --version``\ ，确认 ``nono`` 已正确安装且在 ``PATH`` 中。
- **代码执行超时或调用次数超限。** 查看对应的 ``code_policy/cell_*.json``\ 。每段代码默认限时 120 秒（包含工具调用耗时），最多调用 100 次机器人工具（``--policy-mode stateless`` 下默认为 600 秒、32 次），可通过 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整上限。

代码执行超时或被取消后，RPent 会终止 Python 进程、清空所有变量，并等待正在执行中的机器人工具调用返回。已完成的动作仍然生效，继续操作前请先检查机器人当前状态。

.. warning::

   终止 Python 进程无法立即停住实体机器人。遇紧急情况需要马上停止运动时，请按下硬件急停。

LIBERO-PRO 评测结果
-------------------

Code as Policy 模式在 LIBERO-PRO 全部 800 个回合中成功 668 次（83.50%），更多对比见 :doc:`评测成绩 <../leaderboard/performance>` 和 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`\ 。

.. dropdown:: 评测协议与各套件明细

   评测覆盖 Spatial、Object、Goal 和 Long 四个场景的 task 与 swap 共 8 个套件，每个套件运行任务 0–9、seed 1–10。

   每个回合仅取最后一次尝试，成功率以全部 800 回合为分母：``environment_success`` 为 ``true`` 计为成功，未完成回合（含超时）均计为失败。

   平均耗时与平均总 Token 数基于 795 条完整记录计算（668 条成功、127 条失败）；另有 5 个回合因达到单回合超时上限而未生成完整统计，不纳入这两项均值。耗时从服务就绪后开始计时，包含结束清理时间；输入 Token 已包含缓存命中部分。

   评测配置：API 规划器搭配 DeepSeek V4.1 Flash（``deepseek-v4.1-flash-1017``，推理强度 ``high``，不加载任务记忆），动作模型使用冻结的 Pi0.5 权重 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``\ 。单回合上限为 100 轮规划、1800 秒超时（``--planner-timeout-s 1800``）；每段 Python 代码限时 120 秒，最多调用 100 次机器人工具。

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
