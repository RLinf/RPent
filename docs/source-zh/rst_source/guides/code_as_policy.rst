.. _pyrua-mode:
.. _code-as-policy-mode:

Code as Policy 模式
===================

**Code as Policy 模式**\ （``--policy-mode code``）让规划器编写 Python 代码控制机器人。每一轮中，规划器可以提交一段 Python 代码单元（cell），连续调用多个机器人工具并直接根据返回结果做判断或循环。

每个代码单元在内置沙箱（``pydantic-monty``\ ，需 Python 3.11+）中独立执行，预加载机器人工具代理 ``robo`` 与事务性字典 ``memo``\ 。局部变量与函数不会跨轮保留，规划器可通过在 ``memo`` 中写入标准 JSON 值来跨单元传递状态（详情见 :ref:`code-as-policy-sandbox`\ ）。相比之下，默认的 ``tools`` 模式也能在一轮里发出多个工具调用并保留对话历史，但不提供 ``memo``\ ，也无法在同一轮里根据前一步结果动态调整后续动作。相关代码策略思路可参考 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_\ 。

``--policy-mode code`` 可搭配 ``--context-strategy`` 使用：

- ``--context-strategy default``\ （默认）：规划器自管理对话循环，命令行、``--tui`` 和 :doc:`Dashboard <dashboard>` 均支持，适配 ``api``\ 、``claude_code``\ 、``codex``\ 、``gemini_cli`` 和 ``opencode``\ 。
- ``--context-strategy reconstructed_history``\ ：每轮执行一个 Python 代码单元，并按结构化执行历史重建提示词，命令行、``--tui`` 和 :doc:`Dashboard <dashboard>` 均支持，适配 ``api`` 和 ``codex``\ （详见 :ref:`code-as-policy-stateless`\ ）。

``--policy-mode code``\ （无论搭配哪种 ``--context-strategy``\ ）均不支持任务记忆、动作序列导出、``--explore`` 和 ``--planner flash``\ ，这些场景请使用默认的 ``tools`` 模式。

``--context-strategy default`` 下工具返回的图像会随代码执行结果一并返回；``reconstructed_history`` 下仅附带最新观测图像。两种策略均可传入 ``--no-images`` 关闭图像。完整参数见 :doc:`命令行参考 <cli>`\ 。

运行任务（以 LIBERO-PRO 为例）
------------------------------

Code as Policy 模式适用于 RPent 支持的任意仿真环境或真实机器人，在原有运行命令中加上 ``--policy-mode code`` 即可启用（RoboCasa365 需使用双环境拆分部署，详见 :ref:`code-as-policy-robocasa`\ ）。下面以 LIBERO-PRO 为例演示完整流程。

由于 ``--policy-mode code`` 依赖 Python 3.11+，请先确认环境满足版本要求，再查看 :doc:`../get_started/quickstart` 中的 GPU 要求并按前两步安装 LIBERO-PRO、下载仿真资源和模型权重。接着在同一个虚拟环境中配置 :ref:`Codex <planner-codex>`\ ，运行 ``rpent-check-llm --planner codex`` 确认连通。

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

.. dropdown:: 代码示例（\ ``code_policy/cell_000001.py``\ ）

   .. code-block:: python

      state = robo.view_env_state(step=-1)
      pos = robo.segment(prompt="alphabet soup", camera="agentview")["world_xyz"]
      result = robo.move_to(xyz=[pos[0], pos[1], pos[2] + 0.08])
      if result.get("terminated"):
          robo.finish(status="success", summary="Task completed.")

如需记录模型请求、回复与工具调用，可使用 ``--record-trajectory``\ （详见 :doc:`flywheel`\ ）。

.. _pyrua-sandbox:
.. _code-as-policy-sandbox:

执行边界与限制
--------------

Code as Policy 模式在内置的 Python 沙箱（``pydantic-monty``）中执行代码，可在 Linux 与 macOS 上直接运行。Python 3.11+ 环境下会自动安装该依赖，无需手动配置沙箱。代码单元无法访问宿主机文件系统、宿主环境变量、网络或第三方库（如 NumPy）。

.. warning::

   停止代码执行无法立即停住实体机器人。遇紧急情况需要马上停止运动时，请按下硬件急停。

.. dropdown:: 沙箱能力与资源上限

   - **预加载对象**：``robo``\ （机器人工具代理）与 ``memo``\ （持久化 JSON 字典）。
   - **标准库与语法支持**：支持导入 ``math``\ 、``json``\ 、``re``\ 、``statistics``\ 、``collections``\ 、``itertools``\ 、``time``\ 、``random``\ 、``functools``\ 、``datetime``\ 、``copy``\ 、``bisect``\ 、``pathlib``\ （仅纯路径操作，不支持文件系统读写）等标准库模块；支持函数、lambda、类、集合、推导式、f-string 及 ``try/except/finally`` 等常规 Python 语法，暂不支持 ``del``\ （可用 ``dict.pop(...)`` 或切片替代）。调用 ``robo.finish(...)`` 会立即结束当前单元与任务，并跳过剩余代码（含 ``except``/``finally`` 块）。
   - **资源上限**：

     - 源码长度：``64 KiB``
     - 内存：``64 MiB``
     - 递归深度：``200``
     - 单单元累计 ``sleep``：最多 ``10 s``\ （若 ``--code-timeout-s`` 更短，则以其为上限）
     - 输出截断上限：``stdout`` 与 ``stderr`` 各 ``24 KiB``\ （超出部分标记为 ``\n[output truncated]``\ ）
     - ``memo`` 大小：``64 KiB``\ （键为字符串、值为标准 JSON 值的字典，不含 ``NaN``/``Inf``）
     - 单元超时：``--code-timeout-s``\ （``default`` 下默认 ``120 s``\ ，``reconstructed_history`` 下默认 ``600 s``\ ；限制纯 Python 执行耗时，并在每次 ``robo.*`` 调用边界及结束提交 ``memo`` 前检查；已开始的 ``robo.*`` 调用会正常完成，或由其自身超时/外部取消终止，随后代码单元立即以 ``outcome: "timed_out"`` 结束。Dashboard Stop 等外部中断会立即取消纯 Python 执行，并通过机器人工具包中断进行中的 ``robo.*`` 调用）
     - 机器人调用次数上限：``--code-max-calls``\ （``default`` 下默认 ``100`` 次机器人调用，``reconstructed_history`` 下默认 ``32`` 次机器人调用）

   - **状态回滚**：``memo`` 仅在单元正常结束或调用 ``robo.finish(...)`` 时原子提交。若发生未捕获异常、耗尽 ``--code-max-calls``\ 、超时或取消，``memo`` 会回滚，但已执行的机器人动作不会回滚。在 ``code_policy/cell_*.json`` 中，耗尽调用额度会记录为 ``outcome: "call_limit"``\ ；若 ``memo`` 值非法或超限，普通单元会以 ``outcome: "exception"`` 失败并回滚 ``memo``\ ，而调用 ``robo.finish(...)`` 会保留结束结果与上一份有效 ``memo``\ ，同时写入 ``memo_error``\ 。

.. _code-as-policy-stateless:

重建历史上下文策略
------------------

在长程任务中，原始工具日志和历史图像容易让对话上下文快速膨胀。启用 ``--policy-mode code --context-strategy reconstructed_history`` 后，RPent 每轮都会根据结构化执行历史从零重建确定性提示词，使提示词前缀保持稳定以复用 KV cache；同时每个代码单元仍在独立沙箱中执行，并通过事务性 ``memo`` 跨轮传递状态。

与默认的规划器自管理对话循环（``--context-strategy default``）相比，``reconstructed_history`` 的主要差异如下：

- **适用规划器与交互模式：** 支持 ``api`` 和 ``codex``\ （不支持 ``claude_code``\ 、``gemini_cli``\ 、``opencode``\ 、``flash`` 及需人工确认的真机任务）。可搭配 ``--tui`` 和 ``--dashboard`` 启动并中断初始任务，但不支持运行中追加消息或任务结束后的多轮追问。
- **每轮单个 Python 代码单元：** 每轮最多接受一次 ``python(code=...)`` 调用，同轮多余调用会被拒绝。使用 ``codex`` 时，每轮在临时线程中运行，并禁用 Codex 客户端工具与宿主机 skills，详见 :ref:`planner-codex-isolation`\ 。
- **按结构化历史重建提示词与上下文预算：** 每轮按任务说明、历史 Python 代码单元与结构化工具调用结果、最新观测从零拼装提示词，不携带原始 ``stdout``/``stderr`` 日志和历史图像。传入 ``--no-images`` 还会跳过每轮附带的当前观测图像，预算规则见下方“提示词结构与上下文预算”。

在 LIBERO-PRO 上使用 Codex 的示例命令：

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --policy-mode code --context-strategy reconstructed_history \
     --output-dir ./runs/reconstructed-history

.. dropdown:: ``reconstructed_history`` 默认参数覆盖

   ``--context-strategy reconstructed_history`` 会调整以下默认参数（用户显式传入的 CLI 参数始终优先）：

   .. list-table:: ``reconstructed_history`` 默认参数覆盖
      :header-rows: 1
      :widths: 30 25 45

      * - 参数
        - ``default``
        - ``reconstructed_history``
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
        - 整回合超时：``CODEX_TIMEOUT_S``\ （仅 ``codex``）、``CELL_TIMEOUT_S`` 或 ``1200``
        - 整回合墙钟上限保持不变。单轮超时默认 ``api`` 为 ``180`` 秒、``codex`` 为 ``300`` 秒，可通过 ``RPENT_TURN_TIMEOUT_S`` 覆盖。
      * - ``--reasoning-effort``
        - ``high``\ （``api``），``none``\ （``codex``）
        - ``high``\ （``api`` 与 ``codex`` 均为 ``high``）
      * - ``--codex-sandbox``
        - ``full-access``
        - ``read-only``
      * - ``--context-window``
        - 模型上下文长度，无法获取时回退至 200K（仅 ``api``）
        - ``api`` 优先检测模型上下文长度，无法获取时回退至 ``300000``；``codex`` 默认 ``300000``

.. dropdown:: 提示词结构与上下文预算

   每轮从零拼装提示词，按顺序包含以下三部分：

   - ``TASK``\ ：当前任务说明。
   - 历史代码单元与结果摘要：按执行顺序保留所有历史 Python 代码单元，以及每次 ``robo.*`` 工具调用的结构化返回结果（不含图像）。历史记录不重复写入环境状态，也不附带原始 ``stdout``/``stderr`` 日志。
   - ``CURRENT_CONTEXT``\ ：最新环境观测、当前 ``memo`` 状态、执行限制、剩余代码单元额度，以及未指定 ``--no-images`` 时的当前观测图像。

   ``reconstructed_history`` 策略每轮重建提示词时不截断历史。一旦超出 ``--context-window``\ （``codex`` 默认 ``300000``\ ，``api`` 优先检测模型上下文长度，无法获取时回退至 ``300000``），运行即直接以 ``token_window_exceeded`` 中止，确保提示词前缀与 KV cache 保持不变。

.. _pyrua-no-am:
.. _code-as-policy-no-am:

不使用动作模型运行任务
----------------------

加上 ``--policy-mode code --no-am``\ （也可搭配 ``--context-strategy reconstructed_history``）后，RPent 不会启动动作模型服务，也会自动隐藏依赖动作模型的工具（例如 LIBERO 中的 ``pi0_pick`` 和 ``pi0_doubled``），只保留感知和原生控制工具。

``--no-am`` 适用于 RPent 支持的多个仿真环境和真实机器人（各后端的环境、感知、操作员与安全说明请见对应指南）。

.. dropdown:: ``--no-am`` 支持的仿真环境与真实机器人

   - **仿真环境：** :doc:`标准 LIBERO <../simulators/libero>`\ 、:doc:`RoboDojo <../simulators/robodojo>`\ 、:doc:`RoboCasa365 <../simulators/robocasa>`\ 、:doc:`RoboTwin <../simulators/robotwin>`\ 、:doc:`RoboLab <../simulators/robolab>` 和 :doc:`EFE <../simulators/efe>`\ 。其中 LIBERO 仅标准版支持 ``--no-am``\ （可显式指定 ``--libero-type standard``\ ，或省略该参数并配合标准套件自动识别；``pro`` 和 ``plus`` 会报错）。RoboCasa365 运行 ``--policy-mode code``\ （含 ``--no-am``）时需采用双环境拆分 CLI 部署（详见 :ref:`code-as-policy-robocasa`\ ）。
   - **真实机器人：**

     - *任务 0 验证*：\ :doc:`单臂 Franka <../real_world_robots/franka>`\ 、:doc:`双臂 Franka <../real_world_robots/dual_franka>` 和 :doc:`YAM <../real_world_robots/yam>` 均可用任务 0 验证直接控制。
     - *更高任务*：单臂 Franka 和双臂 Franka 的任务 1 在启动时会拦截 ``--no-am``\ ；双臂 Franka 任务 2 允许直接控制，可不加载动作模型；YAM 任务 1–2 在 ``--no-am`` 下启动不报错，但实际完成任务仍需依赖动作模型。

下面以标准 LIBERO 为例演示无动作模型运行。如果已按上文为 LIBERO-PRO 安装了 ``robot-libero``\ ，直接沿用该环境即可；如果尚未配置环境，先按 :doc:`../get_started/quickstart` 第一步安装 ``robot-libero``\ ，再完成 :ref:`SAM3 <libero-sam3>` 和 :ref:`Codex <planner-codex>` 配置。

下载标准 LIBERO 仿真资源后，运行 Object 套件的任务 0（seed 0）：

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/code-as-policy-no-am

在标准 LIBERO 上启用 ``--no-am`` 后，动作工具只返回状态数据，不附带图像；规划器需要确认画面时，会主动调用 ``view_env_state``\ 。

.. _code-as-policy-robocasa:

RoboCasa365：双环境拆分部署（Python 3.10 与 3.11+）
---------------------------------------------------

仅 ``robot-robocasa`` 用户需要此步骤。由于 ``robot-robocasa`` 锁定 Python 3.10（``>=3.10,<3.11``），而 ``--policy-mode code`` 需要 Python 3.11+，通过 ``./rpent-install.sh install robot-robocasa`` 安装的单个虚拟环境无法直接运行 ``--policy-mode code``\ （含 ``--no-am``）。

.. dropdown:: 双环境拆分启动步骤（3 个终端）

   请先按 :doc:`../simulators/robocasa` 创建 ``.venv-robocasa``\ 、设置 ``ROBOCASA_ASSETS_PATH`` 并下载 RLDX 权重。随后在 RPent 仓库根目录下准备 Python 3.11+ 客户端环境，并在其中配置规划器（如参考 :ref:`Codex <planner-codex>` 运行 ``rpent-check-llm --planner codex``）：

   .. code-block:: bash

      uv venv --python 3.11 .venv-client
      uv pip install --python .venv-client/bin/python -e ".[planner]"

   请先在各终端设置空闲端口 ``ENV_PORT`` 与 ``VLA_PORT``\ （例如 ``export ENV_PORT=8100 VLA_PORT=8101``\ ），并确保服务端与客户端命令中的端口号一致。

   1. 在\ **终端 1**\ 中激活 Python 3.10 的 RoboCasa 环境（已设置 ``ROBOCASA_ASSETS_PATH``）并启动环境服务（在前台持续运行）：

      .. code-block:: bash

         source .venv-robocasa/bin/activate
         export ENV_PORT=8100
         python -m components.sim.robocasa.env_server \
           --task-name OpenDrawer --split target --seed 0 \
           --cuda-device 0 \
           --transport http --host 127.0.0.1 --port "$ENV_PORT"

   2. 在\ **终端 2**\ 中激活同一个 Python 3.10 环境并启动 RLDX 服务（在前台持续运行；使用 ``--no-am`` 时可跳过此步）。请将 ``/path/to/rldx-1-ft-rc365`` 替换为按 :doc:`../simulators/robocasa` 下载的本地 RLDX 权重路径：

      .. code-block:: bash

         source .venv-robocasa/bin/activate
         export VLA_PORT=8101
         python -m components.models.rldx.server \
           --model-path /path/to/rldx-1-ft-rc365 \
           --cuda-device 0 \
           --transport http --host 127.0.0.1 --port "$VLA_PORT"

   3. 等待每个已启动的服务输出 ``RPC server listening on ...``\ 。随后在\ **终端 3**\ 中（RPent 仓库根目录）激活 ``.venv-client``\ ，传入与服务端一致的 ``--task-name``\ 、``--split`` 和 ``--seed`` 连接 endpoint：

      .. code-block:: bash

         source .venv-client/bin/activate
         export ENV_PORT=8100 VLA_PORT=8101
         rpent --robot robocasa \
           --task-name OpenDrawer --split target --seed 0 \
           --env-endpoint "http://127.0.0.1:$ENV_PORT" \
           --am-endpoint "http://127.0.0.1:$VLA_PORT" \
           --planner codex --policy-mode code

      省略 ``--am-endpoint`` 并加上 ``--no-am`` 即可在不启动 RLDX 动作模型的情况下运行。

.. _pyrua-troubleshooting:
.. _code-as-policy-troubleshooting:

排查运行问题
------------

常见问题排查如下：

- **代码因沙箱或资源限制被拦截或失败。** 可查看 ``code_policy/cell_*.json`` 获取具体报错信息；允许导入的模块、``memo`` 规则与资源上限见 :ref:`code-as-policy-sandbox`\ 。
- **代码执行超时或调用次数超限。** 查看对应的 ``code_policy/cell_*.json`` 与 ``code_policy/calls.jsonl``\ 。``default`` 代码模式下每个 Python 代码单元默认限时 ``120 s``\ 、最多 ``100`` 次机器人调用，``--context-strategy reconstructed_history`` 下默认限时 ``600 s``\ 、最多 ``32`` 次机器人调用。单元超时限制纯 Python 执行耗时，并在 ``robo.*`` 调用边界及提交 ``memo`` 前检查；已开始的 ``robo.*`` 调用会正常完成（或由其自身超时/外部取消终止），随后代码单元以 ``outcome: "timed_out"`` 结束。可通过 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整上限。
- **Codex 因宿主机 MCP 配置拒绝启动**\ （``reconstructed_history``）。删除 Codex 配置中的 ``[mcp_servers.rpent]`` 以及未关闭的额外 ``mcp_servers``\ ，或使用独立的 ``CODEX_HOME`` 隔离用户配置。完整扫描路径与排查步骤见 :ref:`planner-codex-isolation`\ 。
- **运行触及上下文窗口预算**\ （``token_window_exceeded``）。预算校验规则见 :ref:`code-as-policy-stateless` 中的“提示词结构与上下文预算”。若模型支持更大上下文，可调高 ``--context-window``\ ，或传入 ``--no-images`` 减少每轮图像 token 占用。
- **运行未返回代码或多余工具调用被拒**\ （``no_code_budget`` / ``model_returned_without_code``）。``reconstructed_history`` 策略每轮最多接受一次 ``python(code=...)`` 调用，同轮多余调用会被拒绝。查看 ``transcript_*.json`` 可定位原因：非法工具提交重试耗尽会以 ``model_returned_without_code`` 终止，连续纯文本回复未调用工具则会以 ``no_code_budget`` 终止。

已执行的机器人动作永不回滚，继续前请先检查机器人当前状态。发生未捕获异常、耗尽 ``--code-max-calls``\ 、超时或被取消时，仅会回滚该单元对 ``memo`` 的修改。

LIBERO-PRO 评测结果
-------------------

Code as Policy 模式（``--policy-mode code``）在 LIBERO-PRO 全部 800 个回合中成功 668 次（83.50%）。该成绩来自旧版持久化进程运行时（含 NumPy 与完整标准库），基于 ``pydantic-monty`` 沙箱运行时的同等基准成绩暂未提供。更多对比见 :doc:`评测成绩 <../leaderboard/performance>` 和 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`\ 。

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
