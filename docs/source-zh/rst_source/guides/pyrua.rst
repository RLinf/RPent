.. _pyrua-mode:

使用 PyRUA 模式
================

PyRUA 模式下，规划器可在同一个 Python 代码片段中连续调用多个机器人工具，根据每次返回的结果决定下一步。默认的 ``tools`` 模式在模型调用之间返回工具结果。要用无状态规划器、不经动作模型直接执行 Python，见 :doc:`lento`\ 。

下面用 LIBERO-PRO 演示如何运行任务并查看记录。要在标准 LIBERO 上使用原生控制并保留 SAM3 感知，见 :ref:`pyrua-no-am`\ 。

如何用 Python 组合机器人原语并筛选返回给规划器的观测，详见 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_。

.. _pyrua-sandbox:

配置沙箱
--------

PyRUA 在独立的沙箱进程（worker）中执行规划器提交的 Python 代码。运行 RPent 的 Linux 主机需启用 Landlock 和 seccomp。沙箱限制 worker 访问主机文件和网络，Codex 的终端权限由 ``--codex-sandbox`` 单独设置。

在 x86-64 Ubuntu 上，用以下命令将 nono 安装到用户目录并检查版本：

.. code-block:: bash

   sudo apt install libseccomp2
   curl -fLO https://github.com/nolabs-ai/nono/releases/download/v0.82.0/nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz
   tar -xzf nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz nono
   install -Dm755 nono "$HOME/.local/bin/nono"
   export PATH="$HOME/.local/bin:$PATH"
   nono --version

其他 Linux 环境需安装发行版中提供 ``libseccomp.so.2`` 的软件包，再按 CPU 架构从 `nono v0.82.0 发布页 <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_ 下载对应的压缩包。

运行 LIBERO-PRO 任务
--------------------

在本机运行示例前，先准备仿真环境和规划器。

- 使用 NVIDIA GPU，驱动版本应与 PyTorch 的 CUDA 构建版本兼容。
- 按 :doc:`../get_started/quickstart` 的前两步安装 LIBERO-PRO，并下载仿真资源和模型权重。后续命令沿用这个环境。
- 配置 :ref:`Codex <planner-codex>`，用 ``rpent-check-llm --planner codex`` 检查连接。

运行 Object Swap 套件的任务 2，随机种子设为 0：

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/pyrua

运行结束后，查看 ``./runs/pyrua/transcript_*.json`` 中的 ``environment_success`` 字段，确认 LIBERO 的任务判定。重跑本页的示例时，用 ``--output-dir`` 指定新目录。

.. _pyrua-no-am:

跳过动作模型运行任务
--------------------

加上 ``--no-am`` 后，规划器可用机器人的原生控制工具。LIBERO 需选择 ``--libero-type standard``\ 。首次安装时，按 :doc:`../get_started/quickstart` 的第一步安装 ``robot-libero``\ ，再配置 :ref:`沙箱 <pyrua-sandbox>`\ 、:ref:`SAM3 <libero-sam3>` 和 :ref:`Codex <planner-codex>`\ 。也可用 ``--sam3-endpoint`` 连接已有的 SAM3 服务。

下载标准 LIBERO 的仿真资源，运行 Object 套件的任务 0，随机种子设为 0：

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

在 ``./runs/pyrua-no-am/transcript_*.json`` 中查看 ``environment_success``\ ，确认任务结果。标准 LIBERO 使用 ``--no-am`` 时，动作回复不附带图像。规划器可调用 ``view_env_state`` 获取图像。工具调用见 ``./runs/pyrua-no-am/code_policy/calls.jsonl``\ 。

下表中的机器人和仿真环境也支持 ``--policy-mode code --no-am``\ 。各后端的环境、感知和操作员配置见对应指南。

.. list-table::
   :header-rows: 1

   * - 机器人或仿真环境
     - ``--no-am`` 下可用的控制方式
   * - :doc:`RoboDojo <../simulators/robodojo>`
     - ARX-X5 原生控制。
   * - :doc:`RoboCasa365 <../simulators/robocasa>` 和 :doc:`RoboTwin <../simulators/robotwin>`
     - 脚本化运动和夹爪工具。
   * - :doc:`RoboLab <../simulators/robolab>`
     - DROID 原生控制。
   * - :doc:`EFE <../simulators/efe>`
     - 由已连接的 EFE 控制器提供工具。EFE 本身无需 RPent 动作模型。
   * - :doc:`单臂 Franka <../real_world_robots/franka>`、:doc:`双臂 Franka <../real_world_robots/dual_franka>` 和 :doc:`YAM <../real_world_robots/yam>`
     - 原生运动和夹爪工具，沿用各后端的操作员控制。

.. warning::

   操作实体机器人前，先阅读对应指南的安全和急停说明。需要立即停止机器人运动时，请使用硬件急停。

单臂 Franka、双臂 Franka 和 YAM 都可用任务 0 验证原生控制。单臂和双臂 Franka 的任务 1 需要动作模型，双臂 Franka 的任务 2 支持直接控制。YAM 的分拣任务 1、2 按 :doc:`YAM 指南 <../real_world_robots/yam>` 配置 VLA。

支持的规划器与模式
------------------

命令行和 :doc:`Dashboard <dashboard>` 均可用 ``--policy-mode code`` 启用 PyRUA，支持 ``api``\ 、``claude_code``\ 、``codex``\ 、``gemini_cli`` 和 ``opencode``\ 。PyRUA 会停用任务记忆和动作序列导出，也会拒绝 ``--explore`` 和 ``--planner flash``\ 。这些功能请用默认的 ``tools`` 模式。参数见 :doc:`命令行参考 <cli>`\ 。

.. _pyrua-run-records:

查看运行记录
------------

在 ``--output-dir`` 指定的运行目录中打开 ``code_policy/``。

.. list-table::
   :header-rows: 1

   * - 路径
     - 内容
   * - ``cell_*.py`` 和 ``cell_*.json``
     - 提交的代码和执行结果，包括输出与异常。
   * - ``calls.jsonl``
     - Python 发起的机器人工具调用及其结果和耗时。
   * - ``worker.stderr.log``
     - 启动和运行诊断。
   * - ``scratch/``
     - 代码在本次会话中写入的文件。

.. _pyrua-troubleshooting:

排查运行问题
------------

Python worker 启动失败时，先查看 ``worker.stderr.log`` 里的沙箱报错。再到 RPent 主机上运行 ``nono --version`` 检查版本。

如果代码片段超时或工具调用次数超限，打开对应的 ``cell_*.json`` 查看报错。下次运行时可用 ``--code-timeout-s`` 或 ``--code-max-calls`` 调整上限。

运行上限与代码片段结果
----------------------

每个代码片段默认限时 120 秒，包含机器人工具调用时间，最多调用 100 次机器人工具。可用 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整。``--max-turns`` 统计规划器调用 Python 工具和操作员工具的次数。操作员请求在片段限时之外执行。

worker 通过 ``robo`` 对象提供机器人工具。代码片段可以使用 Python 标准库和 NumPy，在 ``scratch/`` 中写文件，也可以在结果中附带工具返回的图像。用 ``--no-images`` 关闭图像回复。

后续代码片段可复用 Python 变量。``robo.finish(...)`` 成功后会结束会话并清空变量。超时或取消也会清空变量，并等待正在执行的机器人工具调用结束。已执行的动作仍然生效，因此继续前先检查机器人状态。

.. dropdown:: 在 Python 中调用外部 MCP 工具

   规划器的 Python API 参考列出已注册的 :doc:`MCP 工具 <../toolkits/mcp>`\ 、调用写法和关键字参数。工具名含连字符或以数字开头时，参考会给出按名称查找的写法。例如，无参数工具可写成 ``getattr(robo, "3d-dock__read-status")()``\ 。

LIBERO-PRO 评测结果
-------------------

PyRUA 模式在 LIBERO-PRO 的 800 个回合中成功了 663 个，成功率为 82.88%。参见 :doc:`评测成绩 <../leaderboard/performance>` 和 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`\ 。

.. dropdown:: 评测方法与各套件结果

   评测覆盖 Spatial、Object、Goal 和 Long 的 task 与 swap 套件。每个套件运行任务 0–9，每个任务使用 seed 1–10。

   每个回合只统计最后一次尝试。成功率以全部 800 回合为分母。记录中的 ``environment_success`` 为 ``true`` 表示 LIBERO 判定成功，未完成的回合（含超时）计为失败。

   每回合的平均耗时和平均总 Token 数按 786 条完整的最终记录计算，其中 663 条成功、123 条失败。14 次超时不纳入这两项平均值。耗时从服务就绪后计起，包含运行结束后的清理。输入 Token 包含缓存输入。

   评测使用 API 规划器和 DeepSeek V4.1 Flash（``deepseek-v4.1-flash-1017``），推理强度为 high，不加载任务记忆。动作由 Pi0.5 执行，权重固定为 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``。每回合最多规划 100 轮，每段 Python 代码限时 120 秒，最多调用 100 次机器人工具。

   本页汇总评测结果。精确复跑还需原始 RPent commit、Pi0.5 权重版本和单回合超时设置，现有评测摘要未提供这些信息。

   .. list-table:: PyRUA 在 LIBERO-PRO 上的 800 回合评测
      :header-rows: 1

      * - 任务套件
        - 成功率（成功/总数）
        - 平均总 Token（输入＋输出）
        - 平均耗时（秒）
        - 完整记录数（不含超时）
      * - Spatial Task
        - 95.00%（95/100）
        - 1,104,045.70
        - 567.25
        - 99
      * - Spatial Swap
        - 87.00%（87/100）
        - 1,550,259.47
        - 663.28
        - 94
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
        - 79.00%（79/100）
        - 1,775,835.65
        - 769.18
        - 93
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
        - 82.88%（663/800）
        - 1,791,802.63
        - 781.98
        - 786
