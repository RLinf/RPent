.. _pyrua-mode:

使用 PyRUA 模式
================

加上 ``--policy-mode code`` 可启用 PyRUA 模式。规划器在同一轮内提交一段 Python 代码片段（cell），连续调用多个机器人工具，并根据返回结果做条件判断或循环；变量会在代码片段之间保留，直到超时或取消时清空。相比之下，默认 ``tools`` 模式虽可在一轮内发起多个调用，但无法保留 Python 状态，也不能在同一轮内按前一个调用的结果决定下一步。方法详见 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_\ 。

命令行和 :doc:`Dashboard <dashboard>` 均可使用 PyRUA，支持 ``api``\ 、``claude_code``\ 、``codex``\ 、``gemini_cli`` 和 ``opencode``\ 。

PyRUA 模式不支持任务记忆、动作序列导出、``--explore`` 和 ``--planner flash``\ ；需要这些功能时，请使用默认的 ``tools`` 模式。代码片段回复默认附带工具返回的图像，传 ``--no-images`` 可省略；完整选项见 :doc:`命令行参考 <cli>`\ 。

.. _pyrua-sandbox:

配置沙箱
--------

PyRUA 在 RPent 主机上通过 ``nono`` 沙箱限制 Python 代码访问主机文件和网络，需要启用了 Landlock 和 seccomp 的 Linux 主机。

在 x86-64 Ubuntu 上，用以下命令将 ``nono`` 安装到用户目录并检查版本：

.. code-block:: bash

   sudo apt install libseccomp2
   curl -fLO https://github.com/nolabs-ai/nono/releases/download/v0.82.0/nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz &&
   echo '2d81384d9025c7ff9c9e29b8f5e83d39cc6739ba37ba8a0c50fe50ceea4653de  nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz' | sha256sum --check &&
   tar -xzf nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz nono &&
   install -Dm755 nono "$HOME/.local/bin/nono" &&
   export PATH="$HOME/.local/bin:$PATH" &&
   nono --version

``export PATH`` 仅对当前终端生效；如需在新终端中持久生效，将 ``$HOME/.local/bin`` 加入 ``~/.bashrc``\ （或对应 shell 配置文件）。

其他 Linux 环境需安装发行版中提供 ``libseccomp.so.2`` 的软件包，再按 CPU 架构从 `nono v0.82.0 发布页 <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_ 下载对应的压缩包。

运行 LIBERO-PRO 任务
--------------------

先查阅 :doc:`../get_started/quickstart` 中的 GPU 要求，再按前两步安装 LIBERO-PRO、下载仿真资源和模型权重。在同一个虚拟环境中，配置 :ref:`Codex <planner-codex>` 并运行 ``rpent-check-llm --planner codex`` 检查连接。

下面运行 Object Swap 套件的任务 2，随机种子设为 0。RPent 会自动拉起 LIBERO-PRO、Pi0.5 和 SAM3 服务，并将提交的代码片段与工具调用写入 ``./runs/pyrua/code_policy/``\ 。每次运行用 ``--output-dir`` 指定新目录。

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/pyrua

.. _pyrua-run-records:

查看运行记录
------------

打开输出目录中的 ``transcript_*.json``\ ；若其中的 ``environment_success`` 为 ``true``\ ，表示 LIBERO 判定任务成功。

Python 执行记录保存在 ``code_policy/`` 下。

- ``cell_*.py`` 保存提交的代码；``cell_*.json`` 保存输出、异常和耗时。
- ``calls.jsonl`` 记录机器人工具调用、结果和耗时。
- ``scratch/`` 保存 Python 代码写入的文件。

.. dropdown:: 保存的代码片段示例（\ ``code_policy/cell_000001.py``\ ）

   .. code-block:: python

      state = robo.view_env_state(step=-1)
      pos = robo.segment(prompt="alphabet soup", camera="agentview")["world_xyz"]
      result = robo.move_to(xyz=[pos[0], pos[1], pos[2] + 0.08])
      if result.get("terminated"):
          robo.finish(status="success", summary="Task completed.")

.. _pyrua-no-am:

跳过动作模型运行任务
--------------------

同时指定 ``--policy-mode code --no-am`` 后，RPent 不再启动动作模型服务，并隐藏依赖动作模型的工具（在 LIBERO 中包括 ``pi0_pick`` 和 ``pi0_doubled`` 等），同时保留感知和原生控制工具。在 LIBERO 中，``--no-am`` 仅适用于标准 LIBERO（显式传 ``--libero-type standard``\ ，或省略该参数并配合标准套件由程序自动推断；``pro`` 和 ``plus`` 会报错）。

如果已按上文为 LIBERO-PRO 安装 ``robot-libero``\ ，直接沿用该环境即可。若尚未安装环境，按 :doc:`../get_started/quickstart` 的第一步安装 ``robot-libero``\ ，再配置 :ref:`沙箱 <pyrua-sandbox>`\ 、:ref:`SAM3 <libero-sam3>` 和 :ref:`Codex <planner-codex>`\ 。

下载标准 LIBERO 的仿真资源，再运行 Object 套件的任务 0，随机种子设为 0。

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

用 ``--no-am`` 运行标准 LIBERO 时，动作工具只返回状态数据、不附带图像；规划器需要查看移动后的画面时，会调用 ``view_env_state``\ 。

.. dropdown:: 其他支持跳过动作模型的机器人和仿真环境

   环境、感知和操作员配置见对应指南。

   - 仿真环境包括 :doc:`RoboDojo <../simulators/robodojo>`\ 、:doc:`RoboCasa365 <../simulators/robocasa>`\ 、:doc:`RoboTwin <../simulators/robotwin>`\ 、:doc:`RoboLab <../simulators/robolab>` 和 :doc:`EFE <../simulators/efe>`\ 。
   - :doc:`单臂 Franka <../real_world_robots/franka>`\ 、:doc:`双臂 Franka <../real_world_robots/dual_franka>` 和 :doc:`YAM <../real_world_robots/yam>` 均用任务 0 验证直接控制。单臂 Franka 任务 1 和双臂 Franka 任务 1 会在启动时拒绝 ``--no-am``\ ；双臂 Franka 任务 2 的指令允许直接控制，可以跳过动作模型。YAM 任务 1–2 实际仍依赖动作模型。

   .. warning::

      操作实体机器人前，先阅读对应指南的安全说明。需要立即停止机器人运动时，使用硬件急停。

.. _pyrua-troubleshooting:

排查运行问题
------------

- **Python 沙箱启动失败。** 查看 ``code_policy/worker.stderr.log`` 中的报错，并在 RPent 主机上运行 ``nono --version``\ ，确认 ``nono`` 已安装且在 ``PATH`` 中。
- **代码片段超时或调用次数超限。** 查看对应的 ``code_policy/cell_*.json``\ 。每个代码片段默认限时 120 秒（含工具调用），最多调用 100 次机器人工具。可用 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整。

代码片段超时或取消后，RPent 会终止 Python 进程、清空变量，并等待正在执行的机器人工具调用结束。已完成的动作仍然生效，继续前先检查机器人状态。

.. warning::

   Python 进程终止后，实体机器人仍可能继续运动。需要立即停止运动时，使用硬件急停。

LIBERO-PRO 评测结果
-------------------

PyRUA 在 LIBERO-PRO 全部 800 个回合中成功 668 次（83.50%）。参见 :doc:`评测成绩 <../leaderboard/performance>` 和 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`\ 。

.. dropdown:: 评测方法与各套件结果

   评测覆盖 Spatial、Object、Goal 和 Long 的 task 与 swap 套件。每个套件运行任务 0–9，每个任务使用 seed 1–10。

   每个回合只统计最后一次尝试。成功率以全部 800 回合为分母。记录中的 ``environment_success`` 为 ``true`` 表示 LIBERO 判定成功，未完成的回合（含超时）计为失败。

   每回合的平均耗时和平均总 Token 数按 795 条完整的最终记录计算，其中 668 条成功、127 条失败。5 个回合达到单回合时间上限，未生成完整的最终耗时和 Token 统计，不纳入这两项平均值。耗时从服务就绪后计起，包含运行结束后的清理。输入 Token 包含缓存输入。

   评测使用 API 规划器和 DeepSeek V4.1 Flash（``deepseek-v4.1-flash-1017``），推理强度为 high，不加载任务记忆。动作由 Pi0.5 执行，权重固定为 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``\ 。每回合最多规划 100 轮，用 ``--planner-timeout-s 1800`` 将单回合限时设为 1800 秒。每个代码片段限时 120 秒，最多调用 100 次机器人工具。

   本次评测未记录精确复跑所需的 RPent commit 和 Pi0.5 权重版本。

   .. list-table:: PyRUA 在 LIBERO-PRO 上的 800 回合评测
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
