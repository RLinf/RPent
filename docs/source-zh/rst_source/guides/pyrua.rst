.. _pyrua-mode:

使用 PyRUA 模式
================

在 PyRUA 模式下，规划器可以在同一段 Python 代码内根据返回结果继续调用机器人工具。在默认的 ``tools`` 模式下，工具结果会在模型调用轮次之间返回给规划器。

如何用 Python 组合机器人原语并筛选返回给规划器的观测，详见 `PyRUA-Lean 论文 <https://arxiv.org/abs/2610.01939>`_。

运行一个任务
------------

- 使用启用了 Landlock 和 seccomp 的 Linux 环境。
- 下载 `nono v0.82.0 <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_ 发布包，把其中的 ``nono`` 放进 ``PATH`` 中的一个目录。Ubuntu 上运行 ``sudo apt install libseccomp2`` 安装 worker 所需的 seccomp 库。
- 按 :doc:`../get_started/quickstart` 的前两步安装 LIBERO-PRO，下载仿真资源和模型权重。
- 配置 :ref:`Codex <planner-codex>`，用 ``rpent-check-llm --planner codex`` 检查连接。

用下面的命令运行 LIBERO-PRO Object Swap 套件的任务 2，随机种子为 0。``--policy-mode code`` 用于启用 PyRUA 模式。

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex \
     --policy-mode code --reasoning-effort low --output-dir ./runs/pyrua

运行结束后，在 ``./runs/pyrua/`` 下打开 ``transcript_*.json``。``environment_success`` 为 ``true`` 表示 LIBERO 判定任务成功。重跑本页的示例时，用 ``--output-dir`` 换一个目录，以便保留上一次的记录。代码和工具调用的保存位置见 :ref:`pyrua-run-records`。如果 Python worker 启动失败，见 :ref:`pyrua-troubleshooting`。

在命令行或 :doc:`Dashboard <dashboard>` 的启动命令中加上 ``--policy-mode code`` 即可启用 PyRUA，可选用 ``api``、``claude_code``、``codex``、``gemini_cli`` 或 ``opencode``。代码模式禁用任务记忆和配方导出（``*_recipe.jsonl``），传入 ``--planner flash`` 或 ``--explore`` 会报错。要使用这些功能，请切换到 ``--policy-mode tools``。参数列表见 :doc:`cli`。

跳过动作模型运行任务
--------------------

加上 ``--no-am`` 后，RPent 在本次运行中跳过动作模型，规划器可以调用机器人的原生控制工具。LIBERO 下使用 ``--no-am`` 必须指定 ``--libero-type standard``，选用 ``pro`` 或 ``plus`` 会在启动时报错。

快速入门安装的 ``robot-libero`` 组件同时包含标准 LIBERO 和 LIBERO-PRO。继续使用同一个 Python 环境和上面的 Codex 配置即可。安装细节见 :doc:`../simulators/libero`。

这个示例跳过动作模型，因此只需要 SAM3 权重。用 ``SAM3_CHECKPOINT_PATH`` 指定本地权重，由 RPent 启动 SAM3。也可以加上 ``--sam3-endpoint``，连接已有的 SAM3 服务。

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

在 ``./runs/pyrua-no-am/transcript_*.json`` 中查看 ``environment_success``，确认 LIBERO 的任务判定。在 ``./runs/pyrua-no-am/code_policy/calls.jsonl`` 中查看运动和夹爪调用。此模式下标准 LIBERO 的动作回复不附带图像，规划器需要新观测时会调用 ``view_env_state``，这些调用也保存在同一份日志中。

下表中的机器人和仿真环境也支持 ``--policy-mode code --no-am``。环境、感知和操作员控制的配置见表中的指南。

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

单臂 Franka、双臂 Franka 和 YAM 均可通过任务 0 验证 ``--no-am`` 下的原生运动和夹爪控制。单臂和双臂 Franka 的任务 1 使用 ``--no-am`` 会在启动时报错。命令行允许双臂 Franka 的任务 2 和 YAM 的任务 1、2 使用该选项，对应指南将这些分拣任务列为需要 VLA 的任务。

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

运行上限与沙箱
--------------

每段代码默认限时 120 秒，包含工具调用时间，最多可调用 100 次机器人工具。可用 ``--code-timeout-s`` 和 ``--code-max-calls`` 调整，超出调用次数会报错。``--max-turns`` 统计整个任务中规划器对 Python 工具和操作员工具的调用次数。代码内部的机器人工具调用计入该代码片段的额度。等待操作员复位场景或确认结果的时间不计入代码片段的限时。

代码可使用 Python 标准库和 NumPy，并在 ``scratch/`` 下写入文件。nono 限制 worker 对主机文件和网络的访问。Codex 的终端权限由 ``--codex-sandbox`` 单独设置。

后续代码片段可复用 Python 变量。超时或取消会清空变量，但已经执行的机器人动作仍然生效，因此继续运行前应先检查机器人状态。

LIBERO-PRO 评测结果
-------------------

PyRUA 模式在 LIBERO-PRO 评测中成功了 663 回合，总计 800 回合，成功率为 82.88%。评测覆盖 Spatial、Object、Goal 和 Long 的 task 与 swap 套件。每个套件运行任务 0–9，每个任务使用 seed 1–10。

每个回合只统计最后一次尝试。成功率以全部 800 回合为分母。记录中的 ``environment_success`` 为 ``true`` 表示 LIBERO 判定成功，未完成的回合（含超时）计为失败。各套件的成绩见 :doc:`评测成绩 <../leaderboard/performance>`。

每回合的平均耗时和平均总 Token 数按 786 条完整的最终记录计算，其中 663 条成功、123 条失败。14 次超时不纳入这两项平均值。耗时从服务就绪后计起，包含运行结束后的清理。输入 Token 包含缓存输入。汇总见 :doc:`耗时与 Token 开销 <../leaderboard/time-token-costs>`。

评测使用 API 规划器和 DeepSeek V4.1 Flash（``deepseek-v4.1-flash-1017``），推理强度为 high，不加载任务记忆。动作由 Pi0.5 执行，权重固定为 ``RLinf-Pi05-LIBERO-130-fullshot-SFT``。每回合最多规划 100 轮，每段 Python 代码限时 120 秒，最多调用 100 次机器人工具。

精确复跑还需核对原实验的 RPent 提交、Pi0.5 权重版本和回合超时设置。可用逐回合记录核算汇总成绩。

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

引用
----

.. code-block:: bibtex

   @misc{si2026fewertokensbetteraction,
     title={{Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14\% Higher Success Rate but 65\% Fewer Tokens}},
     author={Ruiyang Si and Jianxin Bi and Shunyu Yang and Rui Ni and Wenbo Huang and
             Qiang Wang and Shulong Jiang and Yintianrun Zhang and Feixiang Ruan and
             Kewei Zhang and Duomin Wang and Xiuyu Li and Haiwen Feng and Zhen Dong and
             Daquan Zhou},
     year={2026},
     eprint={2610.01939},
     archivePrefix={arXiv},
     primaryClass={cs.CV},
     url={https://arxiv.org/abs/2610.01939}
   }
