交互使用
========

你可以在终端输入指令，也可以通过 Dashboard 在浏览器中提交任务、查看规划器输出、相机画面和动作记录。以下示例使用已完成 :doc:`../get_started/quickstart` 配置的 LIBERO；其他平台先按对应环境页完成安装。

终端 Dashboard
------------------------

在已配置好的 RPent 环境中，进入仓库根目录安装终端客户端。以下命令使用已安装的 LIBERO 和规划器启动本地会话。

.. code-block:: bash

   python -m pip install -e '.[tui]'
   rpent tui --robot libero --planner claude_code --model claude-opus-4-8

本地启动时，Dashboard 只监听回环地址，默认允许交互。退出终端界面会结束该会话。如果后端启动时需要单独确认，请按原流程单独启动 Dashboard。

连接已有会话时，请将下方示例地址替换为 Dashboard 启动时打印的地址。连接后默认只读，退出后服务继续运行。需要发送指令时加上 ``--interactive``。

.. code-block:: bash

   rpent tui --connect http://127.0.0.1:8080

输入 ``/`` 查看当前机器人的任务命令和可用回复，按 Tab 补全，按 Enter 提交。用 ``/messages`` 查看消息，输入 ``/withdraw ID`` 撤回排队中的消息。Esc 可清空输入或返回主界面。在主界面输入框为空且规划器忙碌时，按 Esc 会请求中断。

* 用 ``/status`` 查看组件状态和用量，``/check`` 检查模型连通性，``/model NAME`` 为下个任务指定模型。
* 点击动作或输入 ``/step N`` 查看详情。有录像时，``/video N`` 播放该动作，``/video`` 播放整段任务。用 ``/camera`` 切换相机。
* 用 ``/primitives`` 查看动作参数。允许手动控制时，``/primitive NAME JSON`` 会立即执行动作，参数须为 JSON 对象。连接真机时，该命令可能驱动机械臂。

拖动竖线调整左右分栏宽度，拖动横线调整相机画面和动作时间线的高度。终端会在本机记住布局，双击任意分割线即可恢复默认布局。

选中 Agentview 后，如果有录像，终端会在动作结束后自动回放，再显示最新相机画面。录像编号对应动作编号。输入 ``/live`` 可跳过回放。自动回放期间，如果规划器正在执行任务且主界面输入框为空，按 Esc 仍会请求中断任务。手动选择录像播放时，按 Esc 只退出回放。

全屏界面需要支持 UTF-8 的 POSIX 终端。Kitty 和 iTerm2 支持内嵌图像，其他终端用字符显示画面。加上 ``--plain`` 使用逐行输入，或用 ``--status`` 获取已有会话的单次快照。

.. _terminal-interaction:

终端交互（TUI）
---------------

在任务命令中添加 ``--tui`` 或 ``-t``，即可在终端输入指令。请使用支持交互输入的终端（TTY）。

.. code-block:: bash

   rpent --robot libero --suite libero_10_task --task 0 --seed 1 \
     --planner claude_code --model claude-opus-4-8 --tui

使用 ``claude_code``、``codex``、``gemini_cli`` 或 ``opencode`` 时，首次输入会预填任务指令，可编辑后按 Enter 提交，也可直接提交。输入 ``/help`` 查看命令，输入 ``/quit``、``/exit`` 或 ``/q`` 结束会话。

例如，Claude Code、Codex、Gemini CLI 或 OpenCode 正在执行任务，你想让它检查杯子的位置。可以按需要选择以下输入方式，输入后按 Enter：

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - 输入示例
     - 处理方式
   * - ``检查杯子的位置``
     - 将消息放到队尾，等待当前 agent 回合结束。一个回合可能包含多次工具调用，单次工具执行完不会立即发送这条消息。
   * - ``/interrupt``
     - 中断当前回合，然后发送队首消息。例如，“检查杯子的位置”已经排在队首时，就会发送它。
   * - ``/interrupt 先检查杯子的位置``
     - 中断当前回合，优先发送“先检查杯子的位置”，原有排队消息继续保留。

追加消息在原会话中处理，每个回合结束后发送一条。中断时，RPent 先取消并等待活动工具停止，再中断后端回合，确认停止后才发送消息。中断失败时，消息保持排队，需重试中断。已经完成的物理动作不会被撤销。

使用 ``api`` 规划器时，所选任务会自动开始；智能体回复后，终端接受后续指令并保留已有对话。输入 ``/exit`` 退出。例如：

.. code-block:: bash

   rpent --robot libero --suite libero_10_task --task 0 --seed 1 \
     --planner api --model anthropic:claude-opus-4-8 --tui

在 ``--policy-mode code --context-strategy reconstructed_history`` 下，``--tui`` 仅支持运行与中断初始任务，不支持运行中追加消息或任务结束后的多轮追问（见 :ref:`code-as-policy-stateless`\ ）。与默认 ``api`` 直接开始运行不同，``reconstructed_history`` 下的 ``api`` 在 ``--tui`` 中会先显示预填好初始任务指令的输入框，按 Enter 开始运行，输入 ``/interrupt`` 或 ``/quit`` 可取消。

模型认证配置见 :doc:`configure_planner`。``--tui`` 不能与 ``--dashboard`` 同时使用。真机配置及人工确认方式见 :doc:`../real_world_robots/franka` 和 :doc:`../real_world_robots/dual_franka`。

.. _dashboard-usage:

Dashboard
---------

Dashboard 支持 ``api``、``claude_code``、``codex``、``gemini_cli`` 和 ``opencode`` 规划器。在命令行传递 ``--planner`` 与 ``--model``，配置方式和普通运行一致，详见 :doc:`configure_planner`。

搭配 ``api`` 或 ``codex`` 规划器时，``--dashboard`` 也支持 ``--policy-mode code --context-strategy reconstructed_history``\ ，可用于运行并中断初始任务（交互限制见 :ref:`code-as-policy-stateless`\ ）。

启动并提交任务
~~~~~~~~~~~~~~~~~~~~~

加上 ``--dashboard`` 可启动长生命周期的本地 Dashboard Session。系统会自动选择一个空闲端口，并在终端输出访问 URL：

.. code-block:: bash

   rpent --robot libero --dashboard \
     --planner claude_code --model claude-opus-4-8

Session 配置全部来自命令行，打开地址后会直接进入实时监控。共享服务就绪后，输入以下命令启动 TaskRun：

.. code-block:: text

   /rpent-task libero_object_swap 2 0

每个 TaskRun 使用独立环境，VLA 和 SAM3 服务由 Session 复用。可通过新的 ``/rpent-task`` 启动或切换任务；运行中也可以提交追加消息，或按 Esc 请求中断。在终端按 Ctrl+C 可结束 Session。

使用 Claude Code、Codex、Gemini CLI 或 OpenCode 时，普通消息会排队等待当前 agent 回合结束。例如，想在任务运行中让规划器先检查杯子的位置：

1. 在输入框中输入“先检查杯子的位置”，按 Enter 提交，消息进入队列。
2. 若不想等待当前回合自然结束，在输入框中按 Esc 请求中断。
3. RPent 先取消并等待活动工具停止，再中断后端回合。确认停止后，自动发送队首消息，在原会话中继续。

Esc 不改变队列顺序；如果此前已有其他排队消息，会先发送那些消息。中断失败时不会发送新消息，需重试中断。成功执行 ``finish`` 后任务结束，不再发送排队消息。

``--dashboard`` 不能与 ``--tui`` 或 ``--env-endpoint`` 同时使用；外部 ``--am-endpoint`` 和 ``--sam3-endpoint`` 服务仍然可用。使用 ``--dashboard-language zh-cn`` 可切换中文 UI。

查看结果与结束会话
~~~~~~~~~~~~~~~~~~~~~~~~~~~

任务结束后，可回看动作时间线和视频；任务成功标准见对应环境页。保存路径会显示在运行输出中，规划器对话保存在该目录的 ``transcript_*.json`` 中。关闭网页不会停止后端服务；在启动终端按 Ctrl+C 结束会话。

默认只监听 ``127.0.0.1``。远程访问建议使用 :doc:`advanced_deployment` 中的 SSH 端口转发。
