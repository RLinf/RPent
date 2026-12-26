交互使用
========

你可以在终端输入指令，也可以通过 Dashboard 在浏览器中提交任务、查看规划器输出、相机画面和动作记录。以下示例使用已完成 :doc:`../get_started/quickstart` 配置的 LIBERO；其他平台先按对应环境页完成安装。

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

在 LIBERO 动作执行期间规划
~~~~~~~~~~~~~~~~~~~~~~~~~~

在 Dashboard 运行 LIBERO 仿真评测时，在启动参数中加上 ``--async-tools``。可以使用 ``--planner api`` 并配置 API 模型，也可以用已登录的 ``--planner codex``。对话区会显示后台动作的排队、开始和结束状态。省略此参数时，规划器每次都等动作返回结果后再继续。

抓取或移动动作执行期间，规划器可以预先提交成功后的动作。预案和结果都到齐后，RPent 检查成功条件，满足才接着执行。条件不满足或反馈不足时，RPent 把动作结果和最新观测交回规划器，由它判断下一步。

后续条件不成立或环境结束任务时，RPent 会停止预案。中断或切换任务时，RPent 会取消排队动作，并等待正在执行的动作停止。

查看结果与结束会话
~~~~~~~~~~~~~~~~~~~~~~~~~~~

任务结束后，可回看动作时间线和视频；任务成功标准见对应环境页。保存路径会显示在运行输出中，规划器对话保存在该目录的 ``transcript_*.json`` 中。关闭网页不会停止后端服务；在启动终端按 Ctrl+C 结束会话。

默认只监听 ``127.0.0.1``。远程访问建议使用 :doc:`advanced_deployment` 中的 SSH 端口转发。
