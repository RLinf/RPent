添加规划器
==========

规划器负责调用模型、通过 ``Toolkit`` 执行机器人工具并返回 ``PlannerResult``。对接自定义 API 或 SDK 时继承 ``Planner``；对接支持 ACP（Agent Client Protocol）的 CLI 时继承 ``AcpPlanner`` 复用会话管理。工具 schema 与提示词渲染路径保持不变，新增规划器无需改动机器人或环境代码。

总览
----

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - 对比维度
     - 自定义 ``Planner``
     - ``AcpPlanner``\ （ACP CLI）
   * - 适用场景
     - 直接对接 Python API 或模型 SDK
     - 支持 ACP 与 HTTP MCP 的外部 CLI
   * - 基类与入口
     - ``rpent.planner.base.Planner``\ （实现 ``solve``\ ）
     - ``rpent.planner.utils.acp.AcpPlanner``\ （实现 ``_create_session``\ ）
   * - 注册位置
     - ``build_planner`` + ``CHECK_PLANNERS``\ （自行管理模型与认证配置时另加 ``EXTERNALLY_CONFIGURED_PLANNERS``\ ）
     - ``ACP_PLANNERS`` + ``build_planner`` + ``_check_acp``
   * - 参考实现
     - ``rpent/planner/api_loop.py``
     - ``rpent/planner/gemini_cli.py``

1. 实现 ``Planner``\ （自定义 API / SDK）
-----------------------------------------

继承 ``Planner`` 并实现 ``solve``。下方为接口示意（省略模型请求与对话循环），完整实现见 ``rpent/planner/api_loop.py``：

.. code-block:: python

   # rpent/planner/my_planner.py
   from rpent.planner.base import Planner, PlannerResult

   class MyPlanner(Planner):
       def solve(
           self,
           *,
           system_prompt,
           user_message,
           toolkit,
           max_turns,
           input_queue=None,
           dashboard_interaction=None,
       ):
           tools = toolkit.list_tools()
           # 使用 system_prompt、user_message 和 tools 调用模型。
           # 通过 Toolkit 执行工具调用：
           tool_result = toolkit.execute_tool(tool_name, arguments)
           ...
           return PlannerResult(
               finish_result=finish_result,
               messages=messages,
               stats=stats,
               error=error,
               stop_reason=stop_reason,
               stop_info=stop_info,
           )

每个 ``Planner`` 实现须满足五项要求：

1. 接收渲染完成的 ``system_prompt`` 和 ``user_message``。
2. 从 ``toolkit.list_tools()`` 读取工具的 ``name``、``description`` 和 ``input_schema``，并通过 ``toolkit.execute_tool(name, arguments)`` 执行工具。
3. 将 ``ToolResult.to_text()`` 与 ``ToolResult.images`` 中的 PNG 字节转换为目标模型 SDK 所需的输入格式。
4. 识别 ``ToolResult.data.get("_finish")``，并在调用 ``finish`` 或达到 ``max_turns`` 等上限时终止循环。
5. 通过 ``PlannerResult`` 返回结束状态、消息历史、用量统计、错误信息、``stop_reason`` 和 ``stop_info``。调用 ``finish`` 只表示结束规划，任务成功与否由环境或操作员判定。

.. dropdown:: 探索模式续跑契约（``stop_info``）

   探索模式（``--explore``）在多个会话间复用同一个环境。取消或报错后，只有规划器在 ``stop_info`` 中将以下四个标志全部设为 ``True``，RPent 才会开启下一轮会话：

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - ``stop_info`` 字段
        - 含义
      * - ``execution_certain``
        - 每一次已下发机器人动作的执行结果均已确认。
      * - ``result_delivery_complete``
        - 所有已完成的工具结果都已送达调用方。
      * - ``cleanup_complete``
        - 上一轮规划器会话已完成清理。
      * - ``allow_new_session``
        - 规划器允许复用当前环境继续下一轮会话。

2. 实现 ``AcpPlanner``\ （ACP CLI 适配器）
------------------------------------------

若目标 CLI 支持 ACP，可继承 ``rpent/planner/utils/acp.py`` 中的 ``AcpPlanner``，设置 ``backend`` 和 ``label``，并在 ``_create_session`` 中返回 ``AcpSession``。共享驱动统一负责会话生命周期、事件记录、连接探测、输入排队、取消、任务级 ``max_turns`` 额度与进程清理。

以下示意假设 CLI 支持 HTTP MCP 以及 ACP 模型和推理强度选择器；使用前替换占位命令 ``my-cli`` 并配置 CLI 工具权限（完整实现见 ``rpent/planner/gemini_cli.py``）：

.. code-block:: python

   # rpent/planner/my_cli.py
   from rpent.planner.utils.acp import AcpPlanner, AcpSession
   from rpent.planner.utils.agent_runtime import agent_environment

   class MyCliPlanner(AcpPlanner):
       backend = "my_cli"
       label = "My CLI"

       def _create_session(
           self,
           root,
           control,
           emit,
           stderr_path,
           *,
           mcp_url,
           tool_names,
           redact,
       ):
           env = agent_environment()
           # 在 root 或 env 中配置 CLI：只开放 tool_names 中的
           # RPent 工具，并关闭 CLI 原生的模型轮数限制。
           ...
           return AcpSession(
               command=["my-cli", "acp"],
               cwd=root,
               env=env,
               mcp_url=mcp_url,
               model=self._model,
               reasoning_effort=self._reasoning_effort,
               control=control,
               emit_event=emit,
               stderr_path=stderr_path,
               redact=redact,
           )

适配器只需配置四件事：

- **MCP 接入**：将 ``mcp_url`` 传入 ``AcpSession``，由共享驱动通过 ACP 注册 HTTP MCP 服务。
- **工具权限**：通过 CLI 自身配置，仅允许调用已注册的 RPent ``tool_names``。
- **模型与推理强度**：仅在 CLI 支持 ACP 模型或 ``thought_level`` 选择器时传入 ``model`` 和 ``reasoning_effort``，否则改用 CLI 自身参数或配置。
- **认证**：沿用 CLI 原生认证方式。

3. 注册与验证
-------------

Dashboard 自动复用命令行选择的规划器，只需完成一次注册：

- **自定义** ``Planner``：在 ``rpent/planner/base.py`` 的 ``build_planner`` 中新增分支；在线后端另在 ``rpent/planner/check.py`` 的 ``CHECK_PLANNERS`` 中配置诊断超时和连接探测（CLI 选项由此生成），自行管理模型与认证配置的后端加入 ``EXTERNALLY_CONFIGURED_PLANNERS``。
- **ACP CLI 适配器**\ （``AcpPlanner``）：在 ``rpent/planner/check.py`` 的 ``ACP_PLANNERS`` 中添加名称和超时，并在 ``build_planner`` 与 ``_check_acp`` 中绑定对应类。``ACP_PLANNERS`` 会自动处理在线注册与外部配置标记。

在 ``tests/unit_tests/rpent/planner/`` 下补充离线单元测试，覆盖工具调用、文本与 PNG 返回、``finish``、``max_turns`` 额度、异常、排队输入、取消与清理：

.. code-block:: bash

   pytest tests/unit_tests/rpent/planner -v

离线测试通过后，再通过 CLI 验证真实模型连接（例如 ``rpent --robot libero --suite libero_spatial --task 0 --planner my_planner``）。``Toolkit`` 调度规则见 :doc:`interfaces`，添加新工具见 :doc:`add_primitive`。
