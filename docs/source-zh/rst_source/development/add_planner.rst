添加规划器
===============

规划器负责调用模型、执行机器人工具并返回任务结果。接入新的后端有两种方式：直接对接 API 或 SDK 时，继承 ``Planner``；对接支持 ACP（Agent Client Protocol）的 CLI 时，继承 ``AcpPlanner`` 复用会话执行和交互逻辑。两种方式共用 RPent 工具包，完成实现后都需要注册并验证。

自定义规划器
--------------

接入模型 API 或 SDK 时，继承 ``Planner`` 并实现 ``solve``。

以下为接口示意，省略了模型请求和工具循环，不能直接作为实现运行。完整示例可参考 ``rpent/planner/api_loop.py``。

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
           # 每次工具调用都通过下面的接口执行：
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

任何规划器都必须：

1. 接收已经渲染好的 ``system_prompt`` 和 ``user_message``。
2. 从 ``toolkit.list_tools()`` 取得工具的 ``name``、``description`` 和 ``input_schema``，并通过 ``toolkit.execute_tool(name, arguments)`` 执行工具。
3. 将 ``ToolResult.to_text()`` 的文本和 ``ToolResult.images`` 中的 PNG 字节转换成模型 SDK 所需的格式。
4. 识别 ``ToolResult.data.get("_finish")``，并按 ``max_turns`` 等限制终止循环。
5. 用 ``PlannerResult`` 返回结束状态、消息、用量统计和错误信息。

规划器用 ``finish`` 请求结束运行。用 ``stop_reason`` 说明规划器为何停下，任务成败由环境判定。

探索模式（``--explore``）会沿用同一个环境。如果上一个会话的动作还在执行，新会话可能重复同一个动作，也可能根据过时的观测做决定。取消或出错后，只有 ``stop_info`` 中以下四项均为 ``True``，才能开启下一次会话。

- 每个动作的结果都已确认（``execution_certain``）。
- 所有工具结果都已送达（``result_delivery_complete``）。
- 上一个会话已完成清理（``cleanup_complete``）。
- 规划器允许开启新会话（``allow_new_session``）。

由于 RPent 的工具定义和提示词渲染流程保持不变，新增规划器无需修改工具或环境服务。接口参见 :doc:`architecture`；添加工具见 :doc:`add_primitive`。

ACP CLI 适配器
--------------

如果 CLI 已支持 ACP，可以复用 ``rpent/planner/utils/acp.py`` 中的 ``AcpPlanner``。继承后设置 ``backend`` 和显示名称 ``label``。在 ``_create_session`` 中准备启动命令、环境和工具策略，并返回 ``AcpSession``。

以下为接口示意，假设 CLI 支持 HTTP MCP 和 ACP 模型、推理强度选择器。使用前需替换占位命令 ``my-cli``，并补齐 CLI 特有的工具权限和轮数配置。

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
           # 在 root 或 env 中写入 CLI 配置：仅开放 tool_names 中的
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

完整示例见 ``rpent/planner/gemini_cli.py``，通过 ACP 管理会话，通过 HTTP MCP 调用 RPent 工具。

``AcpPlanner`` 负责会话管理、事件记录、连接探测、消息排队、中断及进程清理。适配器需按 CLI 的要求处理以下配置：

- MCP 接入：将地址传给 ``AcpSession(mcp_url=...)``，由共享驱动通过 ACP 注册 HTTP MCP 服务。
- 工具权限：使用 CLI 自身的配置，只开放已注册的 RPent 工具。
- 模型选择：使用 CLI 的 ACP 模型选择器时，才向 ``AcpSession`` 传入模型 ID。
- 认证：沿用 CLI 的认证配置。
- 推理强度：CLI 提供 ACP ``thought_level`` 选项时，将 ``reasoning_effort`` 传给 ``AcpSession``；否则使用 CLI 自身的配置项。

共享驱动按 RPent 工具调用次数执行 ``max_turns`` 限制，整个任务共用额度。

接入与验证
---------------

实现完成后，需要让 RPent 能构建规划器并检查连接。Dashboard 复用命令行选定的规划器，因此无需单独接入。两种实现的注册位置如下：

- 自定义 ``Planner``：在 ``rpent/planner/base.py`` 的 ``build_planner`` 中添加构建分支。在线后端还需在 ``rpent/planner/check.py`` 中注册到 ``CHECK_PLANNERS``，设置诊断超时和连接探测；CLI 从该列表生成在线规划器选项。自行配置模型服务的 CLI/SDK 规划器应加入 ``EXTERNALLY_CONFIGURED_PLANNERS``。
- ``AcpPlanner`` 适配器：在 ``rpent/planner/check.py`` 中加入 ``ACP_PLANNERS``，设置诊断超时，并在 ``build_planner`` 和 ``_check_acp`` 中选择对应的类。``ACP_PLANNERS`` 统一用于在线规划器注册和外部配置处理。

注册后，参考 ``tests/unit_tests/rpent/planner/`` 编写离线测试，覆盖工具调用、文本和图像返回、真实的 ``finish`` 调用、工具调用额度、错误结果、消息排队、中断及进程清理。离线测试通过后，再单独验证真实模型连接。

.. _deepseek-runtime-bridge:

使用 DeepSeek Harness 运行时
----------------------------

通过 SDK 桥接，可以让 GPT 模型（``openai-codex``）调用 RPent 工具。先按\ :ref:`登录指南 <deepseek-harness-login>` 完成登录，再将登录目录传给 ``rpent/planner/deepseek_config.py`` 中的 ``preflight_configuration``，检查模型。

- 用 ``rpent/planner/deepseek_tools.py`` 中的 ``_ToolBoundary`` 包装机器人的 Toolkit，传入本次会话的工具调用记录路径。再用 ``rpent/planner/utils/http_mcp_server.py`` 中的 ``HttpMcpServer(..., include_structured=True)`` 提供这些工具。模型接收文本和图像，RPent 保留完整结果，据此核对动作和 ``finish``。
- 为每个会话启动独立的 SDK 运行时，加载 ``rpent/planner/deepseek_bridge.mjs``。将 ``toolLedgerPath`` 设为上一步的记录路径，只启用当前机器人的工具，并将 ``maxParallelToolCalls`` 设为 1。完整配置见 ``tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py`` 中的 ``BridgeRun``，其中包含运行时补丁、工具名、模型选择和启动检查。
- 如果无法确认动作是否完成或结果是否送达，适配器应在发起下一个动作前结束会话并清理资源。

``infra-dsh`` 将 SDK 和配套运行时都固定为 ``0.2.1rc2``。两者均随包提供 MIT 许可证，运行时还附有第三方声明 ``THIRD_PARTY_NOTICES.md``。升级时先核对 SDK 配置启用的插件，再运行\ :ref:`离线运行时测试 <deepseek-runtime-tests>`。
