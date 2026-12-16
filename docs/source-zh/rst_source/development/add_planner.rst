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

运行 R1 在线回合
--------------------

环境会话提供工具和初始观测后，可调用 ``run_r1_session``，让 Pydantic AI Agent 通过会话专属的 OpenAI Chat Completions 地址请求模型。调用方管理环境和 HTTP 客户端。

若训练端已负责调用模型，逐轮将回复传给 ``Episode.step``，关闭会话前调用 ``Episode.finish``。两种方式都通过 ``EpisodeConversation`` 校验工具调用、压缩上下文。这些规则只对 R1 会话生效。

会话初始信息包括系统提示词、用户任务、初始观测文本、环境名、OpenAI 工具定义和可选的相机名称。按相机顺序传入初始观测图像。异步回调 ``execute_batch`` 按模型输出顺序接收 ``(工具名, 参数字典)`` 列表，再按原顺序为每次调用返回 ``(结果字典, PNG 字节列表)``。结果字典必须包含 ``text`` 和布尔值 ``done``。只有回合结束时才能返回 ``reward``，且奖励必须是有限数值。

.. code-block:: python

   from rpent.r1.agent import run_r1_session
   from rpent.r1.conversation import EpisodeConversation

   # opening = dict(system_prompt=..., user_message=..., initial_observation=...,
   #                environment=..., tools=..., image_cameras=...)
   # await execute_batch([("view_env", {})]) -> [({"text": "...", "done": False}, [png])]
   async def run_episode(opening, images, execute_batch, base_url, client):
       history = EpisodeConversation.from_session(opening, images)
       return await run_r1_session(
           history=history,
           execute_batch=execute_batch,
           base_url=base_url,
           http_client=client,
           max_turns=32,
           max_tokens=8192,
           timeout_s=120,
       )

在会话中调用 ``result = await run_episode(opening, images, execute_batch, base_url, client)``。

默认每次回复只能调用一个工具。若要批量调用彼此独立的 ``segment`` 和 ``back_project``，在打开会话时将 ``max_parallel_read_calls`` 设为大于 1 的值。模型输出被截断或过滤时，回合结束，工具不会执行。任一调用无效时，整批跳过，模型有一次纠正机会。调用有效后，重试次数重置。

模型只回复文字时，回合以 ``planner_completed`` 结束。任务是否成功由环境判定。

环境结束回合时，回调返回 ``done=True``，并用布尔值 ``success`` 和 ``truncated`` 分别表示任务是否成功、是否达到环境步数上限。用 ``result.finish_result`` 读取环境结果，用 ``result.stop_reason`` 查看停止原因。

如果 ``opening`` 启用了 ``finalize_on_exit``，请在达到轮数或环境步数上限时检查任务结果。若任务尚未成功且仍无评测结论，请在关闭会话前调用一次 ``EpisodeClient.finalize_episode``。遇到协议错误时跳过评测。

示例中的 ``max_tokens=8192`` 将每次回复限制在 8,192 个 token 以内。R1 默认使用 65,536 个 token 的上下文窗口。估算的输入超过 48,000 个 token 时，保留开局信息、最近 2 条带图消息和最近 2 段推理。如果输入仍然过长，至少保留最近 6 条消息，并将工具调用和结果一起保留。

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
