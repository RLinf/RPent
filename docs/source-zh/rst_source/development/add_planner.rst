添加规划器
===============

规划器负责调用模型、执行机器人工具并返回任务结果。接入新的 CLI 注册后端有两种方式：直接对接 API 或 SDK 时，继承 ``Planner``；对接支持 ACP（Agent Client Protocol）的 CLI 时，继承 ``AcpPlanner`` 复用会话执行和交互逻辑。这两种方式共用 RPent 工具包，完成实现后都需要注册并验证。若要在程序化或在线 RL 循环中直接对接 OpenAI 兼容端点，也可直接使用内置的 ``RolloutPlanner``，无需注册到 CLI。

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

对于无状态上下文策略，``build_context_planner(..., codex_transport=...)`` 与
``build_planner(..., codex_transport=...)`` 接受
``Literal["text", "items"] | None = None`` 用于选择 Codex 传输后端：
``None`` 或 ``"text"`` 构建 ``CodexTextBackend``\ （单轮展平输入），\
``"items"`` 构建 ``CodexItemsBackend``\ （通过
``request_to_responses_payload`` 与 ``thread/inject_items`` 注入结构化历史）。\
对非 ``"codex"`` 规划器或 ``"default"`` 上下文策略传入非 ``None`` 的
``codex_transport`` 会被拒绝。``CodexItemsBackend`` 要求 ``Request.items``
以 ``"user"`` ``Item`` 结尾，否则抛出 ``InvalidRequestError``\ 。

.. _rollout-planner:

Rollout 规划器
--------------

``RolloutPlanner``\ （``rpent/planner/rollout/``）直接基于任意兼容 OpenAI 接口的 ``AsyncOpenAI`` 客户端（如 vLLM、SGLang、OpenAI 或 RL 训练框架的 ``SessionServer``）运行多轮流式 rollout 循环，无需依赖 ``pydantic-ai``。它面向程序化 rollout 与在线 RL 评测，用来保持上下文前缀对 KV-cache 友好、在改动仿真状态前整批预检工具调用，并将破坏仿真场景的基础设施错误与可恢复的外部服务异常分开处理。

以下示意代码将 ``asolve`` 封装在协程中（同步调用请使用 ``solve``）；外层框架负责打开每回合的 :class:`~rpent.tools.toolkit.Toolkit`，并在多回合结束时关闭共享的 ``SceneCache``\ （例如通过 ``try/finally: cache.close()``）：

.. code-block:: python

   from openai import AsyncOpenAI
   from rpent.components.env.scene import SceneCache
   from rpent.planner.context import DEFAULT_PREFIX_COMPACTION
   from rpent.planner.rollout import RolloutPlanner

   planner = RolloutPlanner(
       client=AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY"),
       model="my-model",
       max_tokens=4096,
       context_strategy=DEFAULT_PREFIX_COMPACTION,
       context_window=64000,
       max_parallel_read_calls=4,
   )

   async def run_episode(
       toolkit,
       system_prompt: str,
       user_message: str,
       cache: SceneCache,
   ):
       return await planner.asolve(
           system_prompt=system_prompt,
           user_message=user_message,
           toolkit=toolkit,
           max_turns=32,
           scene_cache=cache,
       )

- **上下文策略与溢出重试**：``RolloutPlanner(context_strategy=..., context_window=...)`` 接受 ``BaseContextStrategy[MessageContext]`` 实例、``PrefixCompactionConfig``\ （如 ``DEFAULT_PREFIX_COMPACTION``\ ）或 ``None``\ 。传入 ``PrefixCompactionConfig`` 时自动包装为 ``PrefixCompactionStrategy``\ ；传入 ``PrefixCompactionStrategy`` 子类时直接保留原实例。``RolloutPlanner`` 将适配后的基准 ``system_prompt`` 与每轮渲染的 ``Request.system`` 分开维护。每轮向 ``build_request`` 传入 ``MessageContext(request, turn=..., tools=..., budget=..., current_tokens=..., force_compact=False, count_text=..., count_image_tokens=...)``\ 。``PrefixCompactionStrategy`` 会先裁剪较早的图像和推理内容，再按安全边界滑动窗口，保持工具调用与重试配对。若服务端返回 HTTP 400 上下文溢出错误，循环以 ``force_compact=True`` 触发一次强制压缩，要求 token 数严格净减少，再重试请求，避免重复压缩。作为对比，``ApiAgentLoop`` 继续使用原生的 ``pydantic_ai_harness.TieredCompaction``\ 。
- **批量预检与工具守卫**：每轮在任意调用到达仿真器前，都会通过 ``validate_tool_calls_batch``\ （对齐每个工具的严格 ``args_schema`` 契约，并支持通过 ``tool_guard_factory`` 注入 ``rpent.planner.rollout`` 中的 ``ToolGuard``）校验整批调用。与 CLI 规划器按工具调用总次数计数不同，``RolloutPlanner`` 的 ``max_turns`` 按模型回复轮数计数，并同时遵守 ``Toolkit.set_tool_budget()``。
- **故障边界与 Toolkit 钩子**：标准 ``Toolkit`` 子类可直接接入。给纯只读工具加上 ``@tool(readonly=True, parallel_batchable=True)`` 即可纳入 ``Toolkit.parallel_readonly_tools`` 并支持原子批量执行；子类还可按需覆写 ``initial_observation()``、``execute_readonly_batch()``\ （配合 ``readonly_batch_operation()``）、``episode_status()`` 和 ``argument_hints``。仿真器故障或执行结果不确定时，``result.stop_info["discard_scene"]`` 为 ``True`` 并丢弃 ``scene_cache``；由 ``episode_status()`` 上报的外部 ``service_errors`` 与网络层 ``RolloutModelError`` 均保持 ``discard_scene = False``，避免误杀健康场景缓存。
- **按需配置协议细节**：默认参数适配通用 OpenAI 兼容服务端（``preserve_finish_reason=False``、空的 ``tool_image_envelope``）。对接 SGLang 等服务端时可传 ``preserve_finish_reason=True``；需要对齐带 ``<tool_response>`` 图像包装训练的权重时，可从 ``rpent.planner.rollout`` 导入并传入 ``tool_image_envelope=TAGGED_TOOL_IMAGE_ENVELOPE``。
