核心接口
============

将新机器人或动作原语接入 RPent 时，需要实现以下接口。具体操作见 :doc:`add_robot`、:doc:`add_primitive`；代码目录与模块职责见 :doc:`architecture`。

机器人入口
----------

把包放到 ``robots/<robot>/`` 后，包的 ``__init__.py`` 会重导出 ``robot_spec.py`` 中实现的两个函数，供 ``main.py`` 调用：

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...
   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ): ...

``get_robot_spec`` 返回 ``RobotSpec``，其中你需要提供：

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 字段或钩子
     - 你要做什么
   * - ``name``
     - 机器人名，对应 ``--robot``。
   * - ``prompts``
     - ``PromptBundle``：``system`` 与 ``user`` 两套 prompt 工厂（见
       ``robots/<robot>/prompt_bundle.py``）。
   * - ``dashboard``
     - 可选的 Dashboard 描述。设为 ``None`` 时，该机器人不支持 Dashboard 控制；
       否则由该配置定义任务命令与字段、运行组件和图像通道。
   * - ``add_cli_args``
     - 注册本机器人的 CLI 参数（如 ``--suite``、``--env-endpoint``）。
   * - ``parse_config``
     - 校验参数并返回 ``RunConfig``；``recipe_tag``、``output_dir``、``prompt_vars``
       三项需由你正确填写（供 prompt 模板插值）。
   * - ``init_runtime``
     - 启动或连接全部 runtime components，或只处理指定名称的子集，并构造对应的
       ``runtime_kwargs``。普通 CLI 传 ``None``；Dashboard 从 spec 得到显式声明的 shared 和 unique 子集后分别传入。``DashboardEventSink`` 用于上报运行时状态。
   * - ``open_episode``
     - 可选的程序化回合入口，返回标准 ``Toolkit`` 上下文管理器，通常通过 ``episode_provider(__package__)`` 延迟接入，并可配合 ``rpent/components/env/scene.py`` 中的 ``SceneCache`` 在连续回合间复用仿真场景。

``get_toolkit`` 一般只需把 ``runtime_kwargs`` 传给机器人子类，``dashboard_events`` 和 ``config`` 由当前 runner 传入。常规机器人运行会构造一个 :class:`~rpent.memory.MemoryManager`\ （root 取自 ``config.prompt_vars["memory_dir"]``，未设置时回退到 ``get_memory_dir(robot_name)``）并传给 toolkit，记忆访问权限也在 ``MemoryManager`` 上配置。如果机器人还需要额外参数，可以继续声明 keyword-only 参数；例如 LIBERO 还使用 ``mode``、``attempts_per_session`` 和 ``state_output_dir``。

参考实现：``robots/libero/robot_spec.py``。

Planner
-------

多数用户使用内置的 ``api``、``claude_code``、``codex``、``gemini_cli`` 或 ``opencode``，见 :doc:`../guides/configure_planner`。自定义 planner 才需实现
``rpent.planner.base.Planner``：

.. code-block:: python

   def solve(
       self,
       *,
       system_prompt: str,
       user_message: str,
       toolkit: Toolkit,
       max_turns: int,
       input_queue=None,
       dashboard_interaction=None,
   ) -> PlannerResult: ...

规划器通过 ``toolkit.list_tools()`` 获取工具定义并传给模型，通过 ``toolkit.execute_tool(name, input_dict)`` 执行模型发出的工具调用，再将工具返回结果传给模型。调用 ``finish`` 或用完任务的工具调用额度后，返回 ``PlannerResult``。

.. _planner-context:

规划器上下文
------------

Pydantic AI、OpenAI Chat Completions 与 Codex 各自接收不同的输入格式。为了避免同一套历史构造或压缩策略按后端重复实现，``rpent/planner/context/`` 定义了与后端无关的 ``Request`` 中间格式，并通过适配器统一转换。使用默认的 ``--context-strategy default`` 时，``load_strategy`` 返回 ``None``，对话历史仍由各规划器 SDK 自行管理（例如 ``ApiAgentLoop`` 继续使用其原生的 ``pydantic_ai_harness.TieredCompaction``\ ）。

所有可插拔的上下文构造与压缩策略统一继承泛型 ``BaseContextStrategy[CtxT]``\ ，并实现 ``build_request(ctx: CtxT) -> Request``\ 。类属性 ``context_type`` 声明输入上下文类型，自动从泛型参数推断：

- ``BaseContextStrategy[TurnContext]``\ ：事件驱动策略，从结构化执行历史重建完整
  ``Request``\ （例如支撑 :ref:`code-as-policy-stateless` 的 ``StatelessPlanner``
  与 ``ReconstructedHistoryStrategy``\ ）。调用方传入 10 字段的 ``TurnContext``\ （
  ``turn``\ 、``task_prompt``\ 、``system_prompt``\ 、``events``\ 、
  ``observation``\ 、``limits``\ 、``budget``\ 、``extra_instruction``\ 、
  ``output_dir`` 和 ``memo``\ ），其中 ``limits: ExecutionLimits`` 为必填项，
  ``budget`` 为 ``TokenBudget(window: int)``\ 。已记录的执行单元在
  ``HistoryStore`` 中通过 ``CellRecord.thinking_parts`` 保存结构化推理片段，\
  供事件驱动的多轮策略回放使用。
- ``BaseContextStrategy[MessageContext]``\ ：消息压缩策略，裁剪已有多轮 ``Request``\ （例如 ``rpent/planner/context/prefix_compaction.py`` 中供 :ref:`rollout-planner` 使用的 ``PrefixCompactionStrategy``\ ，经 ``RolloutPlanner(context_strategy=..., context_window=...)`` 配置）。调用方传入 ``MessageContext(request, turn=0, tools=(), budget=None, current_tokens=None, force_compact=False, count_text=None, count_image_tokens=None)``\ 。服务端返回实测 token 数时填入 ``current_tokens``\ ；后端报上下文溢出、重试压缩时设 ``force_compact=True``\ ，跳过常规阈值检查。

``RolloutPlanner`` 将适配后的基准 ``system_prompt`` 与每轮渲染的 ``Request.system`` 分开维护，保留 ``PrefixCompactionStrategy`` 子类实例，并在 ``force_compact=True`` 时要求 token 数严格净减少。

发送前先用 ``validate_request`` 校验工具调用配对和 ``max_input_tokens``\ ，\
再通过 ``request_to_pydantic_ai``\ 、``request_to_openai_messages``\ （供
:ref:`rollout-planner` 使用）或 ``request_to_responses_payload``\ （返回
``ResponsesPayload(base_instructions, injected_items, final_user_item)``\ ，\
供 ``CodexItemsBackend`` 与 ``CodexTextBackend`` 使用）转换为目标后端输入。

.. dropdown:: Request 结构、配对校验与后端转换规则

   ``Request(system, items)`` 按顺序保存多条 ``Item``，每条 ``Item`` 包含一个角色与一组类型化 ``Part``：

   .. list-table::
      :header-rows: 1
      :widths: 16 38 46

      * - 角色
        - 允许的 ``Part``
        - 配对与结构规则
      * - ``user``
        - ``TextPart``、``ImagePart``
        - 承载用户输入与观测图像。
      * - ``assistant``
        - ``TextPart``、``ThinkingPart``、``ToolCallPart``
        - 同一 ``Item`` 内 ``call_id`` 不能重复；``ThinkingPart`` 包含 ``text``\ 、
          ``signature``\ 、``id``\ 、``provider_name`` 与 ``provider_details``\ （\
          冻结为 ``FrozenMapping`` 以保证深层不可变性与可序列化）；若设置
          ``ToolCallPart.raw_arguments`` 用于原样回放，调用方需自行保证其为合法
          JSON 且与 ``arguments`` 一致。
      * - ``tool``
        - ``ToolResultPart``、``TextPart``、``ImagePart``
        - 至少包含一个 ``ToolResultPart``，且每个 ``ToolResultPart`` 的 ``call_id`` 与 ``name`` 均须匹配前一条 ``assistant`` ``Item`` 中未返回的 ``ToolCallPart``。

   下一条 ``user`` 或 ``assistant`` ``Item`` 出现前，所有未返回的 ``ToolCallPart`` 必须配对完毕，且 ``Request.items`` 须以 ``user`` 或 ``tool`` 结尾。``validate_request`` 遇到结构或配对错误时抛出 ``InvalidRequestError``，在 ``estimate_request_tokens`` 超过 ``max_input_tokens`` 时抛出 ``InputTokenBudgetExceeded``。

   连续的 ``tool`` ``Item`` 在 ``request_to_pydantic_ai`` 中合并为单个
   ``ModelRequest``\ ，并保留 ``ThinkingPart`` 元数据（``id``\ 、``signature``\ 、
   ``provider_name`` 与 ``provider_details``\ ）。

   在 ``request_to_openai_messages`` 中，连续的 ``tool`` ``Item`` 会先输出全部
   ``role="tool"`` 消息，再追加附带图像或文本的 ``role="user"`` 消息。该适配器将
   ``ThinkingPart.text`` 序列化为面向 DeepSeek / vLLM 风格接口的
   ``reasoning_content`` 字段，并丢弃仅含 ``signature`` 或 ``provider_details``
   的 ``ThinkingPart``\ 。

   ``request_to_responses_payload`` 返回
   ``ResponsesPayload(base_instructions, injected_items, final_user_item)``\ ，\
   将末尾的 ``"user"`` ``Item`` 拆分为 ``final_user_item`` 供
   ``CodexItemsBackend`` 使用。转换 ``ThinkingPart`` 时，遇到
   ``provider_name=None`` 或非 OpenAI/Codex 提供商按 fail-closed 策略丢弃
   ``"encrypted_content"`` 与原生 ``"rs_"`` ID；遇到重复 ``"rs_"`` ID 时剥离
   ``"encrypted_content"``\ 。``CodexItemsBackend`` 要求 ``Request.items``
   以 ``"user"`` ``Item`` 结尾，否则抛出 ``InvalidRequestError``\ 。
   ``CodexTextBackend`` 则将文本、推理、工具调用、工具结果与图像展平为单轮输入。

工具集
------

RPent 将无状态工具契约（``ToolSpec``）、绑定处理函数的 ``Tool`` 与执行调度器（``Toolkit``）解耦，使规划器无需依赖规划器 SDK 即可读取和校验工具定义。

用 ``@tool`` 声明函数或方法后，参数类型注解、Pydantic ``Field`` 约束和 Google 风格 docstring 会自动生成工具 schema 与说明。每个 ``Tool`` 都通过 ``Tool.spec`` 暴露无状态 ``ToolSpec``\ （支持 ``validate()`` 参数校验与 ``bind(handler)`` 绑定执行实现）。注册前可用 ``with_handler()`` 替换处理函数，或用 ``wrap()`` 调整工具说明、schema 与入参，不修改原对象。处理函数返回 ``ToolResult(data=..., images=...)``：``data`` 保存 JSON 数据（按需包含 ``error`` 或 ``_finish``），``images`` 保存 PNG 字节。

在 ``robots/<robot>/toolkit.py`` 中继承 ``Toolkit``，用 ``add_tool`` 或 ``add_tools`` 注册工具：

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...

调用 ``super().__init__()`` 时须显式传入 ``memory``\ （``MemoryManager`` 或 ``None``）。``dashboard_events`` 与 ``state`` 均为可选；传入 ``include_common_tools=False`` 可跳过 ``finish`` 和记忆文件工具。

未设置 ``readonly=True`` 的工具按排队顺序独占执行，等待中的独占调用优先于新的只读调用。独占范围涵盖动作后的 ``get_env_state`` 观测采集，以及配置了 ``state`` 时的 Dashboard 事件发布。只读工具若更新共享缓存，应自行加锁同步。``EnvState.save`` 会串行写入产物文件。工具示例与 ``refresh_observation()`` 见 :doc:`add_primitive`。

需要单轮批量执行的纯只读工具可标记 ``parallel_batchable=True``，统一汇总在 ``Toolkit.parallel_readonly_tools`` 中。``execute_readonly_batch()`` 会在单次共享租约下原子执行整批调用；子类如需自定义批量执行逻辑，可调用 ``readonly_batch_operation()`` 获取同一租约。程序化 rollout 工具集还可按需覆写 ``initial_observation()``、``episode_status()`` 和 ``argument_hints``。

``cancel_active_and_wait()`` 暂停接收新调用，向排队中和运行中的调用发送取消信号，并等待清理完成。长时间运行的处理函数应在安全边界检查 ``raise_if_cancelled()``。规划器清空旧请求后，调用 ``resume_calls()`` 恢复接收调用。``close()`` 永久停止接收调用，子类应先调用 ``super().close()``，再保存录像或释放资源。

进程间通信
----------

连接已启动的服务器，或编写 ``env_server`` / ``vla_server`` 服务端程序时，需要遵循以下通信约定。

客户端端点（在 ``add_cli_args`` 中暴露，并在适用的普通 CLI 或 Dashboard runtime 钩子中解析）：

.. code-block:: text

   [protocol://]host:port[/prefix]    # 未写协议时默认为 http

常见：``--env-endpoint``、``--am-endpoint``\ （支持 ``http://`` 与 ``https://``）。``http`` 为默认传输，走 ``POST /call`` 用 ``msgpack`` 传 NumPy 数组；若服务端仅支持 JSON，客户端会自动退回 JSON 传输。需要传输任意 Python 对象或大体积历史堆叠 NumPy 字典时可切到 ``socket``\ （带长度前缀的 pickle 数据帧）。pickle 不适合不可信输入，socket 只应连接可信端点。

环境和 VLA client 通常应分别继承 ``BaseEnvClient``、``BaseVLAClient``；服务端分别继承 ``BaseEnvFacade``、``BaseVLAFacade``，并通过 ``_register_rpc`` 注册扩展路由。这些基类在 ``RpcFacade`` 之上提供公共路由和锁。只有尚无专用基类的服务类型才直接继承 ``RpcFacade``。业务子类不必实现 ``healthz`` / ``shutdown``。

提供原生动作的环境在 ``get_action_spec`` 中用 ``box_action_spec`` 返回结构化 JSON 规格（包含边界、控制器名称和坐标分段）。客户端工具集用 ``direct_action_tool`` 和可选的 ``segment_notes`` 渲染 ``execute_action`` 工具描述，更新说明时无需改动或重启环境服务端。

细节见 :doc:`add_robot` 中的 env_server 与 vla_server 章节。

WAM worker 使用 ``BaseWAMClient`` 和 ``BaseWAMFacade``，通过 ``--am-endpoint`` 连接。模型 adapter、控制匹配和生命周期见 :doc:`add_action_model`。
