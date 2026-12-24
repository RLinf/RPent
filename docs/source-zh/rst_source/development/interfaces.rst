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

规划器从 ``toolkit.list_tools()``\ （或 ``toolkit.list_specs()``、``toolkit.to_openai_tools()``）获取工具定义，并按 ``toolkit.planner_builtin_tools`` 决定是否注入适配器自带工具。随后通过 ``toolkit.execute_tool(name, input_dict)`` 执行单个工具调用，或用 ``toolkit.execute_readonly_batch(calls)`` 批量执行只读调用，并将结果传回模型。调用 ``finish`` 或用完任务的工具调用额度后，返回 ``PlannerResult``。

.. _planner-context:

规划器上下文
------------

Pydantic AI、OpenAI Chat Completions 与 Codex 各自接收不同的输入格式。为了避免同一套历史构造或压缩策略按后端重复实现，``rpent/planner/context/`` 定义了与后端无关的 ``Request`` 中间格式，并通过适配器统一转换。使用默认的 ``--context-strategy default`` 时，``load_strategy`` 返回 ``None``，对话历史仍由各规划器 SDK 自行管理。

按历史管理方式选择对应基类：

- ``BaseContextStrategy``：每轮通过 ``build_request`` 从结构化执行历史重新拼出完整 ``Request``，适合无状态长任务（例如支撑 :ref:`code-as-policy-stateless` 的 ``ReconstructedHistoryStrategy``）。
- ``BaseCompactionStrategy``\ （预留契约接口，仓库内尚无内置实现）：保留已有多轮对话，在接近 ``TokenBudget`` 上限时通过 ``compact_request`` 裁剪 ``Request``，适合带工具调用和推理过程的多轮循环。调用 ``compact_request`` 时可传入服务端实测的 ``current_tokens``；请求因超出上下文窗口被服务端拒绝、需要重试时，可传入 ``force=True`` 跳过常规阈值判断并强制执行一次压缩。``compact_request`` 对原 ``Request`` 裁剪后会返回裁剪后的 ``Request``，无需裁剪时返回 ``None``。

发送前先用 ``validate_request`` 校验工具调用配对和 ``max_input_tokens``，再通过 ``request_to_pydantic_ai``、``request_to_openai_messages``\ （预留适配器接口，仓库内尚无调用方）或 ``CodexTextBackend`` 转换为目标后端输入。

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
        - 同一 ``Item`` 内 ``call_id`` 不能重复；若设置 ``ToolCallPart.raw_arguments`` 用于原样回放，调用方需自行保证其为合法 JSON 且与 ``arguments`` 一致。
      * - ``tool``
        - ``ToolResultPart``、``TextPart``、``ImagePart``
        - 至少包含一个 ``ToolResultPart``，且每个 ``ToolResultPart`` 的 ``call_id`` 与 ``name`` 均须匹配前一条 ``assistant`` ``Item`` 中未返回的 ``ToolCallPart``。

   下一条 ``user`` 或 ``assistant`` ``Item`` 出现前，所有未返回的 ``ToolCallPart`` 必须配对完毕，且 ``Request.items`` 须以 ``user`` 或 ``tool`` 结尾。``validate_request`` 遇到结构或配对错误时抛出 ``InvalidRequestError``，在 ``estimate_request_tokens`` 超过 ``max_input_tokens`` 时抛出 ``InputTokenBudgetExceeded``。

   连续的 ``tool`` ``Item`` 在 ``request_to_pydantic_ai`` 中会合并为单个 ``ModelRequest``；在 ``request_to_openai_messages`` 中则会先输出全部 ``role="tool"`` 消息，再追加附带图像或文本的 ``role="user"`` 消息，并将 ``ThinkingPart`` 序列化为面向 DeepSeek / vLLM 风格接口的 ``reasoning_content`` 字段。``CodexTextBackend`` 则将文本、推理、工具调用、工具结果与图像展平为单轮输入。

工具集
------

工具会跨进程和规划器边界使用：规划器或远端 agent 需要读取工具定义并校验参数，但所在进程未必安装了机器人依赖，也不应为此启动仿真器。RPent 将工具层拆成无状态的 ``ToolSpec``、绑定处理函数的 ``Tool``，以及负责校验、调度和记录的 ``Toolkit``。

``ToolSpec``、``Tool`` 与 ``ToolResult``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

用 ``@tool`` 声明函数或方法后，``rpent/tools/`` 直接根据参数类型注解、Pydantic ``Field`` 约束和 Google 风格 docstring 生成 JSON Schema 与说明，不依赖任何规划器 SDK。每个 ``Tool`` 都通过 ``Tool.spec`` 提供无状态、不可变的 ``ToolSpec`` 契约：

- **参数校验**：``ToolSpec.validate(arguments, relation_validator=...)`` 依次检查严格 Pydantic 类型（提供 ``args_schema`` 时）、Draft 2020-12 JSON Schema 规则、有限数值以及可选的跨字段约束；失败时抛出 ``ToolValidationError``。
- **跨进程传输与模型导出**：``ToolSpec.to_wire()`` 与 ``ToolSpec.from_wire()`` 在 ``ToolSpec`` 和 JSON 兼容字典之间互转，用于跨进程传输；``ToolSpec.to_openai_schema()`` 输出 OpenAI 函数调用格式；``ToolSpec.bind(handler)`` 为 ``ToolSpec`` 绑定处理函数，生成可执行的 ``Tool``。
- **Schema 与转换定制**：``Tool.with_description()``、``Tool.with_schema()``、``Tool.with_handler()`` 和 ``Tool.wrap()`` 均返回新副本，不修改原对象。如果 ``with_schema()`` 改动了顶层参数名且未传入新的 ``args_schema``，会清除旧的 Pydantic 模型，改由 Draft 2020-12 直接按新 schema 校验；``Tool.wrap()`` 还可绑定 ``transform_args`` 与 ``transform_result`` 转换入参和返回值。
- **调度与观测采集标记**：``@tool(readonly=True)`` 标记工具为只读，允许与其他只读工具并发执行，并默认跳过动作后的状态采集。``capture_observation`` 可独立控制执行后是否调用 ``get_env_state``\ （为 ``None`` 时默认取 ``not readonly``）；``uncertain_on_error`` 标记执行失败时是否可能已改动外部状态。

处理函数返回 ``ToolResult(data=..., images=..., model_text=...)``：``data`` 保存结构化 JSON 数据（按需包含 ``error`` 或 ``_finish``），``images`` 保存 PNG 字节；需要给模型更精简的文本反馈时，可设置 ``model_text``，它会覆盖 ``ToolResult.to_text()`` 默认的 JSON 序列化输出。

注册、扩展钩子与执行调度
~~~~~~~~~~~~~~~~~~~~~~~~

在 ``robots/<robot>/toolkit.py`` 中继承 ``Toolkit``，用 ``add_tool`` 或 ``add_tools`` 注册工具：

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...

调用 ``super().__init__()`` 时须显式传入 ``memory``\ （``MemoryManager`` 或 ``None``）。``dashboard_events`` 默认为 ``NullDashboardEventSink()``，``state`` 默认为 ``None``；``include_common_tools=True`` 会自动注册 ``finish``，并在传入 ``memory`` 时注册记忆文件工具。无需公共工具时，传入 ``include_common_tools=False``。子类可将类属性 ``planner_builtin_tools`` 设为 ``False``，关闭规划器自动注入的内置工具（如 ``read_image``）。

规划器通过 ``list_tools()``、``list_specs()`` 或 ``to_openai_tools()`` 获取已注册工具。子类可按需覆写以下钩子定制校验、批处理、后处理与回合生命周期：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 钩子或方法
     - 职责
   * - ``validate_call`` / ``validate_tool_relations``
     - 通过 ``Tool.validate_arguments()`` 校验入参，并补充 JSON Schema 难以表达的跨字段约束。
   * - ``format_validation_error``
     - 将 ``ToolValidationError`` 转为面向模型的 ``ToolResult``\ （例如在 ``model_text`` 中附带简短的重试提示）。
   * - ``after_tool_result``
     - 在 JSON 序列化检查前统一处理单次或批量执行的 ``ToolResult``，并接收执行耗时。
   * - ``execute_readonly_batch`` / ``_dispatch_readonly_batch``
     - 在单次只读调度中并发执行多个 ``readonly=True`` 工具，按输入顺序返回结果且单项失败互不影响；覆写 ``_dispatch_readonly_batch`` 可合并同类后端请求。
   * - ``initial_observation`` / ``completion_result`` / ``finalize_episode``
     - 面向 rollout 运行器的可选回合钩子，默认返回 ``None``。

工具实现示例、``refresh_observation()`` 与 ``EnvState.save`` 见 :doc:`add_primitive`。

未设置 ``readonly=True`` 的工具按排队顺序独占执行，等待中的独占调用优先于新的只读调用。独占范围涵盖动作后的 ``get_env_state`` 观测采集（启用观测采集时），以及配置了 ``state`` 时的 Dashboard 事件发布。只读工具若更新共享缓存，应自行加锁同步。``EnvState.save`` 会串行写入产物文件。

``cancel_active_and_wait()`` 暂停接收新调用，向排队中和运行中的调用发送取消信号，并等待清理完成。长时间运行的处理函数应在安全边界检查 ``raise_if_cancelled()``。规划器清空旧请求后，调用 ``resume_calls()`` 恢复接收调用。``close()`` 永久停止接收调用，子类应先调用 ``super().close()``，再保存录像或释放资源。

进程间通信
----------

连接已启动的服务器，或编写 ``env_server`` / ``vla_server`` 服务端程序时，需要遵循以下通信约定。

客户端端点（在 ``add_cli_args`` 中暴露，并在适用的普通 CLI 或 Dashboard runtime 钩子中解析）：

.. code-block:: text

   [protocol://]host:port[/prefix]    # 未写协议时默认为 http

常见：``--env-endpoint``、``--am-endpoint``\ （支持 ``http://`` 与 ``https://``）。``http`` 为默认传输，走 ``POST /call`` 用 ``msgpack`` 传 NumPy 数组；若服务端仅支持 JSON，客户端会自动退回 JSON 传输。需要传输任意 Python 对象或大体积历史堆叠 NumPy 字典时可切到 ``socket``\ （带长度前缀的 pickle 数据帧）。pickle 不适合不可信输入，socket 只应连接可信端点。

环境和 VLA client 通常应分别继承 ``BaseEnvClient``、``BaseVLAClient``；服务端分别继承 ``BaseEnvFacade``、``BaseVLAFacade``，并通过 ``_register_rpc`` 注册扩展路由。这些基类在 ``RpcFacade`` 之上提供公共路由和锁。只有尚无专用基类的服务类型才直接继承 ``RpcFacade``。业务子类不必实现 ``healthz`` / ``shutdown``。

细节见 :doc:`add_robot` 中的 env_server 与 vla_server 章节。

WAM worker 使用 ``BaseWAMClient`` 和 ``BaseWAMFacade``，通过 ``--am-endpoint`` 连接。模型 adapter、控制匹配和生命周期见 :doc:`add_action_model`。
