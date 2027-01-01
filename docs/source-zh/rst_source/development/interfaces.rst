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
     - 可选的 Dashboard 描述。设为 ``None`` 时，该机器人不支持 Dashboard 控制；否则由该配置定义任务命令与字段、运行组件和图像通道。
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

Pydantic AI、OpenAI Chat Completions 与 Codex 各自接收不同的输入格式。为了避免同一套历史构造或压缩策略按后端重复实现，``rpent/planner/context/`` 定义了与后端无关的 ``Request`` 中间格式，并通过适配器统一转换。使用默认的 ``--context-strategy default`` 时，``load_strategy`` 返回 ``None``，对话历史仍由各规划器 SDK 自行管理。

按历史管理方式选择对应基类：

- ``BaseContextStrategy``：每轮通过 ``build_request`` 从结构化执行历史重新拼出完整 ``Request``，适合无状态长任务（例如支撑 :ref:`code-as-policy-stateless` 的 ``ReconstructedHistoryStrategy``）。
- ``BaseCompactionStrategy``：保留已有多轮对话，在接近 ``TokenBudget`` 上限时通过 ``compact_request`` 裁剪 ``Request``，适合带工具调用和推理过程的多轮循环（例如 ``rpent/planner/context/prefix_compaction.py`` 中供 :ref:`rollout-planner` 使用的 ``PrefixCompactionStrategy``）。调用 ``compact_request`` 时可传入服务端实测的 ``current_tokens``；请求因超出上下文窗口被服务端拒绝、需要重试时，可传入 ``force=True`` 跳过常规阈值判断并强制执行一次压缩。``compact_request`` 触发裁剪时返回新的 ``Request``，无需裁剪时返回 ``None``。

发送前先用 ``validate_request`` 校验工具调用配对和 ``max_input_tokens``，再通过 ``request_to_pydantic_ai``、``request_to_openai_messages``\ （供 :ref:`rollout-planner` 使用）或 ``CodexTextBackend`` 转换为目标后端输入。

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

RPent 将无状态工具契约（``ToolSpec``）、绑定处理函数的 ``Tool`` 与执行调度器（``Toolkit``）解耦，使规划器无需依赖规划器 SDK 即可读取和校验工具定义。

用 ``@tool`` 声明函数或方法后，参数类型注解、Pydantic ``Field`` 约束和 Google 风格 docstring 会自动生成工具 schema 与说明。每个 ``Tool`` 都通过 ``Tool.spec`` 暴露无状态 ``ToolSpec``\ （支持 ``validate()`` 参数校验与 ``bind(handler)`` 绑定执行实现）。注册前可用 ``with_handler()`` 替换处理函数，或用 ``wrap()`` 调整工具说明、schema 与入参，不修改原对象。处理函数返回 ``ToolResult(data=..., images=...)``：``data`` 保存 JSON 数据（按需包含 ``error`` 或 ``_finish``），``images`` 保存 PNG 字节。

可以通过 ``ToolProvider`` 配合 ``Toolkit.mount()`` 组合工具集，也可以继续在 ``robots/<robot>/toolkit.py`` 中继承 ``Toolkit``，并用 ``add_tool``、``add_tools``、``replace_tool`` 或 ``remove_tool`` 注册与定制工具。顶层装配入口（例如 ``rpent.robots.base.get_toolkit`` 在挂载外部 MCP 服务之后）会调用 ``freeze()`` 冻结工具清单，再渲染 Prompt 或包裹 ``CodePolicyTools``；各机器人自身的 ``get_toolkit()`` 应返回未冻结的实例，以便外层继续挂载外部 MCP 工具：

.. code-block:: python

   def mount(self, provider: ToolProvider, *, prefix: str | None = None, sep: str = "_", include=None, exclude=None, replace: bool = False) -> tuple[str, ...]: ...
   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...
   def replace_tool(self, old_name: str, new_tool: Tool) -> None: ...
   def freeze(self) -> tuple[Tool, ...]: ...

调用 ``super().__init__()`` 时须显式传入 ``memory``\ （``MemoryManager`` 或 ``None``）。``dashboard_events``、``state``、``image_delivery``\ （``"all"``、``"primary_only"``、``"tool_only"`` 或 ``"none"``）与 ``hooks``\ （如 ``ObservationToolProvider`` 实现的 ``EpisodeHooks`` 协议）均为可选；传入 ``include_common_tools=False`` 可跳过 ``finish`` 和记忆文件工具。

组合式机器人应显式挂载各自所需的 Provider（例如 ``robots/metaworld/adapter.py`` 中依次挂载 ``ObservationToolProvider``、``MotionToolProvider``、``PerceptionToolProvider`` 与 ``ActionModelProvider(namespace, *tools, model=..., env=..., check_cancelled=..., episode_state=...)``），并调用 ``capture_initial_state()`` 记录第 0 步初始状态。

Provider 对外部注入的 RPC 客户端只做借用；由运行时入口在停止守护进程前通过 ``close_runtime_clients`` 统一关闭 ``init_runtime`` 创建的客户端。

调度与观测采集由 ``ToolSpec`` 上三个正交字段控制：``readonly``\ （是否不修改外部状态）、``lock_group`` + ``exclusive``\ （按组加锁，如 ``"robot"``、``"workspace"``，MCP 等外部工具设为 ``None`` 可无锁并发；``exclusive=True`` 要求非空 ``lock_group``）以及 ``observation_mode``\ （``"none"``、``"auto"`` 或 ``"full"``，非 ``"none"`` 要求 ``exclusive=True`` 且 ``lock_group="robot"``）。同一锁组内，等待中的独占调用优先于新的共享读调用，独占范围涵盖动作后的 ``get_env_state`` 观测采集及 Dashboard 事件发布。默认仅 ``lock_group="robot"`` 的非只读调用失败才标记 ``execution_uncertain=True``\ （工作区以及 MCP 等无锁外部工具的错误不会误判机器人状态未知，除非显式设置 ``uncertain_on_error=True``）。只读工具若更新共享缓存，应自行加锁同步。``EnvState.save`` 会串行写入产物文件。工具示例与 ``refresh_observation()`` 见 :doc:`add_primitive`。

需要单轮批量执行的纯只读工具可标记 ``parallel_batchable=True``，统一汇总在 ``Toolkit.parallel_readonly_tools`` 中。``execute_readonly_batch()`` 按调用顺序执行，并将相邻且属于同一 ``lock_group`` 的调用合并到一次共享租约下；子类如需自定义批量执行逻辑，可调用 ``readonly_batch_operation()`` 获取锁组租约。程序化 rollout 工具集还可按需覆写 ``initial_observation()``、``episode_status()`` 和 ``argument_hints``。

``cancel_active_and_wait()`` 暂停接收新调用，向排队中和运行中的调用发送取消信号，并等待清理完成。长时间运行的处理函数应在安全边界检查 ``raise_if_cancelled()``。规划器清空旧请求后，调用 ``resume_calls()`` 恢复接收调用。``close()`` 会幂等地停止接收新调用、排空在途操作，并按挂载逆序关闭所有 ``ToolProvider``；子类应先调用 ``super().close()``，再保存录像或释放自有资源。

进程间通信
----------

连接已启动的服务器，或编写 ``env_server`` / ``vla_server`` 服务端程序时，需要遵循以下通信约定。

客户端端点（在 ``add_cli_args`` 中暴露，并在适用的普通 CLI 或 Dashboard runtime 钩子中解析）：

.. code-block:: text

   [protocol://]host:port[/prefix]    # 未写协议时默认为 http

常见：``--env-endpoint``、``--am-endpoint``\ （支持 ``http://`` 与 ``https://``）。``http`` 为默认传输，走 ``POST /call`` 用 ``msgpack`` 传 NumPy 数组；若服务端仅支持 JSON，客户端会自动退回 JSON 传输。需要传输任意 Python 对象或大体积历史堆叠 NumPy 字典时可切到 ``socket``\ （带长度前缀的 pickle 数据帧）。pickle 不适合不可信输入，socket 只应连接可信端点。

环境和 VLA client 通常应分别继承 ``BaseEnvClient``、``BaseVLAClient``；服务端分别继承 ``BaseEnvFacade``、``BaseVLAFacade``，并通过 ``_register_rpc`` 注册扩展路由。这些基类在 ``RpcFacade`` 之上提供公共路由和锁。

``ActionModelClient`` 定义所有 VLA 与 WAM 客户端共享的静态协议（``is_stateless``、``reset()``）。``BaseAMClient`` 提供 ``DEFAULT_TIMEOUT_S = 30.0``、``PREDICTION_TIMEOUT_S = 120.0``、``_IS_STATELESS = False``\ （经 ``is_stateless`` 只读属性暴露）、空操作 ``reset()`` 与 ``close()``。支持 ``model_meta`` 的请求-响应式客户端经 ``BaseVLAClient``\ （双参数 ``predict(obs, options=None)``，供 ``Pi05VLAClient`` 与 ``XPolicyLabVLAClient`` 使用）或 ``BaseWAMClient``\ （``BaseWAMClient.validate_contract`` 一并校验 ``control`` 与 ``uses_sessions``）继承内部 ``_RpcAMClient``。``LingBotVLAClient`` 与 ``VPP2Client``\ （单参数 ``observation``）、``RoboCasaVLAClient``\ （单参数 ``RLDXRequest(obs, options=None)``）以及 ``Awomo05Client``\ （推拉式 RPC，配合 ``ActionModelProvider.run(..., predict=...)`` 使用）直接继承 ``BaseAMClient``。只有尚无专用基类的服务类型才直接继承 ``RpcFacade``。业务子类不必实现 ``healthz`` / ``shutdown``。

提供原生动作的环境在 ``get_action_spec`` 中用 ``box_action_spec`` 返回结构化 JSON 规格（包含边界、控制器名称和坐标分段）。客户端工具集用 ``direct_action_tool`` 和可选的 ``segment_notes`` 渲染 ``execute_action`` 工具描述，更新说明时无需改动或重启环境服务端。

细节见 :doc:`add_robot` 中的 env_server 与 vla_server 章节。

WAM worker 使用 ``BaseWAMClient`` 和 ``BaseWAMFacade``，通过 ``--am-endpoint`` 连接。模型 adapter、控制匹配和生命周期见 :doc:`add_action_model`。
