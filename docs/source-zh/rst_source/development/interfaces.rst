核心接口
========

本页汇总 RPent 四个核心扩展点的接口契约：机器人入口、规划器、工具包和 RPC 服务。完整接入步骤见 :doc:`add_robot`、:doc:`add_primitive`、:doc:`add_action_model` 和 :doc:`add_planner`；系统架构与包依赖边界见 :doc:`architecture`。

机器人入口（``RobotSpec`` 与 ``get_toolkit``）
----------------------------------------------

``robots/<robot>/`` 下的包入口惰性导出 ``robot_spec.py`` 中的两个工厂函数：

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...
   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ): ...

``RobotSpec`` 字段与钩子：

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 字段 / 钩子
     - 契约说明
   * - ``name``
     - 供 ``--robot`` 选择的机器人名称。
   * - ``prompts``
     - ``PromptBundle``，提供 ``system`` 与 ``user`` 提示词工厂（支持 Code as Policy 时另设 ``code_system``）。
   * - ``add_cli_args``
     - 向共享 CLI 解析器注册机器人参数（按 ``use_dashboard`` 决定任务参数是否必填）。
   * - ``parse_config``
     - 校验最终参数并返回 ``RunConfig``\ （含 ``recipe_tag``、``output_dir``、``prompt_vars``、``task_desc``，以及可选 ``mcp_servers`` 与 ``use_memory``）。
   * - ``init_runtime``
     - 启动或连接全部服务（``components=None``）或 Dashboard 指定子集（``shared`` / ``unique``），返回 ``(owned_daemons, runtime_kwargs)``。
   * - ``resolve_dashboard``
     - 可选回调，按解析后的参数返回 ``DashboardSpec``；设为 ``None`` 表示禁用 Dashboard 控制。
   * - ``prepare_prompt_vars``
     - 可选钩子，在 ``init_runtime`` 后把运行时变量合并覆盖到 ``RunConfig.prompt_vars``。
   * - ``finalize_run``
     - 可选回调，清理后接收 ``RunFinalizationContext`` 以写出评测结果文件。
   * - ``supports_no_am``
     - 设为 ``True`` 表示机器人无需动作模型也能运行控制与观测工具（``--no-am``）。

``get_toolkit`` 根据 ``runtime_kwargs``、``dashboard_events`` 和 ``config`` 构造机器人的 ``Toolkit`` 子类。``config.use_memory`` 为真时，构造 :class:`~rpent.memory.MemoryManager`\ （根目录取 ``config.prompt_vars["memory_dir"]``，未设置时回退到 ``get_memory_dir(robot_name)``）并作为 ``memory`` 传入；禁用记忆时传入 ``memory=None``。参考实现：``robots/libero/robot_spec.py``。

规划器（``Planner``）
---------------------

内置规划器（``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``）的使用见 :doc:`../guides/configure_planner`。自定义后端继承 ``rpent.planner.base.Planner``\ （ACP CLI 继承 ``rpent.planner.utils.acp.AcpPlanner``，详见 :doc:`add_planner`\ ）：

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

契约要求：从 ``toolkit.list_tools()`` 读取工具 schema，通过 ``toolkit.execute_tool(name, input_dict)`` 执行调用，把 ``ToolResult.to_text()`` 和 ``ToolResult.images`` 中的 PNG 字节传回模型，在 ``finish`` 调用或工具调用额度用尽时返回 ``PlannerResult``。

工具包（``Toolkit``）
---------------------

在 ``robots/<robot>/toolkit.py`` 中继承 ``rpent.tools.Toolkit``，调用 ``super().__init__(...)`` 后通过 ``add_tool`` 或 ``add_tools`` 注册绑定到实例的 ``@tool`` 声明：

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...
   def add_tools(self, tools: Iterable[Tool]) -> None: ...

关键运行时不变量：

- **公共工具**：``Toolkit.__init__`` 始终注册 ``finish``；传入 ``MemoryManager`` 时会校验目录布局并注册公共记忆文件工具。
- **并发与调度**：未标记 ``readonly=True`` 的工具按到达顺序独占执行，独占范围涵盖动作后的 ``get_env_state`` 采集与 Dashboard 事件发布。等待中的独占调用优先于新到达的 ``readonly=True`` 调用。只读工具若修改共享缓存须自行加锁；``EnvState.save`` 内部串行保存工件。
- **取消与关闭**：``cancel_active_and_wait()`` 暂停接收新调用、通知排队和运行中的调用并等待清理，长耗时处理函数应在安全边界检查 ``raise_if_cancelled()``。规划器排空旧请求后调用 ``resume_calls()`` 恢复。``close()`` 永久关闭入口；子类应先调用 ``super().close()`` 再写出剩余工件或释放资源。

进程间通信（RPC）
-----------------

客户端 endpoint 采用 ``[protocol://]host:port``\ （省略协议时默认 ``http``），常见参数为 ``--env-endpoint`` 和 ``--am-endpoint``：

- **HTTP（默认）**：通过 ``POST /call`` 发送 JSON，NumPy 数组自动编码为 ``{"__ndarray__": <base64>, "dtype": ..., "shape": ...}``，NumPy 标量编码为 ``{"__npscalar__": <value>, "dtype": ...}`` 以保留精确 dtype。
- **Socket**\ （``socket://``）：使用带长度前缀的 pickle 帧，适合大型或历史堆叠的嵌套 NumPy 字典，避免反复 JSON 编解码。由于 pickle 不安全，仅用于可信 endpoint。

基于 ``RpcFacade`` 的专用服务基类（业务子类不要自行实现 ``healthz`` 或 ``shutdown``，扩展路由通过 ``_register_rpc`` 注册）：

.. list-table::
   :header-rows: 1
   :widths: 22 28 28 22

   * - 服务类别
     - 客户端基类
     - 服务端基类
     - 接入指南
   * - 仿真 / 真机环境
     - ``BaseEnvClient``
     - ``BaseEnvFacade``
     - :doc:`add_robot`
   * - VLA 模型
     - ``BaseVLAClient``
     - ``BaseVLAFacade``
     - :doc:`add_action_model`
   * - WAM 模型
     - ``BaseWAMClient``
     - ``BaseWAMFacade``
     - :doc:`add_action_model`

仅在该服务类别没有专用基类时才直接继承 ``RpcFacade``。
