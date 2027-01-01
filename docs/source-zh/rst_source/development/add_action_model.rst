添加动作模型
================

接入 VLA 或 WAM 服务，并将预测结果交给平台的原生动作执行器。工具声明与状态采集见 :doc:`add_primitive`，平台发现和运行时接线见 :doc:`add_robot`。

共享架构
--------

RPent 负责 agent 编排、平台观测与动作的语义映射，以及模型服务的连接。对于 RLinf 已支持的模型与平台组合，接入代码复用其模型加载、推理和数据转换；其余组合由模型包连接模型的原生实现，并补充所需的数据转换。

VLA 和 WAM 通过公共 AM 基类复用 RPC 注册与推理转发。VLA 保留现有的模型专用消息格式和推理路径；WAM 使用 ``rpent/components/models/contracts.py`` 中的物理观测与原生控制声明，连接平台客户端和模型适配器。

``rpent.components.models.backends.add_am_args(parser, platform=...)`` 统一注册当前平台支持的后端与公共部署参数。GPU 选择和兼容别名见 :doc:`../guides/cli`。

下面以 WAM 执行链路说明平台与模型之间的职责边界：

.. code-block:: text

   CLI / Dashboard
     -> robots/<platform>/robot_spec.py: configuration and service startup
     -> toolkit.py / adapter.py: register platform tools or mount ActionModelProvider
     -> wam_act: observe, predict, execute, record
     -> observation.py + wam_client.py: physical observations and control identity
     -> BaseWAMClient -> existing HTTP/socket RPC -> BaseWAMFacade
     -> encode -> predict_native -> decode
     -> action chunk -> env_client.chunk_step / step_actions_with_cancel -> simulator

所有 WAM 与 VLA 客户端均满足 ``ActionModelClient``\ （``reset()`` 以及布尔字段或属性 ``is_stateless``）：请求-响应式客户端同时暴露 ``predict(observation)``\ （包括 ``BaseWAMClient``、``MetaWorldWAMClient``、``LiberoWAMClient``、``RoboTwinWAMClient``、``Pi05VLAClient``、``LingBotVLAClient``、``VPP2Client``、``RoboCasaVLAClient`` 与 ``XPolicyLabVLAClient``）；推拉式 ``Awomo05Client`` 则经 ``ActionModelProvider.run(..., predict=...)`` 调用 ``update_obs`` / ``get_action``。

全部九个动作模型机器人（``metaworld``、``libero``、``robolab``、``franka``、``yam``、``dual_franka``、``robotwin``、``robocasa`` 与 ``robodojo``）均声明标准的 ``@tool(requires_action_model=True, ...)`` 方法，经 ``Toolkit.mount(ActionModelProvider(namespace, *tools, model=..., env=..., check_cancelled=..., episode_state=...))`` 挂载，并通过 ``ActionModelProvider.run(...)`` 与 ``step_actions_with_cancel`` 执行有界推理循环。平台 toolkit 负责注册、取消、状态采集和录制；需要单次调用校验或回执的机器人可在传入 ``ActionModelProvider`` 前或挂载后包装工具。

.. list-table:: 文件职责
   :header-rows: 1

   * - 位置
     - 职责
   * - ``components/sim/<platform>/observation.py``
     - 提取具名物理传感器与状态，不做模型归一化。
   * - ``components/sim/<platform>/control.py``
     - 定义原生动作的字段顺序、含义和执行模式。
   * - ``components/sim/<platform>/wam_client.py``
     - 选择兼容控制方式，给物理观测附加执行身份。
   * - ``rpent/components/models/contracts.py``
     - 分节声明共享物理观测、原生控制及其上的 AM 请求，以及 WAM 专用的能力、请求和结果字典。
   * - ``rpent/components/models/client.py``
     - 定义公共 ``BaseAMClient``\ （提供 ``DEFAULT_TIMEOUT_S = 30.0``、``PREDICTION_TIMEOUT_S = 120.0``、``_IS_STATELESS = False`` 与 ``is_stateless`` 只读属性、空操作 ``reset()`` 及 ``close()``）、供请求-响应式 RPC 客户端复用的内部基类 ``_RpcAMClient`` 以及 ``BaseVLAClient`` / ``BaseWAMClient`` 子类；``BaseWAMClient.validate_contract`` 同时校验 ``control`` 与 ``uses_sessions``，``BaseWAMClient.is_stateless``\ （``LiberoWAMClient`` 和 ``RoboTwinWAMClient`` 转发 ``is_stateless``）统一提供无状态失败判定来源。
   * - ``rpent/components/models/facade.py``
     - 通过 ``BaseAMFacade`` 共享推理路由、可选的模型元数据查询和 RPC 会话初始化；子类分别负责 VLA/WAM 行为。
   * - ``rpent/components/models/backends.py``
     - 统一注册公共部署参数，将 VLA/WAM 配置解析为 ``AMConfig``，按指定 Python、工作目录和 GPU 启动 worker。
   * - ``rpent/tools/robot/action_model.py``
     - 定义消费端静态协议 ``ActionModelClient``\ （``is_stateless``、``reset``）、``EpisodeState``、``ChunkOutcome``、``RunResult``、``step_actions_with_cancel`` 与 ``ActionModelProvider(namespace, *tools, model=..., env=..., check_cancelled=..., episode_state=...)``，提供有界动作模型执行、预测采集、取消检查、重置与错误映射。
   * - ``components/models/openpi/client.py``
     - 为 Pi0.5 适配平台观测和模型输出；其他 VLA 接入提供各自的模型客户端。
   * - ``<model>/runtime_config.py``
     - 补充 WAM 模型专属参数、默认值和配置要求。
   * - ``<model>/server.py``
     - 加载 WAM 模型或连接其原生服务，实现 ``encode``、``predict_native`` 和 ``decode``。
   * - ``<model>/adapter/__init__.py``
     - 声明该模型支持的平台，以及每个平台上报的契约。

``rpent.tools.robot.action_model`` 为有界动作模型执行提供共享契约：

- **无状态判定与数据结构。**

  ``EpisodeState`` 是 ``tuple[bool, bool]`` 的类型别名（表示 ``(terminated, truncated)``）；``ChunkOutcome`` 为包含 ``steps_executed``、``terminated``、``truncated``、``stopped`` 与 ``stop_detail`` 的 ``NamedTuple``；``RunResult`` 为包含 ``chunks_executed``、``steps_executed``、``terminated``、``truncated``、``stop_reason`` 与 ``stop_detail`` 的 ``NamedTuple``。

  ``Pi05VLAClient`` 与 ``XPolicyLabVLAClient`` 继承 ``BaseVLAClient``\ （保留 ``predict(obs, options=None)`` 与 ``vla.get_model_meta`` 契约）。``LingBotVLAClient`` 与 ``VPP2Client``\ （单参数 ``observation``）、``RoboCasaVLAClient``\ （结构化 ``RLDXRequest(obs, options=None)`` ``NamedTuple``，拒绝其他类型）以及 ``Awomo05Client``\ （推拉式 ``update_obs`` / ``get_action`` RPC，不定义 ``predict``）均直接继承 ``BaseAMClient``。``BaseAMClient._IS_STATELESS`` 默认为 ``False``\ （通过只读属性 ``is_stateless`` 暴露，保守处理），``BaseAMClient.reset()`` 默认为空操作：``Pi05VLAClient``、``LingBotVLAClient``、``VPP2Client`` 设为 ``_IS_STATELESS = True``，``RoboCasaVLAClient``、``Awomo05Client``、``XPolicyLabVLAClient`` 继承 ``_IS_STATELESS = False``。

  ``BaseWAMClient.uses_sessions`` 校验 ``model_meta`` 中的布尔字段 ``uses_sessions``，``BaseWAMClient.validate_contract`` 一并校验 ``control`` 与 ``uses_sessions``，``BaseWAMClient.is_stateless`` 返回 ``not self.uses_sessions``\ （``LiberoWAMClient`` 和 ``RoboTwinWAMClient`` 转发 ``is_stateless``）。``ActionModelProvider`` 将 ``model`` 标注为静态 ``Protocol`` ``ActionModelClient``，在 ``__init__`` 中用 ``inspect.getattr_static`` 静态校验 ``reset`` 与 ``is_stateless``\ （不触发 property getter），未传入 ``predict=`` 钩子时在 ``run()`` 中校验可调用的 ``predict``，并在 ``run()`` 中直接读取 ``self._model.is_stateless``，值非 ``bool`` 时抛出 ``ValueError``。

- **取消检查归属。** ``ActionModelProvider.run`` 仅在片段边界调用 ``check_cancelled``\ （读取回合状态前、进入预测采集前以及调用 ``execute_actions`` 前）；平台工具将 ``check_cancelled`` 传给 ``step_actions_with_cancel``\ （或各适配器的单步取消钩子），保证每步仅检查一次，避免重复轮询。

- **片段执行与循环引擎。**

  ``step_actions_with_cancel(actions, step_action, *, check_cancelled=None, episode_state=None, stop_when=None)`` 接受非文本/非二进制的 ``Sequence``\ （拒绝 ``str``、``bytes``、``bytearray``）或一维及以上 ``np.ndarray``。它在每步前检查 ``episode_state``；执行结束或提前停止后，再读取一次并返回 ``ChunkOutcome``。

  ``ActionModelProvider.run(*, prepare_input=None, execute_actions, predict=None, decode_actions=None, max_chunks=1, capture_label=None)`` 执行最多 ``max_chunks`` 轮迭代（校验 ``max_chunks`` 为正整数 ``int``、``model.is_stateless`` 为 ``bool``；各工具的上限在工具 schema 中声明）。省略 ``predict`` 时必须提供 ``prepare_input`` 且 ``model`` 须定义可调用的 ``predict``；推拉式模型或需要自定义推理包装的调用方可传入无参 ``predict`` 回调（如 ``get_action``），并按需省略 ``prepare_input`` 或将其用于在预测上下文之外执行就绪检查。

  提前停止统一通过 ``ChunkOutcome(stopped=True, stop_detail=...)`` 上报（来自 ``step_actions_with_cancel(..., stop_when=...)`` 或 ``execute_actions`` 内的片段后检查）。``execute_actions`` 接收单个 ``actions`` 参数并返回 ``ChunkOutcome``。

  每轮迭代在调用 ``prepare_input()`` 前检查取消与 ``episode_state``，进入 ``env.prediction(label)``\ （``env`` 为 ``CapturingEnvClient`` 且 ``capture_label`` 解析为真值字符串时）前再次检查两者，并包裹 ``predict``、``decode_actions``、取消检查与 ``execute_actions``。

  ``decode_actions`` 为单参数 ``decode_actions(prediction)``；为 ``None`` 时，对 ``Mapping`` 预测读取 ``prediction.get("actions")``，并校验结果为一维及以上 ``np.ndarray`` 或非文本/非二进制的 ``Sequence``。

  只有 ``outcome.steps_executed > 0`` 时才递增 ``chunks_executed``，且直接采信 ``outcome.terminated`` 与 ``outcome.truncated``。最终返回的 ``RunResult`` 包含 ``chunks_executed``、``steps_executed``、``terminated``、``truncated``、``stop_reason``\ （``"max_chunks"``、``"episode_ended"``、``"empty_actions"`` 或 ``"stopped"``）与 ``stop_detail``。

- **错误契约。**

  ``ToolCancelled`` 始终原样向上抛出。``ToolRefusedError`` 与 ``ToolPreExecutionError`` 仅在尚未执行任何仿真步（``steps_executed == 0``）时原样传播；一旦已有仿真步执行（无论在 ``ActionModelProvider.run`` 还是 ``step_actions_with_cancel`` 中），会被包装为 ``RuntimeError`` 抛出。

  若 ``model.is_stateless`` 为 ``True`` 且 ``model.predict`` 在执行任何仿真步之前失败（且不是 ``ToolCancelled``、``ToolRefusedError`` 或 ``ToolPreExecutionError``），``ActionModelProvider.run`` 抛出 ``ToolPreExecutionError(str(exc), code="action_model_predict_failed")``。``Toolkit`` 将其转换为扁平载荷 ``{"error": str(exc), "code": "action_model_predict_failed"}``\ （不含 ``"success"`` 字段），标记 ``execution_uncertain=False`` 并跳过动作后采集。

  有状态模型或已有仿真步执行后的失败直接抛出原始异常。在默认 ``Toolkit`` 处理（``lock_group="robot"``）下，原始异常标记 ``execution_uncertain=True``；使用自定义回执包装器的机器人（如 ``robodojo``）由其自身包装器处理回执。

- **Provider 注册。**

  ``ActionModelProvider(namespace, *tools, model=..., env=None, check_cancelled=None, episode_state=None)`` 继承 ``BaseToolProvider``，要求传入非 ``None`` 的 ``ActionModelClient`` ``model``\ （静态定义可调用的 ``reset`` 以及 ``is_stateless``）和至少一个带 ``@tool(requires_action_model=True, ...)`` 的 ``Tool``\ （拒绝普通可调用对象与非动作模型工具）。可用 ``provider.with_tools(*tools)`` 派生共享同一模型与运行时钩子的同级 provider。``provider.tools()`` 返回已注册工具元组，``provider.reset()`` 调用 ``model.reset()``\ （已接入 ``LiberoPrimitives.reset()`` 与 ``RLDXSkill.reset()`` 等平台重置路径）。在 toolkit 中通过 ``self.mount(provider)`` 挂载。

- **预测记录。** 向 ``ActionModelProvider`` 传入 ``env=self.env`` 并在 ``.run(...)`` 中传入 ``capture_label=...``\ （字符串或 ``(obs) -> str`` 可调用对象）后，若 ``env`` 为 ``CapturingEnvClient``，会自动进入 ``with self.env.prediction(label):`` 上下文，同时包裹推理与动作执行，并在提前退出时避免留下孤立预测记录。

.. note::

   MetaWorld 的 ``wam_act`` ``tool_result`` 返回 ``chunks_executed``、``steps_executed``、``terminated``、``truncated`` 与 ``stop_reason``。

物理观测可由 VLA 和 WAM 复用，模型编码仍由各自的 WAM facade 实现。例如 Cosmos 将 LIBERO 的 xyzw 四元数拼入 9 维状态，Fast-WAM 则转换成轴角后组成 8 维状态。RoboTwin 分开提供控制器关节目标与实测关节位置；Fast-WAM 使用对应原生 ``joint_action.vector`` 的目标值。

平台 ``robot_spec.py`` 通过回调连接各层启动逻辑。WAM worker 的调用链如下：

.. code-block:: text

   robot_spec._init_runtime()
     -> rpent.components.models.backends.select_am(args, platform): resolve AMConfig and model options
     -> rpent.robots.runtime.try_spawn_server(spawn_fn)
          -> rpent.components.models.backends.start_wam_service(config, output_dir)
               -> AMConfig.spawn_worker() -> ProcessDaemon.start()
               -> make_rpc_client()
               -> return daemon + RPC client
          -> register owned daemon
     -> rpent.robots.runtime.try_wait_server(post_fn)
          -> wait for readiness
          -> create platform WAM client and check control compatibility
          -> report ready to Dashboard

VLA 启动函数也使用 ``AMConfig.spawn_worker()``。平台保留各自的服务命令和传输方式，包括 LingBot 的原生 WebSocket 连接与 RoboCasa 的带会话 RPC。``ProcessDaemon`` 在启动失败时关闭日志；公共 ``rpent/robots/runtime.py`` 在资源交接后负责等待就绪、组件状态和进程组清理。连接外部 endpoint 时不返回自有 daemon。

``AMConfig`` 保存解析后的后端、平台、endpoint、checkpoint、Python、工作目录、GPU 和额外的 worker 参数。默认值解析不会修改原始 Namespace，避免 Dashboard 再次使用时把默认值误认为显式参数。WAM 的 ``runtime_config.py`` 补充模型专属默认值和 worker 参数；VLA 平台启动函数保留各自的原生命令构造。

添加 VLA
--------

由于模型运行在独立进程中，添加基于模型的原语还需要以下组件：

1. **编写模型服务端**\ （``components/models/<name>/server.py``）：该进程只持有模型权重和 CUDA 上下文。模型包同时需要 ``component.toml`` 清单（若清单的 ``dependencies`` 为空、只安装 RPent RPC 适配层且模型服务在独立环境中运行，须设置 ``external_runtime = true``）。继承 :class:`rpent.components.models.facade.BaseVLAFacade`，实现 ``predict``，并通过扩展 ``_register_rpc`` 注册其他模型 RPC：

   - 默认传输方式为 **HTTP**\ （通过 ``POST /call`` 用 ``msgpack`` 传 NumPy 数组，若服务端仅支持 JSON 会自动退回 JSON 传输）。
   - 当观测需要传输任意 Python 对象，或是大体积历史堆叠的嵌套 NumPy 字典且仅在可信本地端点间通信时，可切换到 **socket RPC**\ （``--transport socket``）。

   ``BaseVLAFacade`` 会注册 ``vla.predict`` 并串行化模型调用。构造时传入 ``model_meta=...`` 还会注册只读的 ``vla.get_model_meta`` 路由，元数据字段由具体模型定义。继承的 ``RpcFacade.serve`` 负责绑定传输层、处理 ``healthz`` 和 ``shutdown``、检测父进程退出并清理资源。

2. **编写 model client。** 继承 :class:`rpent.components.models.client.BaseVLAClient`；它已经提供公共的 ``vla.predict`` 调用，子类只需增加环境专用的输入 / 输出适配。LIBERO 的实现可参考 ``components.models.openpi.client.Pi05VLAClient``。

3. **声明 ``@tool(requires_action_model=True)`` 方法并经** ``ActionModelProvider`` **执行。** 用 ``ActionModelProvider(namespace, *tools, model=..., env=..., check_cancelled=..., episode_state=...)`` 绑定工具，在方法内调用 ``self.action_model.run(..., capture_label=...)`` 并返回 ``ToolResult``。model client 的接口是 :meth:`components.models.openpi.client.Pi05VLAClient.predict`，指令从 ``env_obs["task_descriptions"]`` 中读取；返回形状为 ``[chunk, action_dim]`` 的 NumPy 动作块（已移除 batch 维度）：

   .. code-block:: python

      from rpent.tools import ToolResult, tool
      from rpent.tools.robot.action_model import (
          ActionModelProvider,
          step_actions_with_cancel,
      )


      class MyRobotPrimitives:
          def __init__(self, env_client, model_client, check_cancelled, episode_state):
              self.env = env_client
              self._check_cancelled = check_cancelled
              self._episode_state = episode_state
              self.action_model = ActionModelProvider(
                  "myrobot",
                  self.mymodel_pick,
                  model=model_client,
                  env=env_client,
                  check_cancelled=check_cancelled,
                  episode_state=episode_state,
              )

          @tool(requires_action_model=True)
          def mymodel_pick(self, target: str, max_chunks: int = 1) -> ToolResult:
              label = f"pick {target}"
              res = self.action_model.run(
                  prepare_input=lambda: {
                      **get_policy_observation(),
                      "task_descriptions": label,
                  },
                  execute_actions=lambda actions: step_actions_with_cancel(
                      actions,
                      self.env.step,
                      check_cancelled=self._check_cancelled,
                      episode_state=self._episode_state,
                  ),
                  max_chunks=max_chunks,
                  capture_label=label,
              )
              return ToolResult(data=res._asdict())

4. **在 toolkit 中挂载 provider。** 在已配置动作模型客户端时，于机器人的 toolkit 中调用 ``self.mount(self._primitives.action_model)``\ （未设置 endpoint 时跳过挂载），并在遍历 ``iter_tools(self._primitives)`` 时跳过 ``requires_action_model`` 工具。

5. **在 ``robot_spec.py`` 中连接各组件。** 机器人的 ``get_toolkit`` 使用 ``runtime_kwargs`` 构造 toolkit：

   .. code-block:: python

      def get_toolkit(*, runtime_kwargs, dashboard_events, config):
          from robots.myrobot.toolkit import MyRobotToolkit
          from rpent.memory import MemoryManager

          return MyRobotToolkit(
              runtime_kwargs=runtime_kwargs,
              dashboard_events=dashboard_events,
              memory=MemoryManager(config.prompt_vars["memory_dir"]),
          )

   机器人包中的 ``_init_runtime`` 则负责构造 ``runtime_kwargs``，例如 ``{"env": MyRobotEnvClient(...), "model": MyModelClient(...)}``，再由 toolkit 构造器将其转发给 primitives。

已有服务的部署方式与 endpoint 示例见 :doc:`../guides/advanced_deployment`。有状态模型还需要实现下面的按客户端隔离与重置逻辑。

按客户端隔离策略状态
~~~~~~~~~~~~~~~~~~~~

大多数 VLA 后端是无状态的：``predict`` 只做推理，不保存各客户端的中间状态，``session_id`` 可以忽略。但有些模型带按客户端隔离的策略状态（如 RLDX-1 的 memory/RTC），同一个 ``vla_server`` 服务多个客户端时，不同客户端的策略状态会互相污染，必须按 session 隔离。接入分三块：

- **facade 侧**：构造 ``BaseVLAFacade`` 子类时传 ``enable_sessions=True`` 和 ``session_timeout_s``，并实现 ``_on_session_drop``——session 结束（客户端调用 ``session.close`` RPC 或空闲超时）时在这里清理该客户端的策略状态。需要显式重置时，额外提供 ``vla.reset_session`` RPC（只清策略状态，不销毁 session）。``serve`` 必须传 ``session_sweep_s`` （> 0），让后台线程定期回收过期 session。

- **client 侧**：model client 内部的 ``RpcClient`` 以 ``enable_sessions=True`` 构造，连接时自动向 server 注册 session。 ``session_id`` 由 facade 从连接派生并注入 server 端 handler，客户端 **不传**，也不应在 ``predict`` 的 ``options`` 里伪造 ``session_ids``。

- **primitives 侧**：任务开始前调用 ``client.reset()``\ （``BaseAMClient.reset()`` 默认为空操作，``Awomo05Client``、``RoboCasaVLAClient`` 等有状态客户端覆写该方法以触发服务端 ``vla.reset_session`` RPC）清空上一回合残留的策略状态，保证连续多次运行之间状态不串。

添加 WAM
--------

Cosmos Policy 和 Cosmos3 支持 LIBERO、LIBERO-Pro；Fast-WAM 支持 LIBERO、LIBERO-Pro 和 RoboTwin；UniWAM 支持 RoboTwin。每个模型与平台组合都需要匹配的 checkpoint。

``cosmos-policy`` 使用 NVIDIA 发布的 ``Cosmos-Policy-LIBERO-Predict2-2B`` 权重和官方 LIBERO 推理接口。``cosmos3`` 通过 RLinf 的 ``Cosmos3SGLangAdapter`` 和 HTTP client，连接独立部署的 SGLang ``/v1/actions/generations`` 服务。图像拼接、请求构造、动作反归一化和旋转转换由 RLinf 负责，其 ``prepare_actions_for_libero`` 还负责适配仿真器的夹爪约定。RPent 复用已有 LIBERO client，只在接口边界映射观测与预测。这两个后端需要不同的 checkpoint。

1. 在 ``components/models/`` 下创建模型包，并提供 ``component.toml`` 清单（若模型服务端运行在独立环境中且清单无 ``dependencies``，须设置 ``external_runtime = true``）。``server.py`` 继承 ``BaseWAMFacade``，基类按 ``encode``、``predict_native``、``decode`` 的顺序调用；实现这三个方法，并把它们需要的 checkpoint 状态保存在实例上。
2. 在模型的 ``ADAPTERS`` 中注册支持的平台。每个条目声明 checkpoint 身份、相机与状态要求、原生控制约定及可执行 chunk 长度。需要已执行关节目标历史的模型声明 ``joint_target_history_shape``，并在启动时校验 checkpoint 的历史配置。encode 将物理观测转换为模型输入，decode 将预测还原为声明的平台动作格式。
3. 观测和控制契约匹配时，复用平台的 ``wam_client.py``。``BaseWAMClient`` 在初始化时调用一次 ``wam.get_model_meta``，将结果保存在 ``model_meta``；平台在执行预测前检查控制兼容性。
4. 在 ``runtime_config.py`` 中补充部署参数，并在 ``rpent.components.models.backends.WAM_BACKENDS`` 注册后端；模型专属启动逻辑留在模型包内。在模型包中声明是否使用会话；推理保留会话历史时实现 ``reset_native``。
5. 在平台运行时与工具执行中接入所选后端。回合边界重置模型历史，结束后关闭客户端。每个 toolkit 都必须持有 ``MemoryManager``。

.. _wam-protocol:

通信与生命周期
~~~~~~~~~~~~~~

RPC 路由为 ``wam.get_model_meta``、``wam.predict`` 和 ``wam.reset``。请求包含 ``images``、``state``、``instruction``、``embodiment`` 和 ``action_space``。模型元数据包含 ``control`` 控制字典、必需相机与状态维度、可执行 ``chunk_size``、后端与 checkpoint 身份及会话设置。预测结果包含 ``actions``，可选返回 ``future_observation``、``value`` 和 ``metadata``。

模型元数据声明 ``joint_target_history_shape=(max_length, width)`` 时，请求必须包含按时间先后排列、形状为 ``[1..max_length, width]`` 的 ``joint_target_history``，数值须有限。UniWAM 声明 ``(16, 14)``；没有此声明的模型不要求历史。服务端在编码前校验历史，历史长度与动作块长度独立。

``BaseWAMClient`` 在构造时查询一次模型元数据并保存在 ``model_meta``，后续预测直接使用该快照。可选的 ``prediction_timeout_s`` 提供客户端请求预算，未提供时默认为 300 秒；显式传入的 client 超时优先。Cosmos3 在原生 HTTP 超时上增加 30 秒作为 RPC 开销余量。

消息直接使用已有传输支持的字典和 NumPy 数组，没有对象到通信格式的转换，也没有协议版本字段。client 和 worker 应从同一份代码部署。连接时，平台将服务的控制字典与本地支持的定义直接比较，并缓存选择；更换服务或控制方式时创建新 client。服务端检查收到的观测，客户端在执行前检查动作形状、chunk 长度及有限数值。decoder 保留夹爪二值化、动作前缀选择等转换之前的必要检查，避免转换隐藏无效输出。

平台 client 用 ``predict()`` 返回动作，用 ``predict_result()`` 返回完整字典。回合复位同时清空环境与模型历史。RoboTwin 复用环境首次初始化的 reset，并在构造 toolkit 时清空模型历史。连接 client 不会复位已有回合；直接使用 client 时，在首次预测前调用 ``reset()``，结束后调用 ``close()``。带会话的 worker 实现 ``reset_native``；当前模型包均只声明一次 ``USES_SESSIONS = False``，供启动逻辑和能力声明共用。

模型依赖安装在单独准备的环境中，RPent 的公共安装不会安装模型 worker 的依赖。自己启动的 worker 复用已有 daemon 生命周期；外部服务在 RPent 停止自己管理的服务后仍保持运行。

添加平台与检查兼容性
~~~~~~~~~~~~~~~~~~~~

增加平台时，提供物理观测、原生控制定义、平台 client 及工具和运行时接线。每个模型仍需匹配的 checkpoint 和自己的转换；注册本身不能证明权重兼容。RoboTwin 已定义 EEF16 控制方式，但 Fast-WAM 的 RoboTwin facade 使用 qpos14。Cosmos Policy 不提供 RoboTwin 契约。

``future_observation`` 和 ``value`` 为模型预测预留字段，独立的预测与规划 RPC 以及规划器使用预测结果尚未实现。每个 toolkit 必须持有 ``MemoryManager``，并注册记忆文件工具。可通过 ``--memory-dir`` 指定记忆目录。

UniWAM 根据机器人最近实际执行的动作记录生成下一段动作。这些记录也包含 ``move_to`` 等工具执行的动作。部署方法见 :doc:`../simulators/robotwin`。

.. _action-model-deployment:

动作模型部署与任务运行
----------------------

公共动作模型参数、GPU 选择及兼容别名统一见 :doc:`../guides/cli`。独立 worker 的 ``--help`` 列出其自身不带模型前缀的参数，例如 ``--config`` 和 ``--predict-future``。

独立部署模型服务
~~~~~~~~~~~~~~~~

反复运行任务时，先用下面的命令启动一次 worker，再在每次 RPent 运行时通过 ``--am-endpoint`` 连接。RPent 退出后模型服务继续运行，使用结束后需单独停止。也可以使用后面的单次运行示例，让 RPent 自动启动和停止 worker。

先准备官方模型环境、checkpoint 和辅助文件，并安装 RPent 运行时依赖；``PYTHONPATH`` 只让该环境能导入当前代码，不会安装依赖。仿真器保留在 RPent 环境中。在已准备好的 Cosmos 源码目录启动：

.. code-block:: bash

   PYTHONPATH=/path/to/RPent /path/to/cosmos/.venv/bin/python \
     -m components.models.cosmos_policy.server \
     --checkpoint /path/to/cosmos-libero --cuda-device 0 --port 8116

checkpoint 目录包含 ``Cosmos-Policy-LIBERO-Predict2-2B.pt``、``libero_dataset_statistics.json`` 和 ``libero_t5_embeddings.pkl``。可用 ``--dataset-stats``、``--text-embeddings`` 覆盖辅助路径。默认使用 5 步动作去噪、seed 1，每次预测 16 个动作，不生成未来状态和价值。``--cached-instructions-only`` 拒绝未缓存指令，否则由官方运行时处理未缓存文字。``--predict-future`` 可开启可选输出，但 RPent 尚不利用这些输出规划。

在已准备好的 Fast-WAM 环境中启动：

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/RPent \
     /path/to/fast-wam/venv/bin/python \
     -m components.models.fast_wam.server \
     --platform libero --checkpoint /path/to/fast-wam-libero.pt \
     --config /path/to/worker.yaml --dataset-stats /path/to/dataset_stats.json \
     --port 8117

LIBERO worker 的模型环境需要安装 RLinf ``release/v0.4`` 的 Fast-WAM 接入，以及其 ``requirements/install.sh`` 指定的 Fast-WAM 版本（目前为 ``45d8e1458921d83f8ad6cf9ce993d371208dabd0``）。在 RLinf 仓库执行 ``bash requirements/install.sh embodied --model fastwam`` 配套安装；其他 Fast-WAM 版本的 VAE 接口可能不兼容。worker 调用 RLinf 的 ``get_model`` 和 ``predict_action_batch``，图像缩放与拼接、状态归一化、推理及 LIBERO 动作还原均由 RLinf 负责。RPent 只将物理观测映射到 RLinf 输入字段，并从返回动作中移除单环境 batch 维度。RLinf 的该策略尚不支持 RoboTwin 的三相机/qpos14 接口，因此 RoboTwin 保留官方 Fast-WAM 推理路径。

LIBERO 直接使用 RLinf 原生模型 YAML。RPent 从部署参数填入 checkpoint 和统计文件路径，由 RLinf 组合官方模型与 processor 配置并解析推理选项。例如：

.. code-block:: yaml

   action_horizon: 32
   num_action_chunks: 10
   num_inference_steps: 20
   binarize_gripper: true
   seed: 1
   fastwam:
     config_dir: /path/to/FastWAM/configs
     config_name: sim_libero
     overrides: []

官方配置及 overrides 需匹配 checkpoint。模型与 processor 的组合交给 ``fastwam.config_dir/config_name/overrides``，worker 从已加载的 policy 读取可执行 chunk 长度。

RoboTwin 使用 ``--platform robotwin``，并更换为对应 checkpoint 和配置。它的 YAML 提供解析好的 Hydra ``model``、``processor``，后者来自官方配置的 ``data.train.processor``，还需包含 ``action_horizon``、``execute_steps``、``video_size`` 和 ``concat``。``inference_options`` 传给官方 ``model.infer_action``，不能覆盖编码后的观测或 ``action_horizon``。处理未缓存指令时需在模型配置中启用文本编码器。``execute_steps`` 为正数且不超过 ``action_horizon``，是对外声明的可执行 ``chunk_size``。固定三相机布局、合并后的状态/动作字段和禁用 LIBERO 夹爪二值化在启动时检查；预测时仍在截取动作前缀前检查输出形状和有限数值。

Cosmos3 需要转换为 Diffusers 组件格式的任务训练 checkpoint，并按 RLinf 的 ``Cosmos3 SGLang Evaluation`` 指南独立部署 SGLang。使用包含 ``Cosmos3SGLangAdapter`` 的 RLinf 版本及其配套 SGLang 依赖。RPC worker 在该环境中运行：

.. code-block:: bash

   PYTHONPATH=/path/to/RPent:/path/to/RLinf /path/to/sglang-env/bin/python \
     -m components.models.cosmos3.server \
     --platform libero --checkpoint nvidia/cosmos3-nano-libero10-sdg-export-S2_s43 \
     --config /path/to/cosmos3.yaml \
     --sglang-endpoint http://127.0.0.1:30000 --port 8118

``--checkpoint`` 标识 SGLang 实际加载的模型；RPC worker 不加载权重，也不要求本机存有权重，但需要配置中引用的本地动作统计文件。``cosmos3.yaml`` 使用解析好的 RLinf 配置，不执行 Hydra ``defaults`` 组合。按标准 Cosmos3 配方训练的 LIBERO rot6d checkpoint 可使用：

.. code-block:: yaml

   env:
     eval:
       env_type: libero
   rollout:
     model:
       raw_action_dim: 10
       action_dim: 7
       action_normalization: quantile_rot
       action_stats_path: /path/to/libero_native_frame_wise_relative_rot6d.json
       num_action_chunks: 16
       action_mode: policy
       action_fps: 20.0
       fps: 20
       num_inference_steps: 30
       action_view_point: ego_view
       num_frames: 17
       size: 320x192
     sglang:
       seed: 1
       http_timeout_s: 600
       server:
         batching_max_size: 1

这些设置和归一化统计必须与 checkpoint 的训练配方匹配。模型进程和 GPU 分配由 SGLang 管理；停止 RPent worker 不会停止 SGLang。RPent 的 ``--am-cuda-device`` 配置本地 RPC worker 进程，不会改变外部服务使用的 GPU。

连接已有服务运行任务
~~~~~~~~~~~~~~~~~~~~

准备好平台资产和 planner 凭据后，在 RPent 仿真器环境中运行下面任一示例（前置配置见 :doc:`../simulators/libero`）：

.. code-block:: bash

   # Cosmos worker already running on port 8116.
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-endpoint http://127.0.0.1:8116 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Fast-WAM worker already running on port 8117.
   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-endpoint http://127.0.0.1:8117 \
     --memory-profile local --planner api --model openai:gpt-5.5

   # Cosmos3 RPC worker already running on port 8118.
   rpent --robot libero --suite libero_10 --task 0 \
     --am-backend cosmos3 --am-endpoint http://127.0.0.1:8118 \
     --memory-profile local --planner api --model openai:gpt-5.5

之后修改 task 或 suite 即可继续使用兼容的 worker。模型路径和推理选项在部署服务时配置，无需在每次任务命令中重复填写。planner 模型可换成你已配置的供应商支持的模型。RoboTwin 的任务命令见 :doc:`../simulators/robotwin`。

由 RPent 在每次运行时启动服务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

下面的示例会在每次运行时启动新的 worker，并在退出时停止它。模型环境和文件与独立部署相同；RPent 不会自动下载权重或安装模型依赖。将示例路径替换为实际部署路径：

.. code-block:: bash

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend pi05 --am-checkpoint /path/to/pi05-libero \
     --am-python /path/to/pi05-env/bin/python \
     --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend cosmos-policy --am-checkpoint /path/to/cosmos-libero \
     --am-python /path/to/cosmos/.venv/bin/python --am-root /path/to/cosmos \
     --memory-profile local --planner api --model openai:gpt-5.5

   rpent --robot libero --suite libero_spatial --task 0 \
     --am-backend fast-wam --am-checkpoint /path/to/fast-wam-libero.pt \
     --am-python /path/to/fast-wam/venv/bin/python \
     --fast-wam-config /path/to/worker.yaml \
     --fast-wam-dataset-stats /path/to/dataset_stats.json \
     --memory-profile local --planner api --model openai:gpt-5.5

``--am-endpoint`` 与 ``--am-checkpoint`` 互斥。Cosmos 需要 ``--am-root``，也可用 ``COSMOS_POLICY_PYTHON`` 和 ``COSMOS_POLICY_ROOT`` 分别提供 Python 路径和工作目录的默认值。Fast-WAM 必须同时提供 ``--fast-wam-config`` 和 ``--fast-wam-dataset-stats``。

Cosmos3 需要 ``--cosmos3-config`` 和 ``--cosmos3-sglang-endpoint``；该方式只启动 RPC worker，连接已经运行的 SGLang 服务。

测试
----

新增模型与平台组合时，扩展已有的适配器、RPC 和平台测试。测试目录、GPU 环境要求和运行命令见 :doc:`testing`。
