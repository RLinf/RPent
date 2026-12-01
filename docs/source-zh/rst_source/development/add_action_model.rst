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
     -> robots/<platform>/robot_spec.py：配置解析与服务启动
     -> toolkit.py：注册平台工具
     -> wam_act：观测、预测、执行与录制
     -> observation.py + wam_client.py：提取物理观测并附加控制标识
     -> BaseWAMClient -> 现有 HTTP/socket RPC -> BaseWAMFacade
     -> encode -> predict_native -> decode
     -> 动作块 -> 平台 env_client.chunk_step -> 仿真器

``wam_act`` 在 LIBERO 的 ``tools.py`` 和 RoboTwin 的 ``primitives.py`` 中通过 ``@tool`` 声明，返回 ``ToolResult(data=...)``。平台已有 toolkit 负责工具注册、取消、状态采集和录制。

.. list-table:: 文件职责
   :header-rows: 1

   * - 位置
     - 职责
   * - ``components/sim/<platform>/observation.py``
     - 提取具名物理传感器与状态，不做模型归一化。
   * - ``components/sim/<platform>/control.py``
     - 定义原生动作的字段顺序、含义和执行模式。
   * - ``components/sim/<platform>/wam_client.py``
     - 选择兼容控制方式，为物理观测附加具身与动作空间标识。
   * - ``rpent/components/models/contracts.py``
     - 分别声明共享的物理观测、原生控制与 AM 请求结构，以及 WAM 专用的能力、请求和结果字典。
   * - ``rpent/components/models/client.py``
     - 定义公共 ``BaseAMClient`` 及 VLA/WAM 子类，共享推理转发和超时处理，各自保留协议参数与检查。
   * - ``rpent/components/models/facade.py``
     - 通过 ``BaseAMFacade`` 共享推理路由、可选的模型元数据查询和 RPC 会话初始化；子类分别负责 VLA/WAM 行为。
   * - ``rpent/components/models/backends.py``
     - 统一注册公共部署参数，将 VLA/WAM 配置解析为 ``AMConfig``，按指定 Python、工作目录和 GPU 启动 worker。
   * - ``components/models/openpi/client.py``
     - 为 Pi0.5 适配平台观测和模型输出；其他 VLA 接入提供各自的模型客户端。
   * - ``<model>/runtime_config.py``
     - 补充 WAM 模型专属参数、默认值和配置要求。
   * - ``<model>/server.py``
     - 加载 WAM 模型或连接其原生服务，实现 ``encode``、``predict_native`` 和 ``decode``。
   * - ``<model>/adapter/__init__.py``
     - 声明该模型支持的平台，以及每个平台上报的契约。

物理观测可由 VLA 和 WAM 复用，模型编码仍由各自的 WAM facade 实现。例如 Cosmos 将 LIBERO 的 xyzw 四元数拼入 9 维状态，Fast-WAM 则转换成轴角后组成 8 维状态。RoboTwin 分开提供控制器关节目标与实测关节位置；Fast-WAM 使用对应原生 ``joint_action.vector`` 的目标值。

平台 ``robot_spec.py`` 通过回调连接各层启动逻辑。WAM worker 的调用链如下：

.. code-block:: text

   robot_spec._init_runtime()
     -> rpent.components.models.backends.select_am(args, platform)：解析 AMConfig 与模型选项
     -> rpent.robots.runtime.try_spawn_server(spawn_fn)
          -> rpent.components.models.backends.start_wam_service(config, output_dir)
               -> AMConfig.spawn_worker() -> ProcessDaemon.start()
               -> make_rpc_client()
               -> 返回 daemon 与 RPC client
          -> 注册自有 daemon
     -> rpent.robots.runtime.try_wait_server(post_fn)
          -> 等待服务就绪
          -> 创建平台 WAM client 并检查控制兼容性
          -> 向 Dashboard 上报就绪状态

VLA 启动函数也使用 ``AMConfig.spawn_worker()``。平台保留各自的服务命令和传输方式，包括 LingBot 的原生 WebSocket 连接与 RoboCasa 的带会话 RPC。``ProcessDaemon`` 在启动失败时关闭日志；公共 ``rpent/robots/runtime.py`` 在资源交接后负责等待就绪、组件状态和进程组清理。连接外部 endpoint 时不返回自有 daemon。

``AMConfig`` 保存解析后的后端、平台、endpoint、checkpoint、Python、工作目录、GPU 和额外的 worker 参数。默认值解析不会修改原始 Namespace，避免 Dashboard 再次使用时把默认值误认为显式参数。WAM 的 ``runtime_config.py`` 补充模型专属默认值和 worker 参数；VLA 平台启动函数保留各自的原生命令构造。

添加 VLA
--------

由于模型运行在独立进程中，添加基于模型的原语还需要以下组件：

1. **编写模型服务端**\ （``components/models/<name>/server.py``）：该进程只持有模型权重和 CUDA 上下文。模型包同时需要 ``component.toml`` 清单。继承 :class:`rpent.components.models.facade.BaseVLAFacade`，实现 ``predict``，并通过扩展 ``_register_rpc`` 注册其他模型 RPC：

   - 默认传输方式为 **HTTP**，通过 ``POST /call`` 传输 JSON，适合 LIBERO/Pi0.5 使用的扁平 ``image + state`` 数据。
   - 观测数据包含多帧历史信息或采用嵌套数据结构时，可以切换到 **socket RPC**\ （``--transport socket``），避免重复做 JSON 编码。

   ``BaseVLAFacade`` 会注册 ``vla.predict`` 并串行化模型调用。构造时传入 ``model_meta=...`` 还会注册只读的 ``vla.get_model_meta`` 路由，元数据字段由具体模型定义。继承的 ``RpcFacade.serve`` 负责绑定传输层、处理 ``healthz`` 和 ``shutdown``、检测父进程退出并清理资源。

2. **编写 model client。** 继承 :class:`rpent.components.models.client.BaseVLAClient`；它已经提供公共的 ``vla.predict`` 调用，子类按需补充环境专用的输入 / 输出适配。LIBERO 的实现可参考 ``components.models.openpi.client.Pi05VLAClient``。

3. **在 primitives 中添加方法。** 在当前机器人的 primitives 类中调用 model client，将其返回的动作块交给环境执行，并返回 ``ToolResult``。model client 的接口是 :meth:`components.models.openpi.client.Pi05VLAClient.predict`，指令从 ``env_obs["task_descriptions"]`` 中读取，返回形状为 ``[chunk, action_dim]`` 的 NumPy 动作块（已移除 batch 维度）：

   .. code-block:: python

      @tool
      def mymodel_pick(self, target: str) -> ToolResult:
          """使用模型抓取指定目标。"""
          env_obs = self._env.get_obs()
          env_obs["task_descriptions"] = f"pick {target}"
          chunk = self._model.predict(env_obs)
          self._env.chunk_step(chunk)
          return ToolResult(data={"model": "mymodel", "target": target})

4. **在 toolkit 中注册声明的工具。** 具体做法与脚本化原语相同。

5. **连接各组件**：在 ``robot_spec.py`` 中，机器人的 ``get_toolkit`` 使用 ``runtime_kwargs`` 构造 toolkit：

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

- **facade 侧**：构造 ``BaseVLAFacade`` 子类时传 ``enable_sessions=True`` 和 ``session_timeout_s``，并实现 ``_on_session_drop``——session 结束（客户端调用 ``session.close`` RPC 或空闲超时）时在这里清理该客户端的策略状态。需要显式重置时，额外提供 ``reset_session`` RPC（只清策略状态，不销毁 session）。``serve`` 必须传 ``session_sweep_s``\ （> 0），让后台线程定期回收过期 session。

- **client 侧**：model client 内部的 ``RpcClient`` 以 ``enable_sessions=True`` 构造，连接时自动向 server 注册 session。``session_id`` 由 facade 从连接派生并注入 server 端 handler，客户端 **不传**，也不应在 ``predict`` 的 ``options`` 里伪造 ``session_ids``。

- **primitives 侧**：任务开始前调用 ``reset_session`` 清空上一回合残留的策略状态，保证连续多次运行之间状态不串。

添加 WAM
--------

Cosmos Policy 和 Cosmos3 支持 LIBERO、LIBERO-Pro；Fast-WAM 支持 LIBERO、LIBERO-Pro 和 RoboTwin；UniWAM 支持 RoboTwin。每个模型与平台组合都需要匹配的 checkpoint。

``cosmos-policy`` 使用 NVIDIA 发布的 ``Cosmos-Policy-LIBERO-Predict2-2B`` 权重和官方 LIBERO 推理接口。``cosmos3`` 通过 RLinf 的 ``Cosmos3SGLangAdapter`` 和 HTTP client，连接独立部署的 SGLang ``/v1/actions/generations`` 服务。图像拼接、请求构造、动作反归一化和旋转转换由 RLinf 负责，其 ``prepare_actions_for_libero`` 还负责适配仿真环境的夹爪约定。RPent 复用已有 LIBERO client，只在接口边界映射观测与预测。这两个后端需要不同的 checkpoint。

1. 在 ``components/models/`` 下创建模型包，并提供 ``component.toml`` 清单。``server.py`` 继承 ``BaseWAMFacade``，基类按 ``encode``、``predict_native``、``decode`` 的顺序调用；实现这三个方法，并把它们需要的 checkpoint 状态保存在实例上。
2. 在模型的 ``ADAPTERS`` 中注册支持的平台。每个条目声明 checkpoint 标识、相机与状态要求、原生控制约定及可执行 chunk 长度。需要已执行关节目标历史的模型声明 ``joint_target_history_shape``，并在启动时校验 checkpoint 的历史配置。encode 将物理观测转换为模型输入，decode 将预测还原为声明的平台动作格式。
3. 观测和控制契约匹配时，复用平台的 ``wam_client.py``。``BaseWAMClient`` 在初始化时调用一次 ``wam.get_model_meta``，将结果保存在 ``model_meta``；平台在执行预测前检查控制兼容性。
4. 在 ``runtime_config.py`` 中补充部署参数，并在 ``rpent.components.models.backends.WAM_BACKENDS`` 注册后端；模型专属启动逻辑留在模型包内。在模型包中声明是否使用会话；推理保留会话历史时实现 ``reset_native``。
5. 在平台运行时与工具执行中接入所选后端。回合边界重置模型历史，结束后关闭客户端。每个 toolkit 都必须持有 ``MemoryManager``。

.. _wam-protocol:

通信与生命周期
~~~~~~~~~~~~~~

RPC 路由为 ``wam.get_model_meta``、``wam.predict`` 和 ``wam.reset``。请求包含 ``images``、``state``、``instruction``、``embodiment`` 和 ``action_space``。模型元数据包含 ``control`` 控制字典、必需相机与状态维度、可执行 ``chunk_size``、后端与 checkpoint 标识及会话设置。预测结果包含 ``actions``，可选返回 ``future_observation``、``value`` 和 ``metadata``。

当模型元数据声明 ``joint_target_history_shape=(max_length, width)`` 时，请求必须包含按时间先后排列、形状为 ``[1..max_length, width]`` 的 ``joint_target_history``，且所有数值必须为有限实数（不含 NaN 或 Inf）。UniWAM 声明 ``(16, 14)``；没有此声明的模型不要求历史。服务端在编码前校验历史，历史长度与动作块长度独立。

``BaseWAMClient`` 在构造时查询一次模型元数据并保存在 ``model_meta``，后续预测直接使用该快照。可选的 ``prediction_timeout_s`` 提供客户端请求预算，未提供时默认为 300 秒；显式传入的 client 超时优先。Cosmos3 在原生 HTTP 超时上增加 30 秒作为 RPC 开销余量。

消息直接使用已有传输支持的字典和 NumPy 数组，没有对象到通信格式的转换，也没有协议版本字段。client 和 worker 应从同一份代码部署。连接时，平台将服务的控制字典与本地支持的定义直接比较，并缓存选择；更换服务或控制方式时创建新 client。服务端检查收到的观测，客户端在执行前检查动作形状、chunk 长度以及数值是否有效（不含 NaN 或 Inf）。decoder 保留夹爪二值化、动作前缀选择等转换之前的必要检查，避免转换隐藏无效输出。

平台 client 用 ``predict()`` 返回动作，用 ``predict_result()`` 返回完整字典。回合复位同时清空环境与模型历史。RoboTwin 复用环境首次初始化的 reset，并在构造 toolkit 时清空模型历史。连接 client 不会复位已有回合；直接使用 client 时，在首次预测前调用 ``reset()``，结束后调用 ``close()``。带会话的 worker 实现 ``reset_native``；当前模型包均只声明一次 ``USES_SESSIONS = False``，供启动逻辑和能力声明共用。

模型依赖安装在单独准备的环境中，RPent 的公共安装不会安装模型 worker 的依赖。自己启动的 worker 复用已有 daemon 生命周期；外部服务在 RPent 停止自己管理的服务后仍保持运行。

添加平台与检查兼容性
~~~~~~~~~~~~~~~~~~~~

增加平台时，提供物理观测、原生控制定义、平台 client 及工具和运行时接线。每个模型仍需匹配的 checkpoint 和自己的转换；仅完成注册并不代表权重兼容。RoboTwin 已定义 EEF16 控制方式，但 Fast-WAM 的 RoboTwin facade 使用 qpos14。Cosmos Policy 不提供 RoboTwin 契约。

``future_observation`` 和 ``value`` 为模型预测预留字段，独立的预测与规划 RPC 以及规划器使用预测结果尚未实现。每个 toolkit 必须持有 ``MemoryManager``，并注册记忆文件工具。可通过 ``--memory-dir`` 指定记忆目录。

UniWAM 根据机器人最近实际执行的动作记录生成下一段动作。这些记录也包含 ``move_to`` 等工具执行的动作。部署方法见 :doc:`../simulators/robotwin`。

部署与任务运行
--------------

Cosmos Policy、Fast-WAM 和 Cosmos3 的独立服务部署、YAML 配置，以及单次运行与外部 endpoint 任务命令，见 :doc:`../guides/advanced_deployment` 中的 :ref:`action-model-deployment`。公共动作模型参数、GPU 选择及兼容别名见 :doc:`../guides/cli`。

测试
----

新增模型与平台组合时，扩展已有的适配器、RPC 和平台测试。测试目录、GPU 环境要求和运行命令见 :doc:`testing`。
