添加动作模型
============

将 VLA（Vision-Language-Action）或 WAM（World Action Model）封装为独立 RPC 服务，并把模型预测接入机器人的原生动作执行器。已有 VLA 和 WAM 服务的启动命令与 YAML 配置见 :doc:`../guides/advanced_deployment`\ （WAM worker 见 :ref:`action-model-deployment`\ ）；工具声明与机器人运行时接入见 :doc:`add_primitive` 和 :doc:`add_robot`。

总览
----

RPent 将模型权重与 CUDA 依赖隔离在独立 worker 进程中，通过 HTTP 或 socket RPC 通信。如果 RLinf 已支持目标模型与平台，直接复用 RLinf 的加载与数据变换；否则在 ``components/models/<name>/`` 下封装模型原生推理接口。

根据模型与平台之间交换观测和动作的方式，在 **VLA** 和 **WAM** 两条路径中二选一：

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - 对比维度
     - VLA
     - WAM
   * - 观测与动作传输格式
     - 由模型客户端和服务端自行约定专用格式
     - 使用统一的物理观测 ``AMObservation`` 与原生控制契约 ``AMControlSpec``
   * - 服务端基类
     - ``BaseVLAFacade``\ （实现 ``predict``\ ）
     - ``BaseWAMFacade``\ （实现 ``encode``、``predict_native``、``decode``\ ）
   * - 客户端基类
     - ``BaseVLAClient``\ （按 embodiment 编码观测）
     - ``BaseWAMClient`` + 平台 ``components/sim/<platform>/wam_client.py``
   * - 后端注册位置
     - ``rpent/components/models/backends.py`` 中的 ``PLATFORM_VLA_BACKENDS``
     - ``WAM_BACKENDS`` + 模型 ``ADAPTERS`` + ``runtime_config.py``
   * - 参考实现
     - ``components/models/openpi/``\ （Pi0.5）
     - ``components/models/cosmos_policy/``\ （Cosmos Policy）

两类模型跨进程调用边界一致：

.. code-block:: text

   Planner -> Toolkit (@tool) -> Model Client (BaseVLAClient / BaseWAMClient)
     --[ HTTP / socket RPC ]--> Model Server (BaseVLAFacade / BaseWAMFacade)
     --> action chunk -> env_client.chunk_step -> Simulator / Robot

.. tip::

   公共 CLI 参数（``--am-backend``、``--am-endpoint``、``--am-checkpoint``、``--am-python``、``--am-cuda-device``）由 ``rpent.components.models.backends.add_am_args`` 统一注册。自启动 worker 通过 ``rpent.robots.runtime.try_spawn_server`` 和 ``try_wait_server`` 管理生命周期；通过 ``--am-endpoint`` 接入的外部服务不会被 RPent 关闭。

接入 VLA
--------

模型使用专用观测与动作格式（如 Pi0.5、RLDX-1、LingBot）时，按以下三步接入。

1. 实现模型服务端
~~~~~~~~~~~~~~~~~

创建组件目录 ``components/models/<name>/``，放置 ``component.toml`` 与 ``server.py``。继承 :class:`~rpent.components.models.facade.BaseVLAFacade` 并实现 ``predict``。基类自动注册 ``vla.predict``\ （传入 ``model_meta`` 时同时注册只读路由 ``vla.get_model_meta``），串行化推理请求，并由 ``RpcFacade.serve`` 统一处理 ``healthz``、``shutdown`` 和父进程退出检测：

.. code-block:: python

   # components/models/myvla/server.py
   import numpy as np
   from rpent.components.models.facade import BaseVLAFacade

   class MyVLAFacade(BaseVLAFacade):
       def __init__(self, checkpoint: str, device: str) -> None:
           self._policy = load_my_vla(checkpoint, device=device)
           super().__init__(model_meta={"backend": "myvla", "checkpoint": checkpoint})

       def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
           # 返回 [B, chunk, action_dim] 或 [chunk, action_dim] 的 NumPy 数组
           return np.asarray(self._policy.infer(obs, **(options or {})), dtype=np.float32)

   facade = MyVLAFacade(checkpoint=args.checkpoint, device=device)
   facade.serve(transport=args.transport, host=args.host, port=args.port)

按观测结构选择传输协议：

- **HTTP（默认）**：通过 ``POST /call`` 传输 JSON，自动 base64 编解码扁平 NumPy 数组，适合常规图像和状态输入。
- **Socket RPC**\ （``--transport socket``）：传输带长度前缀的 pickle 帧，适合可信主机上包含多层嵌套或历史堆叠 NumPy 数组的观测。

2. 编写模型客户端
~~~~~~~~~~~~~~~~~

继承 :class:`~rpent.components.models.client.BaseVLAClient`，把环境观测编码为服务端期望的格式，并在返回前去掉 batch 维度，输出 ``[chunk, action_dim]`` NumPy 数组（多机器人参考见 ``components/models/openpi/client.py``）：

.. code-block:: python

   # components/models/myvla/client.py
   import numpy as np
   from rpent.components.models.client import BaseVLAClient

   class MyVLAClient(BaseVLAClient):
       def predict(self, env_obs: dict, options: dict | None = None) -> np.ndarray:
           wire_obs = {
               "main_images": np.asarray(env_obs["main_images"], dtype=np.uint8)[None],
               "states": np.asarray(env_obs["states"], dtype=np.float32)[None],
               "task_descriptions": [str(env_obs["task_descriptions"])],
           }
           actions = np.asarray(super().predict(wire_obs, options), dtype=np.float32)
           return actions[0] if actions.ndim == 3 else actions

3. 在原语中调用并接入 ``robot_spec.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在机器人的 primitives 类中用 ``@tool`` 声明调用入口：

.. code-block:: python

   @tool
   def myvla_act(self, instruction: str) -> ToolResult:
       """Execute one action chunk for the given instruction."""
       env_obs = self._env.get_obs()
       env_obs["task_descriptions"] = instruction
       chunk = self._model.predict(env_obs)
       self._env.chunk_step(chunk)
       return ToolResult(data={"model": "myvla", "steps": len(chunk)})

最后在 ``rpent/components/models/backends.py`` 的 ``PLATFORM_VLA_BACKENDS`` 中登记后端名，在 ``robots/<robot>/robot_spec.py`` 中用 ``AMConfig.spawn_worker()`` 配合 ``try_spawn_server`` / ``try_wait_server`` 启动或连接服务，并通过 ``runtime_kwargs`` 传给 ``get_toolkit``\ （完整流程见 :doc:`add_robot`\ ）。

.. dropdown:: 按客户端隔离有状态策略（可选）

   无状态 VLA 忽略 ``session_id`` 即可。如果模型在多轮调用间保存状态（例如 RLDX-1 的 memory / RTC 缓存），需要按 RPC session 隔离：

   1. **服务端**：构造 ``BaseVLAFacade`` 子类时传入 ``enable_sessions=True`` 和 ``session_timeout_s``，重写 ``_on_session_drop(self, session_id)`` 清理状态；如需显式重置，在 ``_register_rpc`` 中注册 ``vla.reset_session``；调用 ``serve()`` 时必须传入 ``session_sweep_s > 0`` 以定期回收过期会话。
   2. **客户端**：构造底层 ``RpcClient`` 时传入 ``enable_sessions=True``。``session_id`` 由服务端按连接自动注入，不要在 ``options`` 中手动传入。
   3. **原语层**：每个新 episode 开始前调用 ``reset_session``，避免状态跨任务污染。

   .. code-block:: python

      class StatefulVLAFacade(BaseVLAFacade):
          def __init__(self, policy) -> None:
              self._policy = policy
              self._states: dict[str, object] = {}
              super().__init__(enable_sessions=True, session_timeout_s=600.0)

          def _register_rpc(self) -> None:
              super()._register_rpc()
              self._rpc["vla.reset_session"] = self.reset_session

          def predict(self, obs: dict, options=None, *, session_id: str | None = None):
              return self._policy.infer(obs, state=self._states.get(session_id))

          def reset_session(self, *, session_id: str | None = None) -> dict:
              self._states.pop(session_id, None)
              return {"ok": True}

          def _on_session_drop(self, session_id: str) -> None:
              self._states.pop(session_id, None)

接入 WAM
--------

如果希望模型接收标准化的物理观测（``AMObservation``），并按平台声明的原生控制契约（``AMControlSpec``）输出动作，使用 WAM 接口。现有参考包括 ``components/models/cosmos_policy/``、``fast_wam/``、``cosmos3/`` 和 ``uniwam/``。

1. 声明平台契约（``adapter/__init__.py``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``components/models/<name>/adapter/__init__.py`` 中通过 ``ADAPTERS`` 把每个支持的平台名映射到返回 ``WAMModelMeta`` 的工厂函数，声明控制契约、所需相机视角、状态维度、可执行 ``chunk_size`` 及是否启用会话：

.. code-block:: python

   # components/models/mywam/adapter/__init__.py
   from rpent.components.models.contracts import WAMModelMeta
   from rpent.components.models.platforms import LIBERO_OSC

   USES_SESSIONS = False
   STATE_SCHEMA = {"gripper_qpos": 2, "eef_position": 3, "eef_quaternion_xyzw": 4}

   def libero_model_meta(*, checkpoint: str) -> WAMModelMeta:
       return WAMModelMeta(
           backend="mywam",
           checkpoint=checkpoint,
           control=LIBERO_OSC,
           camera_roles=("primary", "wrist"),
           state_schema=STATE_SCHEMA,
           chunk_size=16,
           uses_sessions=USES_SESSIONS,
           metadata={},
       )

   ADAPTERS = {"libero": libero_model_meta}

如果模型依赖历史已执行关节目标（如 UniWAM），同时在 ``WAMModelMeta`` 中声明 ``joint_target_history_shape=(max_length, width)``，并在启动时校验 checkpoint 的历史配置。

2. 实现 WAM 服务端（``server.py``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``components/models/<name>/server.py`` 中继承 :class:`~rpent.components.models.facade.BaseWAMFacade`。``BaseWAMFacade.predict`` 会先校验 ``embodiment``、``action_space``、``instruction``、RGB 图像形状与 dtype、状态维度与有限性以及 ``joint_target_history``，随后按固定顺序调用 ``encode`` → ``predict_native`` → ``decode``：

.. code-block:: python

   # components/models/mywam/server.py
   import numpy as np
   from components.models.mywam.adapter import ADAPTERS
   from rpent.components.models.contracts import WAMPrediction, WAMRequest
   from rpent.components.models.facade import BaseWAMFacade

   class MyWAMFacade(BaseWAMFacade):
       def __init__(self, *, checkpoint: str, platform: str) -> None:
           model_meta = ADAPTERS[platform](checkpoint=checkpoint)
           self._model = load_my_wam(checkpoint)
           super().__init__(model_meta)

       def encode(self, request: WAMRequest) -> dict:
           return {
               "images": request["images"],
               "state": request["state"],
               "instruction": request["instruction"],
           }

       def predict_native(self, model_input: dict, *, session_id: str | None = None):
           return self._model.infer(model_input)

       def decode(self, result) -> WAMPrediction:
           actions = np.asarray(result["actions"], dtype=np.float32)
           return WAMPrediction(actions=actions)

若 ``uses_sessions=True``，还须实现 ``reset_native(self, *, session_id=None)``；``BaseWAMFacade`` 会在 ``wam.reset`` 与 ``_on_session_drop`` 中自动调用它。

3. 注册部署参数与后端
~~~~~~~~~~~~~~~~~~~~~

在 ``components/models/<name>/runtime_config.py`` 中定义模型专属部署选项（不要在该文件导入重型模型依赖），导出 ``ADAPTERS``、``USES_SESSIONS``、``OPTION_FIELDS``、``add_arguments(parser)``、``validate_options(args)`` 和 ``worker_arguments(args)``\ （参考 ``components/models/cosmos_policy/runtime_config.py``）。

随后在 ``rpent/components/models/backends.py`` 的 ``WAM_BACKENDS`` 中登记一行：

.. code-block:: python

   WAM_BACKENDS = {
       ...
       "mywam": "mywam",
   }

注册完成后，``add_am_args(parser, platform=...)`` 会自动为 ``ADAPTERS`` 中的每个平台暴露该后端。

4. 对接平台运行时
~~~~~~~~~~~~~~~~~

已支持 WAM 的平台（如 LIBERO 和 RoboTwin）只要新后端声明了兼容的 ``AMControlSpec``，就可以直接复用该平台现有的 ``components/sim/<platform>/wam_client.py`` 和 ``robot_spec.py`` 接线（``select_am`` → ``start_wam_service`` → ``BaseWAMClient``）。

为新平台增加 WAM 支持时，在 ``components/sim/<platform>/`` 下补充三个模块：

- ``observation.py``：提取原始物理相机图像与具名状态数组（不做模型专用归一化）。
- ``control.py``：声明该平台的 ``AMControlSpec``。
- ``wam_client.py``：封装 ``BaseWAMClient``，连接时调用 ``validate_contract(expected)`` 校验控制契约，并在 episode 边界重置模型历史。

.. _wam-protocol:

.. dropdown:: WAM RPC 协议与兼容性规则

   ``BaseWAMFacade`` 与 ``BaseWAMClient`` 通过现有 HTTP 或 socket RPC 传输普通字典与 NumPy 数组，客户端和 worker 须来自同一代码版本。

   .. list-table::
      :header-rows: 1
      :widths: 22 78

      * - 路由
        - 契约说明
      * - ``wam.get_model_meta``
        - 只读路由，返回 ``WAMModelMeta``\ （含 ``backend``、``checkpoint``、``control``、``camera_roles``、``state_schema``、``chunk_size``、``uses_sessions``，以及可选 ``joint_target_history_shape`` 和 ``prediction_timeout_s``\ ）。``BaseWAMClient`` 在构造时查询一次并缓存到 ``model_meta``。
      * - ``wam.predict``
        - 输入 ``WAMRequest``\ （含 ``images``、``state``、``instruction``、``embodiment``、``action_space``；若声明了历史形状，还须传入形状为 ``[1..max_length, width]``、按时间从早到晚排列的有限数值 ``joint_target_history``\ ）。返回 ``WAMPrediction``，必须含有限数值 ``actions``\ （形状 ``[chunk_size, len(action_schema)]``\ ），可选含 ``future_observation``、``value`` 与 ``metadata``。
      * - ``wam.reset``
        - 通过 ``reset_native`` 清除有状态 worker 的 episode 历史。应在 episode 边界显式调用；仅建立连接不会重置当前运行中的 episode。

   关键约定：

   - **超时**：``BaseWAMClient`` 默认超时 ``300.0`` 秒；若 worker 在 ``WAMModelMeta`` 中声明了 ``prediction_timeout_s`` 则采用该值，调用方显式传入 ``timeout_s`` 时优先级最高。
   - **校验边界**：服务端在 ``encode`` 前校验输入观测；客户端在执行前校验返回动作的形状、长度和有限性。解码器在夹爪二值化或截取动作前缀等可能掩盖非法值的变换前，仍须保留必要校验。
   - **兼容性**：在 ``ADAPTERS`` 注册平台只表示声明契约，每个模型/平台组合仍需要匹配的 checkpoint 与对应变换。
   - **预留预测字段**：``future_observation`` 和 ``value`` 为预留输出字段，RPent 规划器尚不消费这些预测结果。

本地验证
--------

1. 在 ``tests/unit_tests/components/models/`` 下补充离线 CPU 单元测试，覆盖 ``runtime_config`` 参数校验、``encode`` / ``decode`` 数据变换，以及用轻量假模型跑通本地 HTTP/socket RPC：

   .. code-block:: bash

      pytest tests/unit_tests/components/models -v
      ./tests/tooling/run.sh layout

2. 通过公开 CLI 连接已启动的 worker 做端到端冒烟验证：

   .. code-block:: bash

      rpent --robot libero --suite libero_spatial --task 0 \
        --am-backend mywam --am-endpoint http://127.0.0.1:8119 \
        --memory-profile local --planner api --model openai:gpt-5.5

3. 在各支持机器人的 ``tests/e2e_tests/suites/<robot>.toml`` 中新增 ``[[cases]]`` 条目以接入 GPU 端到端测试（见 :doc:`testing`\ ），并在 :doc:`../guides/advanced_deployment` 中补充独立部署命令。
