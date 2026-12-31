添加动作原语
==================

在 RPent 中，*动作原语* 负责将一次工具调用转换为环境可执行的动作。它既可以基于 VLA、WAM 或 Diffusion Policy，也可以是 ``move_to``、``open_gripper`` 等脚本化例程。本页介绍工具声明、注册与执行。

两类原语
--------

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - 类别
     - 运行位置
     - 例子
   * - **基于模型的**
       （VLA / WAM / Diffusion Policy / …）
     - 在独立模型服务进程中运行，通过 toolkit 持有的
       *model client* 调用。
     - Pi0.5（LIBERO）、RLDX-1（RoboCasa）
   * - **脚本化**
       （运动学 / 启发式）
     - 在 agent 进程内运行；需要进行运动学计算时，可能通过一次
       server 侧 RPC 完成。不需要加载模型权重。
     - ``move_to``、``rotate_wrist``、``release``、
       ``back_project``

从 LLM 的视角看，两类原语采用相同的接口：一份工具定义、一个 primitives 方法，以及调用完成后的状态快照。区别仅在于方法的具体实现。

添加一个脚本化原语
------------------

在机器人的 primitives 类中声明方法，并在机器人的 ``Toolkit`` 子类中注册绑定到实例的工具：

.. code-block:: python

   from rpent.tools import Toolkit, ToolResult, iter_tools, tool

   class MyRobotPrimitives:
       def __init__(self, env):
           self._env = env

       @tool
       def open_drawer(self, dx: float = 0.15) -> ToolResult:
           """Pull the grasped drawer handle backwards.

           Args:
               dx: Pull distance in meters.
           """
           self._env.step(build_open_drawer_chunk(dx))
           return ToolResult(data={"ok": True, "dx": dx})

   class MyRobotToolkit(Toolkit):
       # 示意代码；实际子类还需覆写 get_env_state。
       def __init__(self, *, env, dashboard_events, state, memory):
           super().__init__(
               dashboard_events=dashboard_events,
               state=state,
               memory=memory,
           )
           self._primitives = MyRobotPrimitives(env)
           self.add_tools(iter_tools(self._primitives))

``@tool`` 根据参数类型注解、Pydantic ``Field`` 约束和 Google 风格 docstring 生成工具 schema；``Toolkit`` 在执行前校验参数，执行后调用 ``get_env_state`` 采集状态（``ToolSpec`` 与 ``Toolkit`` 契约见 :doc:`interfaces`）。常用配置项如下：

- ``@tool(readonly=True)``：标记 ``view_env_state``、``back_project`` 等只读工具，允许并发执行并默认跳过 ``get_env_state``。
- ``@tool(exclude=("state",))`` 配合 ``Tool.with_handler(...)``：在模块级工具中隐藏内部资源参数，并在注册时绑定。
- ``Tool.wrap()``：无需修改底层实现即可调整工具的说明、schema、只读标记或入参/返回值转换。

如果机器人需要 ``move_to`` 或 RGB-D 感知工具，先查看 :ref:`reuse-shared-primitives`，再决定是否自行实现。

.. _add-primitive-model-based:

基于模型的工具
----------------

VLA/WAM 的服务、客户端、adapter 与会话生命周期见 :doc:`add_action_model`。平台工具调用模型客户端，通过环境执行返回的原生动作块，再返回 ``ToolResult``。工具声明与注册仍使用上文的 ``@tool`` 和 ``iter_tools``。

判断报错的工具是否执行了动作
----------------------------

夹爪可能已经合上了，相机却没拍到动作后的画面。默认情况下，动作工具抛出异常，或动作结束后 ``get_env_state`` 采集观测时抛出异常，Toolkit 都会在返回的 ``ToolResult`` 上设置 ``execution_uncertain=True``。

- 如果后端没有抛出异常，却也没能确认夹爪是否执行了指令，可以返回 ``ToolResult(data={"error": "No gripper acknowledgement"}, execution_uncertain=True)``。调用方可以先查看夹爪的位置，再决定是否重试。
- 有些工具只写文件，不移动机器人。写入中途失败，文件可能已经改了一部分。这类工具应参照 ``write_text_file``，用 ``@tool(readonly=False, lock_group="workspace", observation_mode="none", uncertain_on_error=True)`` 声明，在工作区锁内串行写入、不触发机器人观测采集，同时在出错时仍标记 ``execution_uncertain=True``。

在两次调用之间查看环境
----------------------

要在下一条指令前确认夹爪的位置，可以调用 ``Toolkit.refresh_observation()``。刷新会等正在执行的工具结束，刷新期间也不会执行其他工具。这次观测不占规划器的工具调用次数。

导出或回放动作时，跳过 ``{"action": "refresh_observation"}``，这一步只记录了观测。对于要回放的动作，``StepRecord.command`` 里只放工具名和参数。动作由谁发起，另行记录。

单线程 serve（EGL 渲染后端）
----------------------------

大多数后端直接使用基类继承的 ``serve``：transport server 为每个请求开一个工作线程并发处理。但如果你的服务器进程用 EGL 渲染（如 robosuite / MuJoCo 的 offscreen 渲染，见 ``render_camera``），EGL context 必须留在同一线程，并发 dispatch 会破坏 context 亲和。

这时把 :class:`~rpent.utils.rpc.main_thread_serve.MainThreadServeMixin` 混入你的 facade 类（**先于** ``BaseEnvFacade`` / ``BaseVLAFacade``），直接继承它覆盖的 ``serve`` 即可——它在守护线程跑 transport server，但在调用 ``serve`` 的线程（通常是主线程）串行执行每个 dispatch，通过 work queue 把请求从 transport 线程交给该线程：

.. code-block:: python

   from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(MainThreadServeMixin, BaseEnvFacade):
       ...

   facade.serve(transport="http", host=host, port=port)  # dispatch 在主线程串行

mixin 覆盖的 ``serve`` 与 :class:`~rpent.utils.rpc.RpcFacade` 的 ``serve`` 契约一致：同样支持 ``healthz`` / ``shutdown``、父进程退出检测和会话管理（构造时传入 ``enable_sessions=True``，则调用 ``serve`` 时仍须传入 ``session_sweep_s``）。子类直接继承即可，无需重写 ``serve`` 再转发调用，参考 ``components/sim/robocasa/env_server.py`` 中的 ``RoboCasaEnvFacade``。没有 EGL 单线程要求的后端直接使用基类默认的 ``serve``。

新原语的设计原则
----------------

- **工具名称应描述意图，而非底层动作序列。** 例如使用 ``pi0_pick``，而不是 ``execute_action_chunk_of_length_20``。
- **改变状态的工具在返回前采集状态。** 改变状态的工具会在返回前通过 ``get_env_state`` 采集状态；纯读取工具标记为 ``readonly=True``。
- **保持结果数据简短。** 返回值会以文本形式提供给 LLM；图像、深度数据和其他大型观测应通过 ``EnvState.save`` 保存；``EnvState`` 会自动将每个逻辑基础文件名记入 ``StepRecord.artifacts``。图像通过 ``view_env_state`` 提供，几何数据通过环境工具访问，不返回原始路径。
- **让图像和相机信息一一对应。** 每读到一张图像，就把图像字节、步骤记录、相机名和 ``StepRecord.artifacts`` 中的名称传给 ``rpent.tools.media.recorded_image``。如果世界坐标图与图像来自同一相机、同一观测步，且分辨率相同，可用 ``world`` 指定该坐标图。将返回的图像字节与相机元数据配对，按显示顺序传给 ``ToolResult.from_images``。图像尺寸先写高度，再写宽度。查询世界坐标图时，先传行号，再传列号。
- **在服务端强制执行安全限制。** LLM 可能传入任意参数，工作空间边界和安全限制必须放在 ``env_server``，不能只依赖 ``Toolkit``。

.. _reuse-shared-primitives:

复用共享控制器与工具包
----------------------

RPent 提供可复用的运动控制器与感知工具，各平台可直接接入到自己的 ``Toolkit`` 中。

共享运动控制器
~~~~~~~~~~~~~~

如果 ``move_to`` 原语采用闭环笛卡尔伺服或关节空间运动规划，或夹爪工具采用闭环开度控制，可以直接复用 ``rpent/tools/motion/`` 中的控制器，避免重复实现目标校验和到位判断。回调接口与接入示例见 :ref:`add-robot-move-to`。

.. _rgbd-robot-integration:

接入通用 RGB-D 感知工具
~~~~~~~~~~~~~~~~~~~~~~~

要在仿真环境或真实机器人上接入通用 RGB-D 感知工具（见 :doc:`../toolkits/rgbd`），需准备一个 ``ObservationProvider``\ （可直接使用 ``rpent.tools.robot.DiskSnapshotStore`` / ``InMemoryObservationStore``，或自行实现 ``get_observation(camera=..., step=...)`` 返回 ``rpent.tools.robot.CalibratedFrame``），提供该相机在该步的 RGB 图像与三维数据。该对象可直接提供与图像对齐的世界坐标图（单位为米），也可提供与图像对齐的光轴深度图（单位为米）、相机内参和相机到世界坐标系的变换（若相机随机械臂移动，使用采集时刻的相机位姿）。使用 OpenGL 或 MuJoCo 相机位姿（+Y 向上、-Z 向前）时，传入 ``camera_axes="opengl"``。提供深度图时，``back_project`` 和 ``segment`` 只反投影查询到的像素，访问 ``world_xyz`` 时才计算整帧坐标图。如需额外启用可选的 ``geometry`` 工具，在机器人的 ``component.toml`` 的 ``requires`` 中声明 ``tool-geometry``。参考实现见 ``robots/libero/observations.py``、``robots/metaworld/geometry.py`` 和 ``robots/libero/toolkit.py``。

使用 ``back_project`` 按高度筛选采样点时，需提供世界坐标系的向上方向 ``up_direction``；使用 ``geometry`` 测量 ``query`` 描述的物体时，需同时提供 ``up_direction`` 和相机位姿 ``camera_to_world``。多相机平台可实现 ``additional_observations(primary)``，返回同一步、同一世界坐标系下的其他视角。

在 ``Toolkit`` 中挂载 ``PerceptionToolProvider``，传入 ``ObservationProvider`` 实例 ``observations``、当前会话的 ``EnvState`` 实例 ``state`` 和已初始化的分割客户端 ``segmenter``；如需启用 ``geometry``，再准备定位客户端 ``grounder``\ （如果只需 ``back_project`` 和 ``segment``，将 ``grounder`` 设为 ``None``）：

.. code-block:: python

   from rpent.tools.perception import PerceptionToolProvider

   self.mount(
       PerceptionToolProvider(observations, segmenter=segmenter, state=state)
   )

   if grounder is not None:
       from components.tools.geometry.geometry_tool import GeometryTool

       geometry = GeometryTool(
           observations=observations, state=state, segmenter=segmenter,
           grounder=grounder, check_cancelled=self.raise_if_cancelled,
       )
       self.add_tool(geometry.geometry)

不落盘运行 ``back_project`` 和 ``segment`` 时，将 ``rpent.tools.robot.InMemoryObservationStore`` 作为 ``observations``\ （支持 ``record(..., lazy_capture=...)`` 以及 ``register_mask`` 与 ``get_mask`` 压缩存储掩膜），并向 ``PerceptionToolProvider`` 传入 ``state=None``\ （设置 ``render_overlay=False`` 可跳过叠加图 PNG 编码）。``observations`` 实现 ``MaskStore``\ （``SnapshotStore`` 已包含）时，``segment`` 会自动注册检出的掩膜并返回 ``mask_id``，后续 ``back_project`` 可直接按该 ID 查询三维表面而无需重复分割。同一只读轮次包含多次 ``segment`` 文本调用时，``Toolkit.execute_readonly_batch()`` 会通过 ``BatchScopeProvider`` 自动将同一相机视角的文本查询合并为一次 ``segment_texts`` RPC（也可直接用 ``PerceptionToolProvider.batch_text_queries(calls)`` 包裹）。

``geometry`` 会缓存当前观测步的测量结果。如果新 episode 从相同步号重新计数且沿用同一个几何工具实例，请在新 episode 开始时调用 ``geometry.reset_cache()`` 清除旧缓存。
