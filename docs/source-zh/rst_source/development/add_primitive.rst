添加动作原语
============

在 RPent 中，*动作原语* 负责将规划器的一次工具调用转换为环境动作或观测读取。本页介绍如何用 ``@tool`` 声明原语、在 ``Toolkit`` 子类中注册、处理状态采集与异常不确定性，以及复用 RPent 内置控制器和感知工具包。

总览
----

无论底层实现方式如何，所有原语向规划器暴露的接口一致：JSON 工具 schema、绑定到实例的 Python 处理函数，以及返回的 ``ToolResult``。

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - 原语类型
     - 运行位置
     - 接入模式与示例
   * - **脚本化原语**
     - agent 进程内（可选通过 RPC 做运动学计算），不加载模型权重
     - 在 ``MyRobotPrimitives`` 上用 ``@tool`` 声明（``move_to``、``rotate_wrist``、``release``）
   * - **基于模型的原语**
     - 独立模型服务进程，通过模型客户端调用
     - 在 ``@tool`` 方法内调用 ``BaseVLAClient`` / ``BaseWAMClient``\ （Pi0.5、RLDX-1、Cosmos Policy）
   * - **共享内置组件**
     - 跨机器人复用 ``rpent/tools/`` 或 ``components/tools/``
     - ``rpent/tools/move_to/`` 控制器、RGB-D 工具包（``back_project``、``segment``、``geometry``）

1. 声明与注册原语
-----------------

在机器人的 primitives 类中用 ``@tool`` 声明方法，并在 ``Toolkit`` 子类中通过 ``self.add_tools(iter_tools(self._primitives))`` 注册绑定后的工具：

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
           self._env.chunk_step(build_open_drawer_chunk(dx))
           return ToolResult(data={"ok": True, "dx": dx})

   class MyRobotToolkit(Toolkit):
       def __init__(self, *, env, dashboard_events, state, memory):
           super().__init__(
               dashboard_events=dashboard_events,
               state=state,
               memory=memory,
           )
           self._primitives = MyRobotPrimitives(env)
           self.add_tools(iter_tools(self._primitives))

``@tool`` 的常用选项：

- **Schema 生成**：Python 类型注解和 Google 风格 docstring 会自动生成所有在线规划器共用的工具 schema；``Toolkit`` 在调用前自动校验参数。
- **只读工具**：对 ``view_env_state``、``back_project`` 等观测读取工具加上 ``@tool(readonly=True)``，跳过动作后状态采集，并允许与其他只读工具并行执行。
- **模块级工具**：用 ``@tool(exclude=("state",))`` 从模型 schema 中隐藏内部资源参数，注册时再用 ``Tool.with_handler`` 绑定依赖。
- **依赖动作模型的工具**：加上 ``@tool(requires_action_model=True)`` 后，若 ``Toolkit`` 构造时 ``action_model_available=False``\ （如 ``--no-am`` 模式），工具会自动隐藏。

.. _add-primitive-model-based:

基于模型的原语沿用相同的 ``@tool`` 和 ``iter_tools`` 注册流程，在方法内调用 ``BaseVLAClient`` 或 ``BaseWAMClient`` 预测动作块并通过 ``chunk_step`` 执行。模型服务端、客户端与运行时启动见 :doc:`add_action_model`。

2. 状态采集、执行不确定性与取消
-------------------------------

``Toolkit`` 在每次工具调用外层统一处理调度、状态采集与异常语义：

- **独占执行与状态采集**：未标记 ``readonly=True`` 的工具按到达顺序独占执行；函数返回后，``Toolkit`` 在释放独占锁前调用子类实现的 ``get_env_state``\ （见 :ref:`add-robot-toolkit`\ ）采集动作后的最新环境状态。图像和大型数组通过 ``EnvState.save`` 保存（会自动把逻辑基础文件名记入 ``StepRecord.artifacts``），不要把原始文件路径或大块数据塞进 ``ToolResult.data``。
- **执行结果不确定**\ （``execution_uncertain``）：夹爪可能已经合上，但调用中途抛了异常或相机漏帧。默认情况下，非只读工具抛出异常或动作后的 ``get_env_state`` 抛出异常时，``Toolkit`` 会自动在返回的 ``ToolResult`` 上设置 ``execution_uncertain=True``。

  - 如果底层后端没有抛异常，但无法确认动作是否执行，请显式返回 ``ToolResult(data={"error": "No gripper acknowledgement"}, execution_uncertain=True)``，提示调用方先确认状态再决定是否重试。
  - 带写文件等副作用的只读工具（如 ``write_text_file``）应使用 ``@tool(readonly=True, uncertain_on_error=True)`` 标记可能的部分写入。
- **两次调用之间刷新观测**：调用 ``Toolkit.refresh_observation()`` 可在不消耗规划器工具调用次数的情况下刷新环境观测。刷新会等待运行中的工具结束，并在下一条工具启动前完成。导出或回放动作时跳过 ``{"action": "refresh_observation"}``；可回放动作只在 ``StepRecord.command`` 中记录工具名和参数。
- **协作式取消**：耗时较长的原语应在安全边界调用 ``Toolkit.raise_if_cancelled()``，确保 Dashboard 中断或 episode 结束时能干净退出。

3. 复用共享控制器与工具包
-------------------------

从零编写控制器或感知链路前，先看 RPent 内置的共享模块是否已经满足需求。

共享 ``move_to`` 控制器
~~~~~~~~~~~~~~~~~~~~~~~

如果 ``move_to`` 原语采用闭环笛卡尔伺服或关节空间运动规划，可以直接复用 ``rpent/tools/move_to/`` 中的 ``servo_move_to`` 或 ``planned_move_to``，避免重复实现目标校验与到位判断。回调接口与示例见 :ref:`add-robot-move-to`。

.. _rgbd-robot-integration:

接入通用 RGB-D 感知工具
~~~~~~~~~~~~~~~~~~~~~~~

要在仿真环境或真实机器人上接入共享 RGB-D 工具（见 :doc:`../toolkits/rgbd`\ ），由平台的观测适配器实现 ``get_observation(camera=..., step=...)``，返回 ``components.tools.rgbd.observation.GeometryObservation`` 对象，包含该相机在该步的 RGB 图像与三维数据。适配器可直接提供与图像对齐的世界坐标图（单位为米），也可提供与图像对齐的光轴深度图（单位为米）、相机内参和 ``camera_to_world`` 变换。

按高度筛选 ``back_project`` 采样点时需提供 ``up_direction``；启用 ``geometry`` 时需同时提供 ``up_direction`` 和 ``camera_to_world``。多相机平台可实现 ``additional_observations(primary)``，返回同一步、同一世界坐标系下的其他视角。

在平台的 ``toolkit`` 中注册工具前，先准备观测适配器 ``observations``、当前会话的 ``EnvState`` 实例 ``state`` 和已初始化的分割客户端 ``segmenter``；如需启用 ``geometry``，再准备定位客户端 ``grounder``\ （如果只需 ``back_project`` 和 ``segment``，将 ``grounder`` 设为 ``None``）：

.. code-block:: python

   from functools import partial

   from components.tools.rgbd.back_project import back_project
   from components.tools.rgbd.segment import SegmentTool

   sample = back_project.with_handler(partial(back_project, observations=observations))
   toolkit.add_tool(sample)
   masks = SegmentTool(observations=observations, state=state, segmenter=segmenter)
   toolkit.add_tool(masks.segment)

   if grounder is not None:
       from components.tools.rgbd.geometry.geometry_tool import GeometryTool

       geometry = GeometryTool(
           observations=observations, state=state, segmenter=segmenter,
           grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
       )
       toolkit.add_tool(geometry.geometry)

``geometry`` 会缓存当前观测步的测量结果。如果新 episode 从相同步号重新计数且沿用同一个几何工具实例，请在新 episode 开始时调用 ``geometry.reset_cache()`` 清除旧缓存。

4. 设计原则与验证
-----------------

- **工具名描述意图，而非底层动作序列**：例如使用 ``pi0_pick``，而不是 ``execute_action_chunk_of_length_20``。
- **保持工具返回数据简短**：``ToolResult.data`` 只返回简明的状态字段；图像与大型数组通过 ``EnvState.save`` 保存，并通过 ``view_env_state`` 或感知工具读取。
- **安全边界放在环境服务端**：规划器可能传入任意参数，工作空间限幅和安全检查必须由 ``env_server`` 强制执行。
- **在 CPU 上做离线单元测试**：在 ``tests/unit_tests/robots/<name>/`` 中覆盖 schema 生成、参数校验、状态采集、取消与异常处理，运行 ``pytest tests/unit_tests/robots/<name> -v``\ （详见 :doc:`testing`\ ）。
