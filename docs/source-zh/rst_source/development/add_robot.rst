添加机器人或仿真环境
====================

将新的真实机器人或仿真环境接入 RPent 的规划闭环与 Dashboard。完整参考实现见 ``robots/libero/``。

总览
----

接入前优先复用 RPent 基类（``BaseEnvClient``、``BaseEnvFacade``、``BaseVLAClient``、``BaseVLAFacade``、``BaseWAMClient``、``BaseWAMFacade``、``MemoryManager``）；如果 RLinf 已实现目标仿真环境或动作模型，RPent 侧尽量保持薄适配层。

按以下 7 步完成主流程；可选进阶能力（自定义结果文件、Code as Policy / ``--no-am``、自定义 MCP 过滤）放在文末：

.. list-table::
   :header-rows: 1
   :widths: 10 34 56

   * - 步骤
     - 涉及文件
     - 实现内容
   * - 1
     - ``robots/<name>/component.toml``、``__init__.py``、``robot_spec.py``
     - 组件清单、惰性导出、``get_robot_spec`` 与 ``get_toolkit``\ （:ref:`add-robot-entry`\ ）
   * - 2
     - ``env_client.py``、``components/sim/<name>/env_server.py``
     - 环境 RPC 客户端与服务端 facade（:ref:`add-robot-env-rpc`\ ）
   * - 3
     - ``prompt_bundle.py``、``prompts/``
     - 评测与探索模式的系统提示词和用户提示词（:ref:`add-robot-prompts`\ ）
   * - 4
     - ``toolkit.py``
     - 原语实现、``@tool`` 声明与 ``EnvState`` 状态快照（:ref:`add-robot-toolkit`\ ）
   * - 5
     - ``robot_spec.py``
     - ``_add_cli_args`` 与返回 ``RunConfig`` 的 ``_parse_config``\ （:ref:`add-robot-config`\ ）
   * - 6
     - ``robot_spec.py``
     - ``_init_runtime`` 启动或连接运行时服务（:ref:`add-robot-runtime`\ ）
   * - 7
     - ``tests/unit_tests/robots/<name>/``、``tests/e2e_tests/suites/<name>.toml``
     - 离线 CPU 单元测试与声明式 GPU 端到端套件（:ref:`add-robot-testing`\ ）

进程边界与核心接口见 :doc:`architecture` 和 :doc:`interfaces`；新增 VLA / WAM 模型见 :doc:`add_action_model`。

.. _add-robot-entry:

1. 入口与组件清单
-----------------

每个机器人是 ``robots/<name>/`` 下的独立目录，包含供 ``rpent-install`` 读取的 ``component.toml``。共享仿真依赖与 ``env_server.py`` 放在 ``components/sim/<name>/`` 以便多机器人复用；仅没有共享仿真组件的真机驱动把 ``env_server.py`` 留在 ``robots/<name>/`` 下。

.. code-block:: text

   robots/myrobot/
       component.toml          # name、probe、python、requires、dependencies
       __init__.py             # 惰性包入口
       robot_spec.py           # RobotSpec、工厂函数、Dashboard spec、runtime 钩子
       env_client.py           # MyEnvClient — agent 侧 RPC stub
       prompt_bundle.py        # system_prompt() / user_prompt() 工厂
       prompts/                # 机器人专属提示词片段
       toolkit.py              # MyRobotToolkit、primitives 与工具定义

   components/sim/mysim/       # 共享仿真组件（仿真环境）
       component.toml          # name = "sim-mysim" 及仿真依赖
       env_server.py           # 环境侧 facade 与 RPC 服务

在 ``robots/myrobot/component.toml`` 中声明安装信息（所有环境均面向 Linux ``x86_64``）：

.. code-block:: toml

   schema = 2
   name = "robot-myrobot"
   probe = "robots.myrobot"
   planner = true
   python = ">=3.10,<3.13"
   requires = ["sim-mysim", "model-mymodel"]

   dependencies = []

.. dropdown:: 组件清单字段说明

   .. list-table::
      :header-rows: 1
      :widths: 18 82

      * - 字段
        - 作用
      * - ``schema``
        - 清单格式版本（``2``）。
      * - ``name``
        - 必须为 ``robot-<dir>``\ （或 ``sim-<dir>`` / ``model-<dir>``\ ），以前缀标明组件类别和目录位置。
      * - ``probe``
        - ``rpent-install install`` 与 ``doctor`` 检查的可导入包名（同时校验 ``robot_spec`` 与 ``env_client``）。
      * - ``planner``
        - 需要规划器栈时设为 ``true``\ （安装 ``rpent[planner]``\ ）；无规划器的仿真或模型服务省略该项。
      * - ``python``
        - 支持的 Python 版本范围（如 ``">=3.10,<3.13"``）；``rpent-install`` 选择所有组件交集中的最新次版本。
      * - ``requires``
        - 装入同一环境的其他组件（仿真环境、模型服务、工具包）。
      * - ``dependencies``
        - 仅本组件使用的 Python 依赖；多组件共享的依赖放在 ``components/infra/``。
      * - ``imports``
        - 可选，列出直接导入的同级机器人；双方至少有一侧在 ``requires`` 中声明对方。

``__init__.py`` 必须保持惰性加载，通过 ``__getattr__`` 延迟导出，避免 ``rpent --robot <name> --help``、``rpent-install doctor`` 或布局检查提前拉入仿真或模型依赖：

.. code-block:: python

   # robots/myrobot/__init__.py
   from typing import TYPE_CHECKING, Any

   if TYPE_CHECKING:
       from robots.myrobot.robot_spec import get_robot_spec, get_toolkit

   __all__ = ["get_robot_spec", "get_toolkit"]


   def __getattr__(name: str) -> Any:
       if name in __all__:
           from robots.myrobot import robot_spec

           return getattr(robot_spec, name)
       raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

在 ``robot_spec.py`` 中实现 ``get_robot_spec`` 与 ``get_toolkit``。``rpent/robots/base.py`` 会自动扫描 ``robots/`` 目录，无需修改任何中心注册表：

.. code-block:: python

   # robots/myrobot/robot_spec.py
   from rpent.dashboard.events import DashboardEventSink
   from rpent.memory import MemoryManager
   from rpent.robots.prompt_bundle import PromptBundle
   from rpent.robots.robot_spec import RobotSpec, RunConfig
   from rpent.utils.config import get_memory_dir
   from robots.myrobot.prompt_bundle import system_prompt, user_prompt

   MYROBOT_DASHBOARD_SPEC = {...}

   def get_robot_spec() -> RobotSpec:
       return RobotSpec(
           name="myrobot",
           prompts=PromptBundle(system=system_prompt, user=user_prompt),
           add_cli_args=_add_cli_args,
           parse_config=_parse_config,
           init_runtime=_init_runtime,
           resolve_dashboard=lambda args: MYROBOT_DASHBOARD_SPEC,
       )

   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ):
       from rpent.session.env_state import EnvState
       from robots.myrobot.toolkit import MyRobotToolkit

       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       return MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           state=EnvState(config.output_dir),
           memory=memory,
       )

.. dropdown:: Dashboard 规格与动态提示词变量（可选钩子）

   - ``resolve_dashboard(args)``：设为 ``None`` 表示禁用 Dashboard 控制。启用时返回配置字典，定义 ``task``\ （任务命令、校验字段、显示模板与输出 slug）、``runtime_components``\ （每项须声明 ``scope: "shared"`` 或 ``scope: "unique"``）及 ``primitives``\ （Dashboard 直接操作白名单）。相机标签页从每步 PNG 工件自动发现；任务建议保持静态，避免导入时依赖仿真包。完整格式见 ``robots/libero/robot_spec.py``。
   - ``prepare_prompt_vars``：可选钩子，在 ``init_runtime`` 连接完成后返回额外变量并覆盖合并到 ``RunConfig.prompt_vars``\ （例如根据已连接服务动态列出可用工具）。

.. _add-robot-env-rpc:

2. 环境客户端与服务端
---------------------

``env_client.py`` 运行在 agent 进程中，将方法调用转为 RPC 请求；``env_server.py`` 持有仿真环境或真机连接并处理请求。

2.1 环境客户端（Agent 侧）
~~~~~~~~~~~~~~~~~~~~~~~~~~

继承 :class:`~rpent.components.env.client.BaseEnvClient`。基类在连接时校验 ``env.get_env_meta``、执行初始 reset、缓存 ``last_obs``，并已实现 ``reset``、``step``、``chunk_step``、``render_camera``、``get_camera_meta`` 和 ``get_task_language``。子类只需补充平台专属方法及超时配置：

.. code-block:: python

   from rpent.components.env.client import BaseEnvClient

   class MyEnvClient(BaseEnvClient):
       _TIMEOUT_S = {
           **BaseEnvClient._TIMEOUT_S,
           "env.custom_method": 30.0,
       }

       def custom_method(self, arg):
           return self._client.call(
               "env.custom_method",
               args=(arg,),
               timeout_s=self._TIMEOUT_S["env.custom_method"],
           )

   env = MyEnvClient(rpc_client, expected_meta=expected_meta)

2.2 环境服务端（环境侧）
~~~~~~~~~~~~~~~~~~~~~~~~

继承 :class:`~rpent.components.env.facade.BaseEnvFacade`。基类注册通用路由、用读写锁串行化写操作，并通过 ``RpcFacade.serve`` 提供 HTTP/socket 服务、``healthz``、``shutdown`` 和父进程退出检测。所有返回值必须是普通 Python 或 NumPy 对象（不得返回 ``torch`` 张量，agent 侧不导入 PyTorch）：

.. code-block:: python

   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(BaseEnvFacade):
       def __init__(self, env, meta):
           self._env = env
           self._meta = meta
           super().__init__()

       def _register_rpc(self):
           super()._register_rpc()
           self._rpc["env.custom_method"] = self.custom_method

       def get_env_meta(self): ...
       def reset(self): ...
       def step(self, action): ...
       def chunk_step(self, actions, **kwargs): ...
       def get_camera_meta(self, camera_name, **kwargs): ...
       def render_camera(self, camera_name, **kwargs): ...
       def get_task_language(self): ...

       def custom_method(self, arg): ...

   facade = MyEnvFacade(env, meta)
   facade.serve(transport="http", host=host, port=port)

仅确认某自定义路由可与其他读操作安全并发时，才将其加入 ``_readonly_methods``。

.. dropdown:: EGL 渲染后端的单线程 ``serve``

   默认 ``RpcFacade.serve`` 会为每个请求分配工作线程并发处理。若环境服务端使用离屏 EGL 渲染（例如 robosuite / MuJoCo 的 ``render_camera``），EGL context 必须固定在同一线程。

   将 :class:`~rpent.utils.rpc.main_thread_serve.MainThreadServeMixin` 混入 facade 类（**位于** ``BaseEnvFacade`` 或 ``BaseVLAFacade`` **之前**）并直接继承其 ``serve``：transport server 运行在守护线程中，所有 RPC 分派通过队列交由调用 ``serve`` 的线程串行执行（参考 ``components/sim/robocasa/env_server.py`` 中的 ``RoboCasaEnvFacade``）：

   .. code-block:: python

      from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
      from rpent.components.env.facade import BaseEnvFacade

      class MyEnvFacade(MainThreadServeMixin, BaseEnvFacade):
          ...

      facade.serve(transport="http", host=host, port=port)

   覆盖后的 ``serve`` 完整保留 ``RpcFacade`` 契约，包括 ``healthz`` / ``shutdown``、父进程检测以及 ``enable_sessions=True`` 时的 ``session_sweep_s``。

.. dropdown:: 可选替代路径：接入外部评测器（XPolicyLab）

   使用 ``env_server.py`` 驱动仿真环境时可跳过本项。若仿真器官方评测客户端掌握 episode 主循环，参考 ``robots/robodojo/xpolicylab/``\ （``__main__.py`` 与 ``bridge.py``）将 RPent 作为策略侧接入：通过 `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ WebSocket 交换观测与动作，等待观测步号递增后再返回工具完成，并在 episode 结束时用 ``PlannerCancellation`` 取消未完成规划。配置见 :ref:`robodojo-experiment-reproduction`。

.. _add-robot-prompts:

3. 提示词（``prompt_bundle.py``）
---------------------------------

定义 ``system_prompt(variables)`` 和 ``user_prompt(variables)``，并在 ``robot_spec.py`` 中通过 ``PromptBundle`` 注册。所有规划器共用同一套提示词，直接以裸名称引用工具（如 ``move_to``、``view_env_state``）。

使用分层记忆的操作类机器人可复用 ``rpent/prompt/evaluate.py``、``rpent/prompt/explore.py`` 和 ``rpent/prompt/workflow.py``\ （省略关键字参数保留默认共享文本，传入 ``PromptNode`` 追加到其后，传入 ``None`` 省略该节）：

.. code-block:: python

   # robots/myrobot/prompt_bundle.py
   from collections.abc import Mapping

   from robots.myrobot.prompts import evaluate as evaluate_parts
   from robots.myrobot.prompts import explore as explore_parts
   from robots.myrobot.prompts import user as user_parts
   from rpent.prompt import evaluate, explore, workflow
   from rpent.prompt.utils import PromptNode

   def system_prompt(
       variables: Mapping[str, object] | None = None,
   ) -> dict[str, str]:
       """Return the system prompt sections for the selected backend and run mode."""
       variables = variables or {}
       exploring = variables.get("mode") == "explore"
       mode_workflow = explore if exploring else evaluate
       backend = str(variables.get("policy_backend") or "default")
       action = evaluate_parts.action_section(backend)
       return mode_workflow.system_prompt(
           role=evaluate_parts.ROLE,
           perception=evaluate_parts.PERCEPTION,
           action=action,
           recovery=explore_parts.RECOVERY if exploring else evaluate_parts.RECOVERY,
           success=explore_parts.SUCCESS if exploring else evaluate_parts.SUCCESS,
       )

   def user_prompt(
       variables: Mapping[str, object] | None = None,
   ) -> dict[str, PromptNode]:
       """Return the user prompt sections for the selected run mode."""
       exploring = (variables or {}).get("mode") == "explore"
       begin = explore_parts.BEGIN if exploring else user_parts.BEGIN
       return workflow.user_prompt(user_parts.TASK, begin)

``PromptBundle.render`` 按以下顺序合并变量后填充 ``{{placeholder}}``\ ：（1）\ ``RunConfig.prompt_vars``，（2）runner 注入的 ``output_dir`` 及探索模式的 ``session_number`` / ``session_max``\ （CLI 仅在续跑轮次更新它们，因此探索模式需在 ``prompt_vars`` 中给出初值），（3）\ ``prepare_prompt_vars`` 返回的覆盖值。未定义的占位符会抛出 ``KeyError``。

.. dropdown:: 共享工作流章节与模块拆分

   ``rpent/prompt/workflow.py`` 按顺序定义了 7 个章节，与 ``system_prompt(...)`` 的关键字参数一一对应：

   .. list-table::
      :header-rows: 1
      :widths: 28 22 50

      * - 章节
        - 参数名
        - 职责
      * - ``ROLE AND TASK``
        - ``role``
        - 任务目标及判定成功所需证据。
      * - ``RUNTIME AND SAFETY``
        - ``runtime``
        - 限制仅调用已注册工具和授权数据。
      * - ``INITIALIZATION AND MEMORY``
        - ``initialization``
        - 启动检查与记忆读取顺序。
      * - ``PERCEPTION AND LOCALIZATION``
        - ``perception``
        - 目标识别与空间定位指导。
      * - ``ACTION AND VERIFICATION``
        - ``action``
        - 动作选择及动作后状态核验。
      * - ``RECOVERY AND BUDGET``
        - ``recovery``
        - 重试、纠偏及预算内停止条件。
      * - ``SUCCESS AND REPORTING``
        - ``success``
        - 核对环境成败判定并收尾汇报。

   机器人专属提示词放在 ``robots/<robot>/prompts/`` 下，按 ``evaluate.py``、``explore.py``\ （含 ``proposal_frontmatter`` 参数）和 ``user.py`` 拆分。不适合该工作流的任务可直接返回自定义 ``dict[str, PromptNode]``，并用 ``rpent.prompt.utils`` 中的 ``BulletList`` 与 ``Numbered`` 组织列表。

.. _add-robot-toolkit:

4. 工具包与原语（``toolkit.py``）
---------------------------------

在 ``toolkit.py`` 中实现机器人的 ``Toolkit`` 子类与原语（较复杂的可像 LIBERO 一样把工具函数拆到 ``tools.py``）。一个 toolkit 主要串联四部分（``@tool`` 选项、取消与 ``execution_uncertain`` 详见 :doc:`add_primitive`\ ）：

1. **原语类**\ （``MyRobotPrimitives``）：接收 ``runtime_kwargs``\ （如 ``env``、``model``），暴露返回 ``ToolResult`` 的 ``@tool`` 方法。
2. **每步状态快照**\ （``dump_state``）：调用 ``env_state.record_step(...)`` 并通过 ``env_state.save(...)`` 保存图像或数组（``record_step`` 块内省略 ``step``，运行级工件传 ``step=None``）。``dump_state`` 是所有观测模态的唯一来源；``EnvState`` 自动登记逻辑文件名，调用方无需拼接存储路径。
3. **Toolkit 子类**：向 ``super().__init__(...)`` 传入 ``dashboard_events``、``state`` 和 ``memory``\ （``MemoryManager | None``）；初始化原语并记录第 0 步快照；用 ``self.add_tools(iter_tools(self._primitives))`` 和 ``self.add_tool(...)`` 注册工具。
4. **清理**\ （``close``）：先调用 ``super().close()``，再写出剩余运行级工件（如 ``episode.mp4``）并释放客户端资源。

.. _add-robot-move-to:

共享 ``move_to`` 控制器（可选）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``rpent/tools/move_to/`` 提供可复用的 ``servo_move_to``\ （闭环笛卡尔伺服）与 ``planned_move_to``\ （关节空间运动规划），以及 ``rpent/tools/move_to/orientation.py`` 中的四元数和偏航角工具函数。两者均自动校验目标并在 ``ToolResult.data`` 中写入 ``reached`` 与 ``move_status``。

.. dropdown:: 实现和测试 ``move_to``

   1. 在机器人的 ``move_to`` 方法中调用对应控制器并传入回调：

      **闭环伺服**\ （``servo_move_to``）

      传入世界坐标系目标 ``xyz``\ （米）、``max_steps`` 与 ``pos_tol``\ （米）。完整示例见 ``robots/libero/tools.py`` 与 ``robots/robocasa/primitives.py``。

      .. list-table::
         :header-rows: 1
         :widths: 36 64

         * - 回调函数
           - 契约说明
         * - ``read_position()``
           - 返回世界坐标系末端位置 ``[x, y, z]``\ （米）。
         * - ``step_towards(error, yaw_error)``
           - 根据位置与可选偏航角误差执行一步动作（负责步长裁剪、坐标变换、取消检查与 ``env.step``）。
         * - ``is_done()``\ （可选）
           - episode 结束时返回 ``True``。
         * - ``read_yaw_error()``\ （可选）
           - 返回带符号的偏航角误差（弧度），无定义时返回 ``None``。

      .. code-block:: python

         from rpent.tools import ToolResult, tool
         from rpent.tools.move_to import servo_move_to

         class MyRobotPrimitives:
             @tool
             def move_to(
                 self,
                 xyz: list[float],
                 *,
                 max_steps: int = 80,
                 tol: float = 0.012,
             ) -> ToolResult:
                 """Move the end effector to a world-frame XYZ target in meters."""
                 outcome = servo_move_to(
                     xyz,
                     read_position=lambda: self.env.eef_pos,
                     step_towards=self.step_towards,
                     max_steps=max_steps,
                     pos_tol=tol,
                     is_done=lambda: self.env.terminated or self.env.truncated,
                 )
                 return ToolResult(
                     data={
                         "reached": outcome.reached,
                         "move_status": outcome.status,
                         "steps_used": outcome.steps_used,
                         "final_dist_m": outcome.position_error_m,
                     }
                 )

      **运动规划**\ （``planned_move_to``）

      传入世界坐标系 ``xyz``\ （米）、``[qw, qx, qy, qz]`` 四元数 ``quat``\ （``None`` 表示保持当前姿态）及 ``substeps``\ （``0`` 保留全部路点）。默认 ``pos_tol=0.02`` m、``rot_tol=0.1`` rad（均须为有限正数）；仅整条路径执行完毕且位置、姿态误差均在容差内时 ``reached`` 为 ``True``。参考 ``robots/robotwin/primitives.py`` 与 ``robots/robodojo/primitives.py``。

      .. list-table::
         :header-rows: 1
         :widths: 36 64

         * - 回调函数
           - 契约说明
         * - ``read_pose()``
           - 返回七维世界位姿 NumPy 数组 ``[x, y, z, qw, qx, qy, qz]``。
         * - ``plan_path(target_pose)``
           - 返回含 ``status`` 的字典；为 ``"Success"`` 时含形状 ``[N, D]`` 的关节路点数组 ``position``。
         * - ``execute_path(waypoints)``
           - 执行采样路点并返回 ``(ToolResult, episode_ended)``，通过 ``ToolResult.data["completed"]`` 标记是否走完。
         * - ``check_cancelled()``
           - 在规划前后调用，收到取消请求时抛异常。

      ``planned_move_to`` 会把规划状态、``waypoints``、最终位姿误差、``reached`` 和 ``move_status`` 合并写入 ``ToolResult``，即使随后到达取消请求也保留该结果。

   2. 在 ``tests/unit_tests/robots/<name>/`` 中补充离线单元测试，覆盖到位判定、episode 结束、取消及步数/路点上限（参考 ``tests/unit_tests/robots/robocasa/test_move_to_contracts.py`` 与 ``tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py``）。

.. _add-robot-config:

5. 命令行参数与 ``RunConfig``
-----------------------------

在 ``_add_cli_args(parser, use_dashboard)`` 中注册机器人专属参数，在 ``_parse_config(args)`` 中校验并返回 :class:`~rpent.robots.RunConfig`。``use_dashboard=True`` 时单任务参数保持可选，由 Dashboard TaskRun 在调用 ``_parse_config`` 前填入：

.. code-block:: python

   from pathlib import Path

   def _add_cli_args(parser, use_dashboard) -> None:
       required = not use_dashboard
       parser.add_argument("--suite", default=None, required=required)
       parser.add_argument("--task", type=int, default=None, required=required)
       parser.add_argument("--seed", type=int, default=0)

   def _parse_config(args) -> RunConfig:
       if not args.suite:
           raise ValueError("--suite is required")
       recipe_tag = f"{args.suite}_t{args.task}_s{args.seed}"
       output_dir = Path(args.output_dir or f"logs/myrobot/{recipe_tag}")
       prompt_vars = {"suite": args.suite, "task": args.task, "seed": args.seed}
       return RunConfig(
           recipe_tag=recipe_tag,
           output_dir=output_dir,
           prompt_vars=prompt_vars,
           task_desc={"suite": args.suite, "task": args.task, "seed": args.seed},
       )

``RunConfig`` 核心字段：

- ``recipe_tag``：单次运行标签，用于 recipe 路径、规划器日志和 transcript。
- ``output_dir``：由 ``init_output_dir`` 创建的本次运行工作目录。
- ``prompt_vars``：传给 ``PromptBundle.render`` 的模板变量字典。
- ``task_desc``：原样写入 transcript JSON 的任务标识字典。
- ``mcp_servers``：可选的机器人自带 MCP 服务元组（通过 ``parse_mcp_servers`` 解析），运行时与 ``--mcp-config`` 合并（见 :ref:`external-mcp-servers`\ ）。

.. _add-robot-runtime:

6. 运行时初始化（``_init_runtime``）
------------------------------------

``_init_runtime(args, output_dir, dashboard_events, components)`` 返回 ``(owned_daemons, runtime_kwargs)``：

- ``owned_daemons``：仅包含当前进程实际拉起的 ``ProcessDaemon`` 子进程，绝不能把外部 ``--env-endpoint`` / ``--am-endpoint`` 服务加入其中。
- ``runtime_kwargs``：传给 ``get_toolkit`` 的依赖字典（通常包含 ``{"env": MyEnvClient(...), "model": MyModelClient(...)}``）。
- ``components``：普通 CLI 传入 ``None``\ （启动全部服务）；Dashboard 分两次传入子集（先 ``scope: "shared"``，再为每个 TaskRun 传 ``scope: "unique"``；LIBERO 为 ``{"vla", "sam3"}`` 与 ``{"env"}``）。

启动任何进程前先拒绝未知 component 名称。用 ``rpent.robots.runtime.try_spawn_server`` 与 ``try_wait_server`` 包装启动与就绪等待，保证 Dashboard 状态事件与部分启动失败清理一致；同时启动多个较慢的本地服务时，先全部拉起再依次等待就绪以重叠初始化时间（参考 ``robots/libero/robot_spec.py`` 与 ``robots/robocasa/robot_spec.py``）：

.. code-block:: python

   from rpent.robots.runtime import try_spawn_server, try_wait_server

   def _init_runtime(args, output_dir, dashboard_events, components):
       selected = {"env", "model"} if components is None else set(components)
       daemons, runtime_kwargs = [], {}

       if "env" in selected:
           env_handle = try_spawn_server(
               lambda: spawn_env_server(args, output_dir),
               daemons,
               dashboard_events=dashboard_events,
               component="env",
           )
           runtime_kwargs["env"] = try_wait_server(
               lambda: connect_env_client(env_handle),
               daemons,
               dashboard_events=dashboard_events,
               component="env",
           )
       return daemons, runtime_kwargs

.. _add-robot-testing:

7. 测试与验证
-------------

每个新机器人接入需要两层测试（完整命令与 CI 调度规则见 :doc:`testing`\ ）：

1. **离线 CPU 单元测试**\ （``tests/unit_tests/robots/<name>/``）：用 fake 或本地 loopback 服务覆盖参数解析、``RunConfig``、提示词、工具 schema/分派与运行时启停清理，无需 GPU 或仿真器：

   .. code-block:: bash

      pytest tests/unit_tests/robots/<name> -v
      ./tests/tooling/run.sh layout

2. **声明式 GPU 端到端套件**\ （``tests/e2e_tests/suites/<name>.toml``）：声明安装组件、共享资产与权重路径、工具示例参数及每个动作模型后端对应的 ``[[cases]]``\ （参考 ``tests/e2e_tests/suites/libero.toml``）。共享运行器（``tests/e2e_tests/runner.py`` 与 ``test_suites.py``）使用工具遍历 ``FunctionModel`` 驱动公开 CLI 验证：

   - 每个暴露的工具均无报错调用至少一次并最终调用 ``finish``\ （记入 ``tool-coverage.json``）。
   - ``states.json`` 中记录至少一次真实环境动作且无错误、生成预期观测工件，所有自启动 daemon 干净退出。
   - 缺少可选权重或 endpoint 时仅跳过对应用例；该有界接入测试不要求任务原生成功。

可选进阶能力
------------

.. dropdown:: 保存评测结果文件（``RobotSpec.finalize_run``）

   通过 ``RobotSpec(..., finalize_run=_finalize_run)`` 注册收尾回调。CLI 和 Dashboard runner 都会在清理后传入 ``RunFinalizationContext``，提供 ``environment_success``\ （在关闭 toolkit 前采集）、``stop_reason``、``cancelled_reason``、``agent_error`` 与 ``stop_info``：

   .. code-block:: python

      from rpent.evaluation import RunFinalizationContext, write_json_atomic

      def _finalize_run(context: RunFinalizationContext):
          return write_json_atomic(
              context.output_dir / "result.json",
              {
                  "robot": context.robot_name,
                  "task": dict(context.task_desc),
                  "success": context.environment_success,
                  "stop_reason": context.stop_reason,
                  "cancelled_reason": context.cancelled_reason,
              },
          )

   评测清单与汇总逻辑保留在机器人包内；需要同时记录 ``finish`` 准许与操作员判定的参考见 :doc:`../simulators/libero`。

.. dropdown:: 支持 Code as Policy 与 ``--no-am``

   已有工具默认支持 ``--policy-mode code``；设置 ``PromptBundle.code_system`` 可提供 Code as Policy 专属提示词。

   若机器人在无动作模型时也能执行控制并采集观测，可按三步支持 ``--no-am``：

   1. 设置 ``RobotSpec.supports_no_am = True``。
   2. 用 ``rpent.components.models.backends.select_optional_am`` 解析可选模型，在 ``resolve_dashboard`` 返回的 ``runtime_components`` 中为模型条目添加 ``"role": "action_model"``，并用 ``rpent.robots.runtime.select_runtime_components`` 筛选服务。
   3. 构造 ``Toolkit`` 时传入 ``action_model_available=am_client is not None``，对依赖模型的工具加上 ``@tool(requires_action_model=True)``，未连接模型时 ``Toolkit`` 会自动隐藏它们。

   .. code-block:: python

      # 放在 robot_spec.py 的 _init_runtime(...) 内
      am_config = select_optional_am(args, "myrobot")
      selected = select_runtime_components(args, dashboard_spec["runtime_components"])

      # toolkit.py
      class MyRobotToolkit(Toolkit):
          def __init__(self, ..., am_client=None):
              super().__init__(..., action_model_available=am_client is not None)

          @tool(requires_action_model=True)
          def vla_act(self, instruction: str) -> ToolResult:
              ...

   按 :doc:`../guides/code_as_policy` 用 ``--policy-mode code --no-am`` 验证跳过模型启动（参考 ``robots/libero/robot_spec.py`` 与 ``robots/robodojo/robot_spec.py``）。

.. dropdown:: 自定义外部 MCP 注册

   RPent 会在 ``get_toolkit`` 返回后自动挂载 ``--mcp-config`` 与 ``RunConfig.mcp_servers`` 中的全部外部 MCP 服务（见 :ref:`external-mcp-servers`\ ）。如需限定暴露的工具，或要求与机器人动作互斥执行（``sync_with_robot=True``，执行后触发 ``get_env_state`` 并将远端结果写入 ``tool_result``），可在 ``get_toolkit`` 内调用 ``Toolkit.add_mcp_tools``：

   .. code-block:: python

      def get_toolkit(*, runtime_kwargs, dashboard_events, config):
          from rpent.session.env_state import EnvState

          memory = None
          if config.use_memory:
              memory = MemoryManager(
                  root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
              )
          toolkit = MyRobotToolkit(
              runtime_kwargs=runtime_kwargs,
              dashboard_events=dashboard_events,
              state=EnvState(config.output_dir),
              memory=memory,
          )
          if any(server.name == "dock" for server in config.mcp_servers):
              toolkit.add_mcp_tools(
                  config.mcp_servers,
                  tools={"dock": ["set_charging_dock", "read_battery"]},
                  sync_with_robot=True,
              )
          return toolkit

   自动挂载会跳过已通过 ``add_mcp_tools`` 注册的服务；引用未声明的服务或被排除的工具会抛出 ``ValueError``。
