添加机器人或仿真环境
==============================

本指南介绍如何将新的真实机器人或仿真环境接入 RPent，让语言模型通过工具调用完成任务。完整的参考实现见 ``robots/libero/``。

接入原则
--------

- **复用 RPent 公共抽象。** Env、VLA、运行时和 Memory 优先复用已有组件，例如 ``BaseEnvClient``、``BaseEnvFacade``、``BaseVLAClient``、 ``BaseVLAFacade`` 和 ``MemoryManager``。
- **优先复用 RLinf 的 Env、VLA 或 WAM。** 如果 RLinf 已有对应实现，RPent 尽量只增加必要的适配层。
- **尽量和现有机器人接入方式保持一致。** ``RobotSpec``、Prompt、Toolkit 和运行时尽量参考已有实现，不为单个机器人引入新的公共机制。
- **无法复用时说明原因。** 如果 RPent 或 RLinf 已有相关 Env / VLA 但无法复用，请在 PR 描述中说明或提交 issue，帮助改进现有抽象。

接入步骤概览
------------

RPent 的整体进程划分、服务职责和通信方式见 :doc:`系统说明 <architecture>`。接入机器人或仿真环境时，按以下顺序实现扩展点：

1. 在 :ref:`入口 <add-robot-entry>` 中注册 ``RobotSpec`` 和 toolkit 工厂，并声明 ``component.toml``。
2. 实现 :ref:`env_client 和 env_server <add-robot-env-rpc>`。如需接入 VLA 服务和 model client，参见
   :ref:`添加一个 VLA（或其他基于模型的原语）<add-primitive-model-based>`。
3. :ref:`定义 prompt <add-robot-prompts>`。
4. :ref:`实现 toolkit 和 primitives <add-robot-toolkit>`。
5. :ref:`注册环境参数并生成 RunConfig <add-robot-config>`。
6. 实现 :ref:`runtime 钩子 <add-robot-runtime>`：同一个钩子既能为普通 CLI 初始化完整 runtime，也能为 Dashboard 初始化指定的 component 子集。
7. 补充 :ref:`离线 CPU 单元测试与声明式 GPU 端到端套件 <add-robot-testing>`\ （``tests/e2e_tests/suites/<name>.toml``）。

.. _add-robot-entry:

入口与组件清单
--------------

每个机器人对应 ``robots/`` 下的一个组件目录，并配有一份 ``component.toml`` 清单声明安装方式。以新机器人 ``myrobot`` 为例，目录结构如下：

.. code-block:: text

   robots/myrobot/
       component.toml          # name、probe、python、requires、dependencies
       __init__.py             # 惰性包入口
       robot_spec.py           # RobotSpec、工厂、Dashboard 描述和 runtime 钩子
       env_client.py           # MyEnvClient —— agent 侧 RPC 客户端（第 1 节）
       prompt_bundle.py        # system_prompt()/user_prompt() 提示词工厂（第 2 节）
       prompts/                # 机器人专用提示词模块（第 2 节）
       toolkit.py              # MyRobotToolkit、primitives 与工具定义（第 3 节）

   components/sim/mysim/       # 共享仿真器组件（接入仿真环境时）
       component.toml          # name = "sim-mysim" 及仿真器依赖
       env_server.py           # 服务端 facade 与 RPC 服务（第 1 节）

``robots/myrobot/component.toml`` 声明 ``rpent-install`` 读取的清单字段：

.. code-block:: toml

   schema = 2
   name = "robot-myrobot"
   probe = "robots.myrobot"
   planner = true
   python = ">=3.10,<3.13"
   requires = ["sim-mysim", "model-mymodel"]

   dependencies = []

仿真器包依赖（例如 ``dependencies = ["my-simulator==1.2"]``）与 ``env_server.py`` 放在 ``components/sim/<name>/`` 中，以便多个机器人复用；只有真机驱动没有共享仿真器组件时，才把 ``env_server.py`` 与硬件专属的 ``dependencies`` 直接放在 ``robots/<name>/`` 下。

所有环境均面向 Linux ``x86_64``，因此清单无需声明平台字段；核心字段说明如下：

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 字段
     - 说明
   * - ``schema``
     - 清单格式版本（``2``）。
   * - ``name``
     - 必须为 ``robot-<目录名>``，前缀决定组件类型与代码位置。
   * - ``probe``
     - 可导入的包路径。``rpent-install install`` 与 ``doctor`` 会导入该包及其包含的入口模块（``robot_spec``、``env_client``），确认真实依赖已就绪。
   * - ``planner``
     - 设为 ``true`` 时，在运行时层 ``rpent`` 之上额外安装 ``rpent[planner]``；仅提供模型服务或仿真器的组件可省略此字段。
   * - ``python``
     - 支持的 Python 版本范围（例如 ``">=3.10,<3.13"``）；``rpent-install`` 会选择环境内所有组件共同支持的最新版本。
   * - ``requires``
     - 需安装到同一环境中的其他组件（通常是对应的仿真器、模型服务和工具）。
   * - ``dependencies``
     - 仅限本机器人独有的 Python 依赖；多个组件共用的依赖应放到 ``components/infra/`` 下的基础设施组件中。
   * - ``imports``
     - 只有本机器人直接复用另一个机器人的代码时填写对方名称，且两者之一须在 ``requires`` 中声明对方以确保一同安装。工具包与模型服务通过契约解耦，不互相 import。
   * - ``external_runtime``
     - 若 ``model-*`` 组件的 ``dependencies`` 为空、只安装 RPent RPC 适配层且模型服务端运行在独立环境中，须设为 ``true``；``rpent-install list``\ （或 ``rpent list``）会将其标注为 ``[external runtime]``。

``__init__.py`` 是包入口，不能在导入时加载重依赖。CLI 参数解析（``rpent --robot <name> --help``）、组件导入检查（``rpent-install doctor``）和布局检查导入 ``robots.<name>`` 时，不得提前拉起可选的仿真环境或模型依赖。通过 ``__getattr__`` 暴露工厂：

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

``rpent/robots/base.py`` 中的注册表会按需导入 ``robots.<name>``，并调用这两个函数：

.. code-block:: python

   # robots/myrobot/robot_spec.py
   from rpent.dashboard.events import DashboardEventSink
   from rpent.memory import MemoryManager
   from rpent.robots.robot_spec import RobotSpec, RunConfig
   from rpent.robots.prompt_bundle import PromptBundle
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
       from robots.myrobot.toolkit import MyRobotToolkit
       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       return MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           memory=memory,
       )

   def _add_cli_args(parser, use_dashboard) -> None:
       """向共享 parser 注册机器人参数。见第 4 节。"""
       ...

   def _parse_config(args) -> RunConfig:
       """校验最终的 args，返回 RunConfig。见第 4 节。"""
       ...

   def _init_runtime(
       args,
       output_dir,
       dashboard_events: DashboardEventSink,
       components: set[str] | None,
   ):
       """初始化全部 runtime components，或只初始化指定子集。

       返回 (daemons, runtime_kwargs)。见第 5 节。
       """
       ...

``resolve_dashboard`` 是可选回调；环境不支持 Dashboard 控制时保持为 ``None``。支持时，由回调返回机器人包中定义的配置：其中 ``task`` 描述命令、校验字段、展示模板和输出目录名称；机器人专用的会话设置仍通过普通命令行参数传入；``runtime_components`` 定义界面中的服务列表；``primitives`` 按顺序列出 Dashboard 展示并允许直接执行的 Toolkit 动作。相机标签页根据每步记录的 PNG 图像文件自动生成。任务候选项应直接保存在该配置中，避免导入机器人包时依赖仿真器包。完整结构参考 ``robots/libero/robot_spec.py``。

``_resolve_robot(name)`` 通过 ``importlib.import_module(f"robots.{name}")`` 动态加载机器人包。因此，只需将机器人包放在 ``robots/`` 下，无需维护中央注册列表。

``resolve_dashboard(args)`` 回调接收解析后的会话参数，可根据 ``--am-backend`` 等选项选择组件。固定布局直接返回静态配置即可，如上例所示。实体环境检查和 Dashboard 启动均调用此回调。

``prepare_prompt_vars`` 是可选钩子：在 ``init_runtime`` 连接任务后细化 Prompt 变量，例如列出服务实际注册的工具。返回的映射会合并到 ``RunConfig.prompt_vars``，供用户 Prompt 与系统 Prompt 渲染；交互式 CLI 的首条消息仍采用合并前的结果作为可编辑默认值。若 ``get_toolkit`` 也需要这些运行时信息，应让它和 Prompt 根据同一份信息生成工具列表，确保 Prompt 列出的工具与 Toolkit 实际注册的工具一致。

下文依次说明这些模块需要实现的内容。``_add_cli_args`` 和 ``_parse_config`` 见第 4 节，runtime 钩子见第 5 节。

.. _add-robot-env-rpc:

1. ``env_client.py`` + ``env_server.py``
-----------------------------------------

这两个文件连接 agent 进程与 ``env_server``。client 在 agent 进程内将方法调用转换成 RPC 请求，``env_server`` 负责处理这些请求。

1.1 Env client（agent 侧）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

继承 :class:`rpent.components.env.client.BaseEnvClient`。它已经负责启动时校验 ``env.get_env_meta``、执行首次 reset、缓存 ``last_obs``，并实现公共的 ``reset``、``step``、``chunk_step``、``render_camera``、``get_camera_meta`` 和 ``get_task_language`` RPC。子类只需增加环境专用方法；扩展方法需要独立超时时，再扩展超时表。RPC 名称需要保持稳定，因为服务端 facade 会显式注册每个名称。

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

1.2 Env server（环境侧）
~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``env_server`` 中定义与 client API 对应的 facade 类，例如 ``MyEnvFacade``。该类继承
:class:`rpent.components.env.facade.BaseEnvFacade`；基类已提供公共 RPC 路由和
读写分派锁。子类实现公共环境方法，并通过 ``_register_rpc`` 增加环境专用路由。方法接收与 client 一致的位置参数和关键字参数，返回传输层支持的 Python / NumPy 值（不要返回 torch；agent 进程不导入 torch）。

.. code-block:: python

   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(BaseEnvFacade):
       def __init__(self, env, meta):
           self._env = env
           self._meta = meta
           super().__init__()

       def _register_rpc(self):
           super()._register_rpc()
           # 自定义方法需额外注册
           self._rpc["env.custom_method"] = self.custom_method

       # BaseEnvFacade 要求的抽象方法必须实现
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

``BaseEnvFacade`` 通过 ``_register_rpc`` 注册公共路由，并使用读写锁串行化会改变状态的调用。只有确认某个扩展路由可以安全地与其他读操作并发时，才把它加入 ``_readonly_methods``。继承的 ``RpcFacade.serve`` 负责绑定传输方式（HTTP 或 socket）、提供 ``healthz`` 和 ``shutdown``、检测父进程退出并执行资源清理。

1.3 接入外部评测器（可选替代路径）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

本节仅适用于由官方评测客户端主导回合循环的仿真环境；使用 ``env_server.py`` 驱动仿真时可跳过。此时需将 RPent 作为策略端接入，参考 ``robots/robodojo/xpolicylab/``\ （入口 ``__main__.py``、桥接 ``bridge.py``）：通过 `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ WebSocket 接口接收观测并返回动作，等观测步数递增后再向工具确认执行完成；回合结束时用 ``PlannerCancellation`` 取消未完成的规划任务，防止残留动作落入下一回合。在 RoboDojo 中，策略进程仅负责规划和本地 cuRobo 运动规划，因此需先将 VPP2 与 SAM3 作为独立服务启动；完整复现步骤见 :ref:`robodojo-experiment-reproduction`。

.. _add-robot-prompts:

2. ``prompt_bundle.py``
-----------------------

该模块负责为机器人的不同运行模式和规划器生成系统与用户提示词。在其中定义 ``system_prompt(variables)`` 和 ``user_prompt(variables)`` 两个工厂函数，并在 ``robot_spec.py`` 中通过 ``PromptBundle(system=system_prompt, user=user_prompt)`` 注册（见上文“入口与组件清单”）。所有规划器（API loop、Claude Code、Codex）共用同一套提示词，正文直接使用工具裸名（如 ``move_to``、``view_env_state``），无需分别维护 CLI 与 API 副本。

接入带分层记忆和观测闭环的操作类机器人时，建议在 ``prompt_bundle.py`` 中复用 ``rpent/prompt/`` 的共享工作流：评测模式调用 ``rpent/prompt/evaluate.py``，探索模式调用 ``rpent/prompt/explore.py``，用户提示词调用 ``rpent/prompt/workflow.py`` 的 ``user_prompt``\ （参考 ``robots/libero/``、``robots/robocasa/`` 和 ``robots/robotwin/``）。省略分节参数时保留共享默认内容；传入机器人专用 ``PromptNode``\ （字符串、``BulletList`` 或 ``Numbered``）会在共享内容后追加；传入 ``None`` 则整节省略。下面的示意代码展示了 ``prompt_bundle.py`` 的常见写法，其中 ``robots/<robot>/prompts/`` 的拆分方式见下方折叠块：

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
       """根据所选后端与运行模式返回系统提示词分节。"""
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
       """根据运行模式返回用户提示词分节。"""
       exploring = (variables or {}).get("mode") == "explore"
       begin = explore_parts.BEGIN if exploring else user_parts.BEGIN
       return workflow.user_prompt(user_parts.TASK, begin)

``PromptBundle.render`` 将合并后的渲染变量（``Mapping[str, object] | None``）传入两个工厂函数，组装返回的 ``dict[str, PromptNode]`` 分节，并填充 ``{{placeholder}}`` 占位符。变量按以下顺序合并（后者覆盖前者）：

- ``parse_config`` 填充的 ``RunConfig.prompt_vars``：机器人自定义字段，如 ``mode``\ （``"eval"`` 或 ``"explore"``）、``policy_backend``、``task_name``、``seed``、``memory_dir`` 和 ``recipe_tag``。探索模式下若模板引用 ``session_number`` 或 ``session_max``，需在此填入初值：CLI 仅在续接会话（``session_number > 1``）更新这两个字段，Dashboard 会在每次 ``system`` 渲染时注入。
- runner 注入字段：渲染前注入 ``output_dir``，以及上述探索模式的 ``session_number`` 和 ``session_max`` 更新值。
- ``prepare_prompt_vars`` 钩子返回的覆盖值（若已注册）。

模板中引用未定义的占位符会直接抛出 ``KeyError``，不会渲染为空字符串。

在 ``policy_mode == "code"`` 下，RPent 始终复用 ``PromptBundle.code_system`` 作为 ``Robot operating knowledge`` 分节，仅外层基础提示词随 ``--context-strategy`` 切换：``default`` 模式（由规划器自行维护对话历史）使用常规 Code as Policy 基础提示词，``reconstructed_history`` 模式（由 RPent 每轮按结构化历史重建提示词，见 :ref:`code-as-policy-stateless`\ ）则使用无状态基础提示词。

.. dropdown:: 共享工作流分节与关键字参数对照

   ``rpent/prompt/workflow.py`` 按固定顺序定义七个分节，与 ``system_prompt(...)`` 的七个关键字参数一一对应：

   .. list-table::
      :header-rows: 1
      :widths: 28 24 48

      * - 分节
        - 关键字参数
        - 职责
      * - ``ROLE AND TASK``
        - ``role``
        - 明确任务目标与成功判定依据。
      * - ``RUNTIME AND SAFETY``
        - ``runtime``
        - 限定仅通过注册工具控制环境，并约束可访问的数据范围。
      * - ``INITIALIZATION AND MEMORY``
        - ``initialization``
        - 规定启动检查与记忆读取顺序。
      * - ``PERCEPTION AND LOCALIZATION``
        - ``perception``
        - 说明如何识别目标并确定位置。
      * - ``ACTION AND VERIFICATION``
        - ``action``
        - 选择动作并根据观测验证实际效果。
      * - ``RECOVERY AND BUDGET``
        - ``recovery``
        - 按剩余预算决定何时纠偏、重试或停止。
      * - ``SUCCESS AND REPORTING``
        - ``success``
        - 核对环境判定并记录结果。

.. dropdown:: 目录拆分与自定义分节字典

   机器人专用提示词建议在 ``robots/<robot>/prompts/`` 下按职责拆分：

   - ``evaluate.py``：机器人专用的角色目标（``ROLE``）、感知、动作、纠偏与评测收尾规则（支持多种动作模型时可在此按后端组织动作说明）。
   - ``explore.py``：探索模式的纠偏（``RECOVERY``）、收尾（``SUCCESS``）、启动指令（``BEGIN``）、重置前交接笔记，以及传入 ``proposal_frontmatter`` 的记忆提案参数。
   - ``user.py``：单次运行的 ``TASK`` 元信息与评测模式 ``BEGIN`` 启动指令。

   若机器人不适用 ``rpent/prompt/workflow.py``\ （如紧凑 WAM 提示词或非操作类任务），可直接返回自定义 ``dict[str, PromptNode]`` 分节字典，并按需使用 ``rpent.prompt.utils`` 中的 ``BulletList`` 和 ``Numbered`` 组织列表。

.. _add-robot-toolkit:

3. ``toolkit.py``
------------------

该模块负责工具定义、动作原语、每步状态记录，以及允许通过 MCP 调用的工具列表。LIBERO 将这些内容分布在 ``tools.py`` 和 ``toolkit.py`` 中；新增机器人时，也可以将它们放在同一个 ``toolkit.py`` 中。

toolkit 模块通常包含四部分：

**Primitives 类**\ （例如 ``MyRobotPrimitives``）是 toolkit 持有的 Python 对象。它保存 ``EnvClient``、VLA ``model`` client 和单次运行所需的状态。每个原语工具（``move_to``、``pi0_pick``、``release`` 等）对应一个方法，并返回包含日志数据和可选 PNG 图片的 ``ToolResult``。

**工具定义和处理函数** 是使用 ``@tool`` 声明的函数或方法。参数类型注解和 Google 风格 docstring 提供 schema 与说明，包括 ``view_env_state``、``back_project`` 等读取工具。

**每步状态 dump** —— ``dump_state(driver, env_state, log)`` 通过 ``env_state.record_step(...)`` 创建由 ``EnvState`` 持有的步骤，并取得分配的 step index；该 ``StepRecord`` 会被立即追加并提交。大型观测通过 ``env_state.save(...)`` 保存——在 ``record_step`` 块内可省略 ``step`` 参数（默认指向刚创建的步骤），传显式 ``step=<int>`` 可指定其它步骤，``step=None`` 用于运行级工件。每次保存成功后，``EnvState`` 会自动把基础文件名加入该 ``StepRecord`` 的扁平 ``artifacts`` 集合；读取方直接使用规范化的工件文件名。

**Toolkit 类** 继承 ``rpent.tools.toolkit.Toolkit``：

- 在 ``super().__init__(...)`` 中传入 ``memory``\ （``MemoryManager | None``）和 ``state``。仅在 ``config.use_memory`` 为真时构造 ``MemoryManager``，构造时设置 ``memory_access`` 和 ``inbox_cell_tag``。评测默认以只读方式访问记忆。
- 在 ``__init__`` 中通过自定义的初始化辅助方法构建 primitives（LIBERO 中的方法名为 ``init_primitives``；它会调用 ``EnvState.reset()``、构造原语并 dump 第 0 步）,
- 用 ``self.add_tools(iter_tools(self._primitives))`` 或 ``self.add_tool(definition)`` 注册绑定后的工具；通过 ``definition.with_handler(...)`` 绑定内部资源或执行检查，由 Toolkit 采集动作后的状态；
- 重写 ``close()``，通过 ``EnvState`` 保存 agent 侧剩余工件（例如 ``state.save("episode.mp4", frames, step=None)``）。

``runtime_kwargs`` 由 ``robot_spec.py:get_toolkit`` 转发给 toolkit，再原样传入 primitives 的 ``__init__``。其中通常包含 ``{"env": MyEnvClient(...), "model": VLAClient(...), ...}``。

.. _add-robot-move-to:

共享运动控制器（可选）
~~~~~~~~~~~~~~~~~~~~~~

``rpent/tools/motion/`` 中的控制器校验输入参数并判断机械臂或夹爪是否到位。机器人的 ``move_to`` 工具通过 ``ToolResult.data`` 中的 ``reached`` 和 ``move_status`` 字段报告结果。

闭环笛卡尔伺服使用 ``servo_move_to``，关节空间运动规划使用 ``planned_move_to``。闭环连续夹爪控制使用 ``rpent.tools.motion`` 中的 ``servo_gripper``，按机器人自身的开度单位显式传入 ``opening_tol``\ （以及可选的 ``settle_steps`` 和 ``settle_opening``）。

.. dropdown:: 实现和测试 ``move_to``

   1. 在机器人的 ``move_to`` 方法中调用对应的控制器，传入所需的回调函数。机械臂选择、夹爪指令等参数在一次移动中保持不变时，可用 ``functools.partial`` 预先绑定。需要机器人状态的回调应在调用时读取最新观测。

      **闭环伺服**

      调用 ``servo_move_to`` 时，传入世界坐标系下的目标位置 ``xyz``、最大步数 ``max_steps`` 和位置容差 ``pos_tol``。位置和容差均以米为单位。

      .. list-table::
         :header-rows: 1
         :widths: 38 62

         * - 回调函数
           - 说明
         * - ``read_position()``
           - 返回末端执行器在世界坐标系中的位置 ``[x, y, z]``，单位为米。
         * - ``step_towards(error, yaw_error)``
           - 根据位置误差和可选的偏航角误差执行一步动作。在这里裁剪步长、转换坐标系、检查取消请求并调用 ``env.step``。
         * - ``is_done()``\ （可选）
           - 回合已结束时返回 ``True``。
         * - ``read_yaw_error()``\ （可选）
           - 返回带符号的偏航角误差，单位为弧度。无法确定偏航角时返回 ``None``。

      控制完整位姿时，用 ``read_pose`` 代替 ``read_position`` 和 ``read_yaw_error``。``read_pose()`` 从同一次观测中读取当前位置和 3×3 旋转矩阵，一并返回。调用 ``servo_move_to`` 时，用 ``xyz`` 指定目标位置，用 ``rotation`` 指定目标旋转矩阵。要保持初始位置或姿态，将对应参数设为 ``None``。

      ``step_towards`` 接收位置误差和旋转向量。两者与 ``read_pose()`` 返回的位姿使用同一坐标系。旋转向量的长度表示角度误差，单位为弧度。姿态容差 ``rot_tol`` 默认为 0.02 弧度。

      要判断末端执行器是否停稳或停滞，可从 ``rpent.tools.motion`` 导入 ``ServoConvergence``，通过 ``convergence`` 参数传入配置。多次移动可复用同一份配置。

      以下示例仅控制位置。请在原语类中实现所需的回调方法。完整实现见 ``robots/libero/tools.py`` 和 ``robots/robocasa/primitives.py``。

      .. code-block:: python

         from rpent.tools import ToolResult, tool
         from rpent.tools.motion import servo_move_to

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
                     read_position=self._read_position,
                     step_towards=self._step_towards,
                     max_steps=max_steps,
                     pos_tol=tol,
                     is_done=self._episode_ended,
                 )
                 return ToolResult(
                     data={
                         "reached": outcome.reached,
                         "move_status": outcome.status,
                         "steps_used": outcome.steps_used,
                         "final_dist_m": outcome.position_error_m,
                     }
                 )

      **运动规划**

      调用 ``planned_move_to`` 时，传入世界坐标系下的目标位置 ``xyz`` 和目标姿态 ``quat``。位置以米为单位，四元数按 ``[qw, qx, qy, qz]`` 排列。要保持当前姿态，将 ``quat`` 设为 ``None``。

      必填的关键字参数 ``substeps`` 限制传给 ``execute_path`` 的路点数量，设为 ``0`` 时保留全部路点。

      .. list-table::
         :header-rows: 1
         :widths: 38 62

         * - 回调函数
           - 说明
         * - ``read_pose()``
           - 返回末端执行器在世界坐标系中的七维位姿，用 NumPy 数组 ``[x, y, z, qw, qx, qy, qz]`` 表示。
         * - ``plan_path(target_pose)``
           - 返回包含 ``status`` 的字典。规划成功时，``status`` 为 ``"Success"``，``position`` 是形状为 ``[N, D]`` 的数组。每行对应一个路点，记录 D 个关节的位置。
         * - ``execute_path(waypoints)``
           - 执行采样后的路径，返回 ``(ToolResult, episode_ended)``。用 ``ToolResult.data["completed"]`` 表示路径是否执行完毕。
         * - ``check_cancelled()``
           - 控制器在规划前后各调用一次。收到取消请求时抛出异常。

      控制器在 ``execute_path`` 返回的 ``ToolResult`` 中补充规划状态、采样后的路点数（``waypoints``）、最终位姿误差、``reached`` 和 ``move_status``。即使随后收到取消请求，控制器也会保留这份结果。

      位置容差 ``pos_tol`` 默认为 0.02 m，姿态容差 ``rot_tol`` 默认为 0.1 rad，两者都必须是有限正数。只有整条路径执行完毕，且最终位置和姿态误差均在各自的容差范围内，``reached`` 才为 ``True``。参考 ``robots/robotwin/primitives.py`` 和 ``robots/robodojo/primitives.py``。

   2. 在 ``tests/unit_tests/robots/<name>/`` 下添加离线单元测试，覆盖 ``move_to`` 的到位判定、回合结束和取消操作。闭环伺服还需测试步数上限和已启用的停稳、停滞判定，运动规划还需测试路点数量上限。参考 ``tests/unit_tests/robots/robocasa/test_move_to_contracts.py`` 和 ``tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py``。

共享空间计算（可选）
~~~~~~~~~~~~~~~~~~~~

用 ``rpent.spatial.orientation`` 计算四元数、旋转向量和偏航角。用 ``rpent.spatial.transforms`` 转换位姿时，按机器人的四元数顺序指定 ``quat_order="wxyz"`` 或 ``quat_order="xyzw"``。

用 ``rpent.spatial.projection.world_from_depth`` 计算每个像素的世界坐标。传入深度图（单位为米）、相机内参和相机到世界坐标系的变换矩阵。将 ``camera_axes`` 设为 ``"opencv"`` 或 ``"opengl"``，与矩阵采用的相机坐标轴约定一致。

共享探索预算与视频录制（可选）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

用 ``rpent.tools.exploration`` 中的 ``AttemptBudget`` 按会话统计探索尝试次数，配合 ``exploration_finish_refusal`` 和 ``exploration_reset_refusal`` 复用探索模式的 ``finish`` 与 ``reset`` 校验。如果显式重置后才开始首次尝试，传入 ``initial_attempt=0`` 或 ``initial_session_attempt=0``。

用 ``rpent.session.video`` 中的 ``EpisodeVideoRecorder`` 保存 Dashboard 动作片段和 ``episode.mp4``。原语类需提供 ``start_recording``、``recorded_frame_count``、``frame_slice`` 和 ``stop_recording``。在 recorder 上，初始化原语后调用 ``start``，每步状态采集前后分别调用 ``take_clip_start`` 和 ``save_action_clip``，在 ``close`` 中调用 ``save_episode_video``。

自定义外部 MCP 注册
~~~~~~~~~~~~~~~~~~~

默认情况下，RPent 会在 ``get_toolkit`` 返回后自动注册 ``--mcp-config``\ （YAML 文件路径）与 ``RunConfig.mcp_servers`` 中的全部外部 MCP 服务，大多数机器人无需编写额外代码（见 :ref:`external-mcp-servers`\ ）。如果机器人需要限定某个服务的可用工具，或要求某组工具与机器人动作互斥执行（``sync_with_robot=True``），可在 ``get_toolkit`` 返回前调用 ``Toolkit.add_mcp_tools``：

.. code-block:: python

   def get_toolkit(*, runtime_kwargs, dashboard_events, config):
       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       toolkit = MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           memory=memory,
       )
       if any(server.name == "dock" for server in config.mcp_servers):
           toolkit.add_mcp_tools(
               config.mcp_servers,
               tools={"dock": ["set_charging_dock", "read_battery"]},
               sync_with_robot=True,
           )
       return toolkit

自动注册流程会跳过已通过 ``add_mcp_tools`` 注册的服务，不会重复挂载。如果传入了未声明的服务名，或指定了被该服务 YAML ``tools`` 列表排除的工具，``add_mcp_tools`` 会抛出 ``ValueError``。设置 ``sync_with_robot=True`` 后，这些工具与机器人动作互斥执行（不会并发运行），执行后会触发 ``get_env_state`` 采集观测，并将远端返回内容保存在观测的 ``tool_result`` 字段中。

建议遵循的约定
--------------

- ``output_dir`` 是 runner 为单次运行创建的工作目录。环境观测由 ``EnvState`` 管理；调用方只使用逻辑基础文件名，不自行拼接存储路径。 transcript 等运行管理输出与环境工件共享该目录。
- 工具提供 ``name``、``description`` 和 ``input_schema``，由各 planner 转换成对应模型接口的格式。
- 环境侧的返回值必须可 pickle，且不包含 torch 对象。
- 每个原语工具执行后要 dump 一次新的状态快照, 这样下一次 ``view_env_state`` 看到的是动作后的世界。
- ``dump_state`` 是 Agent 获取环境状态的唯一数据来源；任何新的模态（例如触觉、力）都通过它提供。

.. _add-robot-config:

4. ``_add_cli_args`` + ``_parse_config`` (runner 钩子)
------------------------------------------------------

机器人特有的 CLI 参数通过两个钩子接入 ``rpent/cli/main.py`` 的解析流程，并参与最终的 argparse 解析：

**``_add_cli_args(parser, use_dashboard) -> None``。** 将机器人参数注册到 main.py 已创建的共享 parser。``use_dashboard`` 决定原本必填的参数是否保持可选。每个 Dashboard TaskRun 会在 ``parse_config`` 调用前，由机器人 Dashboard spec 定义的任务命令提供其声明的字段。main.py 会在 ``parser.parse_args()`` 之前调用该钩子，因此 argparse 的 usage 和错误信息也会包含机器人参数。

**``_parse_config(args) -> RunConfig``。** 普通 CLI 模式下，该钩子在 ``parser.parse_args()`` 后调用；Dashboard 模式下，每个 TaskRun 会先把请求字段写入任务参数，再调用该钩子。该钩子校验这些字段并返回
:class:`~rpent.robots.RunConfig`：

- ``recipe_tag`` —— 单次运行的机器人标签，用于 recipe 路径、planner CLI 输出文件和 transcript 中的 ``recipe_tag`` 字段（LIBERO 使用 ``f"{suite.replace('libero_', '')}_t{task}_s{seed}"``）。
- ``output_dir`` —— 单次运行的临时目录路径。main.py 随后调用 ``init_output_dir`` 创建目录并配置日志。
- ``prompt_vars`` —— 传给 ``PromptBundle.render`` 的字典，通常包含运行标识和 prompt 引用的其他变量。
- ``task_desc`` —— 机器人特定的任务标识字典，会原样写入 transcript JSON 记录（LIBERO 使用 ``{"suite": ..., "task": ..., "seed": ...}``）。
- ``mcp_servers`` —— 可选的机器人自带 MCP 服务元组（可用 ``parse_mcp_servers`` 解析），运行时会与 ``--mcp-config`` 所指定 YAML 文件中的服务配置合并，详见 :ref:`external-mcp-servers`。

.. code-block:: python

   def _add_cli_args(parser, use_dashboard) -> None:
       required = not use_dashboard
       parser.add_argument("--suite", default=None, required=required)
       parser.add_argument("--task", type=int, default=None, required=required)
       # ... 其他机器人参数 ...

   def _parse_config(args) -> RunConfig:
       if not args.suite: raise ValueError("--suite is required")
       # ... 生成 recipe_tag、output_dir 和 prompt_vars ...
       return RunConfig(
           recipe_tag=recipe_tag,
           output_dir=output_dir,
           prompt_vars=prompt_vars,
           task_desc={"suite": args.suite, "task": args.task, "seed": args.seed},
       )

.. _add-robot-runtime:

5. Runtime 初始化钩子
---------------------

``init_runtime`` 返回 ``(owned_daemons, runtime_kwargs)``：

- ``owned_daemons: list[ProcessDaemon]`` 只包含当前进程实际启动的子进程，当前 runner 会在清理阶段停止它们。连接外部 endpoint 时，不能把外部服务加入该列表。
- ``runtime_kwargs: dict`` 会传给 toolkit 构造器，再由后者传入 primitives 的 ``__init__``。完整参数通常包含 ``{"env": MyEnvClient(...), "model": VLAClient(...)}``，以及其他辅助 client。

第四个参数 ``components`` 指定要初始化的服务名称。``None`` 表示全部服务，普通 CLI 会传入这个值。Dashboard 根据 ``dashboard.runtime_components`` 得到两个子集，每个 component 都必须显式声明 ``scope: "shared"`` 或 ``scope: "unique"``。Dashboard 先初始化一次 shared components，再为每个新的环境实例初始化 unique components。两次都调用同一个钩子，最后合并返回的 ``runtime_kwargs``。在 LIBERO 中，这两个子集分别是 ``{"vla", "sam3"}`` 和 ``{"env"}``。

实现应在启动任何服务前拒绝未知 component 名称。如果多个选中的本地服务初始化较慢，应先全部启动，再依次等待 ready，让初始化过程可以重叠。参考实现见 ``robots/libero/robot_spec.py`` 中的有序 component registry。

endpoint（``--env-endpoint``、``--am-endpoint``，以及 LIBERO 的 ``--sam3-endpoint``）解析和环境专用服务命令，应放在拥有对应服务的钩子中。这些 spawner 应通过 ``rpent.robots.runtime.try_spawn_server`` 和 ``try_wait_server`` 组合，使各环境的状态事件、就绪失败和 owned daemon 清理保持一致；runner 不处理这些环境细节。参考模式见 ``robots/libero/robot_spec.py`` 和 ``robots/robocasa/robot_spec.py``。

保存任务结果（可选）
--------------------

如果评测需要为每次运行保存一份结果文件，可以用 ``RobotSpec.finalize_run`` 注册回调。CLI 和 Dashboard 的 runner 会在关闭 toolkit 前读取环境的成败判定。清理结束后，runner 把环境判定和停止信息一起放进 ``RunFinalizationContext``，交给回调。

你可以按评测需要选择写入哪些字段。环境判定读 ``context.environment_success``，规划器的停止原因读 ``context.stop_reason``。如果任务被取消，runner 记录的原因在 ``context.cancelled_reason`` 中。清理失败时，可从 ``context.agent_error`` 读取错误信息，``context.stop_info`` 中的类别会标为 ``error``。如果结果文件需要这个类别，就把它和规划器原先的停止原因分开保存。

下面的回调将任务、环境判定和停止原因写入 ``result.json``。如果还需要记录 ``finish`` 请求是否获准、操作员如何判定，可以参考 :doc:`LIBERO <../simulators/libero>`。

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

用 ``RobotSpec(..., finalize_run=_finalize_run)`` 注册回调。评测清单、机器人专用字段和汇总逻辑都放在机器人的包里。

接入 Code as Policy（可选）
---------------------------

机器人已有的工具无需改动即可在 ``--policy-mode code`` 下使用，无论是默认由规划器维护上下文的 ``--context-strategy default`` 模式，还是由 RPent 每轮按执行历史重建上下文的 ``--context-strategy reconstructed_history`` 模式。按 :ref:`add-robot-prompts` 中的规则设置 ``PromptBundle.code_system``\ ，即可提供机器人专用操作知识。

机器人钩子（如 ``_parse_config`` 或 ``_init_runtime``）若需判断是否启用 Code as Policy 模式，请直接比较 ``policy_mode == "code"``\ （参考 ``robots/libero/robot_spec.py`` 与 ``robots/robocasa/robot_spec.py``）。

机器人无需动作模型也能执行控制指令并返回观测时，可单独添加 ``--no-am`` 支持。

1. 设置 ``RobotSpec.supports_no_am=True``。
2. 用 ``rpent.components.models.backends.select_optional_am`` 解析动作模型配置。在 ``resolve_dashboard`` 返回的 ``runtime_components`` 中为模型条目添加 ``"role": "action_model"``\ 。在运行时钩子中调用 ``rpent.robots.runtime.select_runtime_components`` 筛选服务。
3. 构造机器人的 ``Toolkit``\ （调用 ``super().__init__``\ ）时，传入 ``action_model_available`` 指明本次运行是否连接了动作模型。用 ``@tool(requires_action_model=True)`` 标记依赖动作模型的工具，未连接动作模型时 ``Toolkit`` 会自动隐藏这些工具。

.. code-block:: python

   # robot_spec.py
   def resolve_runtime(args, dashboard_spec):
       am_config = select_optional_am(args, "myrobot")
       selected = select_runtime_components(args, dashboard_spec["runtime_components"])
       ...

   # toolkit.py
   class MyRobotToolkit(Toolkit):
       def __init__(self, ..., am_client=None):
           super().__init__(..., action_model_available=am_client is not None)

       @tool(requires_action_model=True)
       def vla_act(self, instruction: str) -> ToolResult:
           ...

参照 :doc:`../guides/code_as_policy`\ ，用 ``--policy-mode code --no-am`` 运行任务。确认 RPent 跳过动作模型启动，原生控制和观测仍可用。参考实现见 ``robots/libero/robot_spec.py``\ 、``robots/libero/toolkit.py`` 和 ``robots/robodojo/robot_spec.py``\ 。

.. _add-robot-rollout:

接入在线 Rollout（可选）
------------------------

在线 RL 训练使用 ``components/tools/rollout/`` 中的 ``RolloutToolkit``\ （``Toolkit`` 子类），与默认 CLI 工具包分离。它对外提供精简的四工具接口（``view_env``、``segment``、``back_project`` 与批量 ``execute_actions``），在内存中跨轮缓存 RGB-D 帧以支持 ``mask_id`` 反投影，并将底层伺服超参锁定在仿真器侧。规划器如何驱动这些回合见 :ref:`rollout-planner`。

按以下三步接入新仿真环境（最小参考实现见 ``robots/libero/rollout.py``）：

1. **实现机器人适配器**：在 ``robots/<robot>/rollout.py`` 中继承 ``BaseRobotAdapter``\ （``components/tools/rollout/adapter.py``），只负责仿真器状态、图像采集、动作与终局判定；RGB-D 历史帧存储（``components/tools/rollout/store.py`` 中的 ``ObservationStore``）、``PerceptionTools`` 和 JSON Schema 换算由 ``RolloutToolkit`` 组合完成：

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - 钩子或属性
        - 职责
      * - ``cameras`` / ``coordinates``
        - 声明相机名称元组与测得的机器人基座坐标系（``rpent.spatial.calibration.Coordinates``）。
      * - ``capture(camera)``
        - 返回单个视角的 ``(rgb, depth_or_world_or_none, metadata)``，第二项可为二维米制深度图 ``depth_m`` ``(H, W)``、三维世界坐标 ``(H, W, 3)`` 或 ``None``。提供二维 ``depth_m`` 时，``metadata`` 须包含内参（``intrinsic_K`` 或 ``intrinsic_matrix``），以及 ``extrinsic_cam2world``\ （未传 ``camera_axes`` 时默认 ``"opencv"``）或附带显式 ``camera_axes``\ （``"opencv"`` 或 ``"opengl"``）的 ``camera_to_world``。
      * - ``robot_state()`` / ``native_success()``
        - 返回当前以米为单位的机器人状态与仿真器原生成功判定。
      * - ``move_to(...)`` / ``set_gripper(...)``
        - 执行单步原子动作（复用 ``CartesianServoMixin`` 的细节见下方折叠说明）。

2. **编写模型操作说明与** ``open_episode``：在 ``robots/<robot>/prompts/rollout.md`` 中编写面向模型的机器人操作说明，并在 ``robots/<robot>/rollout.py`` 中实现上下文管理器 ``open_episode``。进入 ``SceneCache.use(...)`` 前先校验 ``task``、``max_episode_steps``\ （``check_step_limit``）和渲染质量（``resolve_render_quality``），再重置场景并通过 ``bind_episode(...)`` 返回工具包（示意如下；仿真器对象需提供 ``get_task_language() -> str``）：

   .. code-block:: python

      from contextlib import closing, contextmanager
      from pathlib import Path
      from components.tools.rollout.toolkit import bind_episode, resolve_render_quality
      from rpent.components.env.scene import SceneCache, check_step_limit


      @contextmanager
      def open_episode(
          task,
          *,
          cache: SceneCache | None = None,
          max_episode_steps=10000,
          render_quality=None,
          **options,
      ):
          check_step_limit(max_episode_steps)
          quality = resolve_render_quality(render_quality)
          key = (task["task_name"], quality)  # 先校验 task，再访问缓存。
          scene_cm = cache.use(key, lambda: make_env(key)) if cache else closing(make_env(key))
          with scene_cm as env:
              env.reset(seed=task.get("seed"))
              with bind_episode(
                  MyAdapter,
                  env,
                  Path(__file__).parent / "prompts/rollout.md",
                  init_state_id=task.get("init_state_id"),
                  max_episode_steps=max_episode_steps,
                  cache=cache,
                  **options,
              ) as kit:
                  yield kit

   ``SceneCache.use(...)`` 会跨回合缓存并复用场景，仅在缓存键变化、丢弃或调用 ``cache.close()`` 时关闭（``cache is None`` 时由 ``closing`` 在退出时立即关闭）。``bind_episode`` 负责关闭 ``RolloutToolkit`` 并在出现 ``infrastructure_error`` 时丢弃缓存场景。启用 ``RolloutPlanner(max_parallel_read_calls > 1)`` 时，应将相同的 ``max_parallel_read_calls`` 传入 ``kit.render_prompts(...)`` 以保持提示词与校验上限一致。

3. **注册** ``RobotSpec`` **与打包配置**：在 ``robots/<robot>/robot_spec.py`` 中注册 ``open_episode=episode_provider(__package__)``\ （从 ``rpent.robots.robot_spec`` 导入），在 ``robots/<robot>/component.toml`` 的 ``requires`` 中加入 ``tool-rollout``，并在 ``pyproject.toml`` 的 ``[tool.setuptools.package-data]`` 下添加 ``"robots.<robot>" = ["prompts/*.md"]``。

.. dropdown:: 伺服 Mixin、SAM3 批量分割、感知守卫、厘米换算与自定义工具包

   - **闭环笛卡尔伺服**：继承 ``components/tools/rollout/servo.py`` 中的 ``CartesianServoMixin``，配置 ``_config`` 与 ``tool_rotation``，并实现 ``_measure_native``、``_pose_action`` 和 ``_step`` 即可获得 ``move_to`` 及供 ``set_gripper`` 调用的 ``_run_set_gripper``\ （底层复用 ``rpent/tools/motion/`` 的 ``servo_move_to`` 与 ``servo_gripper``）。
   - **批量 SAM3 分割**：向 ``open_episode(...)`` 或 ``bind_episode(...)`` 传入 ``sam3_endpoint``\ （RPC 地址）或已有的 ``sam3_client``，即可启用 ``segment`` 与单轮并行只读调用中的批量文本查询；两者均省略时以无分割模式运行。
   - **感知工具守卫**：``RolloutPlanner`` 保持与具体工具集解耦，默认不启用守卫。使用 ``RolloutPlanner`` 驱动 ``RolloutToolkit`` 时，传入 ``tool_guard_factory=PerceptionToolGuard``\ （从 ``components.tools.rollout.guard`` 导入），即可在调用到达仿真器前拦截同轮猜测 ``mask_id``、未见视角及非法 ``box`` 或高度范围。
   - **厘米单位换算**：``RolloutToolkit`` 通过 ``components/tools/rollout/schema.py`` 在面向模型的厘米与内部米单位之间自动转换；新增以米为单位的线性动作字段时，使用 ``"_m"`` 后缀命名（或在适配器上通过 ``extra_length_fields`` 显式声明不带后缀的字段名）即可自动缩放 schema 和工具返回。
   - **自定义工具包**：``RolloutToolkit`` 继承自 ``rpent/tools/toolkit.py`` 中的 ``Toolkit``；若需要脱离 ``components/tools/rollout/`` 提供自定义工具集，直接继承 ``Toolkit``\ （传入 ``dashboard_events=NullDashboardEventSink(), memory=None, include_common_tools=False``）即可。

适配器的离线 CPU 单元测试放在 ``tests/unit_tests/robots/<robot>/test_rollout.py`` 中。

.. _add-robot-testing:

6. 需要补充的测试
-----------------

新增机器人时，应提供离线 CPU 单元测试，以及通过公开 CLI 覆盖所有暴露工具的声明式 GPU 端到端套件。

测试放在哪里
~~~~~~~~~~~~

以下 ``myrobot`` 替换为新机器人的包名：

- ``tests/unit_tests/robots/myrobot/``：离线单元测试，覆盖配置解析、client 参数处理、工具分派，以及 runtime 启动和清理逻辑。用 fake 替代仿真器和模型，保证可在 CPU 上运行。
- ``tests/e2e_tests/suites/myrobot.toml``：声明式 GPU 端到端套件，声明安装组件、共享资产与权重路径、工具示例参数，以及一条或多条 ``[[cases]]``\ （每个动作模型后端对应一条用例）。示例见 ``tests/e2e_tests/suites/libero.toml``。

GPU 套件测什么
~~~~~~~~~~~~~~

通用 E2E 运行器（``tests/e2e_tests/runner.py`` 与 ``tests/e2e_tests/test_suites.py``）使用离线工具遍历 ``FunctionModel``，针对真实仿真器和模型服务驱动公开 CLI：

- 每个暴露的工具都会至少调用一次且无报错，随后调用 ``finish``；``tool-coverage.json`` 记录已执行、缺失和失败的调用。
- 至少执行一次真实环境动作并在 ``states.json`` 中无错误记录，生成预期观测工件，且测试结束后自己启动的 daemon 全部正常退出。
- 这种有界接入测试不要求任务成功。缺少可选模型权重、解释器或 endpoint 时会自动跳过对应用例。

离线测试使用 ``pytest tests/unit_tests/robots/myrobot -v`` 运行。干净环境下的 GPU 套件运行方式见 :doc:`testing` 和 ``tests/e2e_tests/run_gpu_suite.sh``。
