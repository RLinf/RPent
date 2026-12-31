.. _system-internals:

系统架构与执行流程
===========================

RPent 将任务规划、工具执行和环境运行分开：规划器选择工具，toolkit 将调用交给感知或动作组件，环境返回执行后的状态。各环境通过 ``RobotSpec`` 接入共同的运行器。

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_framework.png
   :alt: RPent 系统架构
   :width: 100%

一次任务的执行过程
---------------------------

运行器先准备任务与服务器，再由规划器接管执行。每次工具调用都会返回观测，供规划器决定下一步操作。下面按顺序说明一次运行从 CLI 初始化到结束清理的过程。

1. CLI 读取共享参数，按 ``--robot`` 加载环境，再注册该环境的参数并完成校验。
2. ``parse_config`` 生成 ``RunConfig``，确定任务、输出目录和提示词变量。
3. 运行器按记忆配置同步或使用本地数据，构造规划器并渲染提示词。
4. ``open_robot_runtime`` 启动或连接服务并返回管理运行时级进程与客户端的 :class:`~rpent.robots.runtime.RobotRuntime`；``open_robot_session`` 创建 :class:`~rpent.robots.session.RobotSession`，封装无生命周期的 ``Toolkit``、记忆管理器和会话级 ``on_close`` 清理回调。
5. 规划器通过 ``list_tools`` 获取工具定义，通过 ``execute_tool`` 执行调用，再读取工具返回的文本和图像，继续规划。
6. 动作工具调用 VLA 或程序化动作，环境执行后记录状态和观测，供下一轮规划使用。
7. 规划器调用 ``finish``、达到运行限制或发生错误时结束。运行器保存对话，完成录像及清理；需要评测产物的环境通过结束钩子输出结果。

``finish`` 表示规划器结束，成功标准由具体环境或真机操作员提供。对应关系见各环境页。主入口为 ``rpent/cli/main.py``。

组件职责
------------

工具集负责把规划器的决策转成具体环境中的动作。模型服务器和环境各自维护状态，运行器负责管理它们的生命周期。规划器因此可以通过相同的工具接口使用不同机器人。

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - 组件
     - 职责
   * - Planner
     - 选择工具、维护模型交互并返回 ``PlannerResult``。``api`` 使用 Pydantic AI 原生循环，并通过 Harness 的分级上下文压缩管理历史；``claude_code`` 和 ``codex`` 使用各自的 SDK，``gemini_cli`` 和 ``opencode`` 复用 ``rpent/planner/utils/acp.py`` 中的 ACP 驱动。LIBERO Flash 执行保存的计划。
   * - Toolkit
     - 提供无状态 ``ToolSpec`` 契约、校验入参、调度工具调用、采集状态，并向规划器返回 ``ToolResult``。
   * - Environment service
     - 拥有仿真器或真机连接，执行动作并提供原生状态与成功判定。
   * - VLA / perception services
     - 加载模型并提供动作预测、分割等能力，具体服务由环境配置。
   * - MemoryManager
     - 控制记忆读取与探索草稿写入，管理经验合并和索引。

以 LIBERO 为例，环境、Pi0.5 和 SAM3 各自运行在服务进程中。动作工具会推进环境；``view_env_state`` 等读取工具查看已记录状态。RPC 支持 HTTP 和 socket，接口详见 :doc:`interfaces`，独立部署方法见 :doc:`../guides/advanced_deployment`。

代码目录
------------

共享执行逻辑、接口和模型基类位于 ``rpent/``，各机器人的具体实现位于 ``robots/`` 下的独立包。可安装的共享仿真器、模型服务、工具和基础设施组件放在 ``components/``：每个组件各自独立成目录并包含 ``component.toml``，其中 ``components/infra/`` 下的基础设施组件仅提供清单、不含源码。

``tests/tooling/layout.py`` 按 ``robots/`` → ``components/tools/`` → ``components/models/`` → ``components/sim/`` → ``rpent/`` 的依赖方向检查导入边界：

- 核心 ``rpent/`` 按名称动态发现组件，不静态导入具体机器人、仿真器、模型或工具；唯一例外是 ``rpent/cli/flywheel.py`` 导入 ``components/tools``。
- ``components/sim/`` 仅导入 ``rpent/``，且 ``components/sim/`` 与机器人服务端环境模块（``robots/*/{env_server,rlinf_env,rpent_env}.py``）均禁止导入 ``rpent.tools``、``rpent.prompt`` 和 ``rpent.planner``。
- ``components/models/`` 仅导入 ``rpent/`` 与 ``components/sim/``。
- ``components/tools/`` 仅导入 ``rpent/`` 与 ``components/models/`` 中的模型 client。
- 仿真器、模型和工具各自禁止同层互导；机器人包之间的跨包导入必须在 ``component.toml`` 的 ``imports`` 中显式声明。
- ``rpent/`` 下新增的顶级包须对应中性能力层（能在 ``v2``、``r2`` 等后续版本中复用，避免带版本号的项目或模型代号），并在 ``tests/tooling/layout.py`` 的 ``CORE_TOP_LEVEL_PACKAGES`` 与中英文 ``architecture.rst`` 中登记。
- 核心 ``rpent/`` 不引入下游 ``components/tools/`` 的参数词汇，也不写死单一模型或训练器的默认值。新增 ``server``、``client``、``transport`` 或 ``cli`` 层前，先确认它没有重复 ``rpent/utils/rpc/`` 的能力，且不属于外部训练或编排框架。

打包上，PyPI wheel（``RPENT_WHEEL_SCOPE=core``）仅包含 ``rpent/``\ （核心运行时与可选扩展 ``rpent[planner]``），而源码仓库通过各目录的 ``component.toml`` 清单配合 ``rpent install`` 为 ``robots/`` 与 ``components/`` 创建隔离环境。

由于不同仿真环境和动作模型依赖相互冲突的 Python、CUDA 和 MuJoCo 版本，``cli/`` 将零依赖的 ``rpent`` 启动器与 ``.rpent/venvs/`` 下的组件虚拟环境解耦。启动器先定位当前源码仓库，直接针对清单执行 ``install``、``list``、``check`` 和 ``doctor``，并将运行时子命令（``run``、``check-llm``、``memory``、``flywheel``）切入目标虚拟环境执行；目标环境按显式 ``--venv``、当前激活的 ``VIRTUAL_ENV``、``rpent-install.json`` 记录的默认环境顺序解析。

.. code-block:: text

   rpent/            # 核心：契约、调度、模型基类
     components/     # 机器人包所对接服务的核心契约
       env/          # 环境契约、client、facade、动作规格
       models/       # 模型契约、client、facade、后端注册、平台助手
     cli/            # CLI、Dashboard 启动器、记忆与安装命令
     code_policy/    # 面向 code policy 的单次沙箱 Python 执行
     planner/        # 模型后端与 Planner 基类
     prompt/         # 共享提示词拼装
     session/        # Session 与任务生命周期
     spatial/        # 纯几何、姿态与投影数学（仅标准库与 NumPy）
     dashboard/      # Web UI 与事件投递
     robots/         # 发现、描述符、运行时组件
     tools/          # ToolSpec、Toolkit、MCP 与标准机器人/感知工具
     memory/         # 记忆权限、合并与索引
     evaluation/     # 评测结果支持
     utils/          # 日志、配置、RPC 传输与共享工具
     install/        # 清单、解析与指纹
   robots/<name>/    # 机器人包：原生接口适配与差异化功能
     libero/
     libero_plus/
     robocasa/
     robotwin/
     robolab/
     franka/
     dual_franka/
     robodojo/
     yam/
     efe/
   components/
     sim/            # 仿真器服务，每个子目录一个可安装组件
     models/         # 模型服务，每个子目录一个可安装组件
     tools/          # 只依赖 rpent 与模型 client 的工具
     infra/          # 基础设施组件：只有清单，没有代码
   cli/              # 零依赖 rpent 启动器包
   rpent-install.sh  # 在干净源码目录中引导安装器
   tests/
     tooling/        # 仓库结构与导入边界检查

环境发现与接入
---------------------

``rpent/robots/base.py`` 通过 ``enumerate_robots`` 发现 ``robots/`` 中的包；CLI 使用发现结果生成 ``--robot`` 的可选值。选择 ``myrobot`` 后，加载器按需导入 ``robots.myrobot``。包入口提供两个工厂：

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...

   def open_session(*, runtime_kwargs, dashboard_events, config) -> RobotSession: ...

``RobotSpec`` 声明提示词、CLI 参数、运行配置、服务启动逻辑及可选的 Dashboard 与探索能力。``open_session`` 在未冻结且无生命周期的 ``Toolkit`` 上注册工具，封装为 ``RobotSession``，通过 ``session.on_close(...)`` 注册会话级清理回调，并返回该 ``session``；部分环境还接收模式或状态目录参数。``RobotRuntime`` 负责运行时级服务与守护进程，``RobotSession`` 负责会话级清理（先调用 ``toolkit.stop_calls()``，再按 LIFO 逆序执行 ``on_close`` 回调）。完整契约见 :doc:`interfaces`，接入步骤见 :doc:`add_robot`。

Dashboard 会话
----------------

Dashboard 使用长期运行的 Session 管理服务，每次任务创建新的 TaskRun。``DashboardSpec`` 定义任务命令、可见相机、可用控件，以及标记为 ``shared`` 或 ``unique`` 的运行组件。

LIBERO 会话复用 Pi0.5 和 SAM3，每个任务拥有独立环境并按顺序执行。任务创建新的工具集和规划器对话；组件由创建它的会话或任务清理。

浏览器通过 ``/api/session/stream`` 接收服务器发送的事件（SSE），并在新的对话事件产生后读取内容，更新对话、相机画面和动作时间线。直接操作动作原语的控件使用机器人声明的参数定义，后端会在调用工具前校验参数。使用方法见 :doc:`../guides/dashboard`，Dashboard 接入方式见 :doc:`add_robot`。

扩展入口
------------

根据要扩展的组件选择对应指南。

.. list-table::
   :header-rows: 1

   * - 目标
     - 指南
   * - 接入环境、机器人或 Dashboard 控件。
     - :doc:`add_robot`
   * - 接入 VLA 或世界动作模型（WAM）后端。
     - :doc:`add_action_model`
   * - 将动作或感知能力提供为工具。
     - :doc:`add_primitive`
   * - 添加规划器后端。
     - :doc:`add_planner`
   * - 理解记忆的访问和持久化机制。
     - :doc:`memory`
   * - 运行离线单元测试、仓库结构检查与 GPU 端到端套件。
     - :doc:`testing`
