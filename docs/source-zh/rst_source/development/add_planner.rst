添加规划器
===============

规划器负责调用模型、执行机器人工具并返回任务结果。接入新的后端有两种方式：直接对接 API 或 SDK 时，继承 ``Planner``；对接支持 ACP（Agent Client Protocol）的 CLI 时，继承 ``AcpPlanner`` 复用会话执行和交互逻辑。两种方式共用 RPent 工具包，完成实现后都需要注册并验证。

如果自定义规划器使用 GPT，可以参考 :ref:`DeepSeek Harness 接入示例 <deepseek-runtime-bridge>`\ 。

自定义规划器
--------------

接入模型 API 或 SDK 时，继承 ``Planner`` 并实现 ``solve``。

以下为接口示意，省略了模型请求和工具循环，不能直接作为实现运行。完整示例可参考 ``rpent/planner/api_loop.py``。

.. code-block:: python

   # rpent/planner/my_planner.py
   from rpent.planner.base import Planner, PlannerResult

   class MyPlanner(Planner):
       def solve(
           self,
           *,
           system_prompt,
           user_message,
           toolkit,
           max_turns,
           input_queue=None,
           dashboard_interaction=None,
       ):
           tools = toolkit.list_tools()
           # 使用 system_prompt、user_message 和 tools 调用模型。
           # 每次工具调用都通过下面的接口执行：
           tool_result = toolkit.execute_tool(tool_name, arguments)
           ...
           return PlannerResult(
               finish_result=finish_result,
               messages=messages,
               stats=stats,
               error=error,
               stop_reason=stop_reason,
               stop_info=stop_info,
           )

任何规划器都必须：

1. 接收已经渲染好的 ``system_prompt`` 和 ``user_message``。
2. 从 ``toolkit.list_tools()`` 取得工具的 ``name``、``description`` 和 ``input_schema``，并通过 ``toolkit.execute_tool(name, arguments)`` 执行工具。
3. 将 ``ToolResult.to_text()`` 的文本和 ``ToolResult.images`` 中的 PNG 字节转换成模型 SDK 所需的格式。
4. 识别 ``ToolResult.data.get("_finish")``，并按 ``max_turns`` 等限制终止循环。
5. 用 ``PlannerResult`` 返回结束状态、消息、用量统计和错误信息。

规划器用 ``finish`` 请求结束运行。用 ``stop_reason`` 说明规划器为何停下，任务成败由环境判定。

.. _planner-exploration-checks:

探索模式（``--explore``）会沿用同一个环境。如果上一个会话的动作还在执行，新会话可能重复同一个动作，也可能根据过时的观测做决定。取消或出错后，只有 ``stop_info`` 中以下四项均为 ``True``，才能开启下一次会话。

- 每个动作的结果都已确认（``execution_certain``）。
- 所有工具结果都已送达（``result_delivery_complete``）。
- 上一个会话已完成清理（``cleanup_complete``）。
- 规划器允许开启新会话（``allow_new_session``）。

由于 RPent 的工具定义和提示词渲染流程保持不变，新增规划器无需修改工具或环境服务。接口参见 :doc:`architecture`；添加工具见 :doc:`add_primitive`。

ACP CLI 适配器
--------------

如果 CLI 已支持 ACP，可以复用 ``rpent/planner/utils/acp.py`` 中的 ``AcpPlanner``。继承后设置 ``backend`` 和显示名称 ``label``。在 ``_create_session`` 中准备启动命令、环境和工具策略，并返回 ``AcpSession``。

以下为接口示意，假设 CLI 支持 HTTP MCP 和 ACP 模型、推理强度选择器。使用前需替换占位命令 ``my-cli``，并补齐 CLI 特有的工具权限和轮数配置。

.. code-block:: python

   # rpent/planner/my_cli.py
   from rpent.planner.utils.acp import AcpPlanner, AcpSession
   from rpent.planner.utils.agent_runtime import agent_environment

   class MyCliPlanner(AcpPlanner):
       backend = "my_cli"
       label = "My CLI"

       def _create_session(
           self,
           root,
           control,
           emit,
           stderr_path,
           *,
           mcp_url,
           tool_names,
           redact,
       ):
           env = agent_environment()
           # 在 root 或 env 中写入 CLI 配置：仅开放 tool_names 中的
           # RPent 工具，并关闭 CLI 原生的模型轮数限制。
           ...
           return AcpSession(
               command=["my-cli", "acp"],
               cwd=root,
               env=env,
               mcp_url=mcp_url,
               model=self._model,
               reasoning_effort=self._reasoning_effort,
               control=control,
               emit_event=emit,
               stderr_path=stderr_path,
               redact=redact,
           )

完整示例见 ``rpent/planner/gemini_cli.py``，通过 ACP 管理会话，通过 HTTP MCP 调用 RPent 工具。

``AcpPlanner`` 负责会话管理、事件记录、连接探测、消息排队、中断及进程清理。适配器需按 CLI 的要求处理以下配置：

- MCP 接入：将地址传给 ``AcpSession(mcp_url=...)``，由共享驱动通过 ACP 注册 HTTP MCP 服务。
- 工具权限：使用 CLI 自身的配置，只开放已注册的 RPent 工具。
- 模型选择：使用 CLI 的 ACP 模型选择器时，才向 ``AcpSession`` 传入模型 ID。
- 认证：沿用 CLI 的认证配置。
- 推理强度：CLI 提供 ACP ``thought_level`` 选项时，将 ``reasoning_effort`` 传给 ``AcpSession``；否则使用 CLI 自身的配置项。

共享驱动按 RPent 工具调用次数执行 ``max_turns`` 限制，整个任务共用额度。

接入与验证
---------------

实现完成后，需要让 RPent 能构建规划器并检查连接。Dashboard 复用命令行选定的规划器，因此无需单独接入。两种实现的注册位置如下：

- 自定义 ``Planner``：在 ``rpent/planner/base.py`` 的 ``build_planner`` 中添加构建分支。在线后端还需在 ``rpent/planner/check.py`` 中注册到 ``CHECK_PLANNERS``，设置诊断超时和连接探测；CLI 从该列表生成在线规划器选项。自行配置模型服务的 CLI/SDK 规划器应加入 ``EXTERNALLY_CONFIGURED_PLANNERS``。
- ``AcpPlanner`` 适配器：在 ``rpent/planner/check.py`` 中加入 ``ACP_PLANNERS``，设置诊断超时，并在 ``build_planner`` 和 ``_check_acp`` 中选择对应的类。``ACP_PLANNERS`` 统一用于在线规划器注册和外部配置处理。

注册后，参考 ``tests/unit_tests/rpent/planner/`` 编写离线测试，覆盖工具调用、文本和图像返回、真实的 ``finish`` 调用、工具调用额度、错误结果、消息排队、中断及进程清理。离线测试通过后，再单独验证真实模型连接。

.. _deepseek-runtime-bridge:

在自定义规划器中使用 DeepSeek Harness
-------------------------------------

DeepSeek Harness（dsh）是智能体运行时，可让 ``openai-codex`` 提供的 GPT 模型调用 RPent 的机器人工具。使用它的 SDK 时，先实现\ `自定义规划器`_\ 接口，再按\ `接入与验证`_\ 注册，即可在 CLI 中选用。

.. _deepseek-harness-login:

登录并检查模型
~~~~~~~~~~~~~~

在 RPent 源码目录运行以下命令，安装 SDK 和测试工具，然后用 ChatGPT 账号登录。

.. code-block:: bash

   ./rpent-install.sh install infra-dsh infra-dev --venv .venv-dsh
   .venv-dsh/bin/rpent-dsh-login --dsh-home ~/.dsh

看到 ``Authorized.`` 后，用 ``.venv-dsh/bin/python`` 运行下面的示例。模型和推理强度可按当前账号支持的选项调整。使用示例配置时，离线检查会打印 ``gpt-6.1-sol`` 和支持的输入类型（文本和图像）。首次实际调用成功后，即可确认账号有权使用这个模型。

.. code-block:: python

   from rpent.planner.deepseek_config import preflight_configuration

   config = preflight_configuration(
       dsh_home="~/.dsh", model="gpt-6.1-sol", reasoning_effort="xhigh"
   )
   print(config["model"], config["input_modalities"])

接入机器人工具
~~~~~~~~~~~~~~

下面的示意代码写在自定义规划器的 ``solve()`` 方法中，使用传入的 ``toolkit``、``system_prompt``、``user_message``、``max_turns`` 和上一步返回的 ``config``。为每个会话新建输出目录 :code:`session_dir`，用来保存工具记录和状态文件。再为图像附件选择本机可写的目录 :code:`attachment_dir`。这两个路径都用 ``pathlib.Path`` 对象表示。

先用机器人的工具包和记录文件路径准备工具服务：

.. code-block:: python

   from rpent.planner.deepseek_tools import ToolBoundary

   boundary = ToolBoundary(toolkit, session_dir / "tools.json")
   server = boundary.mcp_server()

规划器创建 ``HarnessClient``，为每个会话分配新 ID 并订阅对应的会话事件。下面的 ``send_task()`` 发送任务并读取事件，收到 ``turn/end`` 后返回本轮的结束原因。

.. code-block:: python

   def send_task(client, session_id, subscription, user_message):
       client.session_prompt(
           session_id, [{"type": "text", "text": user_message}],
           notification_subscription=subscription,
       )
       while True:
           notice = subscription.next()
           if notice.method == "session.event":
               event = notice.payload["event"]
               if event["type"] == "turn/end":
                   return event["data"]["reason"]

下面的 ``runtime_config()`` 用本地工具服务返回的地址配置 SDK。桥接程序会把会话状态写入 ``session_dir / "status.json"``。

.. dropdown:: 定义 SDK 配置函数 ``runtime_config()``

   ``build_runtime_patch`` 把机器人的 MCP 服务接到 SDK，并从已安装的 RPent 包加载桥接程序。GPT 一次请求多个 RPent 工具时，这些工具会依次执行。这份配置会关闭内置的 shell、文件工具、子智能体和会话遥测。在 ``HarnessConfig(env=...)`` 中设置 ``DSH_TELEMETRY_DISABLED="1"``，即可一并关闭运行时遥测。

   根据机器人的工具和本机网络调整下面三项设置。

   - 选择要开放的机器人工具。在 ``bridge_config`` 中为这些工具名加上 ``mcp__rpent__`` 前缀，再填入系统提示词、预期的模型配置，以及工具记录和会话状态的保存路径。
   - 分别设置模型决策和工具调用的次数上限。示例中，``maxSteps`` 允许模型最多决策 100 次。一次决策如果请求多个工具，每次调用都计入 ``max_turns``。
   - 如果使用了代理，在 ``HarnessConfig(env=...)`` 的 ``no_proxy`` 中加上本机回环地址，让 SDK 能直连本地工具服务。

   .. code-block:: python

      import json
      import os

      from deepseek_harness import HarnessConfig
      from rpent.planner.deepseek_config import build_runtime_patch


      def runtime_config(url):
          no_proxy = ",".join(filter(None, (
              os.getenv("no_proxy"), os.getenv("NO_PROXY"), "127.0.0.1,localhost,::1",
          )))
          patch = build_runtime_patch(
              mcp_url=url, attachment_home=attachment_dir, tool_timeout_ms=60_000,
              bridge_config={
                  "toolNames": [f"mcp__rpent__{t.name}" for t in boundary.list_tools()],
                  "systemPrompt": system_prompt, "maxSteps": 100,
                  "expectedSelection": {
                      "provider": config["provider"], "model": config["model"],
                      "reasoningEffort": config["reasoning_effort"],
                  },
                  "toolLedgerPath": str(boundary.ledger_path),
                  "controlPath": str(session_dir / "status.json"),
              },
          )
          patch_path = session_dir / "sdk-patch.json"
          patch_path.write_text(json.dumps(patch))
          return HarnessConfig(
              profile="sdk", dsh_home=config["dsh_home"], cwd=str(session_dir),
              patches=(str(patch_path),),
              env={
                  "no_proxy": no_proxy, "NO_PROXY": no_proxy,
                  "DSH_TELEMETRY_DISABLED": "1",
              },
          )

启动本地工具服务，用它返回的地址初始化客户端。先订阅新会话，再调用 ``send_task()``，这样就能收到任务开始时的事件。退出时，先等正在执行的工具停下，再依次关闭订阅、客户端和工具服务。

.. code-block:: python

   from contextlib import ExitStack
   from uuid import uuid4

   from deepseek_harness import HarnessClient

   with ExitStack() as services:
       toolkit.set_tool_budget(max_turns)
       services.callback(toolkit.set_tool_budget, None)
       services.callback(server.stop)
       try:
           url = server.start()
           client = HarnessClient(runtime_config(url))
           services.callback(client.close)
           client.start()
           client.initialize(
               cwd=str(session_dir), provider=config["provider"],
               model=config["model"], reasoning_effort=config["reasoning_effort"],
           )
           session_id = str(uuid4())
           subscription = client.subscribe_session_notifications(session_id)
           services.callback(subscription.close)
           turn_reason = send_task(client, session_id, subscription, user_message)
       finally:
           boundary.cancel_active_and_wait()

如果 ``turn_reason["kind"]`` 为 ``"error"``，请在规划结果中填写以下两项。

- 在 ``PlannerResult.error`` 中记录 SDK 的错误消息。
- 桥接程序记录了故障时，将 ``PlannerResult.stop_reason`` 设为 ``status.json`` 中的 ``stopReason`` 值。没有桥接故障时，填 ``"runtime_error"``。

工具包接受 ``finish`` 调用后，会把结果保存在 ``boundary.finish_result`` 中。机器人是否完成任务由环境判定。若 ``boundary.execution_uncertain`` 为 ``True``，动作可能已经执行。若 ``boundary.result_delivery_failed`` 为 ``True``，或者会话的 ``status.json`` 中 ``stopReason`` 为 ``tool_transport_error`` 或 ``image_pipeline_error``，模型可能没有收到完整的工具结果。两种情况都应停止发送动作。

在探索模式下，规划器应在 ``PlannerResult.stop_info`` 中记录\ :ref:`开始新会话的四个条件 <planner-exploration-checks>`\ 是否满足。

在源码目录运行以下命令。本地模拟模型通过 DeepSeek Harness 调用 RPent 测试工具，接收两张图像。用例会检查图像的顺序和尺寸是否保持不变。更多用例见\ :ref:`离线测试说明 <deepseek-runtime-tests>`\ 。

.. code-block:: bash

   .venv-dsh/bin/python -m pytest -q tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py -k prompt_allowlist_and_image_geometry

.. note::

   RPent 使用 ``deepseek-harness-sdk`` 和 ``deepseek-harness-runtime-bin`` 的 ``0.2.1rc2`` 版本，两者均采用 MIT 许可证，第三方声明见运行时包内的 ``THIRD_PARTY_NOTICES.md``。升级时，请安装新版 SDK 和运行时，执行\ :ref:`离线测试 <deepseek-runtime-tests>`\ ，并核对内置插件的变化。
