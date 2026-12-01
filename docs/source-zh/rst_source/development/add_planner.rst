添加规划器
===============

规划器负责调用模型、执行机器人工具并返回任务结果。接入新的后端有两种方式：直接对接 API 或 SDK 时，继承 ``Planner``；对接支持 ACP（Agent Client Protocol）的 CLI 时，继承 ``AcpPlanner`` 复用会话执行和交互逻辑。两种方式共用 RPent 工具包，完成实现后都需要注册并验证。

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

DeepSeek Harness 可以让 GPT 调用 RPent 的机器人工具。开发自定义规划器时，选择 ``openai-codex`` 作为 GPT 的提供方。按上文注册后，用户就能在 CLI 中选择你的规划器。

.. _deepseek-harness-login:

登录并检查模型
~~~~~~~~~~~~~~

在 RPent 源码目录运行：

.. code-block:: bash

   ./rpent-install.sh install infra-dsh --venv .venv-dsh
   .venv-dsh/bin/rpent-dsh-login --dsh-home ~/.dsh

看到 ``Authorized.`` 后，用 ``.venv-dsh/bin/python`` 运行下面的示例，查看 DeepSeek Harness 识别的模型和登录状态。示例从本机配置中读取模型名称和支持的输入类型并打印出来。首次实际调用成功后，即可确认当前账号有权使用这个模型。

.. code-block:: python

   from rpent.planner.deepseek_config import preflight_configuration

   config = preflight_configuration(
       dsh_home="~/.dsh", model="gpt-6.1-sol", reasoning_effort="xhigh"
   )
   print(config["model"], config["input_modalities"])

接入机器人工具
~~~~~~~~~~~~~~

准备机器人工具服务时，传入机器人的工具包和记录文件路径。下面的示例将工具记录保存在本次会话目录下的 ``tools.json``：

.. code-block:: python

   from rpent.planner.deepseek_tools import ToolBoundary

   boundary = ToolBoundary(toolkit, session_dir / "tools.json")
   server = boundary.mcp_server()

每个会话单独启动一次 SDK 运行时，等机器人工具就绪后再发送任务。如果无法确认动作是否完成，或模型是否收到了结果，请停止发送动作。

.. dropdown:: 启动 SDK 运行时

   ``build_runtime_patch`` 把机器人的 MCP 服务接到 SDK，并从已安装的 RPent 包加载桥接程序。GPT 请求多个原生工具时，RPent 会依次执行。内置的 shell、文件工具、子智能体和遥测均已关闭。

   下面的示例需要任务的系统提示词和保存图像附件的目录。桥接程序会把会话状态写入 ``status.json``。

   .. code-block:: python

      import json
      import os
      from contextlib import ExitStack

      from deepseek_harness import HarnessClient, HarnessConfig
      from rpent.planner.deepseek_config import build_runtime_patch

      no_proxy = ",".join(filter(None, (
          os.getenv("no_proxy"), os.getenv("NO_PROXY"), "127.0.0.1,localhost,::1",
      )))
      with ExitStack() as services:
          services.callback(server.stop)
          try:
              url = server.start()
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
              sdk = HarnessConfig(
                  profile="sdk", dsh_home=config["dsh_home"], cwd=str(session_dir),
                  patches=(str(patch_path),),
                  env={
                      "no_proxy": no_proxy, "NO_PROXY": no_proxy,
                      "DSH_TELEMETRY_DISABLED": "1",
                  },
              )
              client = HarnessClient(sdk)
              services.callback(client.close)
              client.start()
              client.initialize(
                  cwd=str(session_dir), provider=config["provider"],
                  model=config["model"], reasoning_effort=config["reasoning_effort"],
              )
          finally:
              boundary.cancel_active_and_wait()

   请在 ``try`` 内紧接 ``client.initialize()`` 发送任务。退出时，适配器会先取消正在执行的工具，等工具停下后，再依次关闭 SDK 和 MCP 服务。

   完整示例见 ``tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py``。按\ :ref:`离线测试说明 <deepseek-runtime-tests>`\ 安装后，下面的命令会用本地模拟模型检查工具结果和图像是否送达：

   .. code-block:: bash

      .venv-dsh/bin/python -m pytest -q tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py -k prompt_allowlist_and_image_geometry

.. note::

   RPent 使用 ``deepseek-harness-sdk`` 和 ``deepseek-harness-runtime-bin`` 的 ``0.2.1rc2`` 版本，两者均采用 MIT 许可证，运行时的第三方声明见 ``THIRD_PARTY_NOTICES.md``。升级前请运行\ :ref:`离线测试 <deepseek-runtime-tests>`，检查 SDK 的内置插件是否有变动。
