在训练中调用 RPent 环境
==========================

R1 是 RPent 为在线强化学习提供的环境接口。RPent 返回初始观测、执行工具并报告任务结果。根据训练程序如何生成回复，选择一种接入方式。

- 已有生成循环，需要逐轮记录回复和工具结果，见 :ref:`r1-trainer`。
- 已有模型服务，希望 RPent 处理多轮交互，见 :ref:`r1-agent`。

准备环境会话
------------

从训练平台获取已启动的 R1 环境服务地址 ``endpoint``，以及符合该环境要求的任务字典 ``task``。

使用 Python 3.10 至 3.12，在 RPent 仓库根目录执行所选方式的安装命令。

两个示例都用 ``client.session`` 打开会话，将初始数据和按相机顺序排列的 PNG 图片交给 ``Episode``。如果任务在初始化时已经结束，示例会直接返回结果。退出 ``async with`` 时自动关闭会话。

.. _r1-trainer:

训练程序逐轮调用模型
--------------------

只需安装会话客户端。

.. code-block:: bash

   python -m pip install -e '.[r1]'

``generate`` 是训练程序提供的异步函数。输入字典包含消息列表 ``messages`` 和 OpenAI 格式的工具定义 ``tools``。

使用 Chat Completions 时，让 ``generate`` 返回响应字典中的 ``choices[0]``。保留其中的 ``message`` 和 ``finish_reason``。如果模型服务未返回停止原因，请在 ``generate`` 返回前设置 ``choice["finish_reason"] = None``。

.. code-block:: python

   import httpx
   from rpent.r1.client import EpisodeClient
   from rpent.r1.episode import Episode


   async def train_one(endpoint, task, generate):
       async with httpx.AsyncClient(timeout=120) as http:
           client = EpisodeClient(http)
           async with client.session(endpoint, task) as (opening, images):
               episode = Episode(client, endpoint, opening, images)
               for _ in range(32):
                   if episode.reason is not None:
                       break
                   choice = await generate(episode.conversation.chat_payload())
                   await episode.step(
                       choice["message"], finish_reason=choice["finish_reason"]
                   )
               return await episode.finish()

调用 ``await train_one(endpoint, task, generate)`` 运行一次任务。``episode.step`` 检查回复后执行工具。模型输出被截断或过滤时，RPent 停止任务，不执行这次回复中的工具。

用 ``episode.reason`` 判断是否结束。``step`` 的返回值只表示本轮有没有协议错误。示例最多生成 32 轮，最后调用 ``episode.finish()`` 获取任务结果。

.. dropdown:: 怎样获取每轮的工具结果

   调用 ``chat_payload()`` 后，记下 ``n = len(episode.conversation.messages)``。执行 ``step`` 后，从 ``episode.conversation.messages[n:]`` 中选出 ``kind == "tool"`` 的消息。``wire`` 包含工具回复，``images`` 保存原始 PNG。下一轮生成可能会压缩旧消息，请提前读取。

.. _r1-agent:

由 RPent 调用模型
------------------

安装会话客户端和规划器。

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

先创建 ``openai.AsyncOpenAI`` 客户端，配置模型服务地址、密钥和超时时间。

模型服务需要支持流式 Chat Completions，并接受 ``preserve_finish_reason=True``，以便识别截断的工具调用。默认模型名为 ``qwen``，可通过 ``run_r1_session`` 的 ``model_name`` 指定其他名称。

.. code-block:: python

   import httpx
   from rpent.r1.agent import run_r1_session
   from rpent.r1.client import EpisodeClient
   from rpent.r1.episode import Episode


   async def run_agent(endpoint, task, model_client):
       async with httpx.AsyncClient(timeout=120) as http:
           client = EpisodeClient(http)
           async with client.session(endpoint, task) as (opening, images):
               episode = Episode(client, endpoint, opening, images)
               return await run_r1_session(
                   episode=episode,
                   model_client=model_client,
                   max_turns=32,
                   max_tokens=8192,
               )

调用 ``result = await run_agent(endpoint, task, model_client)`` 运行一次任务。模型客户端由训练程序在用完后关闭。

判断任务是否成功
----------------

模型只回复文字时，停止原因是 ``planner_completed``。任务是否成功由环境判定。``truncated`` 表示环境达到了步数上限。

- 训练程序逐轮调用模型时，从返回字典读取 ``success``、``truncated`` 和 ``termination_reason``。
- RPent 调用模型时，从 ``result.stop_reason`` 读取停止原因，从 ``result.finish_result`` 读取 ``success`` 和 ``truncated``。如果 ``finish_result`` 为 ``None``，则环境没有返回结果，不能算成功。

.. dropdown:: 哪些情况需要补评

   如果环境启用了 ``finalize_on_exit``，达到轮数或环境步数上限时，``Episode`` 会为尚未成功、也没有评测结论的任务补评一次。补评成功时，停止原因更新为 ``success``。因协议错误而停止时跳过补评。

批量查询和上下文压缩
--------------------

两种方式使用相同的工具调用限制和上下文压缩规则。

.. dropdown:: 如何批量查询同一画面

   每轮默认只允许一次工具调用。要同时执行两个独立的 ``segment`` 或 ``back_project`` 查询，用 ``client.session(endpoint, task, max_parallel_read_calls=2)`` 打开会话。批内调用 ID 必须互不相同。动作必须单独调用。

   检查失败时，整批都不执行。默认允许模型纠正一次。工具调用有效后，纠错次数重置。

   像素和框要对应同一张图的相机与步数。``mask_id`` 已关联这两项信息。用它调用 ``back_project`` 时，可以省略相机和步数。掩码必须来自之前的回复。

.. dropdown:: 何时压缩上下文

   ``chat_payload()`` 会估算下一次请求的输入长度，图像按 Qwen3.5 的切块方式计数。训练程序已算好长度时，调用 ``chat_payload(current_tokens=n)``，传入包含工具定义和新观测的输入 token 数。

   R1 默认窗口为 65,536 个 token。输入超过 48,000 个 token 时，保留初始观测、最近两条带图消息和最近两段推理，移除更早的图片和推理。如果输入仍然过长，再按组删除旧消息，至少保留最近 6 条逻辑消息。工具调用和对应结果始终一起保留。

   模型服务明确拒绝超长输入时，训练程序可以调用 ``episode.conversation.maybe_compact(force=True)``。如果历史有变化，就重新构造请求，最多重试一次。如果没有变化，就停止生成。不要重复执行上一次工具调用。RPent 自行调用模型时会处理这次重试。

.. dropdown:: 开发环境适配器时怎样选择视觉工具

   常规分割和深度查询用 ``components/tools/rgbd``。如果模型需要用 ``mask_id`` 查询之前某一步的图像区域，用 ``components/tools/r1``。它会把掩码和对应的相机画面保存在会话中。

运行离线测试
------------

安装 ``.[r1,planner]`` 和 pytest 后，在仓库根目录运行以下命令，检查两种方式的工具调用、上下文压缩和停止条件。测试使用模拟回复，无需启动模型或仿真器。

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1
