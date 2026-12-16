在 R1 训练中调用 RPent 环境
================================

R1 在线训练时，RPent 提供观测、执行工具并返回任务结果。根据谁负责调用模型，选择接入方式。

- :ref:`r1-trainer`。训练程序已有生成循环，需要逐轮获取模型回复和工具结果。
- :ref:`r1-agent`。训练程序提供模型服务地址，由 RPent 负责多轮交互。

准备环境会话
------------

从训练平台获取已启动的 R1 环境服务地址 ``endpoint``，以及符合该环境要求的任务字典 ``task``。

使用 Python 3.10 至 3.12，在 RPent 仓库根目录执行所选方式的安装命令。

两个示例都用 ``client.session`` 打开会话，获取初始数据和按相机顺序排列的 PNG 图片。任务已结束时会直接返回结果。退出 ``async with`` 时，客户端会关闭会话。

.. _r1-trainer:

训练程序逐轮调用模型
--------------------

只需安装会话客户端。

.. code-block:: bash

   python -m pip install -e '.[r1]'

``generate`` 是训练程序提供的异步函数。输入字典包含消息列表 ``messages`` 和 OpenAI 格式的工具定义 ``tools``。

使用 Chat Completions 时，返回响应字典中的 ``choices[0]``。保留其中的 ``message`` 和 ``finish_reason``，以便识别截断的回复。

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

调用 ``await train_one(endpoint, task, generate)`` 运行一次任务。``episode.step`` 检查回复后执行工具。模型输出被截断或过滤时，RPent 停止任务，不执行这次回复中的工具。仅在生成服务不提供停止原因时传入 ``finish_reason=None``。

用 ``episode.reason`` 判断是否结束。``step`` 的返回值只表示本轮有没有协议错误。示例最多生成 32 轮，最后由 ``episode.finish()`` 读取环境结果，并在需要时补评。

.. dropdown:: 何时压缩上下文

   每次生成前，``chat_payload()`` 估算下一次请求的输入长度。训练程序已算好长度时，调用 ``chat_payload(current_tokens=n)``，传入包含工具定义和新观测的输入 token 数。

   R1 默认窗口为 65,536 个 token。输入超过 48,000 个 token 时，保留初始观测、最近两条带图消息和最近两段推理，移除更早的图片和推理。如果输入仍然过长，再按组删除旧消息，至少保留最近 6 条逻辑消息。工具调用和对应结果始终一起保留。

   模型服务明确拒绝超长输入时，训练程序可以调用 ``episode.conversation.maybe_compact(force=True)``。只有历史发生变化时才重新构造请求，最多重试一次模型生成。不要重复执行上一次工具调用。RPent 自行调用模型时会处理这次重试。

.. _r1-agent:

由 RPent 调用模型
------------------

选择这种方式需要同时安装会话客户端和规划器。

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

把模型服务的 API 地址传给 ``base_url``，例如 ``http://localhost:8000/v1``。服务需要支持流式 Chat Completions，并保留模型的停止原因。

调用 ``await run_agent(endpoint, task, base_url)``，由 Pydantic AI 请求模型。示例默认使用模型名 ``qwen``。如果服务使用其他名称，向 ``run_r1_session`` 传入 ``model_name``。

若环境要求补评（``finalize_on_exit=True``），用尽轮数或环境步数时要检查任务结果。仅在任务尚未成功且没有评测结论时，关闭会话前补评一次。因协议错误而停止时跳过补评。

.. code-block:: python

   from functools import partial

   import httpx
   from rpent.r1.agent import run_r1_session
   from rpent.r1.client import EpisodeClient
   from rpent.r1.conversation import EpisodeConversation


   async def run_agent(endpoint, task, base_url):
       async with httpx.AsyncClient(timeout=120) as http:
           client = EpisodeClient(http)
           async with client.session(endpoint, task) as (opening, images):
               sid = opening["session_id"]
               result = await run_r1_session(
                   history=EpisodeConversation.from_session(opening, images),
                   execute_batch=partial(client.execute_batch, endpoint, sid),
                   base_url=base_url,
                   http_client=http,
                   max_turns=32,
                   max_tokens=8192,
                   timeout_s=120,
               )
               receipt = result.finish_result or {}
               if (
                   opening.get("finalize_on_exit")
                   and result.stats["turns_used"]
                   and result.stop_reason in ("request_limit", "environment_step_limit")
                   and not receipt.get("success")
                   and "verdict" not in receipt
               ):
                   verdict, steps, truncated = await client.finalize_episode(endpoint, sid)
                   result.finish_result = dict(
                       receipt, done=True, verdict=verdict, env_steps=steps,
                       success=verdict == "success", truncated=truncated,
                   )
               return result

.. dropdown:: 如何批量查询同一画面

   默认每次回复最多调用一个工具。要在一轮内执行多次独立的 ``segment`` 或 ``back_project`` 查询，在打开会话时传入 ``max_parallel_read_calls=2`` 或更大的值。批内调用 ID 必须互不相同，引用的掩码必须来自之前的回复。

   任一调用无效时，整批都不执行。默认允许模型纠正一次，有效调用后恢复这次机会。动作必须单独调用。

.. dropdown:: 自定义工具回调需要返回什么

   ``execute_batch`` 是异步函数。它按模型输出顺序接收 ``(name, arguments)`` 列表，其中参数是字典。每次调用都要按原顺序返回一项 ``(receipt, images)``，分别为结果字典和 PNG 字节串列表。

   结果包含 ``text`` 和布尔值 ``done``。结束时还要给出布尔值 ``success`` 和 ``truncated``。只有任务结束时才能返回奖励 ``reward``，数值必须有限。

判断任务是否成功
----------------

模型只回复文字时，停止原因是 ``planner_completed``。这只说明模型停止了工具调用。环境返回的 ``success`` 才表示任务是否成功。``truncated`` 表示环境达到了步数上限。

- 训练程序逐轮调用模型时，读取返回字典中的 ``success`` 和 ``termination_reason``。
- RPent 调用模型时，读取 ``result.stop_reason``。如果 ``result.finish_result`` 有值，从中读取 ``success``。没有环境结果时，不能判为成功。

运行离线测试
------------

在安装了 ``planner`` 和 pytest 的开发环境中，运行下列离线测试，检查两种方式的工具调用、上下文压缩和停止条件。测试使用模拟回复，无需启动模型或仿真器。

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1
