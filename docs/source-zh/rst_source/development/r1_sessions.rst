在训练中调用 RPent 环境
==========================

R1 是 RPent 为在线强化学习提供的环境接口。RPent 提供观测、执行工具并报告任务结果。根据训练程序如何生成回复，选择一种接入方式。

- 已有生成循环，需要逐轮记录回复和工具结果，见 :ref:`r1-trainer`。
- 已有模型服务，希望 RPent 处理多轮交互，见 :ref:`r1-agent`。

开始前的准备
------------

从训练平台获取 R1 环境服务地址 ``endpoint`` 和任务字典 ``task``。不同环境的任务格式各有要求。使用 Python 3.10 至 3.12，在 RPent 仓库根目录执行所选方式的安装命令。

两个示例都用 ``EpisodeClient`` 打开会话，获取初始观测和按相机顺序排列的 PNG 图片。如果任务在初始化时已经结束，就跳过模型调用。退出 ``async with`` 时自动关闭会话。

.. _r1-trainer:

训练程序逐轮调用模型
--------------------

只需安装会话客户端。

.. code-block:: bash

   python -m pip install -e '.[r1]'

下面的示例通过你提供的异步函数 ``generate`` 生成回复。函数接收一个字典，包含消息列表 ``messages`` 和 OpenAI 格式的工具定义 ``tools``。

返回的字典必须包含 ``message`` 和 ``finish_reason``。使用 Chat Completions 时，可以直接返回响应字典中的 ``choices[0]``。如果模型服务未返回停止原因，将 ``finish_reason`` 设为 ``None``。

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

用 ``episode.reason`` 判断是否结束。``step`` 的返回值只表示本轮有没有协议错误。

.. dropdown:: 如何获取每轮的工具结果

   拿到模型回复后，在调用 ``step`` 前记下 ``n = len(episode.conversation.messages)``。执行 ``step`` 后，从 ``episode.conversation.messages[n:]`` 中选出 ``kind == "tool"`` 的消息。``wire`` 包含工具回复，``images`` 保存原始 PNG。下一轮生成可能会压缩旧消息，请提前读取。

.. _r1-agent:

由 RPent 调用模型
------------------

安装会话客户端和规划器。

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

创建 ``openai.AsyncOpenAI`` 客户端，配置模型服务地址、密钥和超时时间，再将客户端传给 ``run_agent``。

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

用 ``result = await run_agent(endpoint, task, model_client)`` 运行一次任务。用完后，由训练程序关闭模型客户端。

判断任务是否成功
----------------

任务是否成功由环境判定。模型只回复文字时，停止原因是 ``planner_completed``。``truncated`` 表示环境已达到步数上限。

- 训练程序逐轮调用模型时，从返回字典读取 ``success``、``truncated`` 和 ``termination_reason``。
- RPent 调用模型时，从 ``result.stop_reason`` 读取停止原因，从 ``result.finish_result`` 读取 ``success`` 和 ``truncated``。如果 ``finish_result`` 为 ``None``，则环境没有返回结果，不能算成功。

.. dropdown:: 何时向环境请求最终判定

   环境启用 ``finalize_on_exit`` 后，如果达到轮数或环境步数上限时任务尚未成功，也没有判定结果，RPent 会向环境请求一次最终判定。环境判定成功时，停止原因更新为 ``success``。因协议错误而停止时，RPent 跳过这一步。

工具调用和上下文压缩
--------------------

两种方式使用相同的工具、调用限制和上下文压缩规则。

.. dropdown:: 哪些工具可以一起调用，校验失败后怎么办

   每轮默认只允许一次工具调用。要让模型在同一条回复中发起两个独立的 ``segment`` 或 ``back_project`` 查询，用 ``client.session(endpoint, task, max_parallel_read_calls=2)`` 打开会话。批内调用 ID 必须互不相同。动作必须单独调用。

   只要一个调用未通过检查，整批都不执行。模型默认有一次纠错机会。下一次调用通过检查后，纠错次数重置。

.. dropdown:: 查询图像时如何指定相机和步数

   用像素坐标或边界框查询时，指定原图对应的相机和步数。用之前回复中的 ``mask_id`` 调用 ``back_project`` 时，可以省略这两项。

.. dropdown:: 何时压缩上下文，输入超长后如何重试

   ``chat_payload()`` 会估算下一次请求的输入长度，图像按 Qwen3.5 的切块方式计数。训练程序已算好长度时，调用 ``chat_payload(current_tokens=n)``，传入包含工具定义和新观测的输入 token 数。

   R1 默认窗口为 65,536 个 token。输入超过 48,000 个 token 时，保留初始观测、最近两条带图消息和最近两段推理，移除更早的图片和推理。如果输入仍然过长，再删除旧消息，至少保留最近 6 条逻辑消息。每次工具调用和对应结果一起保留或删除。

   如果模型服务因输入过长拒绝请求，训练程序可以调用 ``episode.conversation.maybe_compact(force=True)``。没有实测 token 数时，RPent 按窗口已满处理。返回 ``True`` 表示历史已压缩，此时重新构造请求，最多重试一次。返回 ``False`` 就停止生成。不要重复执行上一次工具调用。RPent 调用模型时会自动重试。

.. dropdown:: 开发环境适配器时如何选择视觉工具

   常规分割和深度查询用 :doc:`../toolkits/rgbd`。如果模型需要用 ``mask_id`` 查询之前某一步的图像区域，用 ``components/tools/r1``。它会把掩码和对应的相机画面保存在会话中。

   单次 SAM3 查询只看得分最高的候选掩码，掩码为空就返回未找到。对同一帧发起 2 至 8 个文本查询时，支持批量查询的服务会为每条提示词选择得分最高的非空掩码。

运行离线测试
------------

安装 ``.[r1,planner]`` 和 pytest 后，在仓库根目录运行以下命令，检查两种方式的工具调用、上下文压缩和停止条件。测试会模拟模型和环境。

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1
