在训练中调用 RPent 环境
==========================

R1 是 RPent 的在线强化学习环境接口，负责提供观测、执行工具和报告任务结果。你可以选择由谁调用模型。

- :ref:`r1-trainer`，方便记录每轮模型回复和工具结果。
- :ref:`r1-agent`，自动完成多轮交互。

开始前的准备
------------

从训练平台获取 R1 环境服务地址 ``endpoint`` 和任务字典 ``task``，也可以 :doc:`在本机启动服务并选择任务 <../guides/r1>`。下文的训练示例使用 Python 3.10 至 3.12，命令均在 RPent 仓库根目录执行。

两种训练方式都用 ``EpisodeClient`` 打开会话，获取初始观测和按相机顺序排列的 PNG 图像。如果任务在初始化时已经结束，就跳过模型调用。退出 ``async with`` 时自动关闭会话。

.. _r1-libero-check:

用 LIBERO-PRO 检查连接
~~~~~~~~~~~~~~~~~~~~~~

如果你在本机启动了 LIBERO-PRO，可用下面的示例检查连接。它只读取腕部相机图像，机械臂保持不动。

.. dropdown:: 查看并运行 check_session.py

   将示例保存到仓库根目录，命名为 ``check_session.py``。另开终端，进入该目录，运行 ``.venv-libero/bin/python check_session.py``，直接使用仿真服务的 Python 环境。

   .. code-block:: python

      import asyncio

      import httpx

      from rpent.r1.client import EpisodeClient


      async def main():
          endpoint = "http://127.0.0.1:8100"
          task = {"suite": "libero_goal", "task": 0, "seed": 1}
          async with httpx.AsyncClient(timeout=120) as http:
              client = EpisodeClient(http)
              async with client.session(endpoint, task) as (opening, images):
                  receipt, frames = await client.execute(
                      endpoint, opening["session_id"], "view_env", {"camera": "wrist"}
                  )
                  print(len(images), len(frames), receipt["done"])


      asyncio.run(main())

   预期输出 ``2 1 False``。初始观测包含两张图像，随后读到一张腕部相机图像。此时任务尚未结束。

.. _r1-trainer:

训练程序逐轮调用模型
--------------------

在训练程序使用的 Python 环境中安装会话客户端。

.. code-block:: bash

   python -m pip install -e '.[r1]'

下面的示例调用你提供的异步函数 ``generate`` 生成回复。函数接收一个字典，包含消息列表 ``messages`` 和 OpenAI 格式的工具定义 ``tools``。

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

调用 ``await train_one(endpoint, task, generate)`` 运行一次任务。``episode.step`` 先校验整条回复，再执行工具。模型输出被截断或过滤时，RPent 停止任务，不执行这次回复中的工具。

用 ``episode.reason`` 判断是否结束。``step`` 的返回值只表示本轮是否发生协议错误。

.. dropdown:: 如何获取每轮的工具结果

   拿到模型回复后，在调用 ``step`` 前记下 ``n = len(episode.conversation.messages)``。执行 ``step`` 后，从 ``episode.conversation.messages[n:]`` 中选出 ``kind == "tool"`` 的消息。``wire`` 包含工具回复，``images`` 保存原始 PNG。下一次调用 ``chat_payload()`` 时可能会压缩历史，请提前读取。

.. _r1-agent:

由 RPent 调用模型
------------------

在运行智能体的 Python 环境中安装会话客户端和规划器。

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

用模型服务地址、密钥和超时时间创建 ``openai.AsyncOpenAI`` 客户端，作为下例的 ``model_client``。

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

任务是否成功由环境判定。模型只回复文字而未调用工具时，交互以 ``planner_completed`` 结束。``finish_reason="length"`` 表示回复达到了 token 上限，``truncated`` 表示环境提前结束了任务，例如用完了允许的步数。两种调用方式读取结果的位置不同。

- 训练程序逐轮调用模型时，返回字典中的 ``termination_reason`` 表示停止原因，``success`` 和 ``truncated`` 表示任务是否成功、是否提前结束。环境未报告成功时，``success`` 为 ``False``。
- RPent 调用模型时，从 ``result.stop_reason`` 读取停止原因，从 ``result.finish_result`` 读取 ``success`` 和 ``truncated``。如果 ``finish_result`` 为 ``None``，则环境尚未给出判定，不能算成功。

.. dropdown:: 何时向环境请求最终判定

   环境启用 ``finalize_on_exit`` 后，两种方式都在 ``episode.finish()`` 中检查是否需要判定。如果模型已回复过，任务因轮数或步数用尽而停止，且尚未成功、没有判定结果，RPent 会请求一次判定。判定成功时，最终结果中的 ``truncated`` 变为 ``False``，停止原因更新为 ``success``。最后一次工具回复保持原样，仍可查到当时是否已达到步数上限。协议错误导致任务停止时跳过判定。

工具调用和上下文压缩
--------------------

两种方式都遵循以下规则。

- 默认每轮最多调用一次工具。参数校验失败时，RPent 会把纠错提示放进下一轮请求。模型有一次纠错机会，下一次调用通过校验后，纠错次数重置。
- 上下文窗口为 65,536 个 token，预估或实测的输入长度超过 48,000 个 token 时压缩历史。
- 模型服务因输入过长拒绝请求时，``run_r1_session`` 会自动尝试压缩历史。逐轮调用时，训练程序需要调用 ``episode.conversation.maybe_compact(force=True)``。只有历史发生变化时才重试生成，最多一次。不要重复执行工具。

.. dropdown:: 哪些工具可以一起调用

   将 ``max_parallel_read_calls`` 设为正整数。例如，用 ``client.session(endpoint, task, max_parallel_read_calls=2)`` 打开会话后，每轮最多可发起两个独立的 ``segment`` 或 ``back_project`` 查询。各调用的 ID 必须互不相同。只要一项未通过校验，整批都不执行。动作必须单独调用。

.. dropdown:: 查询图像时如何指定相机和步数

   用 ``back_project`` 查询像素或边界框的三维位置时，指定原图对应的相机和步数。如果传入之前由 ``segment`` 返回的掩码编号 ``mask_id``，可以省略这两项。

.. dropdown:: 估算输入长度和保留历史的规则

   ``chat_payload()`` 估算输入长度时，图像按 Qwen3.5 的切块方式计数。训练程序已测得长度时，用 ``chat_payload(current_tokens=n)`` 传入包含工具定义和新观测的输入 token 数。

   压缩时保留初始观测、最近两条带图消息和最近两段推理，移除更早的图像和推理。如果输入仍然过长，再删除旧消息，至少保留最近 6 条逻辑消息。每次工具调用和对应结果一起保留或删除。

.. dropdown:: 训练程序如何重试超长请求

   调用 ``episode.conversation.maybe_compact(force=True)``。可用 ``current_tokens=n`` 传入实测长度，未传时按窗口已满处理。返回 ``True`` 表示历史已改变，此时重建请求并重试一次。返回 ``False`` 时停止生成。

.. _r1-image-options:

设置图像尺寸和组种子
--------------------

打开会话时，可给 ``client.session(endpoint, task)`` 传入以下参数。

- ``image_size`` 可取 1 至 4096，默认为 512，RoboLab 默认为 640。要保留原图，请用 ``native_image_size=True``。
- RoboPaint 将图像长边缩放到指定像素数。其他环境只缩小超出上限的图像。旧配置中的 ``image_size=1024`` 在 RoboLab 和 RoboUniverse 中仍是长边上限，在 RoboPaint 中是目标尺寸，在其余环境中表示使用原图。
- 如果 :doc:`服务端 <../guides/r1>` 启用了 ``RPENT_SIM2REAL_CONFIG=stage3``，可用 ``sim2real_group_seed`` 指定组种子。同一任务从相同的初始状态重复采样时，相同组种子会复现相同的深度误差，包括不加误差的情况。未启用时，组种子不起作用。

运行离线测试
------------

安装 ``.[r1,planner]`` 和 pytest 后，在仓库根目录运行以下命令，检查两种方式的工具调用、上下文压缩和停止条件。测试会模拟模型和环境。

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1 tests/unit_tests/components/tools/r1

为环境适配器选择视觉工具
------------------------

接入新环境时，常规分割和深度查询可复用 :doc:`../toolkits/rgbd`。如果模型需要用 ``mask_id`` 查询历史图像，选用 ``components/tools/r1`` 中的视觉工具。它们会在会话中保留 SAM3 分割出的掩码和对应的相机画面。

.. dropdown:: SAM3 如何选择掩码

   单次查询只看得分最高的候选掩码，掩码为空时返回未找到。如果同一轮有 2 至 8 个纯文本 ``segment`` 查询指向同一相机的同一帧，RPent 可以在 ``max_parallel_read_calls`` 限制内合并查询。此时 SAM3 为每条提示选择得分最高的非空掩码。
