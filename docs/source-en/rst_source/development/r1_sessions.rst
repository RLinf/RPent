Use RPent Environments for Online R1 Training
=================================================

RPent supplies the initial observation, runs tools, and reports whether the
environment considers the task complete. Choose who calls the model for each training
episode.

- :ref:`r1-trainer` if you need to collect each model reply and tool result.
- :ref:`r1-agent` if you want RPent to manage the loop with your model server.

Open an Environment Session
---------------------------

Get the URL of a running R1 environment service (``endpoint``) and a task dictionary
(``task``) from your training platform. Each environment defines its own task format.

Use Python 3.10–3.12 and run the install command for your chosen path from the RPent
checkout. In both examples, ``client.session`` returns the opening data and PNG images
in camera order. If the task has already ended, the example returns the outcome
without calling the model. Leaving ``async with`` closes the session.

.. _r1-trainer:

Generate Replies in Your Trainer
------------------------------------

Install the session client.

.. code-block:: bash

   python -m pip install -e '.[r1]'

Pass your asynchronous generation function as ``generate``. It takes a dictionary with
``messages`` and OpenAI tool definitions in ``tools``.
For Chat Completions, return ``choices[0]`` from the response dictionary, including
both ``message`` and ``finish_reason``.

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

Call ``await train_one(endpoint, task, generate)`` to run one episode.
``episode.step`` checks the reply before dispatching tools. A truncated or filtered
reply stops the episode before any of its tools run. If the generator omits the stop reason,
set ``choice["finish_reason"] = None`` explicitly.

Check ``episode.reason`` to see whether to stop. The return value of ``step`` only
identifies a protocol error for that turn. After at most 32 turns,
``episode.finish()`` obtains the outcome and requests a final verdict if needed.

.. dropdown:: Read the tool results for each turn

   Record ``n = len(episode.conversation.messages)`` after calling ``chat_payload()``.
   After ``step``, select entries with ``kind == "tool"`` from
   ``episode.conversation.messages[n:]``. Each entry holds the tool reply in ``wire``
   and the original PNGs in ``images``. Read them before the next generation, which
   may compact the history.

.. _r1-agent:

Let RPent Call the Model
------------------------

Install both the session client and the planner.

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

Call ``await run_agent(endpoint, task, model_client)`` with an ``openai.AsyncOpenAI``
client. Configure the model server URL, API key and timeout on the client. Your
trainer closes it after use.

The server must support streaming Chat Completions and accept
``preserve_finish_reason=True`` so RPent can detect truncated tool calls. The
default model name is ``qwen``. To select another model, pass ``model_name`` to
``run_r1_session``.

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

Batch Queries and Context Compaction
------------------------------------

.. dropdown:: Batch measurements from one observation

   A reply can contain at most one tool call by default. Pass
   ``max_parallel_read_calls=2`` or higher when opening the session to batch
   independent ``segment`` and ``back_project`` calls. Use distinct IDs within a batch
   and refer only to masks returned on earlier turns.

   If any call is invalid, RPent skips the whole batch. By default, the model can
   correct an invalid call once. After a valid call, it gets another chance to
   correct the next error. Send actions separately.

.. dropdown:: When does RPent compact the context?

   ``chat_payload()`` estimates the input size using Qwen3.5 image patches. If the trainer
   has measured the next prompt, pass the token count including tool definitions and
   new observations to ``chat_payload(current_tokens=n)``.

   The default window holds 65,536 tokens. Above 48,000 input tokens, RPent keeps the
   opening, the two latest messages with images and the two latest reasoning blocks.
   It removes older images and reasoning first. If the prompt is still too long, it
   drops older groups while retaining at least six recent logical messages. Each tool
   call stays with its results.

   If the model server explicitly rejects an oversized prompt, the trainer can call
   ``episode.conversation.maybe_compact(force=True)``. If the history changes, rebuild
   the request and retry generation once. Otherwise stop. Never repeat the previous
   tool call. The RPent agent handles this retry automatically.

Check the Outcome
-----------------

A text reply without tool calls ends the loop with ``planner_completed``. Only the
environment can report ``success``. The ``truncated`` flag indicates that the
environment reached its step limit.

- With a trainer, read ``success`` and ``termination_reason`` from the returned
  dictionary.
- With the RPent agent, read ``result.stop_reason``. Count the task as
  successful only if ``result.finish_result`` exists and its ``success`` field is true.

.. dropdown:: When does RPent request a final verdict?

   If the environment sets ``finalize_on_exit``, ``Episode`` requests a verdict once at
   the turn or step limit, provided the task has neither succeeded nor received a
   verdict. A successful verdict changes the stop reason to ``success``. A protocol
   error that ends the episode skips this check.

Run the Offline Tests
------------------------

With the ``planner`` dependencies and pytest installed, run the offline tests for
dispatch, compaction and stopping conditions on both paths. The tests supply model
replies and simulate the environment locally.

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1
