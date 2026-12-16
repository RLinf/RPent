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
``messages`` and OpenAI tool definitions in ``tools`` and returns one complete reply.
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
reply stops the episode before any of its tools run. Pass ``finish_reason=None``
explicitly only if the generator does not report a stop reason.

Check ``episode.reason`` to see whether to stop. The return value of ``step`` only
identifies a protocol error for that turn. After at most 32 turns,
``episode.finish()`` obtains the outcome and requests a final verdict if needed.

.. dropdown:: When does RPent compact the context?

   Before each generation, ``chat_payload()`` estimates the input size. If the trainer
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

.. _r1-agent:

Let RPent Call the Model
------------------------

Install both the session client and the planner.

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

Pass the API base URL of the model server as ``base_url``, for example
``http://localhost:8000/v1``. The server must support streaming Chat Completions and
preserve the finish reason.

Call ``await run_agent(endpoint, task, base_url)`` to run the episode with Pydantic
AI. The default model name is ``qwen``. If your server uses another name, pass
``model_name`` to ``run_r1_session``.

If the opening sets ``finalize_on_exit=True``, the example requests a final verdict
before closing the session. It does so once at a turn or step limit, only if the task
has neither succeeded nor received a verdict. It skips verification if a protocol
error ended the episode.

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

.. dropdown:: Batch measurements from one observation

   A reply can contain at most one tool call by default. Pass
   ``max_parallel_read_calls=2`` or higher when opening the session to batch
   independent ``segment`` and ``back_project`` calls. Use distinct IDs within a batch
   and refer only to masks returned on earlier turns.

   An invalid call skips the whole batch. By default the model gets one correction
   attempt. A valid call resets the allowance. Send actions separately.

.. dropdown:: Implement a custom tool callback

   The asynchronous ``execute_batch`` callback receives a list of ``(name,
   arguments)`` pairs in model order. Arguments are dictionaries. Return one
   ``(receipt, images)`` pair per call in the same order, with a result dictionary and
   a list of PNG byte strings.

   Each result includes ``text`` and a boolean ``done``. Include the booleans
   ``success`` and ``truncated`` when the episode ends. Only a terminal result can
   include a finite numeric ``reward``.

Check the Outcome
-----------------

A text reply without tool calls ends the loop with ``planner_completed``. Only the
environment can report ``success``. The ``truncated`` flag indicates that the
environment reached its step limit.

- With a trainer, read ``success`` and ``termination_reason`` from the returned
  dictionary.
- With the RPent agent, read ``result.stop_reason``. Look for ``success`` in
  ``result.finish_result`` if present. A missing result gives no evidence of success.

Run the Offline Tests
------------------------

With the ``planner`` dependencies and pytest installed, run the offline tests for
dispatch, compaction and stopping conditions on both paths. The tests supply model
replies and simulate the environment locally.

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1
