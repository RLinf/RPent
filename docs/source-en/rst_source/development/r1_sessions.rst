Use RPent Environments in Training
==================================

R1 is RPent's environment interface for online reinforcement learning.
RPent provides observations, runs tools, and reports the task outcome.

Choose where to call the model.

- :ref:`r1-trainer` if you need to record each reply and tool result.
- :ref:`r1-agent` if you want RPent to manage the conversation.

Before You Start
----------------

Get a service URL (``endpoint``) and a task dictionary (``task``) from your
training platform, or :doc:`start a service and choose a task <../guides/r1>`.
The trainer examples below use Python 3.10–3.12. Run the commands from the
repository root.

Both training paths use ``EpisodeClient`` to open a session and receive the initial observation
and PNGs in camera order. If the task ends during setup, both paths skip the
model call. Leaving ``async with`` closes the session.

.. _r1-libero-check:

Check the LIBERO-PRO Connection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you started LIBERO-PRO locally, you can check the connection by reading
the wrist camera without moving the arm.

.. dropdown:: View and run check_session.py

   Save the example as ``check_session.py`` in the repository root. In a second
   terminal, run ``.venv-libero/bin/python check_session.py`` from that directory
   to use the simulator's Python environment.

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

   Expect ``2 1 False``. The session returns two initial images and the
   camera call returns one wrist image. The task is still in progress.

.. _r1-trainer:

Generate Replies in Your Trainer
--------------------------------

Install the session client in your trainer’s Python environment.

.. code-block:: bash

   python -m pip install -e '.[r1]'

In the example below, your asynchronous ``generate`` function receives a dictionary with
``messages`` and OpenAI tool definitions in ``tools``. It must return a dictionary
with ``message`` and ``finish_reason``. For Chat Completions, use ``choices[0]``
from the response dictionary. Set ``finish_reason`` to ``None`` if the server omits it.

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
reply stops the episode before any of its tools run.

Check ``episode.reason`` to see whether to stop. The return value of ``step`` only
identifies a protocol error for that turn.

.. dropdown:: Read the tool results for each turn

   Before calling ``step``, record ``n = len(episode.conversation.messages)``.
   After ``step``, select entries with ``kind == "tool"`` from
   ``episode.conversation.messages[n:]``. Each entry holds the tool reply in ``wire``
   and the original PNGs in ``images``. Read them before the next call to
   ``chat_payload()``, which may compact the history.

.. _r1-agent:

Let RPent Call the Model
------------------------

Install the session client and planner in the Python environment that will run the agent.

.. code-block:: bash

   python -m pip install -e '.[r1,planner]'

Create an ``openai.AsyncOpenAI`` client with your server URL, API key, and
timeout. Use it as ``model_client`` in the example below.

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

Call ``result = await run_agent(endpoint, task, model_client)`` to run one episode.
Your trainer closes the model client after use.

Check the Outcome
-----------------

The environment determines success. If the model answers without calling
a tool, the loop ends with ``planner_completed``. A model response cut off by
the token limit has ``finish_reason="length"``, while ``truncated`` means the
environment ended the episode early, for example at its step limit. Where you
read the result depends on who calls the model.

- If your trainer generates replies, the returned dictionary gives the stop
  reason in ``termination_reason`` and the environment status in ``success``
  and ``truncated``. Unless the environment reports success, ``success`` is ``False``.
- If RPent generates replies, read ``result.stop_reason`` and check ``success``
  and ``truncated`` in ``result.finish_result``. If ``finish_result`` is ``None``,
  the environment has supplied no verdict. Do not count the task as successful.

.. dropdown:: When does RPent request a final verdict?

   If the environment enables ``finalize_on_exit``, both paths use ``episode.finish()``
   to request a verdict once at the turn or step limit. This requires at least one
   model reply and no prior success or verdict. A successful verdict sets
   ``truncated`` to ``False`` and the stop reason to ``success``. The
   last tool reply still shows whether the step limit had been reached.
   A protocol error that ends the episode skips this check.

Tool Calls and Context Compaction
---------------------------------

Both paths follow these rules.

- By default, each reply can contain at most one tool call. If the arguments
  fail validation, RPent sends feedback in the next request. The model has one
  chance to correct the call. A valid call resets the retry count.
- The context window holds 65,536 tokens. RPent compacts history when the
  estimated or measured input exceeds 48,000 tokens.
- If the server rejects an oversized prompt, ``run_r1_session`` automatically
  tries to compact the history. If your trainer calls the model, call
  ``episode.conversation.maybe_compact(force=True)`` yourself. Retry generation
  at most once, and only if the history changed. Never repeat a tool call.

.. dropdown:: Which tool calls can run together?

   Set ``max_parallel_read_calls`` to a positive integer. For example,
   ``client.session(endpoint, task, max_parallel_read_calls=2)`` allows up to two
   independent ``segment`` or ``back_project`` queries per reply. Each call needs a
   distinct ID. If any call fails validation, RPent skips the whole batch. Send
   actions separately.

.. dropdown:: When does a query need a camera and step?

   When using ``back_project`` to locate a pixel or box in 3D, specify the camera
   and step of the source image. Omit both if you pass a ``mask_id`` returned
   by an earlier ``segment`` call.

.. dropdown:: How does RPent count tokens and decide what to keep?

   ``chat_payload()`` estimates the input size using Qwen3.5 image patches. If the
   trainer has measured the next prompt, pass the token count including tool
   definitions and new observations to ``chat_payload(current_tokens=n)``.

   RPent keeps the initial observation, the two latest messages with images, and
   the two latest reasoning blocks. It removes older images and reasoning first.
   If the prompt is still too long, RPent drops older messages, keeping at least
   six recent logical messages. Each tool call stays with its results.

.. dropdown:: How can your trainer retry an oversized request?

   Call ``episode.conversation.maybe_compact(force=True)``. Pass a measured token
   count as ``current_tokens=n`` if available. Otherwise RPent treats the window as
   full. A return value of ``True`` means the history changed. Rebuild the request
   and retry once. On ``False``, stop generation.

.. _r1-image-options:

Set the Image Size and Group Seed
---------------------------------

Pass these options to ``client.session(endpoint, task)`` when opening a session.

- Set ``image_size`` to an integer from 1 to 4096. The default is 512 pixels,
  or 640 for RoboLab. Use ``native_image_size=True`` to keep the original resolution.
- RoboPaint scales the longer edge to the requested size. Other environments
  only shrink images that exceed the limit. In older configurations,
  ``image_size=1024`` is a limit in RoboLab and RoboUniverse, a target size in
  RoboPaint and a request for the original resolution elsewhere.
- With ``RPENT_SIM2REAL_CONFIG=stage3`` on the :doc:`service <../guides/r1>`,
  set ``sim2real_group_seed``
  to reproduce depth errors across samples of the same task and initial state.
  Some groups receive no perturbation. The seed has no effect outside Stage 3.

Run the Offline Tests
---------------------

Install ``.[r1,planner]`` and pytest. From the RPent checkout, run the
following command to test tool calls, context compaction, and stopping
conditions for both paths. The tests simulate the model and environment.

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1 tests/unit_tests/components/tools/r1

Choose Vision Tools for an Environment Adapter
----------------------------------------------

When adding an environment, reuse :doc:`../toolkits/rgbd` for standard
segmentation and depth queries. If the model needs to query an earlier image
region by ``mask_id``, use ``components/tools/r1``. These tools keep the masks
produced by SAM3 and the corresponding camera frames in the session.

.. dropdown:: How does SAM3 choose a mask?

   A single query tests only the top candidate. If its mask is empty, the query
   returns no match. Within ``max_parallel_read_calls``, RPent can group two to
   eight text-only ``segment`` calls from one reply for the same camera and step.
   SAM3 then selects the highest-scoring nonempty mask for each prompt.
