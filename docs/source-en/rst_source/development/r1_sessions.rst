Use RPent Environments in Training
==================================

R1 is RPent's environment interface for online reinforcement learning.
RPent provides observations, runs tools, and reports the task outcome.
Choose who calls the model.

- :ref:`r1-trainer` to collect each model reply and tool result.
- :ref:`r1-agent` to hand the conversation loop to RPent.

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

Install the session client.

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
   and the original PNGs in ``images``. Read them before the next generation, which
   may compact the history.

.. _r1-agent:

Let RPent Call the Model
------------------------

Install both the session client and the planner.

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
environment ended the episode early, for example at its step limit.

- If your trainer generates replies, read ``success``, ``truncated``, and
  ``termination_reason`` from the returned dictionary.
- If RPent generates replies, read ``result.stop_reason`` and check ``success``
  and ``truncated`` in ``result.finish_result``. If ``finish_result`` is ``None``,
  the environment has supplied no verdict. Do not count the task as successful.

.. dropdown:: When does RPent request a final verdict?

   With ``finalize_on_exit`` enabled, ``episode.finish()`` requests a final verdict
   at the turn or step limit. The model must have replied at least once, and the
   task must have neither succeeded nor received a verdict. A successful verdict
   sets the stop reason to ``success``. RPent skips this check if a protocol error
   ends the episode.

Tool Calls and Context Compaction
---------------------------------

Both paths use these defaults.

- Each reply can contain one tool call. After a validation error, the model can
  correct the call once. A valid call resets the retry count.
- The context window holds 65,536 tokens. RPent compacts history when the
  estimated input exceeds 48,000 tokens.
- If the server rejects an oversized prompt, ``run_r1_session`` compacts
  history and retries generation once if the history changed. If your trainer
  calls the model directly, it handles this retry. Never repeat a tool call.

.. dropdown:: Which tool calls can I batch?

   For up to two independent ``segment`` or ``back_project`` queries per reply, use
   ``client.session(endpoint, task, max_parallel_read_calls=2)``. Each call needs a
   distinct ID. If any call fails validation, RPent skips the whole batch. Send
   actions separately.

.. dropdown:: How do I specify the camera and step for an image?

   Use the camera and step of the source image for pixel and box queries.
   A ``mask_id`` from an earlier reply already identifies both, so you can omit
   them when calling ``back_project`` with a mask.

.. dropdown:: How does RPent count tokens and decide what to keep?

   ``chat_payload()`` estimates the input size using Qwen3.5 image patches. If the
   trainer has measured the next prompt, pass the token count including tool
   definitions and new observations to ``chat_payload(current_tokens=n)``.

   RPent keeps the initial observation, the two latest messages with images, and
   the two latest reasoning blocks. It removes older images and reasoning first.
   If the prompt is still too long, RPent drops older messages, keeping at least
   six recent logical messages. Each tool call stays with its results.

.. dropdown:: How does my trainer retry an oversized request?

   Call ``episode.conversation.maybe_compact(force=True)``. Pass a measured token
   count as ``current_tokens=n`` if available. Otherwise RPent treats the window as
   full. On ``True``, rebuild the request and retry. On ``False``, stop generation.

.. _r1-image-options:

Set the Image Size and Group Seed
---------------------------------

Pass these options to ``client.session(endpoint, task)`` when opening a session.

- RoboLab limits the longer edge to 640 pixels by default. Use ``image_size=512``
  to lower the limit to 512 pixels or ``native_image_size=True`` to keep the
  camera resolution.
- If the :doc:`service <../guides/r1>` simulates depth errors, pass the same
  group seed (for example, ``sim2real_group_seed=7``) to reproduce the camera
  offsets across samples of the same task and initial state.

Choose Vision Tools for an Environment Adapter
----------------------------------------------

When adding an environment, use :doc:`../toolkits/rgbd` for standard segmentation
and depth queries. When the model queries an earlier image region by ``mask_id``,
use ``components/tools/r1``.
These tools keep masks and the corresponding camera frames in the session.

.. dropdown:: How does SAM3 choose a mask?

   A single query tests only the top candidate. If its mask is empty, the query
   returns no match. When SAM3 batches two to eight text prompts for one frame,
   it picks the best nonempty mask per prompt. Batching does not raise the limit
   on tool calls per reply.

Run the Offline Tests
---------------------

Install ``.[r1,planner]`` and pytest. From the RPent checkout, run the
following command to test tool calls, context compaction, and stopping
conditions for both paths. The tests simulate the model and environment.

.. code-block:: bash

   python -m pytest -q tests/unit_tests/rpent/r1 tests/unit_tests/components/tools/r1
