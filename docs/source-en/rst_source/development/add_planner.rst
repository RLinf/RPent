Add a Planner
=============

Planners call models, execute robot tools, and return task results. To add a
backend, subclass ``Planner`` for a custom API or SDK, or subclass ``AcpPlanner``
for a CLI that supports ACP (Agent Client Protocol) to reuse session execution
and interaction. Both paths use the RPent toolkit and require registration and
verification after implementation.

Custom Planners
----------------

Subclass ``Planner`` and implement ``solve`` for your model API or SDK.

The following interface sketch omits model requests and the tool loop; it is not a runnable implementation. See ``rpent/planner/api_loop.py`` for a complete backend.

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
           # Call the model with system_prompt, user_message, and tools.
           # Execute each tool call through this interface:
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

Any planner must:

1. Accept the rendered ``system_prompt`` and ``user_message``.
2. Read each tool's ``name``, ``description``, and ``input_schema`` from
   ``toolkit.list_tools()`` and execute
   tools with ``toolkit.execute_tool(name, arguments)``.
3. Convert ``ToolResult.to_text()`` and PNG bytes in ``ToolResult.images`` to the
   format expected by the model SDK.
4. Detect ``ToolResult.data.get("_finish")`` and stop according to
   ``max_turns`` and any other limits.
5. Return the finish state, messages, usage statistics, and any error in
   ``PlannerResult``.

A planner calls ``finish`` to request the end of a run. Record why
it stopped in ``stop_reason`` and let the environment judge success.

Exploration (``--explore``) reuses the same environment. If an action might
still be running, the next session could repeat it or act on an outdated
observation. After a cancellation or error, exploration can start another
session only if your planner confirms all four conditions in ``stop_info``
by setting each to ``True``.

- You know the outcome of every action (``execution_certain``).
- All tool results have been delivered (``result_delivery_complete``).
- The previous session has finished cleanup (``cleanup_complete``).
- The planner permits a new session (``allow_new_session``).

Because the RPent tool schemas and prompt-rendering path stay the same,
adding a planner does not require changes to tools or environment
servers. See :doc:`architecture` for the interface, and
:doc:`add_primitive` if you want to expose new tools to
your custom planner.

Run an Online R1 Episode
------------------------

Use R1 when an environment session supplies the tools and the initial
observation. Call ``run_r1_session`` for a Pydantic AI agent with a
session-specific OpenAI Chat Completions endpoint. The caller owns
the environment and HTTP client. If a trainer already drives generation,
pass each reply to ``Episode.step`` and call ``Episode.finish`` before
closing. Both paths use ``EpisodeConversation`` for tool validation and
context pruning. These rules apply only to R1 sessions.

The opening contains the prompts, initial observation, environment name,
tool definitions and optional camera names. Pass the PNGs in camera order.
The ``execute_batch`` callback receives ``(name, arguments)`` pairs in model
order. Return one ``(receipt, images)`` pair per call in the same order.
Each receipt includes ``text`` and a boolean ``done``. Only terminal receipts
can include a finite numeric ``reward``.

.. code-block:: python

   from rpent.r1.agent import run_r1_session
   from rpent.r1.conversation import EpisodeConversation

   # opening = dict(system_prompt=..., user_message=..., initial_observation=...,
   #                environment=..., tools=..., image_cameras=...)
   # await execute_batch([("view_env", {})]) -> [({"text": "...", "done": False}, [png])]
   async def run_episode(opening, images, execute_batch, base_url, client):
       history = EpisodeConversation.from_session(opening, images)
       return await run_r1_session(
           history=history,
           execute_batch=execute_batch,
           base_url=base_url,
           http_client=client,
           max_turns=32,
           max_tokens=8192,
           timeout_s=120,
       )

While the session is open, call
``result = await run_episode(opening, images, execute_batch, base_url, client)``.

By default the planner calls one tool per reply. To batch independent
``segment`` and ``back_project`` calls, set ``max_parallel_read_calls`` above
one when opening the session. A truncated or filtered reply stops the
episode before any tool runs. An invalid call skips the entire batch.
The planner can correct it once. Each valid turn resets that allowance.

A text reply without a tool call ends the episode with
``planner_completed``. Only the environment can report success.

When the environment ends the episode, return ``done=True``. Set ``success``
to indicate whether the task succeeded and ``truncated`` to indicate whether
the environment reached its step limit. Both fields must be booleans.
Read the receipt from ``result.finish_result`` and the stopping condition
from ``result.stop_reason``.

If ``opening`` sets ``finalize_on_exit``, check the outcome at the turn or
step limit. If the task has neither succeeded nor received a verdict, call
``EpisodeClient.finalize_episode`` once before closing the session.
Skip verification after a protocol error.

In this example, ``max_tokens=8192`` limits each reply to 8,192 tokens.
By default, R1 starts pruning above 48,000 estimated input tokens in a
65,536-token window. It keeps the opening, the two most recent messages
with images and the two most recent reasoning blocks. If more space is
needed, it keeps at least six recent messages without separating tool calls
from their results.

ACP CLI Adapters
----------------

If the CLI supports ACP, you can reuse ``AcpPlanner`` from
``rpent/planner/utils/acp.py``. Subclass it, set its ``backend`` and display
``label``, and implement ``_create_session`` to prepare the command, environment,
and tool policy and return an ``AcpSession``.

This interface sketch assumes the CLI supports HTTP MCP and ACP model and
reasoning-effort selectors. Replace the placeholder command ``my-cli`` and add
the CLI-specific tool permissions and turn-limit settings before using it.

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
           # Configure the CLI through root or env to allow only the RPent
           # tools in tool_names and disable native model-turn limits.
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

See ``rpent/planner/gemini_cli.py`` for a complete example using ACP for sessions
and HTTP MCP for RPent tools.

``AcpPlanner`` handles sessions, event recording, connection probes, queued input,
cancellation, and cleanup. Each adapter configures the following for its CLI:

- MCP registration: pass the address to ``AcpSession(mcp_url=...)``. The shared
  driver registers the HTTP MCP server through ACP.
- Tool permissions: use the CLI's configuration to allow only registered RPent tools.
- Model selection: pass a model ID to ``AcpSession`` only when using the CLI's
  ACP model selector.
- Authentication: reuse the CLI's authentication configuration.
- Reasoning effort: pass ``reasoning_effort`` to ``AcpSession`` for an ACP
  ``thought_level`` selector, or configure the CLI directly.

The shared driver enforces ``max_turns`` as a task-wide RPent tool-call budget.

Wire and Validate the Planner
-----------------------------

Once implemented, register the backend so RPent can construct it and check its
connection. Dashboard uses the planner selected on the command line, so it needs
no separate integration. Registration depends on the base class:

- Custom ``Planner``: add a construction branch in ``build_planner`` in
  ``rpent/planner/base.py``. For an online backend, register it in ``CHECK_PLANNERS``
  in ``rpent/planner/check.py`` with a diagnostic timeout and connection probe;
  the CLI derives its online planner choices from that list. If the CLI/SDK owns
  its provider configuration, also add it to ``EXTERNALLY_CONFIGURED_PLANNERS``.
- ``AcpPlanner`` adapter: add its name to ``ACP_PLANNERS`` in
  ``rpent/planner/check.py``, set its diagnostic timeout, and select its class in
  ``build_planner`` and ``_check_acp``. ``ACP_PLANNERS`` supplies online planner
  registration and external configuration handling.

After registration, use the test patterns in ``tests/unit_tests/rpent/planner/``
to verify tool dispatch, text and image results, actual ``finish`` calls, tool-call
budgets, errors, queued input, cancellation, and process cleanup offline. Once
those tests pass, validate real model connectivity separately.
