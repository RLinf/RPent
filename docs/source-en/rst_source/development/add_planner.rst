Add a Planner
=============

Planners call models, execute robot tools, and return task results. To add a
CLI-registered backend, subclass ``Planner`` for a custom API or SDK, or
subclass ``AcpPlanner`` for a CLI that supports ACP (Agent Client Protocol) to
reuse session execution and interaction; both paths use the RPent toolkit and
require registration and verification after implementation. For programmatic or
online RL loops against an OpenAI-compatible endpoint, you can also use the
built-in ``RolloutPlanner`` directly without CLI registration.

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

For stateless context strategies, ``build_context_planner(..., codex_transport=...)``
and ``build_planner(..., codex_transport=...)`` accept
``Literal["text", "items"] | None = None`` to select the Codex transport:
``None`` or ``"text"`` builds ``CodexTextBackend`` (single-turn flattened
input), and ``"items"`` builds ``CodexItemsBackend`` (structured history
injected via ``request_to_responses_payload`` and ``thread/inject_items``).
Passing a non-``None`` ``codex_transport`` is rejected for non-``"codex"``
planners or the ``"default"`` context strategy. ``CodexItemsBackend`` requires
``Request.items`` to end with a ``"user"`` item and raises
``InvalidRequestError`` otherwise.

.. _rollout-planner:

Rollout Planner
---------------

``RolloutPlanner`` (``rpent/planner/rollout/``) runs a streaming multi-turn
rollout loop directly against any OpenAI-compatible ``AsyncOpenAI`` client
(such as vLLM, SGLang, OpenAI, or an RL trainer's ``SessionServer``) without
depending on ``pydantic-ai``. It exists for
programmatic rollouts and online RL evaluation where keeping prompt prefixes
KV-cache friendly, validating a complete batch of tool calls before mutating
the simulator, and separating scene-corrupting infrastructure failures from
transient external service errors matter.

The following illustrative sketch wraps ``asolve`` inside a coroutine (use
``solve`` for synchronous callers); the outer harness owns opening each
:class:`~rpent.tools.toolkit.Toolkit` and closing its shared ``SceneCache``
(for example, via ``try/finally: cache.close()``) across episodes:

.. code-block:: python

   from openai import AsyncOpenAI
   from rpent.components.env.scene import SceneCache
   from rpent.planner.context import DEFAULT_PREFIX_COMPACTION
   from rpent.planner.rollout import RolloutPlanner

   planner = RolloutPlanner(
       client=AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY"),
       model="my-model",
       max_tokens=4096,
       context_strategy=DEFAULT_PREFIX_COMPACTION,
       context_window=64000,
       max_parallel_read_calls=4,
   )

   async def run_episode(
       toolkit,
       system_prompt: str,
       user_message: str,
       cache: SceneCache,
   ):
       return await planner.asolve(
           system_prompt=system_prompt,
           user_message=user_message,
           toolkit=toolkit,
           max_turns=32,
           scene_cache=cache,
       )

- **Context strategy and overflow retry**: ``RolloutPlanner(context_strategy=..., context_window=...)``
  accepts a ``BaseContextStrategy[MessageContext]`` instance, a
  ``PrefixCompactionConfig`` (such as ``DEFAULT_PREFIX_COMPACTION``), or
  ``None``. Passing a ``PrefixCompactionConfig`` wraps it in
  ``PrefixCompactionStrategy``, and ``PrefixCompactionStrategy`` subclasses are
  preserved as passed. ``RolloutPlanner`` keeps the adapted baseline
  ``system_prompt`` separate from per-turn rendered ``Request.system``. Each
  turn passes ``MessageContext(request, turn=..., tools=..., budget=..., current_tokens=..., force_compact=False, count_text=..., count_image_tokens=...)``
  to ``build_request``. ``PrefixCompactionStrategy`` prunes older images and
  reasoning before sliding turns while preserving tool-call and retry pairing;
  on an HTTP 400 context-overflow error, the loop calls ``build_request`` with
  ``force_compact=True`` for one forced compaction pass, requires strict net
  token reduction, and retries without double-compacting. For comparison,
  ``ApiAgentLoop`` continues using its native
  ``pydantic_ai_harness.TieredCompaction``.
- **Validation and guards**: Every turn validates the entire tool-call batch
  through ``validate_tool_calls_batch`` (matching each tool's strict
  ``args_schema`` contract and an optional ``ToolGuard`` via
  ``tool_guard_factory`` from ``rpent.planner.rollout``) before any call reaches
  the simulator. Unlike CLI planners where ``max_turns`` counts individual tool
  calls, ``RolloutPlanner`` counts model responses (and still honors
  ``Toolkit.set_tool_budget()`` when set).
- **Failure boundaries and Toolkit hooks**: Standard ``Toolkit`` subclasses
  work directly. Mark pure read-only tools with
  ``@tool(readonly=True, parallel_batchable=True)`` to expose them in
  ``Toolkit.parallel_readonly_tools`` for atomic batching. Subclasses can also
  override ``initial_observation()``, ``execute_readonly_batch()`` (using
  ``readonly_batch_operation()``), ``episode_status()``, and
  ``argument_hints``. Simulator or uncertain execution failures set
  ``result.stop_info["discard_scene"] = True`` and discard ``scene_cache``;
  external ``service_errors`` from ``episode_status()`` and transport
  ``RolloutModelError`` exceptions set ``discard_scene = False`` so healthy
  cached scenes stay reusable.
- **Optional checkpoint framing**: Standard endpoints work with defaults
  (``preserve_finish_reason=False``, empty ``tool_image_envelope``). Pass
  ``preserve_finish_reason=True`` for SGLang-style servers or
  ``tool_image_envelope=TAGGED_TOOL_IMAGE_ENVELOPE`` (imported from
  ``rpent.planner.rollout``) when matching checkpoints trained with
  ``<tool_response>`` tags around image replies.
