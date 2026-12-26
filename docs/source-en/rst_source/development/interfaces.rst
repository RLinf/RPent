Core Interfaces
===============

When you wire a new robot or primitive into RPent, you implement the interfaces below.
Walkthroughs: :doc:`add_robot`, :doc:`add_primitive`. Repo layout: :doc:`architecture`.

Robot Entry
-----------

After you add ``robots/<robot>/``, the package ``__init__.py`` re-exports two
functions implemented in ``robot_spec.py`` for ``main.py`` to call:

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...
   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ): ...

``get_robot_spec`` returns a ``RobotSpec``. You supply:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field / hook
     - What you provide
   * - ``name``
     - Robot name for ``--robot``.
   * - ``prompts``
     - A ``PromptBundle`` with ``system`` and ``user`` prompt factories (see
       ``robots/<robot>/prompt_bundle.py``).
   * - ``dashboard``
     - Optional Dashboard description. ``None`` disables Dashboard control for
       the robot. Otherwise, the spec defines its task command and
       fields, runtime components, and frame channels.
   * - ``add_cli_args``
     - Register this robot's CLI flags (e.g. ``--suite``, ``--env-endpoint``).
   * - ``parse_config``
     - Validate args and return ``RunConfig``; set at least ``recipe_tag``,
       ``output_dir``, and ``prompt_vars`` for prompt templating.
   * - ``init_runtime``
     - Start or attach to all runtime components, or to the component names in
       the optional selection, and build ``runtime_kwargs`` for them. The
       normal CLI passes ``None``; the Dashboard passes explicit shared and
       unique subsets derived from its spec. A ``DashboardEventSink``
       reports status.
   * - ``open_episode``
     - Optional programmatic episode entry point yielding a standard
       ``Toolkit``, typically wired lazily via ``episode_provider(__package__)``
       and backed by ``SceneCache`` (``rpent/components/env/scene.py``) to reuse
       simulator scenes across sequential episodes.

``get_toolkit`` usually passes ``runtime_kwargs`` into your robot subclass;
``dashboard_events`` and ``config`` are supplied by the active runner. Standard
robot runs construct a :class:`~rpent.memory.MemoryManager` (rooted at
``config.prompt_vars["memory_dir"]``, falling back to
``get_memory_dir(robot_name)`` when unset) and pass it to the toolkit.
Memory access permissions are configured on the manager. Robots that need
extra toolkit arguments may declare them as keyword-only parameters; LIBERO
additionally uses ``mode``, ``attempts_per_session``, and ``state_output_dir``.

Reference: ``robots/libero/robot_spec.py``.

Planner
-------

Most users pick a built-in ``api``, ``claude_code``, ``codex``, ``gemini_cli``, or ``opencode`` planner — see
:doc:`../guides/configure_planner`. Only **custom planners** need
``rpent.planner.base.Planner``:

.. code-block:: python

   def solve(
       self,
       *,
       system_prompt: str,
       user_message: str,
       toolkit: Toolkit,
       max_turns: int,
       input_queue=None,
       dashboard_interaction=None,
   ) -> PlannerResult: ...

Contract: adapt the declarations from ``toolkit.list_tools()`` for the model; dispatch each call via
``toolkit.execute_tool(name, input_dict)``; feed results back to the model; return
``PlannerResult`` on the ``finish`` tool or when the task's tool-call budget is exhausted.

.. _planner-context:

Planner Context
---------------

Pydantic AI, OpenAI Chat Completions, and Codex each expect a different input
format. To avoid writing the same history construction or compaction logic once
per SDK, ``rpent/planner/context/`` defines a backend-neutral ``Request``
contract translated by per-backend adapters. With ``--context-strategy default``,
``load_strategy`` returns ``None`` and leaves history management to each planner
SDK (for example, ``ApiAgentLoop`` continues using its native
``pydantic_ai_harness.TieredCompaction``).

All pluggable context-construction and compaction strategies subclass the
generic ``BaseContextStrategy[CtxT]`` and implement
``build_request(ctx: CtxT) -> Request``. The ``context_type`` class attribute
declares the input context class and is auto-inferred from the generic
parameter:

- ``BaseContextStrategy[TurnContext]``: event-sourced strategies that rebuild a
  fresh ``Request`` from structured execution history (for example,
  ``ReconstructedHistoryStrategy`` used by ``StatelessPlanner``, which powers
  :ref:`code-as-policy-stateless`). Callers pass a 10-field ``TurnContext``
  (``turn``, ``task_prompt``, ``system_prompt``, ``events``, ``observation``,
  ``limits``, ``budget``, ``extra_instruction``, ``output_dir``, and ``memo``),
  where ``limits: ExecutionLimits`` is required and ``budget`` is a
  ``TokenBudget(window: int)``. Recorded cells keep structured reasoning in
  ``CellRecord.thinking_parts`` inside ``HistoryStore`` for event-sourced
  multi-turn strategies.
- ``BaseContextStrategy[MessageContext]``: message-compaction strategies that
  compact an existing multi-turn ``Request`` (for example,
  ``PrefixCompactionStrategy`` in ``rpent/planner/context/prefix_compaction.py``,
  used by :ref:`rollout-planner` via
  ``RolloutPlanner(context_strategy=..., context_window=...)``). Callers pass
  ``MessageContext(request, turn=0, tools=(), budget=None, current_tokens=None, force_compact=False, count_text=None, count_image_tokens=None)``.
  Set ``current_tokens`` to a server-measured count when available, and set
  ``force_compact=True`` to bypass threshold checks when retrying after a
  backend context-overflow error.

``RolloutPlanner`` keeps the adapted baseline ``system_prompt`` separate from
per-turn rendered ``Request.system``, preserves ``PrefixCompactionStrategy``
subclasses, and requires strict net token reduction when ``force_compact=True``.

Before sending a request, call ``validate_request`` to verify tool pairing and
``max_input_tokens``, then translate it with ``request_to_pydantic_ai``,
``request_to_openai_messages`` (used by :ref:`rollout-planner`), or
``request_to_responses_payload`` (returning
``ResponsesPayload(base_instructions, injected_items, final_user_item)`` for
``CodexItemsBackend`` alongside ``CodexTextBackend``).

.. dropdown:: Request structure, pairing rules, and adapter details

   A ``Request(system, items)`` carries ordered ``Item`` entries, each with a
   role and a tuple of typed ``Part`` values:

   .. list-table::
      :header-rows: 1
      :widths: 16 38 46

      * - Role
        - Allowed ``Part`` types
        - Pairing and structural rules
      * - ``user``
        - ``TextPart``, ``ImagePart``
        - Carries user prompts and observation images.
      * - ``assistant``
        - ``TextPart``, ``ThinkingPart``, ``ToolCallPart``
        - ``call_id`` values must be unique within an ``Item``. ``ThinkingPart`` carries ``text``, ``signature``, ``id``, ``provider_name``, and ``provider_details`` (frozen as ``FrozenMapping`` for deep immutability and serialization). When setting ``ToolCallPart.raw_arguments`` for verbatim replay, callers are responsible for keeping it valid JSON that matches ``arguments``.
      * - ``tool``
        - ``ToolResultPart``, ``TextPart``, ``ImagePart``
        - Must include at least one ``ToolResultPart``; every ``ToolResultPart`` must match a pending ``ToolCallPart`` (both ``call_id`` and ``name``) from the preceding ``assistant`` ``Item``.

   All pending ``ToolCallPart`` IDs must be answered before the next ``user``
   or ``assistant`` ``Item``, and ``Request.items`` must end on ``user`` or
   ``tool``. ``validate_request`` raises ``InvalidRequestError`` on structural
   or pairing violations and ``InputTokenBudgetExceeded`` when
   ``estimate_request_tokens`` exceeds ``max_input_tokens``.

   ``request_to_pydantic_ai`` coalesces consecutive ``tool`` items into one
   ``ModelRequest`` and preserves ``ThinkingPart`` metadata (``id``,
   ``signature``, ``provider_name``, and ``provider_details``).

   ``request_to_openai_messages`` emits all ``role="tool"`` messages for
   consecutive ``tool`` items before any trailing ``role="user"`` image or text
   message, serializes ``ThinkingPart.text`` into ``reasoning_content`` for
   DeepSeek- and vLLM-style endpoints, and drops signature-only or
   ``provider_details``-only ``ThinkingPart`` entries.

   ``request_to_responses_payload`` returns
   ``ResponsesPayload(base_instructions, injected_items, final_user_item)`` for
   ``CodexItemsBackend``, splitting off a trailing ``"user"`` item as
   ``final_user_item``. For ``ThinkingPart`` entries, it fails closed on
   ``provider_name=None`` or non-OpenAI/Codex providers (dropping
   ``"encrypted_content"`` and native ``"rs_"`` IDs) and strips
   ``"encrypted_content"`` on duplicate ``"rs_"`` IDs. ``CodexItemsBackend``
   requires ``Request.items`` to end with a ``"user"`` item and raises
   ``InvalidRequestError`` otherwise. ``CodexTextBackend`` flattens text,
   reasoning, tool calls, tool results, and images into a single-turn input.

Toolkit
-------

RPent separates a tool's stateless contract (``ToolSpec``) from its bound
handler (``Tool``) and execution scheduler (``Toolkit``), so planners can
inspect and validate tool declarations without importing planner SDKs.

Declare functions or methods with ``@tool``. Type annotations, Pydantic
``Field`` constraints, and Google-style docstrings define the schema and
descriptions. Each ``Tool`` exposes its handler-free ``ToolSpec`` on
``Tool.spec`` (validated with ``validate()`` and bound to an implementation
with ``bind(handler)``). Use ``with_handler()`` or ``wrap()`` to bind a
replacement handler or adapt a tool's description, schema, or arguments without
mutating the original declaration. Handlers return
``ToolResult(data=..., images=...)``: ``data`` holds the JSON payload
(including ``error`` or ``_finish`` when needed) and ``images`` holds PNG
bytes.

Subclass ``Toolkit`` in ``robots/<robot>/toolkit.py`` and register tools with
``add_tool`` or ``add_tools``:

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...

Pass ``memory`` explicitly to ``super().__init__()`` (a ``MemoryManager`` or
``None``). ``dashboard_events`` and ``state`` are optional, and
``include_common_tools=False`` skips registering ``finish`` and memory file
tools.

Tools without ``readonly=True`` run exclusively in admission order, and waiting
exclusive calls take priority over new readonly calls. Exclusive execution
covers post-action ``get_env_state`` capture and Dashboard event publishing
when ``state`` is set. A readonly handler that updates shared caches must
synchronize those updates itself. ``EnvState.save`` writes artifacts one at a
time. See :doc:`add_primitive` for examples and ``refresh_observation()``.

Mark pure read-only tools with ``parallel_batchable=True`` to include them in
``Toolkit.parallel_readonly_tools``. ``execute_readonly_batch()`` runs batched
calls atomically under one shared lease, and subclasses that override it can
acquire that lease with ``readonly_batch_operation()``. Programmatic rollout
toolkits can also override ``initial_observation()``, ``episode_status()``,
and ``argument_hints``.

``cancel_active_and_wait()`` pauses new calls, signals queued and active calls,
and waits for their cleanup. Long-running handlers check ``raise_if_cancelled()``
at safe boundaries. After the planner drains its old requests,
``resume_calls()`` accepts new calls. ``close()`` permanently stops accepting
calls; subclasses call ``super().close()`` before saving recordings or
releasing resources.

Inter-process Communication
---------------------------

Relevant when attaching to existing servers or writing ``env_server`` / ``vla_server``.

Client endpoints — expose in ``add_cli_args`` and parse in the applicable
normal-CLI or Dashboard runtime hook:

.. code-block:: text

   [protocol://]host:port[/prefix]    # defaults to http when protocol is omitted

Common flags: ``--env-endpoint``, ``--am-endpoint`` (``http://`` and ``https://``
are supported). The default ``http`` uses ``msgpack`` over ``POST /call`` to
transfer NumPy arrays, and automatically falls back to JSON if the server only
supports JSON. Switch to ``socket`` when transferring arbitrary Python objects or
large history-stacked nested-NumPy observations via length-prefixed pickle
frames. Pickle is unsafe on untrusted input, so only point ``socket`` at
trusted endpoints.

Environment and VLA clients should normally subclass ``BaseEnvClient`` and
``BaseVLAClient``; their servers should subclass ``BaseEnvFacade`` and
``BaseVLAFacade`` and register extension routes through ``_register_rpc``. The
bases provide common routing and locking on top of ``RpcFacade``. Subclass
``RpcFacade`` directly only for a service type without a specialized base. Do
not implement ``healthz`` or ``shutdown`` in application subclasses.

Environments that expose native actions return a structured JSON spec
(bounds, controller name, and coordinate segments) from ``get_action_spec``
using ``box_action_spec``. Client-side toolkits render the ``execute_action``
description with ``direct_action_tool`` and optional ``segment_notes``, so
updating it does not require modifying or restarting the environment server.

Details are in the env_server / vla_server sections of :doc:`add_robot`.

WAM workers use ``BaseWAMClient`` and ``BaseWAMFacade`` with ``--am-endpoint``.
See :doc:`add_action_model` for model adapters, control matching and lifecycle.
