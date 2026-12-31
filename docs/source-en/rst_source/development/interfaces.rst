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
   def open_session(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ) -> RobotSession: ...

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
   * - ``open_runtime``
     - Preferred context-managed runtime entry point returning a
       :class:`~rpent.robots.runtime.RobotRuntime`, composed from
       :class:`~rpent.robots.runtime.ServiceSpec` entries and
       :class:`~rpent.robots.runtime.Owned` resource wrappers via
       :func:`~rpent.robots.runtime.start_services`.
   * - ``init_runtime``
     - Compatibility hook returning ``(daemons, runtime_kwargs)`` for robots
       that do not define ``open_runtime``. The runner calls
       :func:`~rpent.robots.runtime.open_robot_runtime`, which prefers
       ``open_runtime`` and otherwise wraps ``init_runtime`` via
       ``RobotRuntime.from_init_runtime``.
   * - ``open_episode``
     - Optional programmatic episode entry point yielding a standard
       ``Toolkit``, typically wired lazily via ``episode_provider(__package__)``
       and backed by ``SceneCache`` (``rpent/components/env/scene.py``) to reuse
       simulator scenes across sequential episodes.

Both ``open_runtime`` and ``init_runtime`` accept an optional component
selection (the normal CLI passes ``None``; the Dashboard passes explicit
shared and unique subsets derived from its spec) and report status to
``DashboardEventSink``.

Each robot's ``open_session`` usually passes ``runtime_kwargs`` into its
unfrozen robot toolkit subclass, creates ``session = RobotSession(toolkit, name=...)``,
registers any session-scoped teardown callbacks with
``session.on_close(name, fn)``, and returns ``session``; ``dashboard_events``
and ``config`` are supplied by the active runner. Standard robot runs construct
a :class:`~rpent.memory.MemoryManager` (rooted at
``config.prompt_vars["memory_dir"]``, falling back to
``get_memory_dir(robot_name)`` when unset) and pass it to the toolkit. Memory
access permissions are configured on the manager. Robots that need extra
session arguments may declare them as keyword-only parameters; LIBERO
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
SDK.

Pick the base class that matches how your planner manages history:

- ``BaseContextStrategy``: rebuilds a fresh ``Request`` from structured
  execution history each turn via ``build_request``, suited to stateless
  long-horizon runs (for example, ``ReconstructedHistoryStrategy``, which powers
  :ref:`code-as-policy-stateless`).
- ``BaseCompactionStrategy``: compacts an existing multi-turn ``Request`` via
  ``compact_request`` when approaching a ``TokenBudget``, suited to multi-turn
  tool-call loops with reasoning traces (for example,
  ``PrefixCompactionStrategy`` in ``rpent/planner/context/prefix_compaction.py``, used
  by :ref:`rollout-planner`). ``compact_request`` accepts optional
  server-measured ``current_tokens``; when retrying after a backend
  context-overflow error, pass ``force=True`` to bypass threshold checks and
  force a compaction pass. ``compact_request`` returns a new ``Request``
  when it trims the input, or ``None`` when no compaction is needed.

Before sending a request, call ``validate_request`` to verify tool pairing and
``max_input_tokens``, then translate it with ``request_to_pydantic_ai``,
``request_to_openai_messages`` (used by :ref:`rollout-planner`), or
``CodexTextBackend``.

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
        - ``call_id`` values must be unique within an ``Item``. When setting ``ToolCallPart.raw_arguments`` for verbatim replay, callers are responsible for keeping it valid JSON that matches ``arguments``.
      * - ``tool``
        - ``ToolResultPart``, ``TextPart``, ``ImagePart``
        - Must include at least one ``ToolResultPart``; every ``ToolResultPart`` must match a pending ``ToolCallPart`` (both ``call_id`` and ``name``) from the preceding ``assistant`` ``Item``.

   All pending ``ToolCallPart`` IDs must be answered before the next ``user``
   or ``assistant`` ``Item``, and ``Request.items`` must end on ``user`` or
   ``tool``. ``validate_request`` raises ``InvalidRequestError`` on structural
   or pairing violations and ``InputTokenBudgetExceeded`` when
   ``estimate_request_tokens`` exceeds ``max_input_tokens``.

   ``request_to_pydantic_ai`` coalesces consecutive ``tool`` items into one
   ``ModelRequest``. ``request_to_openai_messages`` emits all ``role="tool"``
   messages for consecutive ``tool`` items before any trailing ``role="user"``
   image or text message, and serializes ``ThinkingPart`` into
   ``reasoning_content`` for DeepSeek- and vLLM-style endpoints.
   ``CodexTextBackend`` flattens text, thinking, tool calls, tool results, and
   images into its turn input.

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

Compose toolkits with ``ToolProvider`` via ``Toolkit.mount()`` or subclass
``Toolkit`` in ``robots/<robot>/toolkit.py`` and register tools with
``add_tool``, ``add_tools``, ``replace_tool``, or ``remove_tool``. Top-level
assembly entrypoints (such as :func:`~rpent.robots.base.open_robot_session`
after attaching configured external MCP servers) call ``freeze()`` to lock the
tool manifest before rendering prompts or wrapping in ``CodePolicyTools``;
robot ``open_session()`` implementations should wrap an unfrozen toolkit in
``RobotSession`` and return that ``session`` so external MCP servers can still
be mounted:

.. code-block:: python

   def mount(self, provider: ToolProvider, *, prefix: str | None = None, sep: str = "_", include=None, exclude=None, replace: bool = False) -> tuple[str, ...]: ...
   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...
   def replace_tool(self, old_name: str, new_tool: Tool) -> None: ...
   def freeze(self) -> tuple[Tool, ...]: ...

Pass ``memory`` explicitly to ``super().__init__()`` (a ``MemoryManager`` or
``None``). ``dashboard_events``, ``state``, ``image_delivery``
(``"all"``, ``"primary_only"``, ``"tool_only"``, or ``"none"``), and
``hooks`` (an ``EpisodeHooks`` object such as
``ObservationToolProvider``) are optional, and ``include_common_tools=False``
skips registering ``finish`` and memory file tools. Composed robots mount
their providers explicitly (for example ``ObservationToolProvider``,
``MotionToolProvider``, ``PerceptionToolProvider``, and any robot-specific
action-model provider, as in ``robots/metaworld/adapter.py``) and call
``capture_initial_state()`` to record step 0.

Ownership is split into three scopes:

- :class:`~rpent.robots.runtime.RobotRuntime` owns runtime-level services,
  :class:`~rpent.robots.runtime.Owned` handles, RPC transports, and daemons,
  tearing them down in LIFO order on ``RobotRuntime.close()`` (the
  ``init_runtime`` fallback closes clients via ``close_runtime_clients``
  through ``RobotRuntime.from_init_runtime`` before stopping owned daemons).
- :class:`~rpent.robots.session.RobotSession` owns session-level teardown. On
  ``session.close()``, it always calls ``toolkit.stop_calls()`` first and then
  runs callbacks registered with ``session.on_close(name, fn)`` in LIFO order,
  collecting failures in ``session.errors``.
- ``Toolkit`` itself carries zero resource lifecycle (scheduling, cancellation,
  and observation hooks only, with no ``close()`` or context-manager methods).
  Providers borrow injected RPC clients and register any session-scoped
  cleanup through ``session.on_close(...)``.

:func:`~rpent.robots.base.open_robot_session` validates that
``open_session(...)`` returns a ``RobotSession``, attaches configured external
MCP servers, and calls ``session.toolkit.freeze()``. If ``add_mcp_servers()``
or ``freeze()`` raises *after* ``open_session()`` returns,
``open_robot_session()`` rolls back via ``session.__exit__()``. If
``open_session()`` itself raises partway through constructing session-scoped
resources before returning ``RobotSession``, ``open_session()`` is responsible
for cleaning up its own partial resources (for example, via
``try / except BaseException``).

Scheduling and observation capture follow three orthogonal fields on
``ToolSpec``: ``readonly`` (whether the tool leaves external state unchanged),
``lock_group`` + ``exclusive`` (per-group lock domain such as ``"robot"``,
``"workspace"``, or ``None`` for unlocked digital/MCP parallelism;
``exclusive=True`` requires a non-``None`` ``lock_group``), and
``observation_mode`` (``"none"``, ``"auto"``, or ``"full"``; modes other than
``"none"`` require ``exclusive=True`` and ``lock_group="robot"``). Within a
lock group, waiting exclusive calls take priority over new shared readers,
covering post-action ``get_env_state`` capture and Dashboard event publishing
when ``state`` is set. By default, failed non-readonly calls mark
``execution_uncertain=True`` only in ``lock_group="robot"`` (workspace and
unlocked digital/MCP errors do not invalidate robot episode state unless
``uncertain_on_error=True``). A readonly handler that updates shared caches
must synchronize those updates itself. ``EnvState.save`` writes artifacts one
at a time. See :doc:`add_primitive` for examples and ``refresh_observation()``.

Mark pure read-only tools with ``parallel_batchable=True`` to include them in
``Toolkit.parallel_readonly_tools``. ``execute_readonly_batch()`` preserves
positional call order while batching adjacent calls that share a ``lock_group``
under one shared lease, and subclasses that override it can acquire a group
lease with ``readonly_batch_operation()``. Programmatic rollout toolkits can
also override ``initial_observation()``, ``episode_status()``, and
``argument_hints``.

``cancel_active_and_wait()`` pauses new calls, signals queued and active calls
(invoking ``_cancel_and_wait`` hooks), and waits for their cleanup.
``stop_calls()`` permanently halts new calls, runs ``_on_calls_cancelled``
hooks, and drains active calls without closing external resources.
Long-running handlers check ``raise_if_cancelled()`` at safe boundaries. After
the planner drains its old requests, ``resume_calls()`` accepts new calls.
Session-scoped artifact saving and teardown callbacks run on
``RobotSession.close()``: ``toolkit.stop_calls()`` executes first, then
``on_close`` callbacks run in LIFO order.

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
