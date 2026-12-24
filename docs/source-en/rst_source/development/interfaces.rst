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

Read tool declarations from ``toolkit.list_tools()`` (or
``toolkit.list_specs()`` / ``toolkit.to_openai_tools()``) and check
``toolkit.planner_builtin_tools`` before adding adapter-owned tools. Dispatch
calls with ``toolkit.execute_tool(name, input_dict)`` (or
``toolkit.execute_readonly_batch(calls)`` for readonly batches), pass results
back to the model, and return ``PlannerResult`` after ``finish`` or when the
tool-call budget runs out.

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
- ``BaseCompactionStrategy`` (reserved contract interface with no in-repo
  implementation): compacts an existing multi-turn ``Request`` via
  ``compact_request`` when approaching a ``TokenBudget``, suited to multi-turn
  tool-call loops with reasoning traces. ``compact_request`` accepts optional
  server-measured ``current_tokens``; when retrying after a backend
  context-overflow error, pass ``force=True`` to bypass threshold checks and
  force a compaction pass. ``compact_request`` returns a compacted ``Request``
  when it trims the input, or ``None`` when no compaction is needed.

Before sending a request, call ``validate_request`` to verify tool pairing and
``max_input_tokens``, then translate it with ``request_to_pydantic_ai``,
``request_to_openai_messages`` (reserved adapter contract with no in-repo
caller), or ``CodexTextBackend``.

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

Tools cross process and planner boundaries: a planner or remote agent needs
tool schemas and argument validation without importing robot dependencies or
starting a simulator. RPent splits the tool layer into a stateless
``ToolSpec``, a bound callable ``Tool``, and a ``Toolkit`` scheduler that
validates, dispatches, and records calls.

``ToolSpec``, ``Tool``, and ``ToolResult``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Declare functions or methods with ``@tool``. ``rpent/tools/`` builds the JSON
Schema and descriptions directly from type annotations, Pydantic ``Field``
constraints, and Google-style docstrings, with no planner SDK dependency. Each
``Tool`` exposes its handler-free contract through ``Tool.spec`` (a frozen
``ToolSpec``):

- **Validation**: ``ToolSpec.validate(arguments, relation_validator=...)``
  checks strict Pydantic types (when ``args_schema`` is attached), Draft
  2020-12 JSON Schema rules, finite numbers, and optional cross-field
  relations, raising ``ToolValidationError`` on failure.
- **Wire and model export**: ``ToolSpec.to_wire()`` and ``ToolSpec.from_wire()``
  convert specs to and from JSON-compatible dicts for cross-process transfer;
  ``ToolSpec.to_openai_schema()`` emits OpenAI function-calling format;
  ``ToolSpec.bind(handler)`` attaches an execution handler to produce a
  ``Tool``.
- **Schema and transform overrides**: ``Tool.with_description()``,
  ``Tool.with_schema()``, ``Tool.with_handler()``, and ``Tool.wrap()`` return
  updated copies without mutating the original tool. When ``with_schema()``
  changes top-level property names without supplying a new ``args_schema``, it
  clears the old Pydantic model so Draft 2020-12 validates the new schema
  directly. ``Tool.wrap()`` also attaches ``transform_args`` and
  ``transform_result`` transforms.
- **Scheduling and capture flags**: ``@tool(readonly=True)`` allows concurrent
  execution with other readonly tools and skips ``get_env_state`` capture by
  default. Set ``capture_observation`` to override that capture independently
  (``None`` defaults to ``not readonly``), and ``uncertain_on_error`` to mark
  handlers that may have mutated external state before failing.

Handlers return ``ToolResult(data=..., images=..., model_text=...)``: ``data``
holds the structured JSON payload (including ``error`` or ``_finish`` when
needed), ``images`` holds PNG bytes, and optional ``model_text`` overrides JSON
rendering in ``ToolResult.to_text()`` when model feedback should be shorter
than the logged payload.

Registration, Hooks, and Execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass ``Toolkit`` in ``robots/<robot>/toolkit.py`` and register tools with
``add_tool`` or ``add_tools``:

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...

Pass ``memory`` explicitly to ``super().__init__()`` (a ``MemoryManager`` or
``None``). ``dashboard_events`` defaults to ``NullDashboardEventSink()``,
``state`` defaults to ``None``, and ``include_common_tools=True`` registers
``finish`` plus memory file tools when ``memory`` is set. Pass
``include_common_tools=False`` to skip those common tools. Set
``planner_builtin_tools = False`` on a subclass to disable adapter-owned
planner tools such as ``read_image``.

Planners read registered declarations through ``list_tools()``,
``list_specs()``, or ``to_openai_tools()``. Subclasses can customize
validation, batching, post-processing, and episode boundaries through the hooks
below:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Hook / method
     - Responsibility
   * - ``validate_call`` / ``validate_tool_relations``
     - Validate raw arguments through ``Tool.validate_arguments()`` and enforce cross-field invariants that JSON Schema cannot express.
   * - ``format_validation_error``
     - Turn a ``ToolValidationError`` into a model-facing ``ToolResult`` (for example, adding a concise retry hint via ``model_text``).
   * - ``after_tool_result``
     - Post-process each single or batched ``ToolResult`` (with elapsed execution time) before checking that it is JSON-serializable.
   * - ``execute_readonly_batch`` / ``_dispatch_readonly_batch``
     - Run a batch of ``readonly=True`` calls concurrently in one readonly scheduling turn, returning results in input order with per-item error isolation; override ``_dispatch_readonly_batch`` to coalesce shared backend RPCs.
   * - ``initial_observation`` / ``completion_result`` / ``finalize_episode``
     - Optional episode lifecycle hooks for rollout runners (each returns ``None`` by default).

See :doc:`add_primitive` for tool examples, ``refresh_observation()``, and
``EnvState.save``.

Tools without ``readonly=True`` run exclusively in admission order, and waiting
exclusive calls take priority over new readonly calls. Exclusive execution
covers ``get_env_state`` capture (when observation capture is enabled) and
Dashboard event publishing when ``state`` is set. A readonly handler that
updates shared caches must synchronize those updates itself. ``EnvState.save``
writes artifacts one at a time.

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

Details are in the env_server / vla_server sections of :doc:`add_robot`.

WAM workers use ``BaseWAMClient`` and ``BaseWAMFacade`` with ``--am-endpoint``.
See :doc:`add_action_model` for model adapters, control matching and lifecycle.
