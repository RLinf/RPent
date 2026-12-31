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

Most users pick a built-in ``api``, ``claude_code``, ``codex``, ``codex_lento``, ``gemini_cli``, or ``opencode`` planner — see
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

Dedicated Planner Context & Compaction
--------------------------------------

Interactive planners (``api``, ``claude_code``, ``codex``, ``gemini_cli``,
``opencode``) manage conversation history inside their own SDK or CLI loop.
Specialized execution modes are implemented directly as standalone ``Planner``
subclasses rather than through a shared cross-planner context layer:

- ``rpent/planner/codex_lento/`` (``--planner codex_lento``):
  ``CodexLentoPlanner`` owns single-cell reconstructed-history execution for
  Codex (implicitly selecting ``code`` policy mode). Each turn,
  ``HistoryStore`` and ``render_codex_turn_input`` render structured cell
  records and the latest observation images directly into Codex SDK turn input
  (see :ref:`code-as-policy-stateless`).
- ``rpent/planner/rollout/`` (:ref:`rollout-planner`): ``RolloutPlanner`` runs
  multi-turn programmatic and RL rollouts directly over OpenAI Chat Completions
  streaming (``AsyncOpenAI``, without depending on ``pydantic_ai``). Prefix
  compaction is self-contained in ``rpent/planner/rollout/compaction.py`` and
  re-exported from ``rpent.planner.rollout`` (``PrefixCompactionConfig``,
  ``PrefixCompactionStrategy``, ``DEFAULT_PREFIX_COMPACTION``,
  ``RolloutCompaction``, ``RolloutRequest``, ``RolloutItem``).

.. dropdown:: RolloutCompaction protocol and prefix compaction details

   Custom rollout compaction policies implement the ``RolloutCompaction``
   protocol from ``rpent.planner.rollout``:

   .. code-block:: python

      class RolloutCompaction(Protocol):
          name: str

          def compact_request(
              self,
              request: RolloutRequest,
              *,
              budget: int | None = None,
              current_tokens: int | None = None,
              force: bool = False,
          ) -> RolloutRequest | None: ...

   ``compact_request`` accepts optional server-measured ``current_tokens``; when
   retrying after an HTTP 400 context-overflow error, ``RolloutPlanner`` passes
   ``force=True`` to bypass normal threshold checks and force a compaction pass.
   It returns a compacted ``RolloutRequest`` when trimming occurs, or ``None``
   when no compaction is needed. ``PrefixCompactionStrategy`` replaces older
   images with deterministic ``placeholder_image_url`` markers and trims older
   reasoning traces before sliding turns so prompt prefixes stay KV-cache
   friendly while preserving tool-call and retry pairing.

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
assembly entrypoints (such as ``rpent.robots.base.get_toolkit`` after attaching
configured external MCP servers) call ``freeze()`` to lock the tool manifest
before rendering prompts or wrapping in ``CodePolicyTools``; robot
``get_toolkit()`` implementations should return an unfrozen toolkit so external
MCP servers can still be mounted:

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
``capture_initial_state()`` to record step 0. Providers borrow injected RPC
clients; runtime entrypoints close ``init_runtime`` clients via
``close_runtime_clients`` before stopping owned daemons.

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

``cancel_active_and_wait()`` pauses new calls, signals queued and active calls,
and waits for their cleanup. Long-running handlers check ``raise_if_cancelled()``
at safe boundaries. After the planner drains its old requests,
``resume_calls()`` accepts new calls. ``close()`` idempotently stops accepting calls, drains in-flight operations,
and closes mounted providers in reverse mount order; subclasses call
``super().close()`` before saving recordings or releasing subclass-owned
resources.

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
