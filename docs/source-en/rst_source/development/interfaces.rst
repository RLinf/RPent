Core Interfaces
===============

Contract reference for the four extension points in RPent: robot entry points,
planners, toolkits, and RPC services. For step-by-step walkthroughs, see
:doc:`add_robot`, :doc:`add_primitive`, :doc:`add_action_model`, and
:doc:`add_planner`. For system architecture and package boundaries, see
:doc:`architecture`.

Robot Entry (``RobotSpec`` & ``get_toolkit``)
---------------------------------------------

Each package under ``robots/<robot>/`` lazily exports two factories from
``robot_spec.py``:

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...
   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ): ...

``RobotSpec`` fields and hooks:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Field / hook
     - Contract
   * - ``name``
     - Robot identifier exposed by ``--robot``.
   * - ``prompts``
     - ``PromptBundle`` providing ``system`` and ``user`` prompt factories (and optional ``code_system`` for Code as Policy).
   * - ``add_cli_args``
     - Register robot flags on the shared CLI parser (respecting ``use_dashboard``).
   * - ``parse_config``
     - Validate final arguments and return ``RunConfig`` (``recipe_tag``, ``output_dir``, ``prompt_vars``, ``task_desc``, optional ``mcp_servers`` and ``use_memory``).
   * - ``init_runtime``
     - Start or attach to all services (``components=None``) or a Dashboard subset (``shared`` / ``unique``), returning ``(owned_daemons, runtime_kwargs)``.
   * - ``resolve_dashboard``
     - Optional callback returning a ``DashboardSpec`` from parsed args; ``None`` disables Dashboard control.
   * - ``prepare_prompt_vars``
     - Optional hook merging runtime-derived keys into ``RunConfig.prompt_vars`` after ``init_runtime``.
   * - ``finalize_run``
     - Optional callback receiving ``RunFinalizationContext`` after cleanup to write benchmark result files.
   * - ``supports_no_am``
     - Set ``True`` when the robot can run control and observation tools without an action model (``--no-am``).

``get_toolkit`` constructs the robot's ``Toolkit`` subclass from
``runtime_kwargs``, ``dashboard_events``, and ``config``. When
``config.use_memory`` is true, build a :class:`~rpent.memory.MemoryManager`
(rooted at ``config.prompt_vars["memory_dir"]`` or
``get_memory_dir(robot_name)``) and pass it as ``memory``; when memory is
disabled, pass ``memory=None``. Reference: ``robots/libero/robot_spec.py``.

Planner
-------

Built-in planners (``api``, ``claude_code``, ``codex``, ``gemini_cli``,
``opencode``) are documented in :doc:`../guides/configure_planner`. Custom
backends subclass ``rpent.planner.base.Planner`` (or
``rpent.planner.utils.acp.AcpPlanner`` for ACP CLIs; see :doc:`add_planner`):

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

Contract: adapt schemas from ``toolkit.list_tools()``, execute each call via
``toolkit.execute_tool(name, input_dict)``, feed ``ToolResult.to_text()`` and
PNG ``ToolResult.images`` back to the model, and return ``PlannerResult`` on
``finish`` or when the tool-call budget expires.

Toolkit
-------

Subclass ``rpent.tools.Toolkit`` in ``robots/<robot>/toolkit.py``, call
``super().__init__(...)``, and register bound ``@tool`` declarations via
``add_tool`` or ``add_tools``:

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...
   def add_tools(self, tools: Iterable[Tool]) -> None: ...

Key runtime invariants:

- **Common tools**: ``Toolkit.__init__`` always registers ``finish``; when a
  ``MemoryManager`` is supplied, it validates layout and also registers the
  common memory file tools.
- **Scheduling**: non-readonly tools execute exclusively in arrival order,
  including post-action ``get_env_state`` capture and Dashboard publication.
  Waiting exclusive calls take priority over new ``readonly=True`` calls.
  Read-only handlers that mutate shared caches must synchronize access
  themselves; ``EnvState.save`` serializes artifact writes.
- **Cancellation and shutdown**: ``cancel_active_and_wait()`` pauses admission,
  signals active and queued calls, and waits for cleanup; long-running handlers
  check ``raise_if_cancelled()`` at safe boundaries. After draining old planner
  requests, ``resume_calls()`` re-opens admission. ``close()`` permanently
  closes admission—subclasses call ``super().close()`` before writing final
  artifacts or releasing resources.

Inter-Process Communication (RPC)
---------------------------------

Client endpoints use ``[protocol://]host:port`` (defaulting to ``http``) via
flags such as ``--env-endpoint`` and ``--am-endpoint``:

- **HTTP (default)**: sends JSON over ``POST /call``, encoding NumPy arrays as
  ``{"__ndarray__": <base64>, "dtype": ..., "shape": ...}`` and NumPy scalars
  as ``{"__npscalar__": <value>, "dtype": ...}`` so dtypes survive round trips.
- **Socket** (``socket://``): sends length-prefixed pickle frames to avoid
  repeated JSON encoding on large or history-stacked NumPy dictionaries. Use
  only with trusted endpoints.

Service base classes built on ``RpcFacade`` (never implement ``healthz`` or
``shutdown`` in subclasses; register extra routes in ``_register_rpc``):

.. list-table::
   :header-rows: 1
   :widths: 22 28 28 22

   * - Service type
     - Client base
     - Server base
     - Walkthrough
   * - Environment
     - ``BaseEnvClient``
     - ``BaseEnvFacade``
     - :doc:`add_robot`
   * - VLA model
     - ``BaseVLAClient``
     - ``BaseVLAFacade``
     - :doc:`add_action_model`
   * - WAM model
     - ``BaseWAMClient``
     - ``BaseWAMFacade``
     - :doc:`add_action_model`

Subclass ``RpcFacade`` directly only for a service type without a specialized
base.
