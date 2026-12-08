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
   * - ``tool_specs``
     - Optional mapping from tool name to shared tool spec (for example
       ``{"move_to": MoveToSpec(...)}``), typically built in
       ``robots/<robot>/tool_spec.py``.
   * - ``replay``
     - Optional ``ReplaySpec`` for trajectory replay and scene reconstruction
       (``replay_actions``, ``scene_arg_keys``, ``obs_eef_xyz_path``,
       ``respawn_env_per_case``), used by ``rpent-flywheel tool-cases`` and
       ``rpent-tool-eval``.

``get_toolkit`` usually passes ``runtime_kwargs`` into your robot subclass;
``dashboard_events`` and ``config`` are supplied by the active runner. It must
construct a :class:`~rpent.memory.MemoryManager` (rooted at the configured
``config.prompt_vars["memory_dir"]``, falling back to
``get_memory_dir(robot_name)`` when unset) and pass it to the toolkit.
The manager is required; the toolkit always registers memory file tools and ``finish``.
Memory access permissions are configured on the manager. Robots that need
extra toolkit arguments may declare them as keyword-only parameters; LIBERO
additionally uses ``mode``, ``attempts_per_session``, and ``state_output_dir``.

Reference: ``robots/libero/robot_spec.py`` (and ``robots/libero/tool_spec.py``
for shared tools). For wiring ``tool-move_to`` and replay evaluation, see
:ref:`add-robot-move-to`.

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

Toolkit
-------

Subclass ``Toolkit`` in ``robots/<robot>/toolkit.py`` and register robot tools with
``add_tool``:

.. code-block:: python

   def add_tool(self, tool: Tool, *, replace: bool = False) -> None: ...

Declare functions or methods with ``@tool``. Type annotations and Google-style
docstrings provide parameter schemas and descriptions; ``@tool(readonly=True)``
allows concurrent readonly calls and skips post-action state capture. Handlers return ``ToolResult(data=..., images=...)``:
``data`` holds the JSON payload, including ``error`` or ``_finish`` when needed,
and ``images`` holds PNG bytes.

The base class registers common file tools when a memory manager is provided; call ``super().__init__()`` then
``add_tool`` for robot tools. Per-step state and ``view_env_state`` are in
:doc:`add_primitive`.

Tools without ``readonly=True`` run exclusively, in admission order. Waiting
exclusive calls take priority over new readonly calls. Exclusive execution
includes observation capture and Dashboard publication. A readonly handler that
updates shared caches must synchronize those updates itself. ``EnvState.save``
serializes artifact writes.

``cancel_active_and_wait()`` pauses new calls, signals queued and active calls,
and waits for their cleanup. Long-running handlers check ``raise_if_cancelled()``
at safe boundaries. After the planner has also drained its old requests,
``resume_calls()`` accepts new calls. ``close()`` permanently closes admission;
subclasses call ``super().close()`` before saving recordings or releasing resources.

Tool Evaluation
---------------

To register a shared tool for evaluation with ``rpent-tool-eval``, add
``components/tools/<tool>/eval_spec.py`` exposing a ``get_eval_spec()`` factory
that returns a ``ToolEvalSpec`` (defined in ``rpent/evaluation/tool.py``):

.. code-block:: python

   def get_eval_spec() -> ToolEvalSpec: ...

``rpent-tool-eval`` discovers ``eval_spec.py`` modules under
``components/tools/`` and passes the spec to ``ToolEvalRunner``. You provide:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - What you provide
   * - ``tool_name``, ``description``
     - Tool identifier matched against ``tool_name`` in replay bundles and CLI
       help text.
   * - ``parse_case``
     - Converts a ``ReplayCaseRecord`` into your tool's case object.
   * - ``create_evaluator``
     - Factory ``(robot_spec, switch_episode, args) -> ToolEvaluator`` (where
       ``switch_episode`` starts or switches the per-episode simulator
       environment) returning a ``ToolEvaluator`` (or ``ReplayToolEvaluator``
       for prefix-action replay) that implements ``run_case`` and
       ``judge_case``.
   * - ``validate_robot``
     - Optional check run before spawning simulator environments to reject
       robots missing required ``tool_specs`` or ``replay`` hooks.
   * - ``add_cli_args``
     - Optional hook to register tool-specific flags on ``rpent-tool-eval``.

For trajectory case export, ``rpent-flywheel tool-cases`` discovers
``components/tools/flywheel/<tool>_cases.py`` modules exposing a
``main(argv, prog=...)`` entry point.

References: ``components/tools/move_to/eval_spec.py`` and
``components/tools/flywheel/move_to_cases.py``.

Inter-process Communication
---------------------------

Relevant when attaching to existing servers or writing ``env_server`` / ``vla_server``.

Client endpoints — expose in ``add_cli_args`` and parse in the applicable
normal-CLI or Dashboard runtime hook:

.. code-block:: text

   [protocol://]host:port    # defaults to http when protocol is omitted

Common flags: ``--env-endpoint``, ``--am-endpoint``. The default ``http`` sends
JSON over ``POST /call``, encoding NumPy arrays as
``{"__ndarray__": <base64>, "dtype": ..., "shape": ...}`` and NumPy scalars as
``{"__npscalar__": <value>, "dtype": ...}`` so dtypes survive the round trip;
switch to ``socket``
for large or history-stacked nested-NumPy observations to move length-prefixed
pickle frames and skip repeated JSON encoding. Pickle is unsafe on untrusted
input, so only point ``socket`` at trusted endpoints.

Environment and VLA clients should normally subclass ``BaseEnvClient`` and
``BaseVLAClient``; their servers should subclass ``BaseEnvFacade`` and
``BaseVLAFacade`` and register extension routes through ``_register_rpc``. The
bases provide common routing and locking on top of ``RpcFacade``. Subclass
``RpcFacade`` directly only for a service type without a specialized base. Do
not implement ``healthz`` or ``shutdown`` in application subclasses.

Details are in the env_server / vla_server sections of :doc:`add_robot`.

WAM workers use ``BaseWAMClient`` and ``BaseWAMFacade`` with ``--am-endpoint``.
See :doc:`add_action_model` for model adapters, control matching and lifecycle.
