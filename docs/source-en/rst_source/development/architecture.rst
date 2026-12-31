.. _system-internals:

Architecture and Execution
==========================

RPent separates task planning, tool execution, and environment operation. The planner chooses tools, the toolkit dispatches them to perception or action components, and the environment returns updated state. Environments connect to the shared runner through ``RobotSpec``.

.. image:: https://raw.githubusercontent.com/RLinf/misc/main/pic/rpent_framework.png
   :alt: RPent system architecture
   :width: 100%

Task Execution
--------------

The runner prepares the task and its services before handing control to the
planner. During execution, each tool result supplies the observations used for
the next decision. The sequence below follows one run from CLI setup to cleanup.

1. The CLI reads shared arguments, loads the environment selected by ``--robot``, and registers and validates its arguments.
2. ``parse_config`` creates a ``RunConfig`` with the task, output directory, and prompt variables.
3. The runner synchronizes or uses local memory according to the profile, constructs the planner, and renders prompts.
4. ``open_robot_runtime`` starts or connects to services and returns a :class:`~rpent.robots.runtime.RobotRuntime` managing runtime-level processes and clients; ``open_robot_session`` creates a :class:`~rpent.robots.session.RobotSession` wrapping the robot's zero-lifecycle ``Toolkit``, memory manager, and session-scoped ``on_close`` callbacks.
5. The planner obtains schemas through ``list_tools``, dispatches calls through ``execute_tool``, and consumes text and image results.
6. Action tools call a VLA or scripted motion. The environment records updated state and observations for the next planning turn.
7. ``finish``, a run limit, or an error ends planning. The runner saves the transcript, finalizes recordings, and cleans up. Environments that publish evaluation artifacts use their finalization hook.

``finish`` marks the end of planning; success comes from the environment or a real-robot operator. See each environment guide for its criterion. The main entry point is ``rpent/cli/main.py``.

Component Responsibilities
--------------------------

The toolkit connects planning to environment-specific actions. Model services
and the environment retain their own state, while the runner manages their
lifetime. This division lets a planner use the same tool interface across
different robots.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Component
     - Responsibility
   * - Planner
     - Select tools, manage model interaction, and return ``PlannerResult``. The ``api`` backend uses the native Pydantic AI loop and Harness tiered context compaction; ``claude_code`` and ``codex`` use their respective SDKs, and ``gemini_cli`` and ``opencode`` share the ACP driver in ``rpent/planner/utils/acp.py``. LIBERO Flash executes stored plans.
   * - Toolkit
     - Expose stateless ``ToolSpec`` contracts, validate arguments, schedule calls, capture state, and return ``ToolResult`` payloads for the planner.
   * - Environment service
     - Own the simulator or robot connection, execute actions, and expose native state and success information.
   * - VLA / perception services
     - Load models for action prediction, segmentation, and other capabilities selected by the environment.
   * - MemoryManager
     - Control memory reads and exploration writes, and manage merging and indexing.

In LIBERO, the environment, Pi0.5, and SAM3 run in separate service processes. Action tools advance the environment; read tools such as ``view_env_state`` inspect recorded state. RPC supports HTTP and socket transports. See :doc:`interfaces` for contracts and :doc:`../guides/advanced_deployment` for standalone deployment.

Repository Layout
-----------------

Shared execution, contracts, and model bases live under ``rpent/``. Each
package under ``robots/`` supplies the environment-specific implementation
described above. Shared installable simulators, model services, tools, and
infrastructure manifests live under ``components/``: each component is a
self-contained directory with a ``component.toml`` manifest, and components
under ``components/infra/`` provide only that manifest without source code.

Import boundaries are enforced by ``tests/tooling/layout.py`` along the layer
order ``robots/`` → ``components/tools/`` → ``components/models/`` → ``components/sim/`` → ``rpent/``:

- Core ``rpent/`` discovers components dynamically and never imports concrete
  robots, simulators, models, or tools statically; the only exception is
  ``rpent/cli/flywheel.py``, which imports ``components/tools``.
- ``components/sim/`` imports only ``rpent/``, and neither ``components/sim/``
  nor robot server-side environment modules
  (``robots/*/{env_server,rlinf_env,rpent_env}.py``) may import
  ``rpent.tools``, ``rpent.prompt``, or ``rpent.planner``.
- ``components/models/`` imports only ``rpent/`` and ``components/sim/``.
- ``components/tools/`` imports only ``rpent/`` and model clients under
  ``components/models/``.
- Sibling imports across simulators, models, or tools are forbidden;
  cross-robot imports require an explicit ``imports`` entry in
  ``component.toml``.
- New top-level packages under ``rpent/`` must represent neutral capability
  layers (surviving ``v2`` or ``r2`` successors) rather than versioned
  project or model codenames, and must be registered in
  ``CORE_TOP_LEVEL_PACKAGES`` in ``tests/tooling/layout.py`` and listed in both
  English and Chinese ``architecture.rst``.
- Core ``rpent/`` stays free of downstream ``components/tools/`` argument
  vocabularies and single-model or trainer defaults. Before adding a new
  ``server``, ``client``, ``transport``, or ``cli`` layer, verify it does not
  duplicate ``rpent/utils/rpc/`` and belongs in RPent rather than an external
  training or orchestration framework.

For packaging, the PyPI wheel (``RPENT_WHEEL_SCOPE=core``) ships only
``rpent/`` (the core runtime plus the optional ``rpent[planner]`` extra), while
a source checkout builds isolated environments for ``robots/`` and
``components/`` from their ``component.toml`` manifests via ``rpent install``.

Because simulators and action models pin incompatible Python, CUDA, and MuJoCo
versions, ``cli/`` packages a zero-dependency ``rpent`` launcher separately from
component virtual environments under ``.rpent/venvs/``. The launcher locates the
active source checkout, runs ``install``, ``list``, ``check``, and ``doctor``
against its manifests, and re-execs runtime subcommands (``run``, ``check-llm``,
``memory``, ``flywheel``) into the target virtual environment—resolving
``--venv`` first, then an active ``VIRTUAL_ENV``, then the matching default
checkout environment recorded in ``rpent-install.json``.

.. code-block:: text

   rpent/            # Core: contracts, scheduling, model bases
     components/     # Core contracts for services used by robot packages
       env/          # Environment contracts, client, facade, action spec
       models/       # Model contracts, client, facade, backends, platforms
     cli/            # CLI, Dashboard launcher, memory and install commands
     code_policy/    # One-shot sandboxed Python execution for code policies
     planner/        # Model backends and Planner base class
     prompt/         # Shared prompt construction
     session/        # Session and task lifecycle
     spatial/        # Pure geometry, orientation, and projection math (stdlib + NumPy only)
     dashboard/      # Web UI and event delivery
     robots/         # Discovery, descriptors, runtime components
     tools/          # ToolSpec, Toolkit, MCP bridge, and standard robot/perception tools
     memory/         # Memory permissions, merge, and indexing
     evaluation/     # Evaluation result support
     utils/          # Logging, config, RPC transport, and shared helpers
     install/        # Manifests, resolution, fingerprints
   robots/<name>/    # Robot package: native adapters and robot-specific features
     libero/
     libero_plus/
     robocasa/
     robotwin/
     robolab/
     franka/
     dual_franka/
     robodojo/
     yam/
     efe/
   components/
     sim/            # Simulator services, one installable component each
     models/         # Model services, one installable component each
     tools/          # Tools that depend only on rpent and model clients
     infra/          # Infrastructure components: a manifest and no code
   cli/              # Zero-dependency rpent launcher package
   rpent-install.sh  # Bootstrap the installer from a fresh checkout
   tests/
     tooling/        # Repository layout and import-boundary checks

Environment Discovery
---------------------

``enumerate_robots`` in ``rpent/robots/base.py`` discovers packages under ``robots/``. The CLI uses that result for ``--robot`` choices. Selecting ``myrobot`` lazily imports ``robots.myrobot``. Its package entry exposes two factories:

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...

   def open_session(*, runtime_kwargs, dashboard_events, config) -> RobotSession: ...

``RobotSpec`` declares prompts, CLI arguments, run configuration, service startup, and optional Dashboard and exploration capabilities. ``open_session`` constructs tools on an unfrozen, zero-lifecycle ``Toolkit``, wraps it in ``RobotSession``, registers session teardown callbacks via ``session.on_close(...)``, and returns that ``session``; some environments accept additional mode or state-directory arguments. ``RobotRuntime`` owns runtime-level services and daemons, while ``RobotSession`` owns session-level teardown (calling ``toolkit.stop_calls()`` first, then running ``on_close`` callbacks in LIFO order). See :doc:`interfaces` for contracts and :doc:`add_robot` for integration steps.

Dashboard Sessions
------------------

The Dashboard uses a long-lived Session to manage services and creates a TaskRun for each task. ``DashboardSpec`` defines task commands, cameras, controls, and runtime components marked ``shared`` or ``unique``.

A LIBERO Session reuses Pi0.5 and SAM3, while each sequential TaskRun owns its environment, toolkit, and planner conversation. The owning session or task cleans up its components.

The browser receives session updates through server-sent events (SSE) at
``/api/session/stream`` and fetches transcript events as they become available.
It uses those updates to refresh the conversation, camera views, and action
timeline. Direct primitive controls use the schemas declared by the robot;
the backend validates their arguments before dispatching the tool call. See
:doc:`../guides/dashboard` for usage and :doc:`add_robot` for Dashboard integration.

Extension Guides
----------------

Choose the guide for the component you want to extend.

.. list-table::
   :header-rows: 1

   * - Goal
     - Guide
   * - Connect an environment, robot, or Dashboard control.
     - :doc:`add_robot`
   * - Integrate a VLA or world action model (WAM) backend.
     - :doc:`add_action_model`
   * - Expose an action or perception capability as a tool.
     - :doc:`add_primitive`
   * - Add a planning backend.
     - :doc:`add_planner`
   * - Understand memory access and persistence.
     - :doc:`memory`
   * - Run offline unit tests, layout checks, and GPU e2e suites.
     - :doc:`testing`
