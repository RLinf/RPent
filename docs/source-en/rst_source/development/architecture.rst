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
4. ``init_runtime`` starts or connects to services and returns runtime inputs and owned processes; ``get_toolkit`` creates tools and their memory manager.
5. The planner obtains schemas through ``list_tools``, dispatches calls through ``execute_tool``, and consumes text and image results.
6. Action tools call an action model (VLA or WAM) or scripted motion. The environment records updated state and observations for the next planning turn.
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
     - Define schemas, dispatch calls, record state, and expose results as ``ToolResult`` for the planner.
   * - Environment service
     - Own the simulator or robot connection, execute actions, and expose native state and success information.
   * - Action model / perception services
     - Load VLA, WAM, segmentation, and other models selected by the environment.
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

Import boundaries are enforced by ``tests/tooling/layout.py`` along the
dependency direction ``robots/`` → ``components/tools/`` → ``components/models/`` → ``components/sim/`` → ``rpent/``:

- Core ``rpent/`` discovers components dynamically and never imports concrete
  robots, simulators, models, or tools statically; the only exception is
  ``rpent/cli/flywheel.py``, which imports ``components/tools``.
- ``components/sim/`` imports only ``rpent/``; ``components/models/`` imports
  only ``rpent/`` and ``components/sim/``; ``components/tools/`` imports only
  ``rpent/`` and model clients under ``components/models/``.
- Sibling imports across simulators, models, or tools are forbidden;
  cross-robot imports require an explicit ``imports`` entry in
  ``component.toml``.

For packaging, the PyPI wheel (``RPENT_WHEEL_SCOPE=core``) ships only
``rpent/`` (the core runtime plus the optional ``rpent[planner]`` extra), while
a source checkout builds isolated environments for ``robots/`` and
``components/`` from their ``component.toml`` manifests via ``rpent-install``.

.. code-block:: text

   rpent/            # Core: contracts, scheduling, model bases
     components/     # Core contracts for services used by robot packages
       env/          # Environment contracts, client, facade, action spec
       models/       # Model contracts, client, facade, backends, platforms
     cli/            # CLI, Dashboard launcher, memory and install commands
     planner/        # Model backends and Planner base class
     prompt/         # Shared prompt construction
     session/        # Session and task lifecycle
     dashboard/      # Web UI and event delivery
     robots/         # Discovery, descriptors, runtime components
     tools/          # Toolkit and shared tool behavior
     memory/         # Memory permissions, merge, and indexing
     evaluation/     # Evaluation result support
     utils/          # Logging, config, RPC transport, and shared helpers
     install/        # Manifests, resolution, fingerprints
   robots/<name>/    # Robot package: native adapters and robot-specific features
     libero/
     libero_plus/
     metaworld/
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
   rpent-install.sh  # Bootstrap the installer from a fresh checkout
   tests/
     tooling/        # Repository layout and import-boundary checks

Robot Discovery
---------------

To keep core ``rpent/`` independent of simulator and hardware packages, RPent
discovers robot packages dynamically at runtime. ``enumerate_robots`` in
``rpent/robots/base.py`` scans ``robots/`` to populate ``--robot`` choices, and
selecting ``myrobot`` lazily imports ``robots.myrobot``. Its package entry
exposes two factories:

.. code-block:: python

   def get_robot_spec() -> RobotSpec: ...

   def get_toolkit(*, runtime_kwargs, dashboard_events, config): ...

``RobotSpec`` declares prompts, CLI arguments, run configuration, service startup, and optional Dashboard and exploration capabilities. ``get_toolkit`` receives the run configuration and constructs tools; some environments accept additional mode or state-directory arguments. See :doc:`interfaces` for contracts and :doc:`add_robot` for integration steps.

Dashboard Sessions
------------------

Whereas the CLI starts and tears down every service for a single run, the
Dashboard keeps a long-lived Session to reuse shared services across tasks and
creates a TaskRun for each task. ``DashboardSpec`` defines task commands,
cameras, controls, and runtime components marked ``shared`` or ``unique``.

A LIBERO Session reuses Pi0.5 and SAM3, while each sequential TaskRun owns its environment, toolkit, and planner conversation. The owning session or task cleans up its components.

The browser receives session updates through server-sent events (SSE) at
``/api/session/stream`` and fetches transcript events as they become available.
It uses those updates to refresh the conversation, camera views, and action
timeline. Direct primitive controls use the schemas declared by the robot;
the backend validates their arguments before dispatching the tool call. See
:doc:`../guides/dashboard` for usage and :doc:`add_robot` for Dashboard integration.

Development Guide Map
---------------------

Pick the guide that matches what you want to add or understand:

.. list-table::
   :header-rows: 1
   :widths: 28 30 22 20

   * - What you want to add
     - Extension point
     - Reference
     - Guide
   * - New simulator, physical robot, or Dashboard control
     - ``robots/<name>/`` (``RobotSpec``, ``BaseEnvClient``, ``BaseEnvFacade``)
     - ``robots/libero/``
     - :doc:`add_robot`
   * - New scripted or shared action / perception tool
     - ``@tool`` + ``Toolkit.add_tool`` / ``add_tools``
     - ``rpent/tools/``
     - :doc:`add_primitive`
   * - New VLA or World Action Model (WAM) backend
     - ``BaseVLAFacade`` / ``BaseWAMFacade`` + ``components/models/<name>/``
     - ``components/models/openpi/``, ``cosmos_policy/``
     - :doc:`add_action_model`
   * - New planner API, SDK, or ACP CLI backend
     - ``Planner`` / ``AcpPlanner`` + ``build_planner``
     - ``rpent/planner/api_loop.py``, ``gemini_cli.py``
     - :doc:`add_planner`
   * - Core method signatures, scheduling, and RPC wire rules
     - ``RobotSpec``, ``Toolkit``, ``Planner``, ``RpcFacade``
     - ``rpent/``
     - :doc:`interfaces`
   * - Memory layers, permissions, and exploration merge rules
     - ``MemoryManager``
     - ``rpent/memory/manager.py``
     - :doc:`memory`
   * - Offline CPU tests, layout checks, and GPU E2E suites
     - ``tests/unit_tests/``, ``tests/e2e_tests/suites/*.toml``
     - ``tests/e2e_tests/suites/libero.toml``
     - :doc:`testing`
