Add a Robot or Simulator
========================

Connect a new physical robot or simulator to RPent's planner loop and
Dashboard. Use ``robots/libero/`` as the worked reference implementation.

At a Glance
-----------

Before writing new abstractions, reuse RPent's base classes (``BaseEnvClient``,
``BaseEnvFacade``, ``BaseVLAClient``, ``BaseVLAFacade``, ``BaseWAMClient``,
``BaseWAMFacade``, ``MemoryManager``) and keep RPent as a thin adapter whenever
RLinf already implements the simulator or action model.

Complete the seven steps below in order; optional capabilities (custom result
files, Code as Policy / ``--no-am``, custom MCP filtering) follow at the end:

.. list-table::
   :header-rows: 1
   :widths: 10 34 56

   * - Step
     - Files
     - What you implement
   * - 1
     - ``robots/<name>/component.toml``, ``__init__.py``, ``robot_spec.py``
     - Package manifest, lazy exports, ``get_robot_spec`` and ``get_toolkit`` (:ref:`add-robot-entry`)
   * - 2
     - ``env_client.py``, ``components/sim/<name>/env_server.py``
     - Environment RPC client and server facade (:ref:`add-robot-env-rpc`)
   * - 3
     - ``prompt_bundle.py``, ``prompts/``
     - Shared evaluation/exploration system and user prompts (:ref:`add-robot-prompts`)
   * - 4
     - ``toolkit.py``
     - Primitives, ``@tool`` declarations, and ``EnvState`` snapshots (:ref:`add-robot-toolkit`)
   * - 5
     - ``robot_spec.py``
     - ``_add_cli_args`` and ``_parse_config`` returning ``RunConfig`` (:ref:`add-robot-config`)
   * - 6
     - ``robot_spec.py``
     - ``_init_runtime`` spawning or attaching to services (:ref:`add-robot-runtime`)
   * - 7
     - ``tests/unit_tests/robots/<name>/``, ``tests/e2e_tests/suites/<name>.toml``
     - Offline CPU unit tests and declarative GPU E2E suite (:ref:`add-robot-testing`)

For process boundaries and core contracts, see :doc:`architecture` and
:doc:`interfaces`. For integrating a new VLA or WAM backend, see
:doc:`add_action_model`.

.. _add-robot-entry:

1. Entry Point and Component Manifest
-------------------------------------

Each robot is a self-contained directory under ``robots/<name>/`` with a
``component.toml`` manifest read by ``rpent-install``. Put shared simulator
packages and ``env_server.py`` under ``components/sim/<name>/`` so multiple
robots can reuse them; keep ``env_server.py`` inside ``robots/<name>/`` only
for hardware drivers that have no shared simulator component.

.. code-block:: text

   robots/myrobot/
       component.toml          # name, probe, python, requires, dependencies
       __init__.py             # lazy package entry point
       robot_spec.py           # RobotSpec, factories, Dashboard spec, runtime hooks
       env_client.py           # MyEnvClient — agent-side RPC stub
       prompt_bundle.py        # system_prompt() / user_prompt() factories
       prompts/                # robot-specific prompt supplements
       toolkit.py              # MyRobotToolkit + primitives + tool definitions

   components/sim/mysim/       # shared simulator component (for simulators)
       component.toml          # name = "sim-mysim", simulator dependencies
       env_server.py           # server-side facade + RPC server

Declare dependencies in ``robots/myrobot/component.toml`` (every environment
targets Linux ``x86_64``):

.. code-block:: toml

   schema = 2
   name = "robot-myrobot"
   probe = "robots.myrobot"
   planner = true
   python = ">=3.10,<3.13"
   requires = ["sim-mysim", "model-mymodel"]

   dependencies = []

.. dropdown:: Component Manifest Field Reference

   .. list-table::
      :header-rows: 1
      :widths: 18 82

      * - Field
        - Purpose
      * - ``schema``
        - Manifest format version (``2``).
      * - ``name``
        - Must be ``robot-<dir>`` (or ``sim-<dir>`` / ``model-<dir>``) so the
          prefix identifies the component kind and directory.
      * - ``probe``
        - Importable package checked by ``rpent-install install`` and
          ``doctor`` along with ``robot_spec`` and ``env_client``.
      * - ``planner``
        - Set ``planner = true`` when the robot imports the planner stack
          (installs ``rpent[planner]``); omit for headless sim/model services.
      * - ``python``
        - Supported Python range (e.g. ``">=3.10,<3.13"``); ``rpent-install``
          picks the newest minor accepted by all selected components.
      * - ``requires``
        - Other components installed into the same environment (simulator,
          model services, tools).
      * - ``dependencies``
        - Python requirements specific to this component. Shared requirements
          belong in ``components/infra/``.
      * - ``imports``
        - Optional list of sibling robots imported directly; one side must also
          declare the other in ``requires``.

Keep ``__init__.py`` lazy with ``__getattr__`` so ``rpent --robot <name> --help``,
``rpent-install doctor``, and layout checks never import simulator or model
dependencies eagerly:

.. code-block:: python

   # robots/myrobot/__init__.py
   from typing import TYPE_CHECKING, Any

   if TYPE_CHECKING:
       from robots.myrobot.robot_spec import get_robot_spec, get_toolkit

   __all__ = ["get_robot_spec", "get_toolkit"]


   def __getattr__(name: str) -> Any:
       if name in __all__:
           from robots.myrobot import robot_spec

           return getattr(robot_spec, name)
       raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

Implement ``get_robot_spec`` and ``get_toolkit`` in ``robot_spec.py``.
``rpent/robots/base.py`` discovers ``robots/<name>/`` automatically from disk—no
central registry file needs to be edited:

.. code-block:: python

   # robots/myrobot/robot_spec.py
   from rpent.dashboard.events import DashboardEventSink
   from rpent.memory import MemoryManager
   from rpent.robots.prompt_bundle import PromptBundle
   from rpent.robots.robot_spec import RobotSpec, RunConfig
   from rpent.utils.config import get_memory_dir
   from robots.myrobot.prompt_bundle import system_prompt, user_prompt

   MYROBOT_DASHBOARD_SPEC = {...}

   def get_robot_spec() -> RobotSpec:
       return RobotSpec(
           name="myrobot",
           prompts=PromptBundle(system=system_prompt, user=user_prompt),
           add_cli_args=_add_cli_args,
           parse_config=_parse_config,
           init_runtime=_init_runtime,
           resolve_dashboard=lambda args: MYROBOT_DASHBOARD_SPEC,
       )

   def get_toolkit(
       *,
       runtime_kwargs,
       dashboard_events: DashboardEventSink,
       config: RunConfig,
   ):
       from rpent.session.env_state import EnvState
       from robots.myrobot.toolkit import MyRobotToolkit

       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       return MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           state=EnvState(config.output_dir),
           memory=memory,
       )

.. dropdown:: Dashboard Spec and Dynamic Prompt Variables (Optional Hooks)

   - ``resolve_dashboard(args)``: leave as ``None`` to disable Dashboard
     control. Otherwise return a spec declaring ``task`` (command, validated
     fields, display template, output slug), ``runtime_components`` (each
     marked ``scope: "shared"`` or ``scope: "unique"``), and ``primitives``
     (ordered allowlist of direct Dashboard actions). Camera tabs are
     discovered from step PNG artifacts; keep task suggestions static so
     importing the robot requires no simulator packages. See
     ``robots/libero/robot_spec.py`` for the full shape.
   - ``prepare_prompt_vars``: optional hook called after ``init_runtime``
     connects, returning extra keys merged over ``RunConfig.prompt_vars``
     before prompt rendering (for example, the live tool list reported by a
     connected service).

.. _add-robot-env-rpc:

2. Environment Client and Server
--------------------------------

``env_client.py`` runs in the agent process and converts method calls into RPC
requests; ``env_server.py`` owns the simulator or hardware connection and
handles those requests.

2.1 Env Client (Agent Side)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`~rpent.components.env.client.BaseEnvClient`. It validates
``env.get_env_meta`` on connect, performs the initial reset, caches
``last_obs``, and provides ``reset``, ``step``, ``chunk_step``,
``render_camera``, ``get_camera_meta``, and ``get_task_language``. Add only
environment-specific RPC methods and timeouts:

.. code-block:: python

   from rpent.components.env.client import BaseEnvClient

   class MyEnvClient(BaseEnvClient):
       _TIMEOUT_S = {
           **BaseEnvClient._TIMEOUT_S,
           "env.custom_method": 30.0,
       }

       def custom_method(self, arg):
           return self._client.call(
               "env.custom_method",
               args=(arg,),
               timeout_s=self._TIMEOUT_S["env.custom_method"],
           )

   env = MyEnvClient(rpc_client, expected_meta=expected_meta)

2.2 Env Server (Environment Side)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`~rpent.components.env.facade.BaseEnvFacade`. It registers the
standard environment routes, serializes state-changing calls with its
read/write lock, and provides HTTP/socket serving, ``healthz``, ``shutdown``,
and parent-death detection via ``RpcFacade.serve``. Return only plain Python
and NumPy values (never ``torch`` tensors—the agent side does not import
PyTorch):

.. code-block:: python

   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(BaseEnvFacade):
       def __init__(self, env, meta):
           self._env = env
           self._meta = meta
           super().__init__()

       def _register_rpc(self):
           super()._register_rpc()
           self._rpc["env.custom_method"] = self.custom_method

       def get_env_meta(self): ...
       def reset(self): ...
       def step(self, action): ...
       def chunk_step(self, actions, **kwargs): ...
       def get_camera_meta(self, camera_name, **kwargs): ...
       def render_camera(self, camera_name, **kwargs): ...
       def get_task_language(self): ...

       def custom_method(self, arg): ...

   facade = MyEnvFacade(env, meta)
   facade.serve(transport="http", host=host, port=port)

Add a custom route to ``_readonly_methods`` only when concurrent execution with
other reads is safe.

.. dropdown:: Single-Threaded ``serve`` for EGL-Rendering Backends

   Default ``RpcFacade.serve`` dispatches each request on a worker thread. If
   your simulator uses offscreen EGL rendering (for example robosuite or
   MuJoCo ``render_camera``), the EGL context must remain bound to a single
   thread.

   Mix :class:`~rpent.utils.rpc.main_thread_serve.MainThreadServeMixin` into
   your facade **before** ``BaseEnvFacade`` (or ``BaseVLAFacade``) and inherit
   its ``serve`` without overriding it. The transport server runs on a daemon
   thread while all RPC dispatches execute serially on the thread calling
   ``serve`` (see ``RoboCasaEnvFacade`` in ``components/sim/robocasa/env_server.py``):

   .. code-block:: python

      from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
      from rpent.components.env.facade import BaseEnvFacade

      class MyEnvFacade(MainThreadServeMixin, BaseEnvFacade):
          ...

      facade.serve(transport="http", host=host, port=port)

   The overridden ``serve`` preserves the full ``RpcFacade`` contract,
   including ``healthz`` / ``shutdown``, parent-watch, and ``session_sweep_s``
   when ``enable_sessions=True``.

.. dropdown:: Optional Alternative: External Evaluator (XPolicyLab)

   Skip this if your simulator runs behind ``env_server.py``. For simulators
   whose official evaluation client owns the episode loop, connect RPent as the
   policy side following ``robots/robodojo/xpolicylab/`` (``__main__.py`` and
   ``bridge.py``): exchange observations and actions over the
   `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ WebSocket
   interface, wait for the observed step counter to advance before reporting
   tool completion, and cancel pending planner work with ``PlannerCancellation``
   at episode end. See :ref:`robodojo-experiment-reproduction` for setup.

.. _add-robot-prompts:

3. Prompts (``prompt_bundle.py``)
---------------------------------

Define ``system_prompt(variables)`` and ``user_prompt(variables)`` and pass
them to ``PromptBundle`` in ``robot_spec.py``. All planners share one prompt:
refer to tools by their bare registered names (``move_to``, ``view_env_state``).

For manipulation robots with layered memory, reuse ``rpent/prompt/evaluate.py``,
``rpent/prompt/explore.py``, and ``rpent/prompt/workflow.py`` (omitting a
keyword keeps the shared default, passing a ``PromptNode`` appends after it,
and passing ``None`` drops that section):

.. code-block:: python

   # robots/myrobot/prompt_bundle.py
   from collections.abc import Mapping

   from robots.myrobot.prompts import evaluate as evaluate_parts
   from robots.myrobot.prompts import explore as explore_parts
   from robots.myrobot.prompts import user as user_parts
   from rpent.prompt import evaluate, explore, workflow
   from rpent.prompt.utils import PromptNode

   def system_prompt(
       variables: Mapping[str, object] | None = None,
   ) -> dict[str, str]:
       """Return the system prompt sections for the selected backend and run mode."""
       variables = variables or {}
       exploring = variables.get("mode") == "explore"
       mode_workflow = explore if exploring else evaluate
       backend = str(variables.get("policy_backend") or "default")
       action = evaluate_parts.action_section(backend)
       return mode_workflow.system_prompt(
           role=evaluate_parts.ROLE,
           perception=evaluate_parts.PERCEPTION,
           action=action,
           recovery=explore_parts.RECOVERY if exploring else evaluate_parts.RECOVERY,
           success=explore_parts.SUCCESS if exploring else evaluate_parts.SUCCESS,
       )

   def user_prompt(
       variables: Mapping[str, object] | None = None,
   ) -> dict[str, PromptNode]:
       """Return the user prompt sections for the selected run mode."""
       exploring = (variables or {}).get("mode") == "explore"
       begin = explore_parts.BEGIN if exploring else user_parts.BEGIN
       return workflow.user_prompt(user_parts.TASK, begin)

``PromptBundle.render`` fills ``{{placeholder}}`` fields by merging (1)
``RunConfig.prompt_vars``, (2) runner-injected ``output_dir`` and exploration
``session_number`` / ``session_max`` (seed initial values in ``prompt_vars``
for CLI exploration since CLI updates them on continuation sessions), and (3)
``prepare_prompt_vars`` overrides. Undefined placeholders raise ``KeyError``.

.. dropdown:: Shared Workflow Sections and Module Layout

   ``rpent/prompt/workflow.py`` defines seven ordered sections paired with
   keyword arguments on ``system_prompt(...)``:

   .. list-table::
      :header-rows: 1
      :widths: 28 22 50

      * - Section
        - Keyword
        - Purpose
      * - ``ROLE AND TASK``
        - ``role``
        - Goal and evidence required to establish success.
      * - ``RUNTIME AND SAFETY``
        - ``runtime``
        - Restrict control to registered tools and authorized data.
      * - ``INITIALIZATION AND MEMORY``
        - ``initialization``
        - Startup checks and memory read order.
      * - ``PERCEPTION AND LOCALIZATION``
        - ``perception``
        - Target identification and localization guidance.
      * - ``ACTION AND VERIFICATION``
        - ``action``
        - Action selection and post-action verification.
      * - ``RECOVERY AND BUDGET``
        - ``recovery``
        - Retry, correction, and budget-aware stopping rules.
      * - ``SUCCESS AND REPORTING``
        - ``success``
        - Environment verdict checks and close-out reporting.

   Split robot-specific text under ``robots/<robot>/prompts/`` into
   ``evaluate.py``, ``explore.py`` (including ``proposal_frontmatter`` args),
   and ``user.py``. For compact or non-manipulation tasks, return a custom
   ``dict[str, PromptNode]`` directly using ``BulletList`` and ``Numbered``
   from ``rpent.prompt.utils``.

.. _add-robot-toolkit:

4. Toolkit and Primitives (``toolkit.py``)
------------------------------------------

Implement the robot's ``Toolkit`` subclass and primitives in ``toolkit.py``
(larger packages like LIBERO split tool functions into ``tools.py``). A toolkit
wires four pieces together (see :doc:`add_primitive` for ``@tool`` options,
cancellation, and ``execution_uncertain``):

1. **Primitives class** (``MyRobotPrimitives``): receives ``runtime_kwargs``
   (e.g. ``env``, ``model``) and exposes ``@tool`` methods returning
   ``ToolResult``.
2. **State snapshots** (``dump_state``): opens ``env_state.record_step(...)``
   and saves images or arrays through ``env_state.save(...)`` (omit ``step``
   inside ``record_step``, use ``step=None`` for run-level files). Treat
   ``dump_state`` as the single source of truth for every observation modality;
   ``EnvState`` tracks logical artifact basenames automatically so callers
   never construct raw storage paths.
3. **Toolkit subclass**: pass ``dashboard_events``, ``state``, and
   ``memory`` (``MemoryManager | None``) to ``super().__init__(...)``;
   initialize primitives and dump step 0; register bound tools with
   ``self.add_tools(iter_tools(self._primitives))`` and ``self.add_tool(...)``.
4. **Cleanup** (``close``): call ``super().close()`` before writing remaining
   run-level artifacts (such as ``episode.mp4``) or releasing client resources.

.. _add-robot-move-to:

Shared ``move_to`` Controllers (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``rpent/tools/move_to/`` provides reusable ``servo_move_to`` (closed-loop
Cartesian servoing) and ``planned_move_to`` (joint-space motion planning)
controllers plus ``rpent/tools/move_to/orientation.py`` for NumPy quaternion
and yaw helpers. Both validate targets and report ``reached`` and
``move_status`` in ``ToolResult.data``.

.. dropdown:: Implement and Test ``move_to``

   1. Call the matching controller from your robot's ``move_to`` method:

      **Closed-loop servoing** (``servo_move_to``)

      Pass world-frame ``xyz`` (meters), ``max_steps``, and ``pos_tol``
      (meters). See ``robots/libero/tools.py`` and
      ``robots/robocasa/primitives.py`` for full implementations.

      .. list-table::
         :header-rows: 1
         :widths: 36 64

         * - Callback
           - Contract
         * - ``read_position()``
           - Return world-frame end-effector position ``[x, y, z]`` in meters.
         * - ``step_towards(error, yaw_error)``
           - Compute and execute one step from position and optional yaw error
             (handle clipping, frame transforms, cancellation, and ``env.step``).
         * - ``is_done()`` (optional)
           - Return ``True`` when the episode has ended.
         * - ``read_yaw_error()`` (optional)
           - Return signed yaw error in radians, or ``None`` if undefined.

      .. code-block:: python

         from rpent.tools import ToolResult, tool
         from rpent.tools.move_to import servo_move_to

         class MyRobotPrimitives:
             @tool
             def move_to(
                 self,
                 xyz: list[float],
                 *,
                 max_steps: int = 80,
                 tol: float = 0.012,
             ) -> ToolResult:
                 """Move the end effector to a world-frame XYZ target in meters."""
                 outcome = servo_move_to(
                     xyz,
                     read_position=lambda: self.env.eef_pos,
                     step_towards=self.step_towards,
                     max_steps=max_steps,
                     pos_tol=tol,
                     is_done=lambda: self.env.terminated or self.env.truncated,
                 )
                 return ToolResult(
                     data={
                         "reached": outcome.reached,
                         "move_status": outcome.status,
                         "steps_used": outcome.steps_used,
                         "final_dist_m": outcome.position_error_m,
                     }
                 )

      **Motion planning** (``planned_move_to``)

      Pass world-frame ``xyz`` (meters), ``quat`` in ``[qw, qx, qy, qz]`` order
      (or ``None`` to hold orientation), and ``substeps`` (``0`` keeps the full
      path). Defaults ``pos_tol=0.02`` m and ``rot_tol=0.1`` rad must be finite
      and positive; ``reached`` is ``True`` only when the full path completes
      within both tolerances. See ``robots/robotwin/primitives.py`` and
      ``robots/robodojo/primitives.py``.

      .. list-table::
         :header-rows: 1
         :widths: 36 64

         * - Callback
           - Contract
         * - ``read_pose()``
           - Return world pose ``[x, y, z, qw, qx, qy, qz]`` as a NumPy array.
         * - ``plan_path(target_pose)``
           - Return dict with ``status``; when ``"Success"``, include
             ``position`` of shape ``[N, D]`` joint waypoints.
         * - ``execute_path(waypoints)``
           - Run sampled waypoints and return ``(ToolResult, episode_ended)``
             with ``ToolResult.data["completed"]`` set.
         * - ``check_cancelled()``
           - Raise if cancellation was requested (called before and after
             planning).

      ``planned_move_to`` merges planning status, ``waypoints``, final pose
      errors, ``reached``, and ``move_status`` into the returned ``ToolResult``
      even if cancellation arrives afterwards.

   2. Add offline unit tests under ``tests/unit_tests/robots/<name>/`` covering
      arrival, episode end, cancellation, and step/waypoint limits (see
      ``tests/unit_tests/robots/robocasa/test_move_to_contracts.py`` and
      ``tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py``).

.. _add-robot-config:

5. CLI Arguments and ``RunConfig``
----------------------------------

Register robot flags in ``_add_cli_args(parser, use_dashboard)`` and validate
them into a :class:`~rpent.robots.RunConfig` in ``_parse_config(args)``. When
``use_dashboard=True``, keep per-task flags optional because each Dashboard
TaskRun supplies them before calling ``_parse_config``:

.. code-block:: python

   from pathlib import Path

   def _add_cli_args(parser, use_dashboard) -> None:
       required = not use_dashboard
       parser.add_argument("--suite", default=None, required=required)
       parser.add_argument("--task", type=int, default=None, required=required)
       parser.add_argument("--seed", type=int, default=0)

   def _parse_config(args) -> RunConfig:
       if not args.suite:
           raise ValueError("--suite is required")
       recipe_tag = f"{args.suite}_t{args.task}_s{args.seed}"
       output_dir = Path(args.output_dir or f"logs/myrobot/{recipe_tag}")
       prompt_vars = {"suite": args.suite, "task": args.task, "seed": args.seed}
       return RunConfig(
           recipe_tag=recipe_tag,
           output_dir=output_dir,
           prompt_vars=prompt_vars,
           task_desc={"suite": args.suite, "task": args.task, "seed": args.seed},
       )

Key ``RunConfig`` fields:

- ``recipe_tag``: per-run tag used in recipe paths, planner logs, and transcripts.
- ``output_dir``: run working directory initialized by ``init_output_dir``.
- ``prompt_vars``: template variables forwarded to ``PromptBundle.render``.
- ``task_desc``: task-identifying dictionary written verbatim to the transcript.
- ``mcp_servers``: optional tuple of robot-owned MCP servers (parsed with
  ``parse_mcp_servers``), merged with ``--mcp-config`` at runtime (see
  :ref:`external-mcp-servers`).

.. _add-robot-runtime:

6. Runtime Initialization (``_init_runtime``)
---------------------------------------------

``_init_runtime(args, output_dir, dashboard_events, components)`` returns
``(owned_daemons, runtime_kwargs)``:

- ``owned_daemons``: only ``ProcessDaemon`` subprocesses spawned by this run.
  Never include external ``--env-endpoint`` / ``--am-endpoint`` services here.
- ``runtime_kwargs``: dictionary passed to ``get_toolkit`` (typically
  ``{"env": MyEnvClient(...), "model": MyModelClient(...)}``).
- ``components``: ``None`` in CLI mode (start all services), or an explicit
  subset from Dashboard (first ``scope: "shared"``, then ``scope: "unique"``
  per TaskRun; for LIBERO, ``{"vla", "sam3"}`` then ``{"env"}``).

Validate unknown component names before spawning anything. Wrap service
spawners and readiness checks with ``rpent.robots.runtime.try_spawn_server``
and ``try_wait_server`` so Dashboard events and partial-startup cleanup stay
consistent; start multiple slow local services before waiting on them so
initialization overlaps (see ``robots/libero/robot_spec.py`` and
``robots/robocasa/robot_spec.py``):

.. code-block:: python

   from rpent.robots.runtime import try_spawn_server, try_wait_server

   def _init_runtime(args, output_dir, dashboard_events, components):
       selected = {"env", "model"} if components is None else set(components)
       daemons, runtime_kwargs = [], {}

       if "env" in selected:
           env_handle = try_spawn_server(
               lambda: spawn_env_server(args, output_dir),
               daemons,
               dashboard_events=dashboard_events,
               component="env",
           )
           runtime_kwargs["env"] = try_wait_server(
               lambda: connect_env_client(env_handle),
               daemons,
               dashboard_events=dashboard_events,
               component="env",
           )
       return daemons, runtime_kwargs

.. _add-robot-testing:

7. Tests and Verification
-------------------------

Every new robot integration requires two test layers (see :doc:`testing` for
full commands and CI scheduling):

1. **Offline CPU unit tests** (``tests/unit_tests/robots/<name>/``): test CLI
   parsing, ``RunConfig``, prompts, tool schemas/dispatch, and runtime
   startup/cleanup using fakes or local loopback servers—no GPU or simulator
   required:

   .. code-block:: bash

      pytest tests/unit_tests/robots/<name> -v
      ./tests/tooling/run.sh layout

2. **Declarative GPU end-to-end suite**
   (``tests/e2e_tests/suites/<name>.toml``): declare the install component,
   shared asset/model paths, sample tool arguments, and one ``[[cases]]`` entry
   per action-model backend (see ``tests/e2e_tests/suites/libero.toml``). The
   shared runner (``tests/e2e_tests/runner.py`` and ``test_suites.py``) drives
   the public CLI with a tool-traversing ``FunctionModel`` to verify that:

   - Every advertised tool executes once without error, followed by ``finish``
     (recorded in ``tool-coverage.json``).
   - At least one real environment action runs without error in ``states.json``,
     expected observation artifacts exist, and all owned daemons exit cleanly.
   - Missing optional checkpoints or endpoints skip only the affected case.
     This bounded integration check does not require native task success.

Optional Capabilities
---------------------

.. dropdown:: Save a Benchmark Result File (``RobotSpec.finalize_run``)

   Register ``RobotSpec(..., finalize_run=_finalize_run)`` to write a per-run
   result file after cleanup. Both CLI and Dashboard runners pass a
   ``RunFinalizationContext`` containing ``environment_success`` (captured
   before toolkit close), ``stop_reason``, ``cancelled_reason``,
   ``agent_error``, and ``stop_info``:

   .. code-block:: python

      from rpent.evaluation import RunFinalizationContext, write_json_atomic

      def _finalize_run(context: RunFinalizationContext):
          return write_json_atomic(
              context.output_dir / "result.json",
              {
                  "robot": context.robot_name,
                  "task": dict(context.task_desc),
                  "success": context.environment_success,
                  "stop_reason": context.stop_reason,
                  "cancelled_reason": context.cancelled_reason,
              },
          )

   Keep benchmark manifests and aggregation logic inside the robot package. For
   a benchmark that also records ``finish`` acceptance and operator decisions,
   see :doc:`../simulators/libero`.

.. dropdown:: Support Code as Policy and ``--no-am``

   Existing robot tools work with ``--policy-mode code`` automatically; set
   ``PromptBundle.code_system`` for robot-specific Code as Policy instructions.

   To also support running without an action model (``--no-am``):

   1. Set ``RobotSpec.supports_no_am = True``.
   2. Resolve the optional model with
      ``rpent.components.models.backends.select_optional_am``, tag the model
      entry in ``resolve_dashboard``'s ``runtime_components`` with
      ``"role": "action_model"``, and filter services with
      ``rpent.robots.runtime.select_runtime_components``.
   3. Pass ``action_model_available=am_client is not None`` to
      ``Toolkit.__init__`` and decorate model-dependent tools with
      ``@tool(requires_action_model=True)`` so ``Toolkit`` hides them when no
      action model is connected.

   .. code-block:: python

      # inside _init_runtime(...) in robot_spec.py
      am_config = select_optional_am(args, "myrobot")
      selected = select_runtime_components(args, dashboard_spec["runtime_components"])

      # toolkit.py
      class MyRobotToolkit(Toolkit):
          def __init__(self, ..., am_client=None):
              super().__init__(..., action_model_available=am_client is not None)

          @tool(requires_action_model=True)
          def vla_act(self, instruction: str) -> ToolResult:
              ...

   Verify with ``--policy-mode code --no-am`` (see
   :doc:`../guides/code_as_policy`, ``robots/libero/robot_spec.py``, and
   ``robots/robodojo/robot_spec.py``).

.. dropdown:: Customize External MCP Registration

   RPent automatically attaches every server from ``--mcp-config`` and
   ``RunConfig.mcp_servers`` after ``get_toolkit`` returns (see
   :ref:`external-mcp-servers`). To restrict exposed tools or require exclusive
   robot synchronization (``sync_with_robot=True``, which triggers
   ``get_env_state`` and stores the remote response under ``tool_result``),
   call ``Toolkit.add_mcp_tools`` inside ``get_toolkit``:

   .. code-block:: python

      def get_toolkit(*, runtime_kwargs, dashboard_events, config):
          from rpent.session.env_state import EnvState

          memory = None
          if config.use_memory:
              memory = MemoryManager(
                  root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
              )
          toolkit = MyRobotToolkit(
              runtime_kwargs=runtime_kwargs,
              dashboard_events=dashboard_events,
              state=EnvState(config.output_dir),
              memory=memory,
          )
          if any(server.name == "dock" for server in config.mcp_servers):
              toolkit.add_mcp_tools(
                  config.mcp_servers,
                  tools={"dock": ["set_charging_dock", "read_battery"]},
                  sync_with_robot=True,
              )
          return toolkit

   Automatic attachment skips servers already registered via ``add_mcp_tools``;
   referencing an undeclared server or excluded tool raises ``ValueError``.
