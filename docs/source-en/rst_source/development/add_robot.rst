Add a Robot or Simulator
========================

This guide walks through what you need to write to plug a new physical /
simulated robot into RPent's LLM-in-the-loop runner. Use
``robots/libero/`` as the worked reference.

Integration Guidelines
----------------------

- **Reuse RPent abstractions.** Prefer existing Env, VLA, runtime, and memory
  components such as ``BaseEnvClient``, ``BaseEnvFacade``,
  ``BaseVLAClient``, ``BaseVLAFacade``, and ``MemoryManager``.
- **Prefer RLinf Env, VLA, or WAM implementations.** If RLinf already supports
  the required component, keep RPent as a thin adapter where possible.
- **Stay consistent with existing robot integrations where possible.**
  Follow the existing ``RobotSpec``, Prompt, Toolkit, and runtime patterns
  instead of introducing a new shared mechanism for one robot.
- **Explain when reuse is not possible.** If an existing RPent or RLinf
  Env / VLA cannot be reused, explain why in the PR description or open an
  issue so the existing abstraction can be improved.

Integration Steps
-----------------

For the overall process layout, service responsibilities, and communication
model, see :doc:`System Design <architecture>`. This guide focuses on the
extension points required to add a robot. Complete them in the following
order:

1. Register the ``RobotSpec`` and toolkit factory in the
   :ref:`entry point <add-robot-entry>` and declare ``component.toml``.
2. Implement :ref:`env_client and env_server <add-robot-env-rpc>`. To
   integrate a VLA service and model client, see :ref:`Add a VLA (or other
   model-based primitive) <add-primitive-model-based>`.
3. :ref:`Define the prompts <add-robot-prompts>`.
4. :ref:`Implement the toolkit and primitives <add-robot-toolkit>`.
5. :ref:`Register robot arguments and build RunConfig
   <add-robot-config>`.
6. Implement the :ref:`runtime hook <add-robot-runtime>`. The same hook starts
   the complete runtime for normal CLI runs or a selected component subset for
   the Dashboard.
7. Add :ref:`offline CPU unit tests and a declarative GPU end-to-end suite
   <add-robot-testing>` (``tests/e2e_tests/suites/<name>.toml``).

.. _add-robot-entry:

Entry Point and Component Manifest
----------------------------------

A robot is a component: a directory under ``robots/`` plus a ``component.toml``
that tells ``rpent-install`` how to install it. For a new robot named
``myrobot``, use this directory layout:

.. code-block:: text

   robots/myrobot/
       component.toml          # name, probe, python, requires, dependencies
       __init__.py             # lazy package entry point
       robot_spec.py           # RobotSpec, factories, Dashboard spec, runtime hooks
       env_client.py           # MyEnvClient — agent-side RPC stub (§1)
       prompt_bundle.py        # system_prompt()/user_prompt() factories (§2)
       prompts/                # robot-specific prompt supplements (§2)
       toolkit.py              # MyRobotToolkit + primitives + tool definitions (§3)

   components/sim/mysim/       # shared simulator component (when adding a simulator)
       component.toml          # name = "sim-mysim", simulator dependencies
       env_server.py           # server-side facade + RPC server (§1)

``robots/myrobot/component.toml`` declares what ``rpent-install`` reads:

.. code-block:: toml

   schema = 2
   name = "robot-myrobot"
   probe = "robots.myrobot"
   planner = true
   python = ">=3.10,<3.13"
   requires = ["sim-mysim", "model-mymodel"]

   dependencies = []

Simulator packages (such as ``dependencies = ["my-simulator==1.2"]``) and
``env_server.py`` belong in ``components/sim/<name>/`` so the simulator can be
shared across robots; place ``env_server.py`` and hardware-specific
``dependencies`` directly in ``robots/<name>/`` only for real-robot drivers
that have no shared simulator component.

Every environment targets Linux ``x86_64``, so manifests omit any platform
field. The supported manifest fields are listed below:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Field
     - Purpose
   * - ``schema``
     - Manifest format version (``2``).
   * - ``name``
     - Must be ``robot-<dir>`` so the prefix identifies the component kind and
       its directory location.
   * - ``probe``
     - Importable package checked by ``rpent-install install`` and ``doctor``
       along with ``robot_spec`` and ``env_client`` to verify that runtime
       dependencies are present.
   * - ``planner``
     - Set ``planner = true`` when the robot imports the planner layer so the
       environment installs ``rpent[planner]`` on top of ``rpent``; omit it for
       simulator or model services that run without the planner stack.
   * - ``python``
     - Supported Python version range (for example ``">=3.10,<3.13"``);
       ``rpent-install`` selects the newest minor accepted by all components in
       the environment.
   * - ``requires``
     - Other components installed into the same environment (typically the
       robot's simulator, model services, and tools).
   * - ``dependencies``
     - Python requirements specific to this robot. Dependencies shared by
       multiple components belong in ``components/infra/``.
   * - ``imports``
     - Optional list of sibling robots whose code this robot imports directly.
       One of the two must declare the other in ``requires`` so both are
       installed together. Toolkits and model services share a contract rather
       than importing each other.
   * - ``external_runtime``
     - Set ``external_runtime = true`` on ``model-*`` components that install
       only the RPent RPC adapter with empty ``dependencies`` and expect the
       model server to run in a separate environment. ``rpent-install list``
       (or ``rpent list``) tags these components with ``[external runtime]``.

``__init__.py`` is the package entry point and must stay lazy. Importing
``robots.<name>`` during CLI argument parsing (``rpent --robot <name> --help``),
component probing (``rpent-install doctor``), or layout checks must not eagerly
pull in optional simulator or model packages. Export the factories through
``__getattr__``:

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

The registry in ``rpent/robots/base.py`` imports ``robots.<name>`` on demand
and calls these two functions:

.. code-block:: python

   # robots/myrobot/robot_spec.py
   from rpent.dashboard.events import DashboardEventSink
   from rpent.memory import MemoryManager
   from rpent.robots.robot_spec import RobotSpec, RunConfig
   from rpent.robots.prompt_bundle import PromptBundle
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
       from robots.myrobot.toolkit import MyRobotToolkit
       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       return MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           memory=memory,
       )

   def _add_cli_args(parser, use_dashboard) -> None:
       """Register robot flags on the shared parser. See §4."""
       ...

   def _parse_config(args) -> RunConfig:
       """Validate final `args`, return a RunConfig. See §4."""
       ...

   def _init_runtime(
       args,
       output_dir,
       dashboard_events: DashboardEventSink,
       components: set[str] | None,
   ):
       """Initialize all runtime components, or only the selected subset.

       Returns (daemons, runtime_kwargs). See §5.
       """
       ...

``resolve_dashboard`` is an optional callback. Leave it as ``None`` if the
environment does not support Dashboard control. Otherwise, return a spec defined
in the robot package: its ``task`` section describes the command, validated fields, display
template, and output slug; robot-specific Session settings remain normal CLI
arguments; ``runtime_components`` describes service rows;
and ``primitives`` is the ordered allowlist of Toolkit actions displayed and
executable as Dashboard controls. Camera tabs are discovered from the PNG
artifacts in each recorded step. Keep task suggestions in the spec so
importing the robot does not require simulator packages. See
``robots/libero/robot_spec.py`` for the reference shape.

The callback receives the parsed session arguments, so it can select components
based on options such as ``--am-backend``. For a fixed layout, return the static
spec as in the example above. Physical environment checks and Dashboard startup
both call ``resolve_dashboard(args)``.

``prepare_prompt_vars`` is an optional hook that refines prompt variables after
``init_runtime`` has connected to the task, for example to list the tools the
connected service actually registers. The returned mapping is merged over
``RunConfig.prompt_vars`` for both the user- and system-prompt renders; the
interactive CLI keeps its earlier user render as the editable default of the
first prompt. If ``get_toolkit`` reads one of these values, derive it from the
same runtime source so the prompt and the toolkit describe one tool set.

That's the entire registration step — ``_resolve_robot(name)`` does an
``importlib.import_module(f"robots.{name}")``, so dropping the package under
``robots/`` on disk is enough. No central list to update.

The sections below describe what each referenced module must contain.
``_add_cli_args`` / ``_parse_config`` are covered in §4 and the runtime hook
in §5.

.. _add-robot-env-rpc:

1. ``env_client.py`` + ``env_server.py``
-----------------------------------------

These files connect the agent process to ``env_server``. The client converts
method calls into RPC requests, and ``env_server`` handles those requests.

1.1 Env Client (agent Side)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`rpent.components.env.client.BaseEnvClient`. It already
validates ``env.get_env_meta`` at startup, performs the initial reset, caches
``last_obs``, and implements the common ``reset``, ``step``, ``chunk_step``,
``render_camera``, ``get_camera_meta``, and ``get_task_language`` RPCs.
Add only environment-specific methods, and extend the timeout table when an
extension needs its own timeout. Keep RPC names stable — the server-side
facade registers each name explicitly.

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

1.2 Env Server (server Side)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Mirror the client's API in a facade class on the server side (e.g.
``MyEnvFacade``). Subclass
:class:`rpent.components.env.facade.BaseEnvFacade`; it provides the common RPC
routes and read/write dispatch locking. Implement the common environment
methods and extend ``_register_rpc`` for environment-specific routes. Methods
take the same positional / keyword arguments the client sends and return
transport-supported Python / NumPy values (not torch — the agent side does not
import torch).

.. code-block:: python

   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(BaseEnvFacade):
       def __init__(self, env, meta):
           self._env = env
           self._meta = meta
           super().__init__()

       def _register_rpc(self):
           super()._register_rpc()
           # Custom methods must be registered explicitly
           self._rpc["env.custom_method"] = self.custom_method

       # Abstract methods required by BaseEnvFacade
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

``BaseEnvFacade`` registers common routes through ``_register_rpc`` and
serializes state-changing calls with its read/write lock. Add a route to
``_readonly_methods`` only when it is genuinely safe to run concurrently with
other reads. The inherited ``RpcFacade.serve`` handles transport binding (HTTP
or socket), ``healthz`` / ``shutdown``, parent-death detection, and clean
teardown.

1.3 Integrate an External Evaluator (Optional Alternative)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This section applies only to simulators whose official evaluation client owns the episode loop; skip it if you drive the simulator with ``env_server.py``. In this mode, connect RPent as the policy side, following ``robots/robodojo/xpolicylab/`` (entry point ``__main__.py``, bridge ``bridge.py``): exchange observations and actions over the `XPolicyLab <https://github.com/XPolicyLab/XPolicyLab>`_ WebSocket interface, and wait for the observed step counter to advance before reporting tool completion. When an episode ends, cancel pending planner work via ``PlannerCancellation`` so stale actions cannot spill into the next episode. In RoboDojo, the policy process runs only planning and local cuRobo motion planning, so start VPP2 and SAM3 ahead of time as standalone services; see :ref:`robodojo-experiment-reproduction` for the full setup.

.. _add-robot-prompts:

2. ``prompt_bundle.py``
-----------------------

This module builds the system and user prompts for each run mode and planner.
Define ``system_prompt(variables)`` and ``user_prompt(variables)`` here, and
register them with ``PromptBundle(system=system_prompt, user=user_prompt)`` in
``robot_spec.py`` (see the entry point above). Every planner (API loop, Claude
Code, Codex) shares one prompt: refer to tools by their bare names
(``move_to``, ``view_env_state``) instead of maintaining separate CLI and API
copies.

For manipulation robots that use layered memory and observation-driven action
loops, reuse the shared workflow in ``rpent/prompt/``: call
``rpent/prompt/evaluate.py`` for evaluation, ``rpent/prompt/explore.py`` for
exploration, and ``user_prompt`` from ``rpent/prompt/workflow.py`` for the user
prompt (see ``robots/libero/``, ``robots/robocasa/``, and ``robots/robotwin/``).
Omitting a section keyword argument keeps the shared default, passing a
robot-specific ``PromptNode`` (a string, ``BulletList``, or ``Numbered``)
appends it after the shared text, and passing ``None`` omits that section. The
illustrative sketch below assumes the ``robots/<robot>/prompts/`` split
described in the module-layout dropdown:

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

``PromptBundle.render`` passes merged render variables
(``Mapping[str, object] | None``) to each factory, assembles the returned
``dict[str, PromptNode]`` sections, and fills ``{{placeholder}}`` fields.
Variables merge in three steps (later keys override earlier ones):

- ``RunConfig.prompt_vars`` from ``parse_config``: robot-defined fields such as
  ``mode`` (``"eval"`` or ``"explore"``), ``policy_backend``, ``task_name``,
  ``seed``, ``memory_dir``, and ``recipe_tag``. In exploration mode, seed
  initial ``session_number`` and ``session_max`` values here if templates
  reference them: the CLI only injects updated values on continuation sessions
  (``session_number > 1``), whereas the Dashboard injects them on every
  ``system`` render.
- Runner-injected fields: ``output_dir`` before rendering, plus the exploration
  ``session_number`` and ``session_max`` updates above.
- ``prepare_prompt_vars`` overrides returned by the robot's hook, if any.

Undefined placeholders raise ``KeyError`` instead of rendering an empty string.

When ``policy_mode == "code"``, RPent always reuses ``PromptBundle.code_system``
as the ``Robot operating knowledge`` section. Only the outer base prompt changes
with ``--context-strategy``: ``default`` (where the planner manages its own
conversation history) uses the standard Code as Policy base prompt, while
``reconstructed_history`` (where RPent rebuilds each turn's prompt from
structured execution history) uses the stateless base prompt (see
:ref:`code-as-policy-stateless`).

.. dropdown:: Shared Workflow Sections and Keyword Arguments

   ``rpent/prompt/workflow.py`` defines seven sections in order, each paired
   with one keyword argument on ``system_prompt(...)``:

   .. list-table::
      :header-rows: 1
      :widths: 28 24 48

      * - Section
        - Keyword argument
        - Purpose
      * - ``ROLE AND TASK``
        - ``role``
        - Identify the goal and the evidence needed to establish success.
      * - ``RUNTIME AND SAFETY``
        - ``runtime``
        - Restrict control to registered tools and authorized data.
      * - ``INITIALIZATION AND MEMORY``
        - ``initialization``
        - Specify startup checks and memory read order.
      * - ``PERCEPTION AND LOCALIZATION``
        - ``perception``
        - Explain how to identify and localize targets.
      * - ``ACTION AND VERIFICATION``
        - ``action``
        - Choose an action and verify its physical effect.
      * - ``RECOVERY AND BUDGET``
        - ``recovery``
        - Decide when to correct, retry, or stop within the remaining budget.
      * - ``SUCCESS AND REPORTING``
        - ``success``
        - Check the environment verdict and record the outcome.

.. dropdown:: Module Layout and Custom Section Dictionaries

   Split robot-specific prompt text under ``robots/<robot>/prompts/`` by
   responsibility:

   - ``evaluate.py``: robot-specific role (``ROLE``), perception, action,
     recovery, and evaluation close-out rules (plus per-backend action helpers
     when the robot supports multiple action models).
   - ``explore.py``: exploration recovery (``RECOVERY``), close-out
     (``SUCCESS``), startup instructions (``BEGIN``), pre-reset handoff notes,
     and arguments passed to ``proposal_frontmatter`` for memory proposals.
   - ``user.py``: per-run ``TASK`` metadata and evaluation ``BEGIN`` startup
     instructions.

   If a robot does not fit ``rpent/prompt/workflow.py`` (for example, a compact
   WAM prompt or a non-manipulation task), return a custom
   ``dict[str, PromptNode]`` directly; custom trees can compose lists with
   ``BulletList`` and ``Numbered`` from ``rpent.prompt.utils``.

.. _add-robot-toolkit:

3. ``toolkit.py``
------------------

This module owns the tool schemas, primitives, per-step state records, and
the list of tools available through MCP. LIBERO splits these between
``tools.py`` and ``toolkit.py``; a new robot may keep them in one
``toolkit.py`` module.

A toolkit module typically contains four pieces:

**Primitives class** (e.g. ``MyRobotPrimitives``) — a Python object owned
by the toolkit. It holds the ``EnvClient``, the VLA ``model`` client, and any
state needed for the current run. It exposes one method per primitive tool
(``move_to``, ``pi0_pick``, ``release``, …), with each method returning a
``ToolResult`` with log data and optional PNG images.

**Tool definitions and handlers** — functions and methods decorated with
``@tool``. Type annotations and Google-style docstrings define their schemas and
descriptions, including readers such as ``view_env_state`` and ``back_project``.

**Per-step state dump** — ``dump_state(driver, env_state, log)`` opens
``env_state.record_step(...)`` and receives the allocated step index; the
``StepRecord`` is appended and committed immediately. Save large observations
through ``env_state.save(...)`` — inside a ``record_step`` block the ``step``
argument may be omitted (it defaults to the new step), pass an explicit
``step=<int>`` to target a different step, and ``step=None`` for run-level
artifacts. ``EnvState`` adds every successfully saved base name to the step's
flat ``artifacts`` set automatically. Readers use the canonical artifact
filenames rather than maintaining a parallel observation index.

**Toolkit class** — subclass ``rpent.tools.toolkit.Toolkit``:

- Pass ``memory`` (``MemoryManager | None``) and ``state`` to
  ``super().__init__(...)``. Construct the manager when ``config.use_memory``
  is true. Configure ``memory_access`` and ``inbox_cell_tag`` on the manager.
  Eval uses read-only memory by default.
- build the primitives in ``__init__`` through a custom initialization
  helper (named ``init_primitives`` in LIBERO; it calls
  ``EnvState.reset()``, constructs the primitives, and dumps step 0),
- register bound tools with ``self.add_tools(iter_tools(self._primitives))``
  or ``self.add_tool(definition)``. Use ``definition.with_handler(...)`` to
  bind internal resources or execution guards; Toolkit captures post-action state,
- override ``close()`` to save remaining agent-side artifacts through
  ``EnvState`` (for example ``state.save("episode.mp4", frames, step=None)``).

``runtime_kwargs`` (forwarded from ``robot_spec.py:get_toolkit``) is the dict
the toolkit passes verbatim to your primitives' ``__init__`` — typically
``{"env": MyEnvClient(...), "model": VLAClient(...), ...}``.

.. _add-robot-move-to:

Shared Motion Controllers (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The controllers in ``rpent/tools/motion/`` validate targets and check whether
the arm or gripper reached them. Your robot's ``move_to`` tool reports the
outcome in ``ToolResult.data`` under ``reached`` and ``move_status``.

Use ``servo_move_to`` for closed-loop Cartesian servoing and
``planned_move_to`` for joint-space motion planning. For closed-loop continuous
gripper control, use ``servo_gripper`` from ``rpent.tools.motion`` with
explicit caller-unit tolerances (``opening_tol`` and optional
``settle_steps``/``settle_opening``).

.. dropdown:: Implement and test ``move_to``

   1. In your robot's ``move_to`` method, call the controller with the
      callbacks it needs. Use ``functools.partial`` for values that stay fixed
      during a move, such as the selected arm or gripper command. Callbacks
      that need robot state should read the latest observation when called.

      **Closed-loop servoing**

      Pass the world-frame target ``xyz``, step limit ``max_steps`` and
      position tolerance ``pos_tol`` to ``servo_move_to``. Use meters for
      both ``xyz`` and ``pos_tol``.

      .. list-table::
         :header-rows: 1
         :widths: 38 62

         * - Callback
           - Contract
         * - ``read_position()``
           - Return the end effector's world position ``[x, y, z]`` in meters.
         * - ``step_towards(error, yaw_error)``
           - Compute and execute one action from the position and optional
             yaw errors. Handle step clipping, frame transforms, cancellation
             checks and ``env.step`` here.
         * - ``is_done()`` (optional)
           - Return ``True`` if the episode has ended.
         * - ``read_yaw_error()`` (optional)
           - Return the signed yaw error in radians or ``None`` if yaw is
             undefined.

      For full pose control, replace ``read_position`` and ``read_yaw_error``
      with ``read_pose``. Return the current position and 3×3 rotation matrix
      as a pair from a single observation. Pass the target position and
      rotation matrix to ``servo_move_to`` as ``xyz`` and ``rotation``.
      Set either target to ``None`` to hold that component at its initial value.

      ``step_towards`` receives the position error and a rotation vector, both
      in the same frame as the pose returned by ``read_pose()``.
      The vector's length is the angular error in radians. The orientation
      tolerance ``rot_tol`` defaults to 0.02 radians.

      To check for settling or stalls, import ``ServoConvergence`` from
      ``rpent.tools.motion`` and pass an instance as ``convergence``.
      You can reuse the same configuration across moves.

      This example controls position only. Define the callbacks as methods
      of your primitives class.
      For working implementations, see
      ``robots/libero/tools.py`` and ``robots/robocasa/primitives.py``.

      .. code-block:: python

         from rpent.tools import ToolResult, tool
         from rpent.tools.motion import servo_move_to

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
                     read_position=self._read_position,
                     step_towards=self._step_towards,
                     max_steps=max_steps,
                     pos_tol=tol,
                     is_done=self._episode_ended,
                 )
                 return ToolResult(
                     data={
                         "reached": outcome.reached,
                         "move_status": outcome.status,
                         "steps_used": outcome.steps_used,
                         "final_dist_m": outcome.position_error_m,
                     }
                 )

      **Motion planning**

      Call ``planned_move_to`` with the world-frame target ``xyz`` in meters
      and orientation ``quat`` in ``[qw, qx, qy, qz]`` order. Pass ``None``
      for ``quat`` to keep the current orientation.

      The required keyword argument ``substeps`` limits the number of
      waypoints passed to ``execute_path``. Set it to ``0`` to keep the full path.

      .. list-table::
         :header-rows: 1
         :widths: 38 62

         * - Callback
           - Contract
         * - ``read_pose()``
           - Return the end effector's world pose as a NumPy array
             ``[x, y, z, qw, qx, qy, qz]``.
         * - ``plan_path(target_pose)``
           - Return a dictionary with ``status``. If ``status`` is
             ``"Success"``, include ``position``, an ``[N, D]`` array
             of N waypoints with D joint positions each.
         * - ``execute_path(waypoints)``
           - Execute the sampled path and return ``(ToolResult, episode_ended)``.
             Set ``ToolResult.data["completed"]`` to indicate whether the
             entire path ran.
         * - ``check_cancelled()``
           - Raise if cancellation was requested. The controller calls this
             before and after planning.

      The controller adds the planning status, sampled waypoint count
      (``waypoints``), final pose errors, ``reached`` and ``move_status`` to the
      ``ToolResult`` returned by ``execute_path``. The controller keeps this
      result even if a cancellation arrives later.

      The position tolerance ``pos_tol`` defaults to 0.02 m and the
      orientation tolerance ``rot_tol`` to 0.1 rad. Both must be finite and
      positive. The controller sets ``reached`` to ``True`` only if the
      entire path ran and both final errors are within tolerance.
      See ``robots/robotwin/primitives.py`` and ``robots/robodojo/primitives.py``.

   2. Add offline unit tests under ``tests/unit_tests/robots/<name>/`` for
      arrival, episode termination and cancellation through ``move_to``.
      For servoing, test the step limit and any settling or stall checks.
      For planning, test the waypoint limit.
      See ``tests/unit_tests/robots/robocasa/test_move_to_contracts.py`` and
      ``tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py``.

Shared Spatial Helpers (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``rpent.spatial.orientation`` for quaternions, rotation vectors and yaw.
For pose conversions in ``rpent.spatial.transforms``, pass the robot's
quaternion order as ``quat_order="wxyz"`` or ``quat_order="xyzw"``.

To compute world coordinates for each pixel, pass the depth map in meters,
camera intrinsics and camera-to-world matrix to
``rpent.spatial.projection.world_from_depth``. Set ``camera_axes`` to
``"opencv"`` or ``"opengl"`` to match the camera axes used by the matrix.

Shared Exploration Budget and Video Recording (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``AttemptBudget`` from ``rpent.tools.exploration`` to track exploration
attempts in a session, and pair it with ``exploration_finish_refusal`` and
``exploration_reset_refusal`` for standard exploration ``finish`` and ``reset``
guards. Pass ``initial_attempt=0`` or ``initial_session_attempt=0`` when the
first attempt starts after an explicit reset.

Use ``EpisodeVideoRecorder`` from ``rpent.session.video`` to save per-action
Dashboard clips and ``episode.mp4``. Your primitives class must expose
``start_recording``, ``recorded_frame_count``, ``frame_slice``, and
``stop_recording``. On the recorder, call ``start`` after initializing
primitives, ``take_clip_start`` before and ``save_action_clip`` after each
step's state capture, and ``save_episode_video`` in ``close``.

Customizing External MCP Registration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, RPent registers every server from ``--mcp-config`` (a YAML file
path) and ``RunConfig.mcp_servers`` automatically after ``get_toolkit`` returns,
so most robots need no extra code (see :ref:`external-mcp-servers`). To
restrict a server to specific tools or force ``sync_with_robot=True``, call
``Toolkit.add_mcp_tools`` before returning from ``get_toolkit``:

.. code-block:: python

   def get_toolkit(*, runtime_kwargs, dashboard_events, config):
       memory = None
       if config.use_memory:
           memory = MemoryManager(
               root=config.prompt_vars.get("memory_dir") or get_memory_dir("myrobot"),
           )
       toolkit = MyRobotToolkit(
           runtime_kwargs=runtime_kwargs,
           dashboard_events=dashboard_events,
           memory=memory,
       )
       if any(server.name == "dock" for server in config.mcp_servers):
           toolkit.add_mcp_tools(
               config.mcp_servers,
               tools={"dock": ["set_charging_dock", "read_battery"]},
               sync_with_robot=True,
           )
       return toolkit

Automatic attachment skips any server already registered through
``add_mcp_tools`` so tools are never duplicated. Calling ``add_mcp_tools`` for
an undeclared server or a tool excluded by the server's YAML ``tools`` list
raises ``ValueError``. Setting ``sync_with_robot=True`` runs those tools
mutually exclusively with robot actions, triggers ``get_env_state``, and
preserves the remote response under ``tool_result``.

Conventions Worth Keeping
-------------------------

- ``output_dir`` is the working directory that the runner creates for each
  run. Environment observations are owned by ``EnvState``; callers use logical
  base names and never construct storage paths. Transcripts and other
  run-management outputs share the same run directory.
- Tools expose ``name``, ``description``, and ``input_schema``. Each planner
  adapts registered tools to its model interface.
- Server-side return values must be picklable and torch-free.
- Each primitive tool dumps a fresh state snapshot after running so the next
  ``view_env_state`` call reflects the post-action world.
- Treat ``dump_state`` as the source of truth for what the agent sees — any new
  modality (e.g. tactile, force) goes through it.

.. _add-robot-config:

4. ``_add_cli_args`` + ``_parse_config`` (runner Hooks)
-------------------------------------------------------

Robot-specific CLI arguments enter ``rpent/cli/main.py`` through two
hooks and participate in the final argparse pass:

**``_add_cli_args(parser, use_dashboard) -> None``.** Register the
robot's arguments on the shared parser created by main.py.
``use_dashboard`` determines whether normally required arguments remain
optional. For each Dashboard TaskRun, the robot's Dashboard task command
supplies the fields declared by its spec before ``parse_config`` runs. main.py
calls this hook before ``parser.parse_args()``, so argparse's usage and error
output includes the robot arguments.

**``_parse_config(args) -> RunConfig``.** In normal CLI mode, this is called
after ``parser.parse_args()``. In Dashboard mode, it is called for each
TaskRun after the requested fields have been copied to the task arguments. It
validates those fields and returns a
:class:`~rpent.robots.RunConfig`:

- ``recipe_tag`` — robot's per-run tag, used in the recipe path, planner CLI
  output files, and the transcript's ``recipe_tag`` field (LIBERO:
  ``f"{suite.replace('libero_', '')}_t{task}_s{seed}"``).
- ``output_dir`` — path to the working directory for this run (main.py then
  calls ``init_output_dir`` to create it and configure logging).
- ``prompt_vars`` — dict passed to ``PromptBundle.render`` (typically the run
  identifiers plus anything else the prompts reference).
- ``task_desc`` — robot-specific dict of task-identifying fields, written into
  the transcript JSON record verbatim (LIBERO:
  ``{"suite": ..., "task": ..., "seed": ...}``).
- ``mcp_servers`` — optional tuple of robot-owned MCP servers (parsed with
  ``parse_mcp_servers``), merged at runtime with
  the servers loaded from the ``--mcp-config`` YAML file; see
  :ref:`external-mcp-servers`.

.. code-block:: python

   def _add_cli_args(parser, use_dashboard) -> None:
       required = not use_dashboard
       parser.add_argument("--suite", default=None, required=required)
       parser.add_argument("--task", type=int, default=None, required=required)
       # ... other robot-specific flags ...

   def _parse_config(args) -> RunConfig:
       if not args.suite: raise ValueError("--suite is required")
       # ... derive recipe_tag, output_dir, and prompt_vars ...
       return RunConfig(
           recipe_tag=recipe_tag,
           output_dir=output_dir,
           prompt_vars=prompt_vars,
           task_desc={"suite": args.suite, "task": args.task, "seed": args.seed},
       )

.. _add-robot-runtime:

5. Runtime Initialization Hook
------------------------------

``init_runtime`` returns ``(owned_daemons, runtime_kwargs)``:

- ``owned_daemons: list[ProcessDaemon]`` contains only subprocesses started
  by this process. The active runner stops them during cleanup. A client for an
  external endpoint must not add that external service to this list.
- ``runtime_kwargs: dict`` is passed to the toolkit constructor, which
  forwards it to the primitives' ``__init__``. A complete set commonly
  contains ``{"env": MyEnvClient(...), "model": VLAClient(...)}`` plus any
  supporting clients.

The fourth argument, ``components``, selects which named services to
initialize. ``None`` means all services and is what the normal CLI passes.
The Dashboard derives two subsets from ``dashboard.runtime_components``. Every
component declares either ``scope: "shared"`` or ``scope: "unique"`` explicitly.
The Dashboard initializes shared components once, then initializes unique
components for every fresh environment instance. It calls this same hook for
both subsets and merges the returned ``runtime_kwargs`` dictionaries. For
LIBERO, the subsets are ``{"vla", "sam3"}`` and ``{"env"}``.

An implementation should reject unknown component names before starting
anything. When several selected local services are expensive to initialize,
start them all before waiting for readiness so their initialization can
overlap. See ``robots/libero/robot_spec.py`` for the ordered component registry
used by the reference implementation.

Endpoint parsing (``--env-endpoint``, ``--am-endpoint``, and LIBERO's
``--sam3-endpoint``) and robot-specific server commands belong in the
hook that owns the corresponding service. Wrap those spawners with
``rpent.robots.runtime.try_spawn_server`` and ``try_wait_server`` so status
events, readiness failures, and owned-daemon cleanup stay consistent across
robots. The runners do not handle these environment details. See
``robots/libero/robot_spec.py`` and ``robots/robocasa/robot_spec.py`` for the
reference pattern.

Save a Run Result (Optional)
----------------------------

If your benchmark needs a result file for each run, register a callback with
``RobotSpec.finalize_run``. The CLI and Dashboard runners call it after
cleanup. Its ``RunFinalizationContext`` contains the environment verdict
captured before the toolkit closed and the reasons the run stopped.

Choose which fields to write. Read the environment verdict from
``context.environment_success``, the planner's reason from ``context.stop_reason``,
and the runner's cancellation reason, if any, from ``context.cancelled_reason``.
For cleanup failures, ``context.agent_error`` carries the diagnostic and
``context.stop_info`` gives the ``error`` category. If your file includes that
category, keep it alongside the planner's original stop reason.

This callback writes the task, its outcome and the reasons it stopped to
``result.json``. For a benchmark that also records accepted ``finish`` requests
and operator decisions, see :doc:`../simulators/libero`.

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

Register the callback as ``RobotSpec(..., finalize_run=_finalize_run)``. Keep
benchmark manifests, robot-specific runtime fields, and aggregation logic in
the robot package.

Add Code as Policy Support (Optional)
-------------------------------------

Existing robot tools work in ``--policy-mode code`` without changes, whether the
planner manages its own conversation history (``--context-strategy default``) or
RPent rebuilds each turn's prompt from structured execution history
(``--context-strategy reconstructed_history``). Set ``PromptBundle.code_system``
(see :ref:`add-robot-prompts`) to provide robot-specific operating knowledge.

When robot hooks (such as ``_parse_config`` or ``_init_runtime``) need to check
whether a run uses Code as Policy mode, compare ``policy_mode == "code"`` (see
``robots/libero/robot_spec.py`` and ``robots/robocasa/robot_spec.py``).

Separately, add support for ``--no-am`` if the robot can execute control
commands and return observations without an action model.

1. Set ``RobotSpec.supports_no_am=True``.
2. Use ``rpent.components.models.backends.select_optional_am`` to resolve
   the model configuration. Add ``"role": "action_model"`` to the model entry in
   ``runtime_components`` in ``resolve_dashboard``. In the runtime hook, call
   ``rpent.robots.runtime.select_runtime_components`` to select services.
3. When constructing the robot's ``Toolkit`` (via ``super().__init__``), pass
   ``action_model_available`` to indicate whether the run connected to an action
   model. Mark tools that require the model with ``@tool(requires_action_model=True)``
   so ``Toolkit`` hides them automatically when no action model is connected.

.. code-block:: python

   # robot_spec.py
   def resolve_runtime(args, dashboard_spec):
       am_config = select_optional_am(args, "myrobot")
       selected = select_runtime_components(args, dashboard_spec["runtime_components"])
       ...

   # toolkit.py
   class MyRobotToolkit(Toolkit):
       def __init__(self, ..., am_client=None):
           super().__init__(..., action_model_available=am_client is not None)

       @tool(requires_action_model=True)
       def vla_act(self, instruction: str) -> ToolResult:
           ...

Follow :doc:`../guides/code_as_policy` to run with ``--policy-mode code --no-am``.
Verify that RPent skips model startup and that native controls and
observations work. See ``robots/libero/robot_spec.py``,
``robots/libero/toolkit.py``, and ``robots/robodojo/robot_spec.py`` for examples.

.. _add-robot-rollout:

Add Online Rollout Support (Optional)
-------------------------------------

Online RL rollouts use ``RolloutToolkit`` (a ``Toolkit`` subclass in
``components/tools/rollout/``) rather than the robot's default CLI toolkit: it
exposes a compact 4-tool contract (``view_env``, ``segment``, ``back_project``,
and batched ``execute_actions``), caches RGB-D frames in memory across turns
for ``mask_id`` projection, and keeps low-level control hyperparameters locked
on the simulator side. See :ref:`rollout-planner` for how ``RolloutPlanner``
drives these episodes.

Wire a simulator in three steps (see ``robots/libero/rollout.py`` for a minimal
reference implementation):

1. **Implement a robot adapter** in ``robots/<robot>/rollout.py`` by subclassing
   ``BaseRobotAdapter`` (``components/tools/rollout/adapter.py``). The adapter
   owns only simulator state, capture, actions, and termination; RGB-D frame
   history (``ObservationStore`` in ``components/tools/rollout/store.py``),
   ``PerceptionTools``, and JSON Schema scaling are composed by
   ``RolloutToolkit``:

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Hook / attribute
        - Responsibility
      * - ``cameras`` / ``coordinates``
        - Declared camera names and the measured robot mounting frame (``Coordinates`` from ``rpent.spatial.calibration``).
      * - ``capture(camera)``
        - Return ``(rgb, depth_or_world_or_none, metadata)`` for one camera view, where the second item is 2D ``depth_m`` ``(H, W)`` in meters, 3D world coordinates ``(H, W, 3)``, or ``None``. For 2D ``depth_m``, ``metadata`` must provide intrinsics (``intrinsic_K`` or ``intrinsic_matrix``) and either ``extrinsic_cam2world`` (defaults ``camera_axes`` to ``"opencv"`` when omitted) or ``camera_to_world`` with an explicit ``camera_axes`` (``"opencv"`` or ``"opengl"``).
      * - ``robot_state()`` / ``native_success()``
        - Return current metric robot state and the simulator's native success flag.
      * - ``move_to(...)`` / ``set_gripper(...)``
        - Execute one atomic action (see the servo mixin notes below for reusing ``CartesianServoMixin``).

2. **Add model instructions and** ``open_episode``: write model-facing
   operating instructions in ``robots/<robot>/prompts/rollout.md`` and define
   the ``open_episode`` context manager in ``robots/<robot>/rollout.py``.
   Validate ``task``, ``max_episode_steps`` (``check_step_limit``), and
   render quality (``resolve_render_quality``) before entering
   ``SceneCache.use(...)``, reset the scene, and yield from ``bind_episode(...)``
   (illustrative sketch; the simulator object must expose ``get_task_language() -> str``):

   .. code-block:: python

      from contextlib import closing, contextmanager
      from pathlib import Path
      from components.tools.rollout.toolkit import bind_episode, resolve_render_quality
      from rpent.components.env.scene import SceneCache, check_step_limit


      @contextmanager
      def open_episode(
          task,
          *,
          cache: SceneCache | None = None,
          max_episode_steps=10000,
          render_quality=None,
          **options,
      ):
          check_step_limit(max_episode_steps)
          quality = resolve_render_quality(render_quality)
          key = (task["task_name"], quality)  # Validate task before touching cache.
          scene_cm = cache.use(key, lambda: make_env(key)) if cache else closing(make_env(key))
          with scene_cm as env:
              env.reset(seed=task.get("seed"))
              with bind_episode(
                  MyAdapter,
                  env,
                  Path(__file__).parent / "prompts/rollout.md",
                  init_state_id=task.get("init_state_id"),
                  max_episode_steps=max_episode_steps,
                  cache=cache,
                  **options,
              ) as kit:
                  yield kit

   ``SceneCache.use(...)`` caches and reuses the scene across episodes, closing
   it only on a key change, discard, or ``cache.close()`` (when ``cache is
   None``, ``closing`` closes the scene on exit). ``bind_episode`` closes
   ``RolloutToolkit`` and discards the cached scene when
   ``infrastructure_error`` is set. Callers that enable
   ``RolloutPlanner(max_parallel_read_calls > 1)`` should pass the same
   ``max_parallel_read_calls`` into ``kit.render_prompts(...)`` so the prompt
   matches the validator limit.

3. **Register** ``RobotSpec`` **and packaging**: set
   ``open_episode=episode_provider(__package__)`` (from ``rpent.robots.robot_spec``) in
   ``robots/<robot>/robot_spec.py``, add ``tool-rollout`` to ``requires`` in
   ``robots/<robot>/component.toml``, and add
   ``"robots.<robot>" = ["prompts/*.md"]`` under
   ``[tool.setuptools.package-data]`` in ``pyproject.toml``.

.. dropdown:: Servo mixin, SAM3 batching, perception guard, centimeter scaling, and custom toolkits

   - **Closed-loop Cartesian servo**: inherit ``CartesianServoMixin``
     (``components/tools/rollout/servo.py``), set ``_config`` and
     ``tool_rotation``, and implement ``_measure_native``, ``_pose_action``,
     and ``_step`` to get ``move_to`` and the ``_run_set_gripper`` helper
     (built on ``servo_move_to`` and ``servo_gripper`` in
     ``rpent/tools/motion/``).
   - **Batched SAM3 segmentation**: pass ``sam3_endpoint`` (RPC URL) or an
     existing ``sam3_client`` to ``open_episode(...)`` / ``bind_episode(...)``
     to enable ``segment`` and batched text queries within a parallel read-only
     turn; omit both to run without segmentation.
   - **Perception tool guard**: ``RolloutPlanner`` stays toolkit-agnostic and
     runs without a guard by default. When driving ``RolloutToolkit`` with
     ``RolloutPlanner``, pass ``tool_guard_factory=PerceptionToolGuard`` (from
     ``components.tools.rollout.guard``) so guessed same-turn ``mask_id``
     references, unseen views, and invalid ``box`` or z-range bounds are
     rejected before reaching the simulator.
   - **Centimeter scaling**: ``RolloutToolkit`` converts between model-facing
     centimeters and internal meters via ``components/tools/rollout/schema.py``.
     Name new linear action fields in meters with the ``"_m"`` suffix (or declare
     unsuffixed field names in ``extra_length_fields`` on the adapter) so
     schemas and tool feedback scale automatically.
   - **Custom toolkits**: ``RolloutToolkit`` subclasses ``Toolkit``
     (``rpent/tools/toolkit.py``); subclass ``Toolkit`` directly (passing
     ``dashboard_events=NullDashboardEventSink(), memory=None, include_common_tools=False``)
     if your simulator needs a custom tool surface outside
     ``components/tools/rollout/``.

Add offline CPU unit tests for your adapter in
``tests/unit_tests/robots/<robot>/test_rollout.py``.

.. _add-robot-testing:

6. Tests to Add
---------------

When adding a robot, provide offline CPU unit tests and a declarative GPU
end-to-end suite that exercises every advertised tool through the public CLI.

Test Locations
~~~~~~~~~~~~~~

Use ``myrobot`` below for the new robot's package name:

- ``tests/unit_tests/robots/myrobot/``: offline tests for configuration,
  client argument handling, tool dispatch, and runtime startup/cleanup logic.
  Use fakes for simulators and models so these tests run on CPU.
- ``tests/e2e_tests/suites/myrobot.toml``: declarative GPU E2E suite listing
  the install component, shared asset/model paths, sample tool arguments, and
  one or more ``[[cases]]`` entries (one per action-model backend). See
  ``tests/e2e_tests/suites/libero.toml`` for an example.

What the GPU Suite Checks
~~~~~~~~~~~~~~~~~~~~~~~~~

The shared E2E runner (``tests/e2e_tests/runner.py`` and
``tests/e2e_tests/test_suites.py``) drives the public CLI with an offline
tool-traversing ``FunctionModel`` against the real simulator and model
services:

- Every advertised tool is called at least once without error, followed by
  ``finish``; ``tool-coverage.json`` records executed, missing, and failed
  calls.
- At least one real environment action is executed and recorded in
  ``states.json`` without errors, expected observation artifacts exist, and
  owned daemons exit cleanly after the test.
- Task success is not required for this bounded integration check. Missing
  optional model checkpoints, interpreters, or endpoints automatically skip
  only the affected case.

Run offline tests with ``pytest tests/unit_tests/robots/myrobot -v``. See
:doc:`testing` and ``tests/e2e_tests/run_gpu_suite.sh`` for running GPU suites
in clean environments.
