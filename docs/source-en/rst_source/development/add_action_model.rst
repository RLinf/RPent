Add an Action Model
===================

Integrate a VLA or WAM service and connect its predictions to a platform's
native action executor. Tool declarations and state capture are described in
:doc:`add_primitive`; platform discovery and runtime wiring are in :doc:`add_robot`.

Shared Architecture
-------------------

RPent handles agent orchestration, platform observation/action mapping and
service connections. Model integrations reuse RLinf's loading, inference and
data transforms where it supports the required model and platform. For other
pairs, the model package connects the model's native implementation and supplies
the missing transforms.

VLA and WAM share AM base classes for RPC registration and prediction dispatch.
VLA retains its existing model-specific payloads and inference paths. WAM uses
the physical observation and native control declarations in ``rpent/components/models/contracts.py``
to connect platform clients to model adapters.

The WAM execution path illustrates the platform/model boundary:

.. code-block:: text

   CLI / Dashboard
     -> robots/<platform>/robot_spec.py: configuration and service startup
     -> toolkit.py: register platform tools
     -> wam_act: observe, predict, execute, record
     -> observation.py + wam_client.py: physical observations and control identity
     -> BaseWAMClient -> existing HTTP/socket RPC -> BaseWAMFacade
     -> encode -> predict_native -> decode
     -> action chunk -> platform env_client.chunk_step -> simulator

``wam_act`` lives in LIBERO's ``tools.py`` and RoboTwin's ``primitives.py``.
Both use ``@tool`` and return ``ToolResult(data=...)``. The existing platform
toolkit owns registration, cancellation, state capture and recording.

.. list-table:: Ownership
   :header-rows: 1

   * - Location
     - Responsibility
   * - ``components/sim/<platform>/observation.py``
     - Extract named physical sensors and state. No model normalization.
   * - ``components/sim/<platform>/control.py``
     - Define native action order, semantics and execution mode.
   * - ``components/sim/<platform>/wam_client.py``
     - Select a compatible controller and attach execution identity to observations.
   * - ``rpent/components/models/contracts.py``
     - Declare shared physical observations/native control and the AM request built on them, then WAM-specific capability, request and result dictionaries in separate sections.
   * - ``rpent/components/models/client.py``
     - Define the shared ``BaseAMClient`` and its VLA/WAM subclasses; share prediction dispatch and timeouts, keeping each contract's arguments and checks.
   * - ``rpent/components/models/facade.py``
     - Share prediction routes, optional model metadata and RPC session setup through ``BaseAMFacade``; keep VLA and WAM behavior in subclasses.
   * - ``rpent/components/models/backends.py``
     - Register common deployment options, resolve VLA/WAM settings into ``AMConfig``, and start workers with their Python, working directory and GPU configuration.
   * - ``components/models/openpi/client.py``
     - Adapt platform observations and model outputs for Pi0.5; other VLA integrations provide their own model clients.
   * - ``<model>/runtime_config.py``
     - Supply WAM model-specific arguments, defaults and configuration requirements.
   * - ``<model>/server.py``
     - Load a WAM model or connect its native service, and implement ``encode``, ``predict_native`` and ``decode``.
   * - ``<model>/adapter/__init__.py``
     - Declare the platforms the model serves and the contract each one reports.

Physical observations are reusable by VLA and WAM integrations. Model encoders
remain distinct: Cosmos uses LIBERO's xyzw quaternion in a 9D state, whereas
Fast-WAM converts orientation to axis-angle for an 8D state. RoboTwin exposes
controller joint targets separately from measured joint positions; Fast-WAM
uses the targets from native ``joint_action.vector``.

The platform ``robot_spec.py`` connects the startup layers through callbacks.
For a WAM worker, the call chain is:

.. code-block:: text

   robot_spec._init_runtime()
     -> rpent.components.models.backends.select_am(args, platform): resolve AMConfig and model options
     -> rpent.robots.runtime.try_spawn_server(spawn_fn)
          -> rpent.components.models.backends.start_wam_service(config, output_dir)
               -> AMConfig.spawn_worker() -> ProcessDaemon.start()
               -> make_rpc_client()
               -> return daemon + RPC client
          -> register owned daemon
     -> rpent.robots.runtime.try_wait_server(post_fn)
          -> wait for readiness
          -> create platform WAM client and check control compatibility
          -> report ready to Dashboard

VLA launchers also use ``AMConfig.spawn_worker()``. Platforms retain their
transport and model command arguments, including LingBot's native WebSocket
connection and RoboCasa's session-enabled RPC. ``ProcessDaemon`` closes its
log on a failed spawn. The shared
``rpent/robots/runtime.py`` owns readiness, component status and group cleanup after
resource handoff. Borrowed endpoints return no owned daemon.

``rpent.components.models.backends.add_am_args(parser, platform=...)`` registers supported backends
and common options. GPU selection and compatibility aliases are documented in
:doc:`../guides/cli`.

``AMConfig`` stores the resolved backend, platform, endpoint, checkpoint,
Python, working directory, GPU and additional worker arguments. Model defaults
are resolved without modifying the parsed namespace, so Dashboard reuse does
not mistake defaults for explicit options. WAM ``runtime_config.py`` modules
provide model-specific defaults and worker arguments; VLA platform launchers
retain their native command construction.

Add a VLA
---------

Because the model runs in its own process, adding a model-based
primitive requires a few additional components:

1. **Implement the model server** (``components/models/<name>/server.py``). This process owns only
   the model weights and CUDA context. Give the package a
   ``component.toml`` manifest alongside it. Use
   :class:`rpent.components.models.facade.BaseVLAFacade` as the base
   class, implement ``predict``, and register any additional model RPCs by
   extending ``_register_rpc``:

   - The default transport is **HTTP** (JSON over ``POST /call``),
     which works well for flat ``image + state`` payloads such as the
     LIBERO / Pi0.5 pattern.
   - Switch to **socket RPC** (``--transport socket``) if your obs is
     a nested dict of numpy arrays with history stacks (avoids the
     JSON re-encode overhead).

   ``BaseVLAFacade`` registers ``vla.predict`` and serializes model calls.
   Passing ``model_meta=...`` to its constructor also registers the read-only
   ``vla.get_model_meta`` route; the model defines the metadata fields.
   Its inherited ``RpcFacade.serve`` handles transport binding, ``healthz``,
   ``shutdown``, parent-death detection, and resource cleanup.

2. **Write a model client.** Subclass
   :class:`rpent.components.models.client.BaseVLAClient`, which
   provides the common ``vla.predict`` call, and add only the
   environment-specific input / output adaptation. See
   ``components.models.openpi.client.Pi05VLAClient`` for the LIBERO
   implementation.

3. **Add a method to the primitives.** In the current
   robot's primitives class, call the model client, pass
   the returned action chunk to the environment, and return a
   ``ToolResult``. The model client API is
   :meth:`components.models.openpi.client.Pi05VLAClient.predict`,
   which reads the instruction from ``env_obs["task_descriptions"]`` and
   returns a ``[chunk, action_dim]`` numpy action chunk (batch dim already
   stripped):

   .. code-block:: python

      @tool
      def mymodel_pick(self, target: str) -> ToolResult:
          """Pick the requested target using the model."""
          env_obs = self._env.get_obs()
          env_obs["task_descriptions"] = f"pick {target}"
          chunk = self._model.predict(env_obs)
          self._env.chunk_step(chunk)
          return ToolResult(data={"model": "mymodel", "target": target})

4. **Register the declared tool in the toolkit.** Follow the
   same pattern as for a scripted primitive.

5. **Wire the components together in ``robot_spec.py``.** The
   robot's ``get_toolkit`` builds the toolkit with
   ``runtime_kwargs``:

   .. code-block:: python

      def get_toolkit(*, runtime_kwargs, dashboard_events, config):
          from robots.myrobot.toolkit import MyRobotToolkit
          from rpent.memory import MemoryManager

          return MyRobotToolkit(
              runtime_kwargs=runtime_kwargs,
              dashboard_events=dashboard_events,
              memory=MemoryManager(config.prompt_vars["memory_dir"]),
          )

   The robot package's ``_init_runtime`` builds
   ``runtime_kwargs``, for example
   ``{"env": MyRobotEnvClient(...), "model": MyModelClient(...)}``.
   The toolkit constructor then forwards it to the primitives.

For existing-service deployment and endpoint examples, see
:doc:`../guides/advanced_deployment`. Stateful models also need the
per-client lifecycle hooks below.

Per-client Policy State
~~~~~~~~~~~~~~~~~~~~~~~

Most VLA backends are stateless: ``predict`` only runs inference and keeps
no per-client state, so ``session_id`` can be ignored. Some models do carry
per-client policy state (e.g. RLDX-1's memory/RTC); when a single
``vla_server`` serves multiple clients, their policy state would
cross-contaminate, so it must be isolated per session. Wiring it up in three
parts:

- **Facade side**: construct the ``BaseVLAFacade`` subclass with
  ``enable_sessions=True`` and ``session_timeout_s``, and implement
  ``_on_session_drop`` — clean up that client's policy state when the session
  ends (the client's ``session.close`` RPC or idle expiry). If you need an
  explicit reset, expose an extra ``reset_session`` RPC (clears policy state
  only, does not destroy the session). ``serve`` must pass ``session_sweep_s``
  (> 0) so a background thread periodically reclaims expired sessions.

- **Client side**: construct the ``RpcClient`` inside the model client with
  ``enable_sessions=True``; it registers a session with the server on
  connect. ``session_id`` is derived from the connection and injected into
  the server-side handler by the facade — the client does **not** pass it,
  and must not forge ``session_ids`` inside ``predict``'s ``options``.

- **Primitives side**: call ``reset_session`` before a task starts to clear
  policy state left over from the previous episode, so consecutive runs do
  not leak state into each other.

Add a WAM
---------

Cosmos Policy and Cosmos3 support LIBERO and LIBERO-Pro; Fast-WAM supports LIBERO,
LIBERO-Pro and RoboTwin; UniWAM supports RoboTwin.
Each model/platform pair requires a matching checkpoint.

``cosmos-policy`` uses NVIDIA's released ``Cosmos-Policy-LIBERO-Predict2-2B``
checkpoint and official LIBERO inference API. ``cosmos3`` connects to a
separately deployed SGLang ``/v1/actions/generations`` service using RLinf's
``Cosmos3SGLangAdapter`` and HTTP client. RLinf handles image composition,
request construction, action denormalization and rotation conversion; its
``prepare_actions_for_libero`` also supplies the simulator's gripper convention.
RPent reuses its existing LIBERO client and maps observations and predictions
at that boundary. These backends require different checkpoints.

1. Create a model package under ``components/models/`` with a
   ``component.toml`` manifest. Its
   ``server.py`` subclasses ``BaseWAMFacade``, which calls ``encode``,
   ``predict_native`` and ``decode`` in that order. Implement the three methods
   and keep whatever checkpoint state they need on the instance.
2. Register each supported platform in the model's ``ADAPTERS`` mapping. Each
   entry declares checkpoint identity, camera/state requirements, native control
   and executable chunk size. Declare ``joint_target_history_shape`` if the
   model requires executed joint targets, and validate the checkpoint's history
   settings at startup. Encode physical observations into model inputs; decode
   predictions into the declared platform action format.
3. Reuse a platform's ``wam_client.py`` when its observation and control
   contracts fit. ``BaseWAMClient`` fetches ``wam.get_model_meta`` once at
   initialization; the platform checks control compatibility before executing
   predictions. The client retains metadata in ``model_meta``.
4. Add model deployment options in ``runtime_config.py`` and register the
   backend in ``rpent.components.models.backends.WAM_BACKENDS``; model-specific launch logic stays
   in the model package. Declare session usage in the
   model package, and implement ``reset_native`` if inference retains
   session history.
5. Wire the selected backend into the platform's runtime and tool execution.
   Reset model history at episode boundaries and close clients when finished.
   Every toolkit requires a ``MemoryManager``.

.. _wam-protocol:

Communication and Lifecycle
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The routes are ``wam.get_model_meta``, ``wam.predict`` and ``wam.reset``.
Requests contain ``images``, ``state``, ``instruction``, ``embodiment`` and
``action_space``. Model metadata contains the ``control`` dictionary, required
cameras and state dimensions, executable ``chunk_size``, backend/checkpoint
identity and session settings. Predictions contain ``actions`` and may contain
``future_observation``, ``value`` and ``metadata``.
When metadata declares ``joint_target_history_shape=(max_length, width)``, requests
must include finite numeric ``joint_target_history`` with shape
``[1..max_length, width]``, oldest first. UniWAM declares ``(16, 14)``;
models without this declaration do not require history. The service validates
history before encoding. History length is independent of action chunk size.
An optional ``prediction_timeout_s`` supplies the client's request budget;
without it, the default is 300 seconds. An explicit client timeout takes precedence.
Cosmos3 advertises its native HTTP timeout plus 30 seconds for RPC overhead.

Messages are dictionaries and NumPy arrays handled by the existing transport.
There is no object-to-wire conversion or protocol-version field. Deploy clients
and workers from the same checkout. ``BaseWAMClient`` fetches metadata once in
its constructor and retains it in ``model_meta``; predictions use that snapshot.
At connection, the platform compares the
worker's control dictionary with its supported control definition and caches the
selection. Create a new client when switching services or control modes.
The service checks incoming observations; the client checks returned action
shape, chunk length and finite numeric values before execution. Decoders retain
checks needed before transformations that could hide invalid output, such as
gripper binarization or selecting an action prefix.

Platform clients expose ``predict()`` for actions and ``predict_result()`` for
the full dictionary. Episode reset clears the environment and model history.
RoboTwin reuses the environment's initial reset and clears model history when
constructing the toolkit. Connecting a client does not reset an active episode;
direct users call ``reset()`` before their first prediction and ``close()`` when
finished. Session-aware workers implement ``reset_native``; current model
packages declare ``USES_SESSIONS = False`` once for runtime and capabilities.

Model dependencies live in separately provisioned environments. The shared
RPent installation does not install the model workers' dependencies.
Owned workers use the existing daemon lifecycle; borrowed endpoints remain
running when RPent stops its owned services.

Add a Platform and Check Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For another platform, provide physical observations, native control definitions,
a platform client and tool/runtime wiring. Each supported model still needs a
matching checkpoint and its own transforms; registration does not establish
checkpoint compatibility. RoboTwin's EEF16 controller is defined, but Fast-WAM's
RoboTwin facade uses qpos14. Cosmos Policy serves no RoboTwin contract.

``future_observation`` and ``value`` reserve space for model predictions.
Separate forecasting/planning RPCs and planner consumption of predictions are
not implemented. Every toolkit requires a ``MemoryManager`` and registers memory
file tools. Use ``--memory-dir`` to select the memory directory.

UniWAM generates the next action chunk from the robot's recent executed actions.
This history also includes actions executed through tools such as ``move_to``.
See :doc:`../simulators/robotwin` for deployment instructions.

Deployment and Task Runs
------------------------

For standalone worker startup, YAML configurations, and per-run or external-endpoint
task commands for Cosmos Policy, Fast-WAM, and Cosmos3, see
:ref:`action-model-deployment` in :doc:`../guides/advanced_deployment`. Common
action-model options, GPU selection, and compatibility aliases are described in
:doc:`../guides/cli`.

Tests
-----

Extend the existing adapter, RPC and platform tests for each new model/platform
pair. See :doc:`testing` for test locations, GPU prerequisites and commands.
