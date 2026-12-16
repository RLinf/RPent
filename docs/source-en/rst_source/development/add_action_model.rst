Add an Action Model
===================

Integrate a Vision-Language-Action (VLA) model or World Action Model (WAM) as
an isolated RPC service and connect its predictions to a robot's native action
executor. For deploying existing VLA and WAM workers, see
:doc:`../guides/advanced_deployment` (and :ref:`action-model-deployment` for
WAM workers). For tool registration and robot runtime wiring, see
:doc:`add_primitive` and :doc:`add_robot`.

At a Glance
-----------

RPent keeps model weights and CUDA dependencies in a separate worker process
and talks to it over HTTP or socket RPC. Reuse RLinf's model loading and data
transforms whenever RLinf already supports your model and platform; otherwise
wrap the model's native inference code inside ``components/models/<name>/``.

Choose between **VLA** and **WAM** based on how the model exchanges
observations and actions with platforms:

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Dimension
     - VLA
     - WAM
   * - Observation & action wire format
     - Model-specific payload owned by the model client and server
     - Shared physical ``AMObservation`` and declared native ``AMControlSpec``
   * - Server base class
     - ``BaseVLAFacade`` (implement ``predict``)
     - ``BaseWAMFacade`` (implement ``encode``, ``predict_native``, ``decode``)
   * - Client base class
     - ``BaseVLAClient`` (add embodiment encoding)
     - ``BaseWAMClient`` + platform ``components/sim/<platform>/wam_client.py``
   * - Registration
     - ``PLATFORM_VLA_BACKENDS`` in ``rpent/components/models/backends.py``
     - ``WAM_BACKENDS`` + model ``ADAPTERS`` + ``runtime_config.py``
   * - Reference implementation
     - ``components/models/openpi/`` (Pi0.5)
     - ``components/models/cosmos_policy/`` (Cosmos Policy)

Both families share the same call boundary across processes:

.. code-block:: text

   Planner -> Toolkit (@tool) -> Model Client (BaseVLAClient / BaseWAMClient)
     --[ HTTP / socket RPC ]--> Model Server (BaseVLAFacade / BaseWAMFacade)
     --> action chunk -> env_client.chunk_step -> Simulator / Robot

.. tip::

   Common CLI flags (``--am-backend``, ``--am-endpoint``, ``--am-checkpoint``,
   ``--am-python``, ``--am-cuda-device``) are registered once per platform via
   ``rpent.components.models.backends.add_am_args``. Owned workers use
   ``rpent.robots.runtime.try_spawn_server`` and ``try_wait_server``; external
   ``--am-endpoint`` services are never stopped by RPent.

Add a VLA
---------

Use this path when your model defines its own observation/action payload format
(such as Pi0.5, RLDX-1, or LingBot).

1. Implement the Model Server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a component directory ``components/models/<name>/`` with a
``component.toml`` manifest and ``server.py``. Subclass
:class:`~rpent.components.models.facade.BaseVLAFacade` and implement
``predict``. The base class registers ``vla.predict`` (plus read-only
``vla.get_model_meta`` when ``model_meta`` is passed), serializes inference
calls, and provides ``healthz``, ``shutdown``, and parent-watch via
``RpcFacade.serve``:

.. code-block:: python

   # components/models/myvla/server.py
   import numpy as np
   from rpent.components.models.facade import BaseVLAFacade

   class MyVLAFacade(BaseVLAFacade):
       def __init__(self, checkpoint: str, device: str) -> None:
           self._policy = load_my_vla(checkpoint, device=device)
           super().__init__(model_meta={"backend": "myvla", "checkpoint": checkpoint})

       def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
           # Return a [B, chunk, action_dim] or [chunk, action_dim] NumPy array.
           return np.asarray(self._policy.infer(obs, **(options or {})), dtype=np.float32)

   facade = MyVLAFacade(checkpoint=args.checkpoint, device=device)
   facade.serve(transport=args.transport, host=args.host, port=args.port)

Choose the transport to match payload shape:

- **HTTP (default)**: JSON over ``POST /call`` with automatic base64 encoding
  for flat NumPy arrays (suited to standard image and state observations).
- **Socket RPC** (``--transport socket``): length-prefixed pickle frames for
  nested or history-stacked NumPy dictionaries on trusted hosts.

2. Write the Model Client
~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`~rpent.components.models.client.BaseVLAClient` to convert
environment observations into the wire payload and strip any batch dimension
before returning a ``[chunk, action_dim]`` NumPy array (see
``components/models/openpi/client.py`` for a multi-embodiment reference):

.. code-block:: python

   # components/models/myvla/client.py
   import numpy as np
   from rpent.components.models.client import BaseVLAClient

   class MyVLAClient(BaseVLAClient):
       def predict(self, env_obs: dict, options: dict | None = None) -> np.ndarray:
           wire_obs = {
               "main_images": np.asarray(env_obs["main_images"], dtype=np.uint8)[None],
               "states": np.asarray(env_obs["states"], dtype=np.float32)[None],
               "task_descriptions": [str(env_obs["task_descriptions"])],
           }
           actions = np.asarray(super().predict(wire_obs, options), dtype=np.float32)
           return actions[0] if actions.ndim == 3 else actions

3. Call the Client from a Primitive and Wire ``robot_spec.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Expose the model to planners through a ``@tool`` method on the robot's
primitives class:

.. code-block:: python

   @tool
   def myvla_act(self, instruction: str) -> ToolResult:
       """Execute one action chunk for the given instruction."""
       env_obs = self._env.get_obs()
       env_obs["task_descriptions"] = instruction
       chunk = self._model.predict(env_obs)
       self._env.chunk_step(chunk)
       return ToolResult(data={"model": "myvla", "steps": len(chunk)})

Then register the backend name in ``PLATFORM_VLA_BACKENDS``
(``rpent/components/models/backends.py``), launch or attach to the worker in
``robots/<robot>/robot_spec.py`` using ``AMConfig.spawn_worker()`` wrapped with
``try_spawn_server`` / ``try_wait_server``, and forward the client via
``runtime_kwargs`` to ``get_toolkit`` (see :doc:`add_robot`).

.. dropdown:: Stateful Per-Client Policy Sessions (Optional)

   Stateless VLAs ignore ``session_id``. If your model keeps per-client policy
   state (such as memory or RTC buffers in RLDX-1), isolate it per RPC session:

   1. **Server**: pass ``enable_sessions=True`` and ``session_timeout_s`` to
      ``BaseVLAFacade.__init__``, override ``_on_session_drop(self, session_id)``
      to free that client's state, optionally register a ``vla.reset_session``
      RPC in ``_register_rpc``, and pass ``session_sweep_s > 0`` to ``serve()``
      to reap expired sessions.
   2. **Client**: construct the underlying ``RpcClient`` with
      ``enable_sessions=True``. The facade derives and injects ``session_id``
      from the connection automatically; do not pass ``session_id`` in
      ``options``.
   3. **Primitives**: call ``reset_session`` before starting a new episode so
      state never leaks across runs.

   .. code-block:: python

      class StatefulVLAFacade(BaseVLAFacade):
          def __init__(self, policy) -> None:
              self._policy = policy
              self._states: dict[str, object] = {}
              super().__init__(enable_sessions=True, session_timeout_s=600.0)

          def _register_rpc(self) -> None:
              super()._register_rpc()
              self._rpc["vla.reset_session"] = self.reset_session

          def predict(self, obs: dict, options=None, *, session_id: str | None = None):
              return self._policy.infer(obs, state=self._states.get(session_id))

          def reset_session(self, *, session_id: str | None = None) -> dict:
              self._states.pop(session_id, None)
              return {"ok": True}

          def _on_session_drop(self, session_id: str) -> None:
              self._states.pop(session_id, None)

Add a WAM
---------

Use the WAM contract when you want a model to consume standardized physical
observations (``AMObservation``) and return actions validated against a
platform's native control definition (``AMControlSpec``). Reference examples
include ``components/models/cosmos_policy/``, ``fast_wam/``, ``cosmos3/``, and
``uniwam/``.

1. Declare Platform Contracts (``adapter/__init__.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``components/models/<name>/adapter/__init__.py``, map each supported
platform name in ``ADAPTERS`` to a factory returning ``WAMModelMeta``. Each
entry declares the platform control contract, required camera roles, state
dimensions, executable ``chunk_size``, and whether the worker tracks session
state:

.. code-block:: python

   # components/models/mywam/adapter/__init__.py
   from rpent.components.models.contracts import WAMModelMeta
   from rpent.components.models.platforms import LIBERO_OSC

   USES_SESSIONS = False
   STATE_SCHEMA = {"gripper_qpos": 2, "eef_position": 3, "eef_quaternion_xyzw": 4}

   def libero_model_meta(*, checkpoint: str) -> WAMModelMeta:
       return WAMModelMeta(
           backend="mywam",
           checkpoint=checkpoint,
           control=LIBERO_OSC,
           camera_roles=("primary", "wrist"),
           state_schema=STATE_SCHEMA,
           chunk_size=16,
           uses_sessions=USES_SESSIONS,
           metadata={},
       )

   ADAPTERS = {"libero": libero_model_meta}

If your model consumes executed controller targets (as UniWAM does), also
declare ``joint_target_history_shape=(max_length, width)`` in ``WAMModelMeta``
and validate the checkpoint's history settings at startup.

2. Implement the WAM Server (``server.py``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Subclass :class:`~rpent.components.models.facade.BaseWAMFacade` in
``components/models/<name>/server.py``. ``BaseWAMFacade.predict`` validates
``embodiment``, ``action_space``, ``instruction``, RGB shapes/dtypes, state
shapes/finiteness, and ``joint_target_history`` before calling your three
hooks in order: ``encode`` → ``predict_native`` → ``decode``.

.. code-block:: python

   # components/models/mywam/server.py
   import numpy as np
   from components.models.mywam.adapter import ADAPTERS
   from rpent.components.models.contracts import WAMPrediction, WAMRequest
   from rpent.components.models.facade import BaseWAMFacade

   class MyWAMFacade(BaseWAMFacade):
       def __init__(self, *, checkpoint: str, platform: str) -> None:
           model_meta = ADAPTERS[platform](checkpoint=checkpoint)
           self._model = load_my_wam(checkpoint)
           super().__init__(model_meta)

       def encode(self, request: WAMRequest) -> dict:
           return {
               "images": request["images"],
               "state": request["state"],
               "instruction": request["instruction"],
           }

       def predict_native(self, model_input: dict, *, session_id: str | None = None):
           return self._model.infer(model_input)

       def decode(self, result) -> WAMPrediction:
           actions = np.asarray(result["actions"], dtype=np.float32)
           return WAMPrediction(actions=actions)

If ``uses_sessions=True``, also override ``reset_native(self, *, session_id=None)``;
``BaseWAMFacade`` calls it from both ``wam.reset`` and ``_on_session_drop``.

3. Register Deployment Options and Backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep model-specific CLI options out of core ``rpent/`` by adding
``components/models/<name>/runtime_config.py`` (without importing heavyweight
model dependencies). Expose ``ADAPTERS``, ``USES_SESSIONS``, ``OPTION_FIELDS``,
``add_arguments(parser)``, ``validate_options(args)``, and
``worker_arguments(args)`` (see ``components/models/cosmos_policy/runtime_config.py``
for a complete template).

Then add one entry to ``WAM_BACKENDS`` in ``rpent/components/models/backends.py``:

.. code-block:: python

   WAM_BACKENDS = {
       ...
       "mywam": "mywam",
   }

``add_am_args(parser, platform=...)`` discovers the new backend automatically
for every platform listed in its ``ADAPTERS`` mapping.

4. Connect Platform Wiring
~~~~~~~~~~~~~~~~~~~~~~~~~~

For platforms that already support WAM (such as LIBERO and RoboTwin), the
existing ``components/sim/<platform>/wam_client.py`` and ``robot_spec.py``
wiring (``select_am`` → ``start_wam_service`` → ``BaseWAMClient``) works
automatically once your backend declares a compatible ``AMControlSpec``.

To add WAM support to a **new platform**, provide three small modules under
``components/sim/<platform>/``:

- ``observation.py``: extract raw physical camera images and named state arrays
  (no model-specific normalization).
- ``control.py``: declare the platform's ``AMControlSpec`` entries.
- ``wam_client.py``: wrap ``BaseWAMClient``, call ``validate_contract(expected)``
  at connection time, and reset model history at episode boundaries.

.. _wam-protocol:

.. dropdown:: WAM RPC Protocol and Compatibility Rules

   ``BaseWAMFacade`` and ``BaseWAMClient`` communicate with plain dictionaries
   and NumPy arrays over HTTP or socket RPC (deploy client and worker from the
   same checkout).

   .. list-table::
      :header-rows: 1
      :widths: 22 78

      * - Route
        - Contract
      * - ``wam.get_model_meta``
        - Read-only. Returns ``WAMModelMeta`` (``backend``, ``checkpoint``,
          ``control``, ``camera_roles``, ``state_schema``, ``chunk_size``,
          ``uses_sessions``, optional ``joint_target_history_shape`` and
          ``prediction_timeout_s``). ``BaseWAMClient`` fetches it once at
          initialization and caches it in ``model_meta``.
      * - ``wam.predict``
        - Takes ``WAMRequest`` (``images``, ``state``, ``instruction``,
          ``embodiment``, ``action_space``, plus finite ``joint_target_history``
          of shape ``[1..max_length, width]`` oldest-first when declared).
          Returns ``WAMPrediction`` with required ``actions`` (shape
          ``[chunk_size, len(action_schema)]``, finite numeric) and optional
          ``future_observation``, ``value``, and ``metadata``.
      * - ``wam.reset``
        - Clears episode history on session-aware workers via ``reset_native``.
          Call at episode boundaries; connecting a client does not reset an
          active episode.

   Key invariants:

   - **Timeouts**: ``BaseWAMClient`` defaults to ``300.0`` s unless the worker
     advertises ``prediction_timeout_s`` in ``WAMModelMeta`` or the caller pins
     ``timeout_s`` explicitly.
   - **Validation boundaries**: the server checks incoming observations before
     ``encode``; the client checks returned action shape, chunk length, and
     finiteness before execution. Decoders must still guard invalid values
     before lossy transforms such as gripper binarization or prefix slicing.
   - **Compatibility**: registering a platform in ``ADAPTERS`` declares the
     control contract it expects—each model/platform pair still requires a
     matching checkpoint and paired transforms.
   - **Optional forecasts**: ``future_observation`` and ``value`` are reserved
     fields; RPent planners do not consume them for forecasting.

Verify Locally
--------------

1. Add offline CPU unit tests under ``tests/unit_tests/components/models/``
   covering ``runtime_config`` validation, ``encode`` / ``decode`` transforms,
   and loopback HTTP/socket RPC calls with a fake policy:

   .. code-block:: bash

      pytest tests/unit_tests/components/models -v
      ./tests/tooling/run.sh layout

2. Smoke-test the backend end to end through the CLI (or attach to a running
   worker with ``--am-endpoint``):

   .. code-block:: bash

      rpent --robot libero --suite libero_spatial --task 0 \
        --am-backend mywam --am-endpoint http://127.0.0.1:8119 \
        --memory-profile local --planner api --model openai:gpt-5.5

3. Add a ``[[cases]]`` entry in each supported robot's
   ``tests/e2e_tests/suites/<robot>.toml`` for GPU end-to-end coverage (see
   :doc:`testing`), and document standalone launch commands in
   :doc:`../guides/advanced_deployment`.
