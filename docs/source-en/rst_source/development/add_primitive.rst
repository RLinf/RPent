Add an Action Primitive
=======================

An *action primitive* in RPent turns a tool call into an action that
the environment can execute. It can be a learned policy (a VLA, a WAM,
a diffusion planner) or a scripted routine (``move_to``,
``open_gripper``). This page covers tool declaration, registration and execution.

Two Types of Primitives
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Family
     - Execution location
     - Examples
   * - **Model-based**
       (VLA / WAM / diffusion / …)
     - Runs in its own model service process and is called through
       a *model client* held by the toolkit.
     - Pi0.5 (LIBERO), RLDX-1 (RoboCasa)
   * - **Scripted**
       (kinematic / heuristic)
     - Runs in the agent process, with an optional server-side RPC for
       kinematics. It does not load model weights.
     - ``move_to``, ``rotate_wrist``, ``release``,
       ``back_project``

From the LLM's perspective, both types expose the same interface: a
tool schema, a primitives method, and a state dump after the
call. They differ only in how the method is implemented.

Add a Scripted Primitive
------------------------

Declare the method on the robot's primitives class, then register its bound
tools in the robot's ``Toolkit`` subclass:

.. code-block:: python

   from rpent.tools import Toolkit, ToolResult, iter_tools, tool

   class MyRobotPrimitives:
       def __init__(self, env):
           self._env = env

       @tool
       def open_drawer(self, dx: float = 0.15) -> ToolResult:
           """Pull the grasped drawer handle backwards.

           Args:
               dx: Pull distance in meters.
           """
           self._env.step(build_open_drawer_chunk(dx))
           return ToolResult(data={"ok": True, "dx": dx})

   class MyRobotToolkit(Toolkit):
       # Illustrative sketch; real subclasses must also override get_env_state.
       def __init__(self, *, env, dashboard_events, state, memory):
           super().__init__(
               dashboard_events=dashboard_events,
               state=state,
               memory=memory,
           )
           self._primitives = MyRobotPrimitives(env)
           self.add_tools(iter_tools(self._primitives))

``@tool`` derives the model-facing schema from type annotations, Pydantic
``Field`` constraints, and Google-style docstrings. ``Toolkit`` validates
arguments before dispatch and captures state with ``get_env_state`` afterward
(see :doc:`interfaces` for ``ToolSpec`` and ``Toolkit`` contracts). Common
options:

- ``@tool(readonly=True)``: mark readers such as ``view_env_state`` and
  ``back_project`` so they can run concurrently and skip ``get_env_state``.
- ``@tool(exclude=("state",))`` with ``Tool.with_handler(...)``: hide internal
  resources on module-level tools and bind them at registration.
- ``Tool.wrap()``: customize a tool's description, schema, scheduling flag,
  or argument/result transforms without editing its underlying handler.

If your robot uses ``move_to`` or RGB-D perception, check
:ref:`reuse-shared-primitives` before writing custom implementations.

.. _add-primitive-model-based:

Model-backed Tools
------------------

For VLA/WAM services, clients, adapters and session lifecycle, follow
:doc:`add_action_model`. The platform tool calls its model client, executes the
returned native action chunk through the environment, and returns a
``ToolResult``. Register it with the same ``@tool`` and ``iter_tools``
mechanism used above.

Check Whether a Failed Action Ran
---------------------------------

A gripper may have closed even if the camera missed the next frame. By default,
Toolkit sets ``execution_uncertain=True`` on the returned ``ToolResult`` if the
action handler raises or if ``get_env_state`` raises after the action.

- If your backend returns without confirming whether an action ran, return
  ``ToolResult(data={"error": "No gripper acknowledgement"}, execution_uncertain=True)``.
  The caller can then check the gripper before retrying.
- If a tool writes to a file without moving the robot, a failed write can leave
  the file partially updated. Use
  ``@tool(readonly=False, lock_group="workspace", observation_mode="none", uncertain_on_error=True)``
  for tools like ``write_text_file`` so writes serialize on the workspace lock,
  skip robot observation capture, and still flag ``execution_uncertain=True`` on error.

Observe the Environment Between Calls
-------------------------------------

Call ``Toolkit.refresh_observation()`` to check the gripper's position before
issuing another command. The refresh waits for any running tools to finish
and completes before the next tool starts. It uses no planner tool calls.

When exporting or replaying actions, skip ``{"action": "refresh_observation"}``.
This step contains an observation. For a replayable action, put the tool name
and arguments in ``StepRecord.command``. Record who issued it separately.

Single-threaded Serve (EGL-rendering Backends)
----------------------------------------------

Most backends use the ``serve`` inherited from their base class, which
spawns a worker thread per request. If your server process renders with EGL
(e.g. robosuite / MuJoCo offscreen rendering, see ``render_camera``), the
EGL context must stay on one thread, and concurrent dispatch would break
context affinity.

Mix :class:`~rpent.utils.rpc.main_thread_serve.MainThreadServeMixin` into
your facade class (**before** ``BaseEnvFacade`` / ``BaseVLAFacade``) and
inherit the ``serve`` it overrides — it runs the transport server on a
daemon thread but executes every dispatch serially on the thread that
called ``serve`` (normally the process main thread), handing requests from
the transport thread over via a work queue:

.. code-block:: python

   from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin
   from rpent.components.env.facade import BaseEnvFacade

   class MyEnvFacade(MainThreadServeMixin, BaseEnvFacade):
       ...

   facade.serve(transport="http", host=host, port=port)  # dispatch on the main thread

The overridden ``serve`` keeps the same contract as
:class:`~rpent.utils.rpc.RpcFacade`'s ``serve``: it still supports
``healthz`` / ``shutdown``, parent-watch, and sessions (when constructed
with ``enable_sessions=True``, ``serve`` still requires ``session_sweep_s``).
Subclasses do **not** need to override ``serve`` to delegate — just inherit
it (see ``RoboCasaEnvFacade`` in ``components/sim/robocasa/env_server.py``).
Backends that do not need EGL single-threading keep the plain inherited
``serve``.

Design Principles for a New Primitive
-------------------------------------

- **Tools describe intent, not motion.** A good tool name is
  ``pi0_pick``, not ``execute_action_chunk_of_length_20``.
- **Stateful tools capture state before returning.** Keep the default
  ``get_env_state`` capture on state-changing tools; mark read-only inspection
  tools ``readonly=True``.
- **Keep result data small.** Tool return values are fed back to the LLM
  as text. Save larger observations through ``EnvState.save``; ``EnvState``
  automatically records each logical base name in its owned
  ``StepRecord.artifacts`` set. Expose images through ``view_env_state`` and
  geometry through environment tools rather than returning raw paths.
- **Keep camera labels with their images.** After loading each image, call
  ``rpent.tools.media.recorded_image`` with the bytes, step record,
  camera name and artifact name. Supply ``world`` only for a map from the
  same camera, step and resolution. Pass the returned pairs of image bytes
  and camera metadata to ``ToolResult.from_images`` in display order.
  Specify image dimensions as [height, width].
  Index the world map by [row, column].
- **Enforce guardrails on the server.** The LLM can call any tool with any
  arguments; enforce workspace bounds and safety clamps in ``env_server``, not
  in the toolkit.

.. _reuse-shared-primitives:

Reuse Shared Controllers and Toolkits
-------------------------------------

RPent provides reusable motion controllers and perception tools that platforms
can wire directly into their toolkit.

Shared Motion Controllers
~~~~~~~~~~~~~~~~~~~~~~~~~

If your ``move_to`` primitive uses closed-loop Cartesian servoing or
joint-space motion planning, or your gripper tool uses closed-loop opening
control, reuse the controllers in ``rpent/tools/motion/`` instead of
reimplementing target validation and convergence checks. See
:ref:`add-robot-move-to` for the callback contracts and examples.

.. _rgbd-robot-integration:

Register the RGB-D Perception Toolkit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To expose the shared RGB-D tools (:doc:`../toolkits/rgbd`) on a simulator or
real robot, supply an ``ObservationProvider`` (using
``rpent.tools.robot.DiskSnapshotStore`` / ``InMemoryObservationStore``, or a
custom class implementing ``get_observation(camera=..., step=...)`` returning a
``rpent.tools.robot.CalibratedFrame``) with the RGB image and 3D data for that
camera and step. It can supply an aligned world XYZ map in meters, or an
aligned optical-axis depth map in meters together with the camera intrinsics
and the camera-to-world transform (for wrist cameras, use the arm's
capture-time pose). Pass ``camera_axes="opengl"`` for OpenGL/MuJoCo camera
poses (+Y up, -Z forward). Depth-backed observations project only queried pixels
for ``back_project`` and ``segment`` and compute the full ``world_xyz`` map on
demand. If you also enable the optional ``geometry`` sub-agent, declare
``tool-geometry`` under ``requires`` in your robot's ``component.toml``. See
``robots/libero/observations.py``, ``robots/metaworld/geometry.py``, and
``robots/libero/toolkit.py`` for reference implementations.

To filter ``back_project`` samples by height, supply the world up direction
(``up_direction``). When ``geometry`` measures the object described in ``query``,
supply both ``up_direction`` and ``camera_to_world``. For multi-camera setups,
implement ``additional_observations(primary)`` to return other views from the
same step in the same world frame.

Mount ``PerceptionToolProvider`` on your ``Toolkit`` with the
``ObservationProvider`` ``observations``, the session's ``EnvState`` instance
``state``, an initialized segmentation client ``segmenter``, and—when enabling
``geometry``—a grounding client ``grounder`` (set ``grounder`` to ``None`` if
you only need ``back_project`` and ``segment``):

.. code-block:: python

   from rpent.tools.perception import PerceptionToolProvider

   self.mount(
       PerceptionToolProvider(observations, segmenter=segmenter, state=state)
   )

   if grounder is not None:
       from components.tools.geometry.geometry_tool import GeometryTool

       geometry = GeometryTool(
           observations=observations, state=state, segmenter=segmenter,
           grounder=grounder, check_cancelled=self.raise_if_cancelled,
       )
       self.add_tool(geometry.geometry)

To run ``back_project`` and ``segment`` without writing step files to disk, use
``rpent.tools.robot.InMemoryObservationStore`` as ``observations`` (which
supports ``record(..., lazy_capture=...)`` plus ``register_mask`` and
``get_mask`` for bit-packed masks) and pass ``state=None`` to
``PerceptionToolProvider`` (set ``render_overlay=False`` to skip encoding
overlay PNGs). When ``observations`` implements ``MaskStore`` (included in
``SnapshotStore``), ``segment`` registers each found mask and returns its
``mask_id`` so follow-up ``back_project`` calls can query the mask directly
without re-running segmentation. When running multiple text-prompt ``segment`` calls in one
read-only turn, ``Toolkit.execute_readonly_batch()`` automatically coalesces
same-view prompts into one ``segment_texts`` RPC via ``BatchScopeProvider``
(or wrap calls directly in ``PerceptionToolProvider.batch_text_queries(calls)``).

``geometry`` caches measurement results for the current observation step. If you
reuse the same geometry tool instance across episodes and step numbers restart,
call ``geometry.reset_cache()`` at the start of each new episode.
