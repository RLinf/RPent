Add an Action Primitive
=======================

An *action primitive* in RPent turns a planner tool call into an environment
action or observation read. This guide shows how to declare a primitive with
``@tool``, register it on a ``Toolkit`` subclass, handle state capture and
error uncertainty, and reuse RPent's shared controllers and perception tools.

At a Glance
-----------

All primitives expose the same interface to planners—a JSON tool schema, a
bound Python handler, and a ``ToolResult``—regardless of how they execute:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Primitive kind
     - Execution location
     - Pattern & examples
   * - **Scripted**
     - Agent process (with optional server-side kinematics RPC); no model weights
     - ``@tool`` method on ``MyRobotPrimitives`` (``move_to``, ``rotate_wrist``, ``release``)
   * - **Model-backed**
     - Dedicated model service process called via a model client
     - ``@tool`` method calling ``BaseVLAClient`` / ``BaseWAMClient`` (Pi0.5, RLDX-1, Cosmos Policy)
   * - **Shared built-in**
     - Reused across robots from ``rpent/tools/`` or ``components/tools/``
     - ``rpent/tools/move_to/`` controllers, RGB-D toolkit (``back_project``, ``segment``, ``geometry``)

1. Declare and Register a Primitive
-----------------------------------

Decorate methods on your robot's primitives class with ``@tool``, then register
the bound tools inside your ``Toolkit`` subclass with
``self.add_tools(iter_tools(self._primitives))``:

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
           self._env.chunk_step(build_open_drawer_chunk(dx))
           return ToolResult(data={"ok": True, "dx": dx})

   class MyRobotToolkit(Toolkit):
       def __init__(self, *, env, dashboard_events, state, memory):
           super().__init__(
               dashboard_events=dashboard_events,
               state=state,
               memory=memory,
           )
           self._primitives = MyRobotPrimitives(env)
           self.add_tools(iter_tools(self._primitives))

Key ``@tool`` options:

- **Schema generation**: Python type annotations and Google-style docstrings
  generate the tool schema exposed to every online planner; ``Toolkit``
  validates arguments before invoking the handler.
- **Read-only tools**: mark observation readers (such as ``view_env_state`` and
  ``back_project``) with ``@tool(readonly=True)``. Read-only calls skip
  post-action state capture and can run concurrently with other read-only calls.
- **Module-level tools**: hide internal resources from the model schema with
  ``@tool(exclude=("state",))`` and bind them at registration time with
  ``Tool.with_handler``.
- **Optional action-model tools**: mark tools that require an action model with
  ``@tool(requires_action_model=True)`` so ``Toolkit`` hides them automatically
  when ``action_model_available=False`` (``--no-am``).

.. _add-primitive-model-based:

Model-backed primitives use the same ``@tool`` and ``iter_tools`` registration
flow, calling a ``BaseVLAClient`` or ``BaseWAMClient`` to predict an action
chunk before executing it via ``chunk_step``. See :doc:`add_action_model` for
implementing the model server, client, and runtime startup.

2. State Capture, Uncertainty, and Cancellation
-----------------------------------------------

``Toolkit`` coordinates scheduling, observation capture, and error semantics
around every tool call:

- **Exclusive execution and state capture**: tools without ``readonly=True``
  run exclusively in arrival order. After the handler returns, ``Toolkit``
  calls the subclass's ``get_env_state`` (see :ref:`add-robot-toolkit`) while
  still holding exclusive access so the next observation reflects the
  post-action world. Save images or large arrays through ``EnvState.save``
  (which records logical base names in ``StepRecord.artifacts``) rather than
  returning raw paths or large payloads in ``ToolResult.data``.
- **Uncertain action outcomes** (``execution_uncertain``): a gripper may have
  moved even if an exception interrupted the call or the camera missed a frame.
  By default, ``Toolkit`` sets ``execution_uncertain=True`` on ``ToolResult``
  whenever a non-readonly handler or post-action ``get_env_state`` raises.

  - If a backend returns without confirming whether motion ran, return
    ``ToolResult(data={"error": "No gripper acknowledgement"}, execution_uncertain=True)``
    so callers inspect state before retrying.
  - For read-only tools with side effects (such as ``write_text_file``), set
    ``@tool(readonly=True, uncertain_on_error=True)`` so failed writes flag
    partial updates.
- **Observe between calls**: call ``Toolkit.refresh_observation()`` to capture
  a fresh observation without consuming a planner tool call. It waits for
  running tools to finish and completes before the next tool starts. When
  exporting or replaying actions, skip ``{"action": "refresh_observation"}``;
  for replayable actions, store only the tool name and arguments in
  ``StepRecord.command``.
- **Cancellation**: long-running primitives should check
  ``Toolkit.raise_if_cancelled()`` at safe boundaries so Dashboard interrupts
  and episode boundaries stop cleanly.

3. Reuse Shared Controllers and Toolkits
----------------------------------------

Before building a custom controller or perception stack from scratch, check
whether RPent's shared implementations fit your robot.

Shared ``move_to`` Controllers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your ``move_to`` primitive uses closed-loop Cartesian servoing or
joint-space motion planning, reuse ``servo_move_to`` or ``planned_move_to`` in
``rpent/tools/move_to/`` instead of reimplementing target validation and
convergence checks. See :ref:`add-robot-move-to` for the callback contracts and
working examples.

.. _rgbd-robot-integration:

Register the RGB-D Perception Toolkit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To expose the shared RGB-D tools (:doc:`../toolkits/rgbd`) on a simulator or
real robot, implement ``get_observation(camera=..., step=...)`` on your
platform's observation adapter so it returns a
``components.tools.rgbd.observation.GeometryObservation`` with the RGB image
and its 3D data for that camera and step. The adapter can supply either an
aligned world XYZ map in meters, or an aligned optical-axis depth map in meters
together with camera intrinsics and ``camera_to_world``.

Supply ``up_direction`` to filter ``back_project`` samples by height, and
supply both ``up_direction`` and ``camera_to_world`` when enabling
``geometry``. For multi-camera setups, implement
``additional_observations(primary)`` to return other views from the same step
in the same world frame.

Prepare the observation adapter ``observations``, the session's ``EnvState``
instance ``state``, an initialized segmentation client ``segmenter``, and—when
enabling ``geometry``—a grounding client ``grounder`` (set ``grounder`` to
``None`` if you only need ``back_project`` and ``segment``):

.. code-block:: python

   from functools import partial

   from components.tools.rgbd.back_project import back_project
   from components.tools.rgbd.segment import SegmentTool

   sample = back_project.with_handler(partial(back_project, observations=observations))
   toolkit.add_tool(sample)
   masks = SegmentTool(observations=observations, state=state, segmenter=segmenter)
   toolkit.add_tool(masks.segment)

   if grounder is not None:
       from components.tools.rgbd.geometry.geometry_tool import GeometryTool

       geometry = GeometryTool(
           observations=observations, state=state, segmenter=segmenter,
           grounder=grounder, check_cancelled=toolkit.raise_if_cancelled,
       )
       toolkit.add_tool(geometry.geometry)

``geometry`` caches measurement results for the current observation step. If
you reuse the same geometry tool instance across episodes where step numbers
restart, call ``geometry.reset_cache()`` at the start of each new episode.

4. Design Principles and Verification
-------------------------------------

- **Describe intent, not raw motion.** Prefer ``pi0_pick`` over
  ``execute_action_chunk_of_length_20``.
- **Keep tool data compact.** Return concise status dictionaries in
  ``ToolResult.data``; store images and arrays through ``EnvState.save`` and
  expose them via ``view_env_state`` or perception tools.
- **Enforce guardrails in the environment server.** Planners can invoke any
  tool with arbitrary arguments, so enforce workspace bounds and safety clamps
  in ``env_server``.
- **Test offline on CPU.** Add contract tests under
  ``tests/unit_tests/robots/<name>/`` covering schema generation, argument
  validation, state capture, cancellation, and error handling, then run
  ``pytest tests/unit_tests/robots/<name> -v`` (see :doc:`testing`).
