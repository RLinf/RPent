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

Declare the method on the robot's primitives class and register its bound tool:

.. code-block:: python

   from rpent.tools import ToolResult, iter_tools, tool

   class MyRobotPrimitives:
       @tool
       def open_drawer(self, dx: float = 0.15) -> ToolResult:
           """Pull the grasped drawer handle backwards.

           Args:
               dx: Pull distance in meters.
           """
           self._env.step(build_open_drawer_chunk(dx))
           return ToolResult(data={"ok": True, "dx": dx})

   # In the toolkit, after constructing self._primitives:
   self.add_tools(iter_tools(self._primitives))

Type annotations and the docstring define the model-facing schema. Toolkit
validates arguments and captures state through ``get_env_state`` after execution.
Use ``@tool(readonly=True)`` for readers such as ``view_env_state`` and
``back_project``. For module-level tools, exclude internal resources with
``@tool(exclude=("state",))`` and bind them with ``Tool.with_handler``.
All online planners use the registered declarations.

If your ``move_to`` primitive uses closed-loop Cartesian servoing or
joint-space motion planning, you can reuse the controllers in
``rpent/tools/move_to/``. See :ref:`add-robot-move-to`.

Use ``@tool(background=True)`` for simulation actions that can run while the
planner reasons over existing observations. In Dashboard API or Codex runs with
``--async-tools``, the planner can submit a background action and prepare a
follow-up for success while it runs. The executor checks the action's feedback
against the success condition. If the condition fails or the feedback is
inconclusive, the planner receives the result and observation for review. If the next decision already
requires a fresh observation, the planner calls the ordinary action tool to
receive both in its response. Use ``wait_for_action`` to collect a background
action that was already started without a usable plan. Both paths use the
Toolkit's scheduling, cancellation, and observation capture.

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
- If a readonly tool writes to a file, a failed write can leave the file
  partially updated. Use ``@tool(readonly=True, uncertain_on_error=True)``
  for tools like ``write_text_file``.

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
- **Stateful tools capture state before returning to the planner.** Toolkit
  calls ``get_env_state`` after the handler while retaining exclusive execution.
  ``readonly`` tools skip this capture and may run alongside other readonly tools.
- **Keep result data small.** Tool return values are fed back to the LLM
  as text. Save larger observations through ``EnvState.save``; ``EnvState``
  automatically records each logical base name in its owned
  ``StepRecord.artifacts`` set. Expose images through ``view_env_state`` and
  geometry through environment tools rather than returning raw paths.
- **Guardrails belong in env_server**, not in the toolkit. The LLM
  can and will call any tool with any arguments; workspace bounds
  and safety clamps must be enforced on the server side.
