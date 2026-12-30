MetaWorld
=========

Run tabletop manipulation tasks with RPent in `MetaWorld <https://github.com/Farama-Foundation/Metaworld>`_. A visual planner drives a MuJoCo Sawyer arm with RGB-D observations and scripted Cartesian motion tools, so no VLA checkpoint is needed.

Overview
--------

Check the supported action models, planners, tasks, and hardware before installing.

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      Scripted Cartesian motion tools by default; optionally a compatible external WAM worker.

   .. grid-item-card:: Planners

      ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``

   .. grid-item-card:: Tasks

      Ten MetaWorld 3.0.0 MT10 task types, each run as one fixed MT1 episode.

   .. grid-item-card:: Hardware

      Linux, Python 3.12; an EGL-capable GPU, or CPU rendering with OSMesa.

Tasks
~~~~~

Each run is one episode of one MT10 task type with a fixed seed from 0 to 4294967295; results are not MT10 or MT50 benchmark scores.

.. list-table::
   :header-rows: 1

   * - Task
     - Instruction given to the planner
   * - ``reach-v3``
     - Move the gripper to the visible red goal marker.
   * - ``push-v3``
     - Push the puck to the visible goal marker on the table.
   * - ``pick-place-v3``
     - Pick up the puck and place it at the visible goal marker.
   * - ``door-open-v3``
     - Pull the handle to open the door.
   * - ``drawer-open-v3``
     - Pull the drawer open using its handle.
   * - ``drawer-close-v3``
     - Push the drawer closed.
   * - ``button-press-topdown-v3``
     - Press the button down from above.
   * - ``peg-insert-side-v3``
     - Insert the peg into the side-facing hole.
   * - ``window-open-v3``
     - Slide the window open using its handle.
   * - ``window-close-v3``
     - Slide the window closed using its handle.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

The table separates what the planner sees, which tools step the simulator, and how the task result is decided.

.. list-table::
   :header-rows: 1

   * - Item
     - Description
   * - Observation
     - ``view_env_state`` returns the latest 480 x 480 RGB image, end-effector position, gripper opening, task instruction, cumulative simulator step count (``episode_steps``), recorded snapshot index (``step``), and ``terminated`` / ``truncated`` flags. ``back_project`` reads world coordinates from the recorded depth image. Object and goal coordinates are not exposed.
   * - Action
     - ``move_to`` moves the end effector toward a world XYZ target, and ``set_gripper`` opens or closes the gripper in place. The wrist orientation is fixed. With ``--am-endpoint``, ``wam_act`` executes action chunks from an external WAM worker.
   * - Reward / success
     - MetaWorld's native success signal, saved as ``success`` in ``result.json``. An episode ends at the step limit (500 by default) or when native success triggers. Planner ``finish`` and ``move_to`` returning ``reached`` are not task success.
   * - Task prompt
     - The fixed instruction for the selected task, listed in the table above.

.. dropdown:: Motion and Projection Details

   ``move_to(target_xyz, gripper=None, max_steps=50)`` applies closed-loop XYZ corrections at MetaWorld's native action scale of 0.01 m per step. A call defaults to 50 steps and runs at most 100 steps; its ``tool_result`` reports ``reached``, ``distance_m``, ``steps``, and ``stop_reason``. When a tool result includes an observation, its top-level ``episode_steps`` field is the episode's cumulative simulator count and ``tool_result.steps`` counts only that call. It stops when the end effector is within 5 mm of the target, when progress stalls, when the episode ends, or at ``max_steps``. Motions are not collision-aware.

   The gripper value uses normalized ``[0.0, 1.0]`` (``0.0`` closes, ``1.0`` opens); omit ``gripper`` to hold the current grip. If the end effector already lies within 5 mm of the target and an explicit ``gripper`` value is passed, ``move_to`` still actuates the gripper in place. Use ``set_gripper(gripper, steps=10)`` to open or close in place; it runs at most 50 steps.

   MetaWorld's success tolerance can be looser than 5 mm, so an episode may succeed and end before ``move_to`` reports ``reached``.

   Call ``back_project`` with camera ``primary``, a selection such as ``{"image_shape": [480, 480], "points_rc": [[240, 240]]}``, and the ``step`` returned by ``view_env_state``. ``samples_xyz`` lists world coordinates in metres in the input order. A pixel with invalid or far-plane depth keeps a ``null`` slot, and if no selected pixel has valid depth the result has ``status: "need_observation"``. Pixel coordinates outside the image fail validation. Observation tools do not advance the simulation.

Installation
------------

Install the ``rpent`` launcher once with ``uv tool install ./cli`` if you have
not already (see :doc:`../get_started/installation`), then install the
MetaWorld environment with ``--robot metaworld``. MetaWorld ships its task
assets in the package, so nothing else needs to be downloaded:

.. code-block:: bash

   rpent install --robot metaworld --venv .venv-metaworld
   source .venv-metaworld/bin/activate

.. note::

   ``sim-metaworld`` pins MuJoCo 3.14.0 and requires gymnasium 1.1 or newer. It conflicts with the LIBERO (including LIBERO-plus), RoboCasa, RoboTwin, and RoboDojo simulators and with the single- and dual-arm Franka and RoboTwin robots, which pin MuJoCo, gymnasium, or NumPy versions it cannot share.

Run a Task
----------

Configure your planner credentials (see :doc:`../guides/configure_planner`), set the model name, and run one task:

.. code-block:: bash

   export PLANNER_MODEL=openai:gpt-5.5
   rpent --robot metaworld --task reach-v3 --seed 0 \
     --planner api --model "$PLANNER_MODEL" \
     --output-dir ./runs/metaworld-reach

``rpent`` starts the environment, runs the planner, and stops the environment when the run ends. Common options:

- ``--task``: one of the ten task IDs above; ``reach-v3`` by default.
- ``--seed``: an integer from 0 to 4294967295; 0 by default.
- ``--camera``: ``corner2`` by default, or ``corner``, ``corner3``, ``topview``, ``behindGripper``, and ``gripperPOV``.
- ``--max-episode-steps``: the episode step limit, at most MetaWorld's native 500; 500 by default.
- ``--env-cuda-device``: the physical CUDA GPU for the EGL renderer, for example ``--env-cuda-device 0``. It overrides ``--cuda-device``, the shared default.

MetaWorld uses local task memory, which starts empty; pass ``--memory-dir`` to choose its directory. ``--memory-profile hf``, exploration mode, and Flash Mode are not supported.

For a Dashboard session, replace ``--task reach-v3 --seed 0`` with ``--dashboard``, then claim a task with ``/rpent-task reach-v3 0``. The Dashboard starts a fresh environment for each task, so it cannot be combined with ``--env-endpoint``. See :doc:`../guides/dashboard`.

.. dropdown:: Separate Simulator Environment and Standalone Server

   To run the simulator in another Python environment, pass ``--sim-python /path/to/python``. That interpreter only needs the ``sim-metaworld`` component installed from this repository.

   To reuse a running environment server, start it with the task, seed, camera, and step limit of the run:

   .. code-block:: bash

      python components/sim/metaworld/env_server.py --task reach-v3 --seed 0 \
        --camera corner2 --max-episode-steps 500 \
        --port 18765 --video-dir ./runs/standalone/videos

   Then connect a run to it with the same task, seed, camera, and step limit:

   .. code-block:: bash

      rpent --robot metaworld --task reach-v3 --seed 0 \
        --env-endpoint http://127.0.0.1:18765 \
        --planner api --model "$PLANNER_MODEL"

   Connecting resets the episode, so give each run its own server. ``rpent`` does not stop a server it connects to; the server's owner sets its renderer device and video directory.

View Results
------------

Each run writes its records to ``--output-dir``:

- ``result.json``: ``success`` holds MetaWorld's native success, and ``planner_finish`` holds the planner's ``finish`` report. ``success`` is ``null`` when the environment result is unavailable. The file also records the task, seed, camera, step limit, and planner budget.
- ``states.json``: the manifest of the initial RGB and depth snapshot plus one more recorded after each non-readonly tool call.
- ``videos/episode_0000.mp4``: recorded when ``rpent`` starts the environment, with the initial frame and one frame per executed simulation step.
- ``environment.json``: the simulator's dependency versions, step limit, action scale, and rendering settings.
- ``env_server.log``: the environment log, written when ``rpent`` starts the environment.

External Action Model
---------------------

To let the planner call a running WAM worker that supports MetaWorld, add ``--am-endpoint``:

.. code-block:: bash

   rpent --robot metaworld --task reach-v3 --seed 0 \
     --planner api --model "$PLANNER_MODEL" \
     --am-endpoint http://HOST:PORT \
     --output-dir ./runs/metaworld-wam

The planner gets ``wam_act(max_chunks=1)``, which executes up to ``max_chunks`` predicted action chunks (at most 20). Its ``tool_result`` reports ``chunks_executed``, ``steps_executed``, ``terminated``, ``truncated``, and ``stop_reason`` (``"max_chunks"``, ``"episode_ended"``, ``"empty_actions"``, or ``"stopped"``, unlike ``move_to``, which reports ``tool_result.steps``), plus ``stop_detail`` when set. ``wam_act`` is registered only when ``--am-endpoint`` is configured; see :doc:`../development/add_action_model` for action-model integration details. When a stateless worker (``uses_sessions=False``) fails during ``predict`` before any chunk or step executes, ``wam_act`` returns a tool error payload with an ``error`` string and ``code="action_model_predict_failed"`` (without a ``"success"`` key), with ``execution_uncertain=False`` and no post-action state capture; stateful (``uses_sessions=True``) or post-step failures propagate the underlying exception, which ``Toolkit`` surfaces as a tool error with ``execution_uncertain=True``. ``move_to`` and ``set_gripper`` remain available. RPent checks the worker before it starts the environment, and a Dashboard session shows the worker's status as ``WAM`` next to ``ENV``.

Start and stop a MetaWorld-trained worker yourself; RPent ships none, and LIBERO or RoboTwin checkpoints do not fit this action space.

.. dropdown:: WAM Worker Requirements

   The worker implements the WAM interface described in :doc:`../development/add_action_model` and reports boolean ``uses_sessions``, embodiment ``metaworld_sawyer_4d``, and action space ``metaworld.cartesian.delta.v1``. It may request only the ``primary`` camera, ``eef_position`` (3 values), and ``gripper_opening`` (1 value), and must not declare joint target history.

   Each request carries the top-left-origin RGB image under ``images.primary``, the end-effector position in world metres under ``state.eef_position``, the normalized opening under ``state.gripper_opening`` (shape ``[1]``), and the task instruction. The worker returns finite ``[N, 4]`` actions in ``[-1, 1]``: XYZ world deltas scaled by 0.01 m, then the gripper (+1 closes, -1 opens), at 80 Hz with fixed wrist orientation.

   An incompatible worker fails before the environment starts, and an invalid action chunk fails before any step. Cancellation and the end of the episode stop further actions. Each run or Dashboard task binds its own worker session and releases it when the task ends.

Troubleshooting
---------------

Check ``env_server.log`` in the output directory first when ``rpent`` started the environment.

- **The environment fails to start on a machine without an EGL-capable GPU.** Install the OSMesa libraries and run ``export MUJOCO_GL=osmesa`` before ``rpent``; RPent keeps the backend you set.
- **The renderer uses the wrong GPU.** Pass ``--env-cuda-device 0`` with the physical GPU ordinal; it overrides ``--cuda-device``. If ``MUJOCO_EGL_DEVICE_ID`` is already set in the environment, it takes precedence and both options are ignored.
- **A run with** ``--env-endpoint`` **fails to connect.** Start the server with the same ``--task``, ``--seed``, ``--camera``, and ``--max-episode-steps`` as the run.
- **A run with** ``--am-endpoint`` **fails before the environment starts.** The worker did not answer within 30 seconds or reported an incompatible embodiment, action space, camera, state schema, or joint target history; see WAM Worker Requirements above.
