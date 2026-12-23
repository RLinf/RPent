.. _lento-mode:

Lento Mode
==========

In Lento mode, the stateless planner controls the robot from Python without an action model. Each turn it writes one Python cell that reads observations through ``data.*`` and moves the robot through ``robo.*``. Molmo locates targets in the camera images, FastPerception builds an optional semantic map, and an optional asynchronous observer watches the robot and can interrupt a cell to trigger a replan.

Select Lento with ``--planner stateless --policy-mode code --code-api lento``. :doc:`PyRUA Mode <pyrua>` also runs planner-written Python, with the ``api``, ``claude_code``, ``codex``, ``gemini_cli`` or ``opencode`` planner and each robot's default tools.

.. _lento-supported:

Supported Robots and Simulators
-------------------------------

Each page below covers installation and gives a complete run command.

.. list-table::
   :header-rows: 1

   * - Robot or simulator
     - How to select Lento
   * - :doc:`VLABench <../simulators/vlabench>`, :doc:`RoboPaint <../simulators/robopaint>` and :doc:`RoboColiseum <../simulators/robocoliseum>`
     - Lento is the only mode; the run command on each page uses it.
   * - :ref:`RoboCasa365 <robocasa-lento>`, :ref:`RoboTwin <robotwin-lento>`, :ref:`RoboDojo <robodojo-lento>` and :ref:`RoboLab <robolab-lento>`
     - Add ``--code-api lento``. The default, ``--code-api default``, keeps the action-model workflow.
   * - :doc:`Single-Arm Franka (Native FR3) <../real_world_robots/franka_lento>`
     - The launcher on the robot host starts a Lento run on a GPU worker.

.. _lento-prepare:

Prepare the Sandbox and Inference Services
------------------------------------------

Prepare the planner host before the first run:

#. Install ``nono`` as described in :ref:`pyrua-sandbox`. Lento runs every Python cell in that sandbox.
#. Start a RUAInfer server as described in the `RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_. Pass its URL with ``--ruainfer-url``; RPent reads the services it offers from the server.
#. Check that the server offers the roles your run uses:

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent check-inference --ruainfer-url "$RUAINFER_URL" --roles planner observer grounder segmenter

Each role passes with ``[OK]``. Drop a role from ``--roles`` when your run does not use it:

.. list-table::
   :header-rows: 1

   * - Role
     - Service
     - Used by
   * - ``planner``
     - The planner model
     - ``--stateless-backend api``
   * - ``observer``
     - A vision model
     - The asynchronous observer
   * - ``grounder``
     - Molmo
     - ``--pointing-mode molmo`` and ``robo.ground``
   * - ``segmenter``
     - FastPerception
     - ``--map``

With ``--stateless-backend codex``, the planner signs in through :ref:`Codex <planner-codex>` and does not use the ``planner`` role. To use a model API without RUAInfer, see :ref:`planner-stateless-api`.

.. _lento-flags:

Adjust a Run
------------

These flags behave the same on the seven simulators above. A simulator page states when it rejects a flag or changes its default.

.. list-table::
   :header-rows: 1

   * - Flag
     - Effect
   * - ``--stateless-backend``
     - ``codex`` (default) runs the planner through Codex; ``api`` calls the ``planner`` role.
   * - ``--pointing-mode``
     - ``molmo`` (default) locates targets with the ``grounder`` role. Simulators that accept ``none`` remove ``robo.ground`` and switch ``robo.move_pose`` to ``xyz``. RoboLab always uses Molmo and does not take this flag.
   * - ``--map`` / ``--no-map``
     - Turn the semantic map on or off (on by default; RoboPaint does not support ``--map``). With ``--no-map``, ``data.state()`` returns ``semantic_map`` as ``None``.
   * - ``--async-observer`` / ``--no-async-observer``
     - Turn the asynchronous observer on or off. RPent turns it on whenever it knows an observer URL and model, from RUAInfer or from ``--observer-url`` and ``--observer-model``, unless you pass ``--no-async-observer``.
   * - ``--max-cells``
     - Limit the Python cells in one episode (default ``120``; ``800`` on RoboPaint).

The run stops at startup if Molmo grounding is on without a grounder, or if the semantic map is on without a segmenter.

.. dropdown:: Optional: Direct Endpoints

   To run without RUAInfer, replace ``--ruainfer-url "$RUAINFER_URL"`` with ``--planner-url`` and ``--planner-model`` for the planner, ``--grounder-url`` for Molmo, and ``--segmenter-url`` for the semantic map. Add ``--observer-url`` and ``--observer-model`` to use the asynchronous observer, or remove ``--async-observer`` if you do not configure one. Omit ``--grounder-url`` with ``--pointing-mode none`` and ``--segmenter-url`` with ``--no-map``.

.. _lento-python-api:

Python API
----------

The seven simulators above provide the calls below (except where noted). Each simulator page lists its cameras and any extra primitives, and the planner receives the full API reference in its system prompt. Call ``robo.*`` methods with keyword arguments. Each call returns a result dictionary when it fails as well as when it succeeds, so the planner checks its status before continuing.

.. list-table::
   :header-rows: 1

   * - Call
     - What it does
   * - ``data.state()``
     - Returns the current state without moving the robot or stepping the simulator: ``observation_id``, ``robot`` (end-effector pose, plus gripper, joint, contact, base or torso state as supported), ``semantic_map``, the ``measurements`` from earlier successful grounding calls, ``observation_refs``, ``actions_executed`` and ``environment_terminal``.
   * - ``data.read(ref)``
     - Returns a NumPy copy of an array in ``observation_refs``: RGB, depth in meters, camera intrinsics or ``world_from_camera``. ``ref`` is the reference string or its entry.
   * - ``robo.move_pose``
     - Moves the end effector to ``target``, a visible surface given as ``query`` and ``camera`` with an optional ``offset_xyz`` in world meters (or ``xyz`` under ``--pointing-mode none``). ``quaternion_xyzw`` sets an absolute orientation; pass it alone to rotate in place.
   * - ``robo.move_delta``
     - Moves the end effector by ``dxyz`` in world meters, with an optional ``rotation_vector_world`` in radians.
   * - ``robo.set_gripper``
     - Opens or closes the gripper (not provided on RoboPaint).
   * - ``robo.ground``
     - Locates a point on a visible surface from a text ``query`` (and optional ``camera``) and returns its world position (omitted under ``--pointing-mode none``).
   * - ``robo.finish``
     - Requests to end the session with ``status="success"`` or ``status="stuck"`` and a ``summary``. Calling it does not establish task success.

RoboCasa365, RoboTwin, RoboDojo and RoboColiseum also provide ``robo.parallel(actions=[...])``, which runs several motions in one control stream. Each action is a dictionary with a ``"primitive"`` key, and each one counts as one action. RPent prepares and plans every action before anything moves, so a grounding or planning failure moves nothing. Motion that has run is not rolled back if a later step fails.

.. _lento-results:

Read the Result
---------------

Only the environment's native verdict counts as task success. Each simulator page names the result file (``result.json``, or ``task_status.json`` on RoboTwin) and field that hold it. If the operator cancels the run, cleanup fails, or an action's outcome is uncertain, that field is ``null`` and the run has no verdict.

These files in the output directory record what the planner did:

- ``stateless/report.json``: planner status for the run.
- ``stateless/system_prompt.txt`` and ``stateless/turn_*.json``: the system prompt and each turn's inputs.
- ``stateless/async_observer.jsonl``: observer checks and interruptions, written when the observer is on.
- ``code_policy/``: submitted cells, robot calls and worker logs (see :ref:`pyrua-run-records`).
- ``run.log``: the RPent process log.

.. _lento-limits:

Limits
------

Lento runs do not read or write task memory, and ``--planner stateless`` rejects ``--explore``. Use a simulator's default mode for :doc:`memory`.
