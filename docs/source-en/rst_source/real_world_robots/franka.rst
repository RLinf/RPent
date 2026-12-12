Single-Arm Franka
=================

.. Product image: https://store.clearpathrobotics.com/products/franka-research-3

.. figure:: https://cdn.shopify.com/s/files/1/1750/5061/products/FR3_image3_x700.png?v=1663341441
   :alt: Full view of a Franka Research 3 arm and gripper
   :figclass: rpent-robot-figure
   :align: center

   Franka arm for real-world experiments.

RPent can control one physical Franka arm through an RLinf ``RealWorldEnv`` worker or the native FR3 backend.

Install
-------

Install ``robot-franka`` into its own environment from the RPent repository root:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-franka --venv .venv-franka-real
   source .venv-franka-real/bin/activate

It includes RLinf, ``rpent-openpi``, and the Franka camera, gripper, and
teleoperation dependencies. The included ``franky-control`` wheel already
bundles libfranka 0.19.0, so a separate system install is only needed if you
replace the bundled wheel or use ROS tooling (see the `official quick-install
guide <https://docs.ros.org/en/humble/p/libfranka/__README.html#quick-install>`_).
The commands below run ``.venv-franka-real/bin/rpent`` so they use that
environment; activating it and running ``rpent`` is equivalent.

Calibration
-----------

Hand-eye calibration is performed with ROS
`easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_. It produces one YAML
per camera (eye-on-base for the external camera, eye-on-hand for the wrist
camera) and saves them under ``~/.ros/easy_handeye/`` by default.

RPent loads those YAMLs directly: list them under ``perception.calibration`` in
the robot config, mapping each camera to its easy_handeye YAML (the checked-in
``robots/franka/config/example.yaml`` already does this):

.. code-block:: yaml

   perception:
     calibration:
       external: ~/.ros/easy_handeye/fr3_external_apriltag_eye_on_base.yaml
       wrist: ~/.ros/easy_handeye/fr3_wrist_apriltag_ee_eye_on_hand.yaml

Paths may be absolute, ``~``-prefixed, or relative; relative paths resolve
against the working directory RPent is launched from.

Development Configuration
-------------------------

The checked-in values are development defaults and must be reviewed before
enabling motion:

* ``robots/franka/config/example.yaml`` contains the machine identity (robot IP,
	camera serials, gripper), workspace geometry (target/reset poses and safety
	limits), and the easy_handeye YAML mapping (see Calibration). It sets
	``backend: franky`` and ``realtime_config: ignore``. On a PREEMPT_RT kernel,
	change ``realtime_config`` to ``enforce`` to refuse startup when real-time
	guarantees are unavailable.

RPent translates this robot-focused schema into the internal RLinf cluster and
environment objects. To use a different file, pass
``--robot-config /path/to/robot_config.yaml``.

Start Ray
---------

The native FR3 backend runs directly on the hardware host. For ``--franka-native``, continue to :ref:`Run Lento on a Franka arm <franka-native-lento>`.

Set the node rank before starting Ray, because Ray captures the environment at
startup:

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head

.. _franka-hardware-safety:

Safety
------

.. warning::

   Keep an operator at the hardware emergency stop (E-stop) whenever motion is
   enabled, and confirm the workspace is clear before starting any command.
   Validate task ``0`` with very small motions before attempting a grasp. Stop
   immediately if camera and state results disagree, if a requested motion is
   not reached, or if any calibration is uncertain. After an E-stop or
   unexpected stop, inspect the physical scene, clear any obstruction, reset
   the robot controller, and restart the session before resuming.

Run a Smoke Test
----------------

Configure the planner and model service using :doc:`../guides/configure_planner` first.

The smoke test verifies that basic analytic motion and gripper primitives work
correctly. To run it, launch RPent with task ``0``:

.. code-block:: bash

   # replace --robot-config with your own config
   .venv-franka-real/bin/rpent --robot franka --task-id 0 \
     --planner claude_code --model claude-opus-4-8 \
     --robot-config robots/franka/config/example.yaml

RPent starts ``robots/franka/env_server.py`` with the current interpreter,
loads the RPent robot config, generates the internal RLinf adapter config,
connects to Ray, waits for ``healthz``, and records the initial state as step
``0``.

VLA Grasp Demo
--------------

RPent provides a demo that uses a VLA to grasp objects. Task ``1`` exposes
``vla_grasp``. Single Franka currently requires a compatible external VLA
service whose observation layout, action layout, checkpoint, and normalization
statistics match the current Franka training configuration:

.. code-block:: bash

   .venv-franka-real/bin/rpent --robot franka --task-id 1 \
     --am-endpoint http://VLA_HOST:PORT \
     --planner claude_code --model claude-opus-4-8 \
     --robot-config robots/franka/config/example.yaml

The VLA server must be deployed separately for now. Without
``--am-endpoint``, analytic motion and gripper tools remain available, but
``vla_grasp`` raises a runtime error.

Tools and Artifacts
-------------------

The extension exposes ``view_env_state``, ``view_camera_meta``, ``move_delta``,
``rotate_delta``, ``open_gripper``, ``close_gripper``, and ``vla_grasp``.
Mutating tools capture robot state, wrist and external RGB images, optional
aligned depth arrays, and camera metadata.

.. _franka-flash:

Franka Flash plans (task cards)
--------------------------------

Single and dual Franka support ``--planner flash`` using a reviewed version-1
JSON plan. A plan records primitive order and motion intent; Molmo selects a
pixel in a fresh camera image for each translation. Existing calibrated depth
projection converts it into robot coordinates. No planning model is called.

The stored translation offset is the demonstrated **actual TCP endpoint**
minus the demonstrated anchor position. Replay adds this offset to the newly
localized anchor and subtracts the current TCP position to obtain the move.
Action order is fixed; interpolation remains the existing controller's responsibility.

First configure the robot and ``perception.calibration`` using the setup above,
start a Molmo service, and record a successful run. Review ``states.json`` and
write ``annotations.json`` keyed by the source step number::

   {
     "1": {"intent": "approach the cup rim", "phrase": "visible cup rim", "camera": "third_person"},
     "2": {"intent": "align the gripper", "rotation_mode": "relative"}
   }

Every translation needs a semantic anchor; every rotation needs an intent and
``relative`` or ``fixed`` rotation mode. Single Franka uses ``third_person`` or
``wrist``; dual Franka uses ``base``, ``d455``, ``left_wrist`` or ``right_wrist``.
The selected view must have depth and valid calibration. Keep each recorded
translation within 0.20 m and each rotation within 0.35 rad.

Generate a plan offline from the reviewed recording (Molmo must be reachable)::

   python -m robots.franka.flash.generate \
     --robot franka --task franka_t0 \
     --robot-config /path/to/robot.yaml \
     --run-dir /path/to/successful-run --annotations annotations.json \
     --molmo-endpoint http://localhost:9000 --destination plan.json

Confirm the source success when prompted. The generator rejects unsupported
commands and does not overwrite an existing destination. It stores hashes of
the robot configuration and calibration files. New recordings save
``recording_fingerprint.json``; generation rejects missing fingerprints or
configuration/calibration changes since recording before localizing anchors.
Re-record after such changes; older recordings without provenance cannot be used.
Replay also checks the plan against the current files. Known observation/verdict
records and an initial confirmed scene reset are excluded from the plan; resets
after task actions are rejected to prevent combining attempts. Dual Franka uses ``--robot dual_franka --task dual_franka_t0``.

Replay from a dedicated operator terminal::

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000

For dual Franka, use ``--robot dual_franka`` and the corresponding plan/config.
Configure Env/VLA endpoints as in the robot setup guide; single-arm plans with
``vla_grasp`` require ``--am-endpoint``. Replay asks before driver initialization
(which may reset the robot), before execution, and for the final task verdict.
Do not use ``--tui``, ``--dashboard`` or ``--explore`` with this mode.

Invalid pixels/depth, workspace violations, excessive motions, and primitive
errors stop replay. Left-arm workspace bounds are checked in the left-base
frame. A successful RPC does not certify task success: the final operator
verdict determines the result. ``flash_outcome.json`` and
``flash_recipe.jsonl`` record the outcome and issued actions.

Only reviewed v1 plans are supported. Experimental supervised v2 plans,
stage splicing, reference-image selection and historical-point reuse are not
part of this interface. These commands require robot-specific installation and
operator validation; offline unit tests do not establish real-robot success.

.. _optional-agent-grounding-fallback:

Large model agent assistance for point selection in Flash mode
--------------------------------------------------------------

In Flash mode, an agent can retry point selection when Molmo cannot find the
target, selects a pixel with invalid coordinates or depth, or its request fails.

When enabled, RPent first captures a fresh observation, then asks the agent to
retry once on the same object part. If that attempt also fails, replay stops
without executing that motion. The next translation starts with Molmo again.

This feature is disabled by default and only applies to live replay in Flash
mode, not offline plan generation.

To enable it, add ``--grounding-agent-model`` to the replay command:

.. code-block:: bash

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000 \
     --grounding-agent-model codex:YOUR_MODEL

You can use Astra or another large model already supported by RPent to improve
the point-selection success rate. Replace ``YOUR_MODEL`` with the model name;
the model must support images and structured output.
For dual Franka, use ``--robot dual_franka`` with its plan and robot configuration.

See :doc:`../guides/configure_planner` for model login and API setup.
Use ``codex:model`` for Codex CLI or ``provider:model`` for an API model.
Add ``--grounding-agent-base-url`` if you need to override the model endpoint.

Codex reuses your model/provider settings and file-based login to run the
fallback agent. It does not load your MCP servers or plugins. If an enabled MCP
server is detected, the request stops before sending the image. If your login
is stored only in the OS keyring, use file-based login or set ``CODEX_API_KEY``.

Each attempt is saved in the step's ``flash_grounding.json``. Agent requests
may incur model costs. The current request timeout is 90 seconds; tokens from
agent point-selection requests are not included in the Flash planner's counts.

.. _franka-native-lento:

Run Lento on a Franka Arm
------------------------------------------

For a recorded pick-and-place example, see :doc:`Move Corn onto a Plate <../real_world_demos/single_franka>`.

Lento plans each turn from camera images and recorded action feedback.
For RLinf, keep Ray running, use your RLinf robot configuration and omit
``--franka-native`` from the local example below.

Prepare the Hardware Host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the native FR3 backend, skip Ray and complete these steps before moving the arm.

- Follow Install and Calibration above. Activate ``.venv-franka-real`` in each terminal. It includes ``franky-control``.
- Use a real-time kernel, an activated Robotiq, the Orbbec SDK, libjpeg headers and a C++17 compiler. The RealSense wrist camera supplies registered depth. Install FFmpeg for recording.
- On the planner host, configure the :ref:`model API <planner-stateless-api>` and install the :ref:`Python sandbox <pyrua-sandbox>`.

Copy the configuration from the repository root.

.. code-block:: bash

   cp -n robots/franka/config/example.yaml "$HOME/franka-native.yaml"

Build the Femto capture program with your SDK path. Rebuild it when upgrading from the fixed 180-degree version.

.. code-block:: bash

   ORBBEC_SDK="/opt/OrbbecSDK"
   g++ -std=c++17 robots/franka/native/femto_record_stream.cpp -I"$ORBBEC_SDK/include" \
     -L"$ORBBEC_SDK/lib" -lOrbbecSDK -ljpeg -pthread -o "$HOME/femto_record_stream"

Edit the copy of the robot config. Set the controller IP, Robotiq serial port, Femto and wrist-camera serials, calibration paths and workspace limits. Add the following mapping, replacing the URDF path and the three placeholders with the measured finger-pad center in flange coordinates (meters).

.. code-block:: yaml

   native:
     robot_urdf: /path/to/fr3.urdf
     orbbec_sdk: /opt/OrbbecSDK
     femto_bridge: ~/femto_record_stream
     femto_rotation_deg: 0
     grasp_tcp_flange_xyz_m: [<measured_x>, <measured_y>, <measured_z>]

Use ``native.femto_rotation_deg: 0`` (default) for an upright camera or ``180`` for an inverted mount. The SDK rotates color and depth together. The capture program adjusts the intrinsics to preserve the calibrated optical frame. Recalibrate after moving the camera.

Both ``native.global_depth_offset_base_m`` and ``native.global_grasp_offset_base_m`` are translations ``[x, y, z]`` in robot-base coordinates, in meters. Both default to ``[0, 0, 0]``. The former corrects projected global-camera points. The latter adds a translation only for global-camera pregrasp targets.

Run and Verify a Task
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Follow the :ref:`hardware safety checks <franka-hardware-safety>` before moving the arm or calibrating a pen. Replace the API key, served model ID and URL in each example. Each command creates its own output directory.

.. code-block:: bash

   export OPENAI_API_KEY="<your-api-key>"
   rpent --robot franka --robot-config "$HOME/franka-native.yaml" \
     --planner stateless --policy-mode code --stateless-backend api --no-am \
     --model "openai-chat:your-served-model" --base-url "http://localhost:8000/v1" \
     --output-dir "$(mktemp -d "$HOME/franka-run.XXXXXXXX")" \
     --franka-native \
     --franka-task "Lift the green block and put it back where it started."

Check that the block clears the table and stays at its original position after release. The hardware process writes ``native_motion.jsonl`` under its ``--output-dir``.

Grounding, Recording and Observation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add ``--grounder-url`` to ``rpent`` for visual targets. Without a grounder, ``move_pose`` accepts only ``position_xyz``. Add ``--franka-record-femto`` to the hardware process to record ``demo_raw.mkv``.

For asynchronous monitoring, run this alternative command. ``--async-observer`` runs a separate observer. ``--observer-mid-act`` enables checks during motion. The example polls once per second, starts checking at step 1 (``--observer-mid-act-min-steps``) and requires one confirmation to interrupt (``--observer-mid-act-confirm-count``).

.. code-block:: bash

   export OPENAI_API_KEY="<your-api-key>"
   rpent --robot franka --robot-config "$HOME/franka-native.yaml" \
     --planner stateless --policy-mode code --stateless-backend api --no-am \
     --model "openai-chat:your-served-model" --base-url "http://localhost:8000/v1" \
     --output-dir "$(mktemp -d "$HOME/franka-run.XXXXXXXX")" \
     --franka-native --async-observer --observer-model "openai-chat:your-served-model" \
     --observer-base-url "http://localhost:8000/v1" --observer-mid-act \
     --observer-mid-act-poll-interval-s 1.0 --observer-mid-act-min-steps 1 \
     --observer-mid-act-confirm-count 1 \
     --franka-task "Lift the green block and put it back where it started."

Use a Separate Hardware Service
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start the service in a hardware terminal. RPC port ``9700`` has no authentication. Keep it on loopback and use an authenticated tunnel for remote clients.

.. code-block:: bash

   python -m robots.franka.native.server --robot-config "$HOME/franka-native.yaml" \
     --host 127.0.0.1 --port 9700 --output-dir "$(mktemp -d "$HOME/franka-native.XXXXXXXX")"

In a second terminal, use matching workspace limits and calibration files. The following command connects to the local endpoint.

.. code-block:: bash

   export OPENAI_API_KEY="<your-api-key>"
   rpent --robot franka --robot-config "$HOME/franka-native.yaml" \
     --planner stateless --policy-mode code --stateless-backend api --no-am \
     --model "openai-chat:your-served-model" --base-url "http://localhost:8000/v1" \
     --output-dir "$(mktemp -d "$HOME/franka-run.XXXXXXXX")" \
     --env-endpoint http://127.0.0.1:9700 \
     --franka-task "Lift the green block and put it back where it started."

.. dropdown:: Optional XVisio Wrist Camera

   For RGB-only XVisio, select ``xvisio_fisheye``, omit ``perception.calibration.wrist`` and set ``native.xvisio_bridge`` to the compiled program.

   .. code-block:: bash

      g++ -std=c++17 robots/franka/native/xvisio_capture.cpp -I/usr/include/xvsdk -lxvsdk -pthread -o "$HOME/xvisio_capture"

.. dropdown:: Pen Calibration and Writing

   Pivot the pen about a fixed tip at several orientations. In the calibration JSON, ``grasp_tcp_flange_xyz_m`` must match the configured pad center. Store the measured tip offset in ``result.offset_tcp_m``. Measure the board height in the robot base frame. Use meters throughout.

   Pass ``--franka-pen-calibration`` and ``--franka-board-z-m`` together on the hardware service command line or on ``rpent --franka-native``. YAML rejects these settings. Pass ``--franka-reference-image`` to ``rpent``. Motion targets and workspace limits refer to the tip. Wrist projection uses the controller end-effector pose.

Recover From a Failed Action
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After a failed grasp, check a fresh camera image and measured gripper state before retrying. If a motion fault or reflex occurs, stop the task, inspect the hardware and controller fault, then restart the native backend after recovery. The motion trace compares observed jerk to nominal FR3 FCI limits for diagnosis. Collision thresholds come from Franky unless set explicitly in the hardware configuration.

Stop the Run
------------

Press Ctrl+C in the terminal to request RPent shutdown; use the hardware emergency stop for an emergency. Check the arm and gripper before shutting down services through the controller's shutdown procedure.
