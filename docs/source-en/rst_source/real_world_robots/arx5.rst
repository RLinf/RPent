ARX5 Dual Arm
=============

Run an ARX5 tabletop station through RPent's native planner. The planner
reads RGB-D from the head and wrist cameras, uses Molmo to
locate targets, and sends one arm action at a time. After each action it
receives measured feedback and a new observation.

Install and Configure the Station
---------------------------------

Use an edge host with Linux SocketCAN and Python 3.10–3.12. Connect two
ARX5 arms and three RealSense cameras to the same edge host. Use the RLinf
revision
``534de60e5086563db5ffd2b1eecc30d0897bb238`` and ARX5 SDK revision
``6768e886935c7a8a368e4dc29adfe10a8b7ca473``. The edge Python environment
must provide both ``rlinf`` and ``bimanual``.

From the RPent checkout, install the component and copy the station template:

.. code-block:: bash

   ./rpent-install.sh install robot-arx5 --venv .venv-arx5
   source .venv-arx5/bin/activate
   cp robots/arx5/config/example.yaml station.yaml

On the edge host, set the paths below to your upstream RLinf checkout and the
ARX5 SDK directory containing ``bimanual``. Run the check in the same Python
environment as the arm services. It must have the dependencies of both checkouts.

.. code-block:: bash

   export PYTHONPATH="/path/to/RLinf:/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'import bimanual; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera'

Fill in these values before starting the services:

.. list-table::
   :header-rows: 1

   * - Setting
     - Value
   * - ``arms``
     - One RPC endpoint per arm and a rigid 4×4 matrix that maps that arm's
       base coordinates into the table frame. Set six measured
       ``home_joints_rad`` values per arm for the reset workflow.
   * - ``cameras``
     - The serial and RGB resolution of each camera. For ``parent_from_camera``,
       use optical-camera to table for the head and optical-camera to the
       corresponding J6 frame for each wrist.
   * - ``j6_to_tcp_m``
     - Vector from J6 to the mounted gripper center, expressed in the J6 frame
       in metres. The example uses 0.12 m along local +X.
   * - ``molmo_endpoint``
     - Address of the RPent-compatible Molmo grounder.

Start the Services
------------------

The example uses left ``can1``, right ``can3``, and ports 55283 and 59295.
Confirm the mapping on your station before using these commands. Run each
server in a separate edge-host terminal with the environment active.

.. warning::

   Starting an arm service initializes the SDK connection. Prepare the
   station for initialization, clear the motion area, and keep an operator
   at the hardware stop while motion is enabled.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --station-config station.yaml --lock-dir "$HOME" --enable-motion --enable-joint-home

Use the same lock directory for processes that claim these CAN interfaces.
For a read-only run, start both services without the two enable flags. The
SDK still initializes. Both RPC servers bind to
loopback. Run the planner on the edge host or route its connections to the
operator-owned endpoints.

The right environment serves the three RGB-D images and both measured poses
in one observation. Each arm reads feedback from its own SDK
connection. Each observation refreshes the two arm states and then reads the three
cameras. RGB and depth use the configured image size (1280×720 for the head
in the example); the driver aligns depth pixels to colour. The native reader
uses host frame age rather than matching individual exposures to joint packets.
After an action, a frame must have entered the driver cache after the feedback
boundary. Older station files may keep ``depth_size``; native capture uses
``size`` for both streams. To use an existing compatible snapshot service instead,
omit ``--station-config`` and set ``snapshot_url`` in the planner configuration
(optionally with ``snapshot_token_file``).

Verify Grounding on the Planner Host
------------------------------------

Install ``robot-arx5`` in the planner's Python environment as well. RealSense
distortion correction uses ``pyrealsense2`` on that host. With the arm services
and Molmo running, set the query to describe a point visible in the chosen
camera. Run this read-only check from the repository root:

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera right_wrist --query 'center of the orange toy'

The check takes one observation. On success it prints ``found: true``,
the table-frame ``xyz`` in metres and the ``depth_camera`` used. An unresolved
point or service error produces a nonzero exit status.

For an offline regression check, run the following in a development
environment with the ARX5 component and pytest installed. It uses simulated
hardware and loopback RPC. The native Python worker case requires Linux and
``nono`` on the executable path.

.. code-block:: bash

   python -m pytest -q -rs tests/unit_tests/robots/arx5

Preview and Reset
-----------------

With the controller services ready and the measured home angles configured,
preview both return paths:

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

Check the two preview results for minimum J6 and gripper-center heights,
joint travel and expected duration. Preview reads feedback without issuing
a motion command. After clearing the return paths and confirming both
grippers can open, run the reset:

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both --execute

The reset previews both arms before opening a gripper, then returns the
right arm followed by the left. Check the output for both completions.

Run and Inspect a Task
----------------------

For stateless Python planning, follow :ref:`pyrua-sandbox` on the planner
host and configure the :ref:`Codex planner <planner-codex>`. Start with
an observation task and inspect the three views:

.. code-block:: bash

   rpent --robot arx5 --planner stateless --arx-config station.yaml \
     --task-language 'Observe the three camera views and describe the objects. Do not move either arm.' \
     --output-dir runs/arx5-observe

To test a 3 cm lift with an OpenAI-compatible planner, set
``MODEL_ID`` and ``BASE_URL`` for your service and configure its credentials
as described in :ref:`planner-api`. Clear the path above the right gripper
before running this command on motion-enabled services:

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --task-language 'Use move_delta once to raise the right gripper by 3 cm along table +Z. Keep its orientation fixed. Check the new observation and finish.' \
     --output-dir runs/arx5-lift

Check ``code_policy/calls.jsonl`` for a right-arm displacement of
``[0, 0, 0.03]`` metres and the measured gripper-center error. Confirm that the
next turn in ``stateless/`` uses the observation ID returned after the move.

``move_pose``, ``move_delta`` and ``move_path`` use metres in the table frame.
Absolute orientation is a unit ``xyzw`` quaternion. Omitting orientation
keeps the measured wrist orientation. The default minimum translation is 2 mm.
Both pose targets and relative translations follow interpolated trajectories. The
controller checks IK, joint limits, path deviation and duration before execution.

Inspect ``run.log`` and the task transcript in the output directory for measured
receipts. Each saved step has images under ``head.png/``, ``left_wrist.png/``
and ``right_wrist.png/``.
``stationary_contact`` confirms a stable gripper opening after
contact. Check the final images or the physical station to verify the task outcome.

Stop and Recover
----------------

Press Ctrl+C in the RPent terminal to cancel a run. An active arm command
requests a hold and checks the measured feedback. Keep the hardware stop
within reach for an immediate stop. Check the station before resuming if
the controller reports ``operator_stop_unconfirmed`` or ``execution_unknown``.

If a command reports ``controller_not_ready``, check the corresponding
controller's output, power and CAN feedback. If observation fails, check
the observation RPC, the three camera streams and the feedback from both arms.
After a post-action observation failure, consult the motion receipt and
check the physical pose before sending another command.
