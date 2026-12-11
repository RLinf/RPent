ARX5 Dual Arm
=============

Use the head and wrist cameras to locate a tabletop target with Molmo, then use Qwen to lift the right gripper 3 cm along the table's +Z axis.

.. figure:: https://arx-global.us/assets/img/x5.webp
   :alt: ARX X5 robot arm
   :figclass: rpent-robot-figure
   :align: center

   ARX X5 product image from ARX.

Installation
------------

This example uses two Linux x86_64 hosts with Git and uv. Prepare both hosts before starting an arm service.

* **Robot host** runs Ubuntu 24.04. Connect one SocketCAN adapter per arm and three RealSense RGB-D cameras (head, left wrist, right wrist). The pinned vendor SDK requires CPython 3.12.
* **Planner (A800 host)** runs the RPent CLI and needs SSH access to the robot host. Provide a Qwen vision model that accepts OpenAI Chat Completions with tool calls. For grounding, provide a Molmo Role RPC service that supports ``grounder.ground`` in surface mode. The example uses Molmo on Planner at port 33683.

From your home directory on **both hosts**, check out the same RPent revision and install the ARX5 component. Start each new terminal in this checkout with the environment active.

.. code-block:: bash

   cd "$HOME"
   git clone --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

Prepare the Hardware on the Robot Host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the RPent checkout, install the upstream ARX5 driver dependencies into the active environment. The SDK checkout contains the compiled Python package and arm models.

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   git -C "$HOME/RLinf" checkout --detach 534de60e5086563db5ffd2b1eecc30d0897bb238
   git clone https://github.com/ARXroboticsX/ARX5_beta.git "$HOME/ARX5_beta"
   git -C "$HOME/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
   uv pip install -r "$HOME/RLinf/requirements/embodied/envs/arx5.txt"

Set the import path in each robot-host service terminal. This check loads the drivers without opening a device.

.. code-block:: bash

   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from bimanual import SingleArm; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera; import pyrealsense2'

Follow the `vendor CAN setup <https://github.com/ARXroboticsX/ARX5_beta/blob/6768e886935c7a8a368e4dc29adfe10a8b7ca473/readme.md>`_ to assign and start both interfaces. The commands below use left ``can1``, right ``can3`` and X5-2023 (the default arm type). For X5-2025 add ``--arm-type 2`` to the corresponding service command. Check both links and list the camera serials before copying the calibration template.

.. code-block:: bash

   ip -brief link show can1
   ip -brief link show can3
   python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
   cp robots/arx5/config/example.yaml station.yaml

Enter the measured calibration in ``station.yaml``. Use meters for translations and verify that table +Z points up.

* **Arms.** Set each ``endpoint`` to its local service address. For each ``table_from_base``, enter the rigid 4×4 transform from that arm's base into table coordinates. For homing, record six measured joint angles in radians in each ``home_joints_rad``.
* **Cameras.** Set the three unique ``serial`` values as quoted strings. Use a ``size`` supported by both color and depth (the template uses 1280×720 for the head and 640×480 for the wrists). For ``parent_from_camera``, enter the 4×4 transform from the optical frame to the table for the head, or to the corresponding J6 frame for a wrist.
* **Gripper and grounder.** Measure ``j6_to_tcp_m`` from J6 to the gripper center in J6 coordinates (the template uses 0.12 m along local +X). Set ``molmo_endpoint`` to the address reachable from Planner.

Start the Arm Services on the Robot Host
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. warning::

   Opening the SDK initializes the arm even in read-only mode. Clear the workspace and keep an operator at the hardware stop during startup and motion.

Start the left service, then the right service in a second terminal on the robot host. Use the same lock directory. The right service opens all three cameras and combines aligned RGB-D with feedback from both arms.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME"

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml

Connect Planner to the Station
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The arm services listen on the Robot Host's loopback interface. From the RPent checkout on Planner, enter the robot host's SSH destination, copy the calibrated file and keep the port forwards running in this terminal. Using the same port numbers lets both copies of the file use the template's loopback arm addresses.

.. code-block:: bash

   read -rp 'Robot host SSH destination (user@host): ' ROBOT_HOST
   scp "$ROBOT_HOST:RPent/station.yaml" station.yaml
   ssh -N -o ExitOnForwardFailure=yes \
     -L 127.0.0.1:55283:127.0.0.1:55283 \
     -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

In a second Planner terminal, install and check the :ref:`PyRUA sandbox <pyrua-sandbox>`. Set ``OPENAI_API_KEY`` as required by your Qwen service. Enter its Chat Completions base URL (including ``/v1``) and the model ID it serves. Check both inference endpoints, substituting the configured Molmo URL if needed.

.. code-block:: bash

   read -rp 'Qwen API base URL: ' BASE_URL
   read -rp 'Qwen model ID: ' MODEL_ID
   rpent check-inference --roles planner grounder --planner-url "$BASE_URL" \
     --planner-model "$MODEL_ID" --planner-api-key "${OPENAI_API_KEY:-}" \
     --grounder-url http://127.0.0.1:33683

An ``[OK]`` for each role confirms endpoint health. The grounding check and lift below exercise the models. If a model service listens on a different host's loopback interface, forward its port to Planner using the same SSH pattern.

Run a Task
----------

Locate a Target Without Moving
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On Planner, name a visible surface point in the selected camera. For example, place an orange toy in the right wrist view and run the following check.

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera right_wrist --query 'center of the orange toy'

A successful check prints JSON with ``"found": true``, an ``observation_id``, table-frame ``xyz`` in meters and the ``depth_camera`` that supplied the depth. If the command exits nonzero, check the target, camera visibility, depth and calibration before attempting motion.

Lift the Right Gripper 3 cm
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Have the operator support the right arm, stop its read-only service and restart it with ``--enable-motion`` added to the right-arm command. Keep the left service read-only. Clear the space above the right gripper. Run the CLI from a plain interactive terminal on Planner (use ``ssh -t`` over SSH). ARX5 does not support ``--tui`` or ``--dashboard``. Choose a fresh output directory for each run.

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --task-language 'Record both TCP positions. Use move_delta once on the right arm with dxyz=[0,0,0.03] in table coordinates and fixed orientation. End the cell. Next turn, report final minus initial right TCP Z and check that the left TCP stayed still. Finish without another move.' \
     --output-dir runs/arx5-lift

Translations and gripper-center targets use meters in the table frame. Omitting the orientation holds the measured wrist orientation. An absolute orientation uses a unit quaternion in ``xyzw`` order. The default minimum translation is 2 mm.

View Results
------------

Use the receipts and images in ``runs/arx5-lift/`` to verify the lift.

#. In ``code_policy/calls.jsonl``, find one ``move_delta`` for the right arm with ``dxyz`` equal to ``[0, 0, 0.03]``. In ``result.tool_result``, a full lift has ``goal_reached`` set to true, ``tcp_error_mm`` and ``j6_error_mm`` at most 5, and ``orientation_error_deg`` at most 3.
#. Match ``result.state.observation_id`` from the move to all three ``images[].observation_id`` values in the next ``stateless/turn_*.json``. In table-frame ``tcp_xyz``, final Z minus initial Z should be about 0.03 m for the right arm. Check that the left TCP stayed still.
#. Use ``result.step`` to find the matching numbered images under ``head.png/``, ``left_wrist.png/`` and ``right_wrist.png/``. The planner's ``finish`` ends the run. Verify the physical outcome against the images and the actual station.
#. If the receipt or images are missing, inspect ``run.log`` for the controller or observation error before issuing another command.

Optional Asynchronous Observer
------------------------------

To have a second vision model review camera images during the run, add the following flags to the lift command with your observer's model ID and OpenAI-compatible base URL. Review events in ``stateless/async_observer.jsonl``. The observer may interrupt a cell to request replanning. Keep the operator at the hardware stop.

.. code-block:: text

   --async-observer --observer-model "$OBSERVER_MODEL" --observer-base-url "$OBSERVER_URL"

Stop and Recover
----------------

Press Ctrl+C in the planner terminal to cancel. An active command requests a hold and checks feedback. Use the hardware stop when an immediate stop is needed. For ``execution_unknown`` or ``operator_stop_unconfirmed``, secure the arms and check the physical pose and CAN feedback at the robot host before restarting the affected controller. After an observation failure, check the previous motion receipt, SSH tunnel and camera streams before moving again.

For a gripper task, ``stationary_contact`` means that the gripper stopped closing short of its closed position. Verify the object in the camera views.

If both arms need to return home, support them and restart both services with ``--enable-motion --enable-joint-home``. On Planner, preview both return paths and check the minimum J6 and TCP heights, joint travel and duration.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

Support any held objects and clear both return paths before executing. The reset previews both paths, then opens the right gripper and homes the right arm before repeating the sequence on the left. Check the terminal for both completion messages.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both --execute
