ARX5 Dual Arm
=============

Connect two ARX5 arms and three RealSense cameras to RPent, then use the right arm to :doc:`pick up a teddy bear <../real_world_demos/arx5>` and lift it 5 cm.

Installation
------------

Use an Ubuntu 24.04 x86_64 host with Git and uv. Connect one SocketCAN adapter per arm and one camera on the head and each wrist. The pinned SDK requires CPython 3.12. In each new terminal, return to ``~/RPent`` and activate ``.venv-arx5``.

.. code-block:: bash

   cd "$HOME"
   git clone --depth 1 --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

On the machine running the planner, install and verify the :ref:`PyRUA sandbox <pyrua-sandbox>` before running the Python tool. This guide runs the planner on the robot host unless you choose a separate planner host.

Prepare the Hardware on the Robot Host
--------------------------------------

Install the driver dependencies from the RPent checkout. The RLinf camera driver imports the scheduler, which requires Ray and PyTorch. Use the CPU build of PyTorch. No Ray cluster is required.

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   git -C "$HOME/RLinf" checkout --detach 534de60e5086563db5ffd2b1eecc30d0897bb238
   git clone https://github.com/ARXroboticsX/ARX5_beta.git "$HOME/ARX5_beta"
   git -C "$HOME/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
   uv pip install -r "$HOME/RLinf/requirements/embodied/envs/arx5.txt"
   uv pip install --torch-backend cpu 'ray>=2.47' 'torch>=2.5'
   uv pip check

Set the import path on the robot host. This check loads the drivers without opening a device.

.. code-block:: bash

   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from bimanual import SingleArm; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera; import pyrealsense2'

Follow the `vendor CAN setup <https://github.com/ARXroboticsX/ARX5_beta/blob/6768e886935c7a8a368e4dc29adfe10a8b7ca473/readme.md>`_ to assign and start both interfaces. The commands below use left ``can1``, right ``can3`` and X5-2023 (the default arm type). For X5-2025 add ``--arm-type 2`` to the corresponding service command. Check both links and list the camera serials before copying the calibration template.

.. code-block:: bash

   ip -brief link show can1
   ip -brief link show can3
   python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
   cp robots/arx5/config/example.yaml station.yaml

Configure the Station
---------------------

Enter the measured calibration in ``station.yaml``. Use meters for translations and verify that table +Z points up.

* **Arms.** Set each ``endpoint`` to its local service address. For each ``table_from_base``, enter the rigid 4×4 transform from that arm's base into table coordinates. For a joint reset, set each arm’s ``home_joints_rad`` to its six measured joint angles in radians. Leave it blank for a tabletop reset.
* **Cameras.** In ``station.yaml``, uncomment the top-level ``camera_endpoint``. Match each quoted ``serial`` to its physical camera. Choose a ``size`` supported by both color and depth. The template uses 1280×720 for the head and 640×480 for each wrist.
* **Gripper.** Measure ``j6_to_tcp_m`` from J6 to the gripper center in J6 coordinates (the template uses 0.12 m along local +X).
* **Grounding.** Set the top-level ``molmo_endpoint`` to the address the planner uses to reach Molmo (for example ``http://<inference-server>:28320``, or ``http://127.0.0.1:33683`` when using the optional SSH tunnel below).

.. code-block:: yaml

   camera_endpoint: http://127.0.0.1:55284
   molmo_endpoint: http://<inference-server>:28320

Use the same ``station.yaml`` for the camera service and the planner. If the camera driver lacks a timestamped frame cache, set ``live_observation.enabled`` to ``false`` to use full snapshots for observer polling.

.. _arx5-camera-calibration:

Calibrate All Three Cameras
---------------------------

Measure the extrinsics of all three cameras on your own station after mounting them. RPent reads the color intrinsics from each RealSense stream. Fill in ``parent_from_camera`` for each camera in ``station.yaml`` using the color optical frame as the source.

.. list-table::
   :header-rows: 1
   :widths: 22 32 46

   * - Camera
     - Transform into
     - Calibration method
   * - ``head``
     - Table frame
     - Measure the pose of a calibration board on the table and locate it in the fixed head camera.
   * - ``left_wrist``
     - Left J6 frame
     - Use hand–eye calibration with the left wrist images and matching left J6 poses.
   * - ``right_wrist``
     - Right J6 frame
     - Repeat with the right wrist images and right J6 poses. Measure this mount separately.

For each wrist, keep the board fixed and pair images from several wrist orientations with the corresponding J6 poses. Recalibrate a camera if its mount moves. Check the result against board corners you did not use for calibration before running the pick.

For a transform named ``A_from_B``, multiply a point in frame B by the matrix to express it in frame A. Each matrix has four rows. Put the 3×3 rotation in the upper left, the translation in meters in the last column, and ``[0, 0, 0, 1]`` in the last row. Use the inverse if your calibration tool reports the opposite direction.

Before starting the arm services, validate the structure, camera serials and transforms in ``station.yaml``. Look for ``OK``.

.. code-block:: bash

   python -c 'from pathlib import Path; from robots.arx5.observation import ArxConfig; ArxConfig.load(Path("station.yaml")); print("OK")'

.. _arx5-arm-services:

Start the Arm and Camera Services
---------------------------------

.. warning::

   Starting the arm services initializes both arms and enables motion and reset commands. Clear the workspace around both arms and keep an operator at the hardware stop.

Open three terminals on the robot host, one for each arm and one for the camera service. Use the same lock directory for both arm services. Run these commands in each terminal.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate
   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"

Start the left arm service in the first terminal.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

Start the right arm service in the second terminal.

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --enable-motion --enable-joint-home

Start the camera service in the third terminal. It captures RGB-D images from the head and both wrists and reads each arm’s pose from its service. Pass ``--station-config`` only to the camera service.

.. code-block:: bash

   python -m robots.arx5.camera_server --station-config station.yaml

.. _arx5-reset:

Reset Both Arms
---------------

Run the reset on the robot host without a planner. This example positions each J6 5 cm forward of its own base origin, with zero lateral offset and a height of 35 cm above the table. Both grippers tilt 45° down.

Check that both arm services are ready. Before the first reset, open a new terminal on the robot host, enter ``~/RPent``, activate ``.venv-arx5`` and set ``PYTHONPATH`` as above. Preview both paths. The preview leaves the arms and grippers stationary.

``--tabletop`` takes the forward offset, lateral offset and J6 height above the table in meters, followed by the downward tilt in degrees. Each arm uses its own ``table_from_base`` to solve for joint angles. The base origin and +X axis projected onto the table define the origin and forward direction for that arm.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

Check the minimum J6 and gripper center heights, joint travel and duration for both paths.

.. warning::

   The preview does not check for collisions between arms or with obstacles. Empty both grippers and clear both paths. Keep everyone outside the range of motion and an operator at the hardware stop.

End any active task before resetting. As long as both arm services remain ready, **use this command alone for subsequent resets**.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

Each reset automatically checks both paths. If both pass, it opens the right gripper and moves the right arm to the requested pose, then repeats the sequence on the left. Look for ``right reset complete`` followed by ``left reset complete``. If the sequence stops early, check both arms’ positions before proceeding.

For one arm, replace ``both`` with ``left`` or ``right``. To return to the recorded ``home_joints_rad``, omit ``--tabletop`` and its four arguments from both commands.

.. _arx5-inference:

Deployment Setup
----------------

This guide connects the **robot host** (running the RPent planner, both arm services and the camera service) to an **inference server** (serving Qwen for planning and Molmo for grounding).

Leave both arm services and the camera service running. Open an interactive planner terminal (use ``ssh -t`` for remote login). Activate the environment here and use this shell for service checks, grounding and the pick.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: Optional: Connect from a Separate Planner Host

   On a separate Linux x86_64 planner host, install the same RPent revision and the PyRUA sandbox as described above. All three services listen only on the robot host’s loopback interface. From the planner host’s RPent checkout, replace ``<user>`` and ``<robot-host>``, copy the station file and forward all three ports listed in ``station.yaml``.

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml
      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 \
        -L 127.0.0.1:55284:127.0.0.1:55284 "$ROBOT_HOST"

   Keep the tunnel running in this terminal. In a second terminal on the planner host, return to ``~/RPent`` and activate ``.venv-arx5`` before continuing. In this setup, run all planner commands (and any optional inference SSH tunnel) below on that separate host.

Start Qwen and Molmo on the GPU Server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If your deployment already serves Qwen and Molmo, skip to checking the inference services. Otherwise, install `RUAInfer <https://github.com/RLinf/RUAInfer>`_ on the inference server and follow its `quick start guide <https://github.com/RLinf/RUAInfer/blob/main/docs/source-en/rst_source/get_started/quickstart.rst>`_.

The demo used a Qwen checkpoint fine-tuned by the Lento team. Obtain the checkpoint or a hosted endpoint from the model provider. RPent and the RUAInfer preset do not include these weights. You can use another Qwen vision model with tool calling, but its actions may differ.

For eight A800 GPUs, set ``endpoints.qwen27b.model`` to your Qwen checkpoint and check ``endpoints.molmo.model`` in the `Lento configuration <https://github.com/RLinf/RUAInfer/blob/main/configs/lento/a800_8gpu.yaml>`_. This preset also starts the segmenter, so replace ``/path/to/models/FastSAM-x.pt`` with the actual checkpoint path. Run this command from the RUAInfer repository root.

.. code-block:: bash

   ruainfer serve --config configs/lento/a800_8gpu.yaml

.. dropdown:: Optional: Forward Inference Ports over SSH

   Direct HTTP services need no SSH tunnel. Only forward ports if your inference server is not directly reachable over HTTP (for example, behind a firewall or an `RLark <https://rlark.readthedocs.io/en/latest/quickstart/>`_ jump host). Register your SSH public key on the inference server, then run on the planner host (or on the robot host outside any RLark Local container):

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -p "<ssh-port>" \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:33683:127.0.0.1:28320 \
        "<user>@<inference-server>"

   If connecting through a jump host, add ``-J "<jump-host>:<jump-port>"`` (taking ``<jump-host>``, ``<jump-port>``, ``<ssh-port>``, ``<user>``, and ``<inference-server>`` from your login command). Leave the tunnel running and use ``http://127.0.0.1:26793/v1`` for ``QWEN_URL`` and ``http://127.0.0.1:33683`` for both ``MOLMO_URL`` and ``molmo_endpoint`` in ``station.yaml``.

Check Both Inference Services
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``rpent check-inference`` checks ``MOLMO_URL``, while grounding reads ``molmo_endpoint`` from ``station.yaml``. Keep both set to the same Molmo address (using ``http://127.0.0.1:33683`` when tunneling over SSH).

Qwen must support tool calls through the OpenAI-compatible Chat Completions API. Molmo must support ``grounder.ground`` in surface mode. RPent uses ``--planner-url`` and ``--planner-model`` to select the remote Qwen service and adds the ``openai-chat:`` protocol prefix automatically. No OpenAI account is required.

Clear any existing OpenAI key in this shell and list the remote model IDs. Use ``EMPTY`` only for a service without authentication. Otherwise, use the key issued for your deployment.

.. code-block:: bash

   unset OPENAI_API_KEY
   export RUAINFER_API_KEY=EMPTY
   export QWEN_URL=http://<inference-server>:26793/v1
   export MOLMO_URL=http://<inference-server>:28320
   curl -fsS -H "Authorization: Bearer $RUAINFER_API_KEY" "$QWEN_URL/models" \
     | python -m json.tool

Find your deployed Qwen model in the ``data`` list. Replace ``<qwen-model-id>`` with its exact ``id`` and use this terminal for all planner commands.

.. code-block:: bash

   export QWEN_MODEL_ID="<qwen-model-id>"
   rpent check-inference --roles planner grounder --planner-url "$QWEN_URL" \
     --planner-model "$QWEN_MODEL_ID" --planner-api-key "$RUAINFER_API_KEY" \
     --grounder-url "$MOLMO_URL"

An ``[OK]`` for each role confirms endpoint health. The grounding check and pick below exercise the models.

.. _arx5-run-task:

Run a Task
----------

Locate a Target Without Moving
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the arms stationary, place the bear within reach of the right arm, white belly up. Clear the workspace before continuing.

On the planner host, locate the center of the white patch below the pink bow.

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

A successful check prints JSON with ``"found": true``, an ``observation_id``, table-frame ``xyz`` in meters and the ``depth_camera`` that supplied the depth. If the command exits nonzero, check the target, camera visibility, depth and calibration before attempting motion.

Compare ``xyz`` with the measured table-frame coordinates of the same point. If a wrist camera also sees the point, repeat with ``--camera left_wrist`` or ``--camera right_wrist``. Check ``depth_camera`` before comparing results. Both queries can use head depth, so matching values alone do not verify the wrist calibration.

Run the Pick
~~~~~~~~~~~~

.. warning::

   Both controllers remain enabled. Empty both grippers, clear both arms’ paths and keep an operator at the hardware stop.

Set the task in the same shell you used to check the inference services. You can change the object description to match your scene.

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

Use ``--arx-only-arm right`` to restrict motion to the right arm and gripper. All three camera views remain available. With ``--stateless-tool-choice auto``, Qwen can reply in text if it cannot identify the target. This option does not require localization, so verify the target before the pick.

The command below uses ``--no-async-observer`` to run the pick synchronously. Choose a new output directory for each attempt. ARX5 does not support ``--tui`` or ``--dashboard``.

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --arx-only-arm right \
     --planner stateless --stateless-backend api --stateless-tool-choice auto \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language "$TASK" --output-dir runs/arx5-pick

.. dropdown:: Motion Commands and Units

   In table coordinates, ``move_pose`` takes a gripper-center position, ``move_delta`` takes a displacement, and ``move_path`` takes a sequence of gripper-center positions, all in meters. For rotation, ``move_pose`` accepts a unit quaternion (``quaternion_xyzw``), and ``move_delta`` accepts a table-frame rotation vector in radians (``rotation_vector_world``). Both hold the measured wrist orientation when rotation is omitted. ``move_path`` holds it throughout the path. The default minimum translation is 2 mm.

.. _arx5-results:

View Results
------------

The planner calls ``finish`` to end the run. Verify the physical outcome separately in the workspace and in ``runs/arx5-pick/``.

#. In ``code_policy/calls.jsonl``, check that ``result.tool_result.goal_reached`` is ``true`` for the lift and compare ``result.state.arms.right.tcp_xyz`` before and after the lift. Table-frame Z should increase by about 0.05 m.
#. Match ``result.state.observation_id`` with the three image IDs in the next ``stateless/turn_*.json``. Use ``result.step`` to find the corresponding frames in ``head.png/`` and ``right_wrist.png/``. Confirm that the bear rose with the gripper and stayed between the fingers.
#. If the receipt or frames are missing, check ``run.log`` and the actual arm positions before issuing another command.

.. _arx5-shortfall:

Troubleshoot a Move That Stops Short
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the arm stops short or ``goal_reached`` is ``false``, check ``result.tool_result.status`` in ``code_policy/calls.jsonl``.

* ``stationary_partial`` means the arm stopped along the path and the controller verified a hold. An obstacle may be blocking the path. Until the arm retreats, the system blocks further motion in that direction and prevents the gripper from closing.
* ``completed_ik_half_step`` means inverse kinematics could not find a path to the full target, so the arm moved to the midpoint.

In both cases, the system blocks further tool calls in that turn. On the next turn, the planner automatically replans from fresh images and the measured pose.

For ``completed_with_pose_error``, the controller is ready but ``goal_reached`` is ``false``. After a timeout, the controller can resume if fresh feedback confirms the arm is stationary, the gripper center and J6 are each within 15 mm of their targets and the orientation error is at most 18°. Arrival requires both position errors to be at most 5 mm and the orientation error at most 3°.

Before grasping, check ``result.state.arms.right.tcp_xyz`` and inspect ``tcp_error_mm``, ``j6_error_mm`` and ``orientation_error_deg`` under ``result.tool_result``.

Optional Asynchronous Observer
------------------------------

The pick runs synchronously. To let a vision model review actions and request replanning, replace the entire line containing ``--no-async-observer`` in the pick command with the two lines below. This example reuses the planner service. For a separate observer, supply its model ID, URL and key instead.

.. code-block:: text

   --async-observer --observer-model "$QWEN_MODEL_ID" \
     --observer-url "$QWEN_URL" --observer-api-key "$RUAINFER_API_KEY" \

The observer can interrupt planning. Review its decisions in ``stateless/async_observer.jsonl`` under the run directory. Keep the operator at the hardware stop.

Stop and Recover
----------------

* To cancel a task, press Ctrl+C in the planner terminal. An active command requests a hold and checks feedback.
* For an immediate stop, use the hardware stop.
* For ``execution_unknown`` or ``operator_stop_unconfirmed``, secure the arms. Check the physical pose and CAN feedback on the robot host before restarting the affected controller.
* After an observation failure, check the last motion receipt, SSH tunnel and camera streams before moving again.

For a gripper task, ``stationary_contact`` means that the gripper stopped closing short of its closed position. Verify the object in the camera views.

Remove the bear and clear both paths, then follow :ref:`Reset Both Arms <arx5-reset>` on the robot host.

Controller Options
------------------

Configure early rechecks and tracking when you start each arm service.

* Early rechecks are on by default. For a Cartesian move that settles within 5 mm and 6° of the J6 target for 0.6 s, the controller can start the recheck before the 4 s timeout. ``--no-early-recheck`` disables early rechecks and partial holds.
* With ``--tracking-config station.yaml``, check ``result.tool_result.tracking`` in ``code_policy/calls.jsonl`` for a summary of tracking errors. Call ``env.get_last_tracking_trace`` on the arm service for samples from the most recently recorded Cartesian move.
* To enable adaptive lift, start the arm service with both ``--tracking-config station.yaml`` and ``--adaptive-lift``. The controller can slow down if the arm lags during a 2–15 cm vertical ``move_delta`` along table +Z with the gripper open. Test only with an empty gripper and a clear path.
