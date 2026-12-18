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
* **Cameras.** Match each quoted ``serial`` to its physical camera. Choose a ``size`` supported by both color and depth. The template uses 1280×720 for the head and 640×480 for each wrist.
* **Gripper.** Measure ``j6_to_tcp_m`` from J6 to the gripper center in J6 coordinates (the template uses 0.12 m along local +X).
* **Grounding.** Set the top-level ``molmo_endpoint`` to the address the planner uses to reach Molmo (for example ``http://<inference-server>:28320``, or ``http://127.0.0.1:33683`` when using the optional SSH tunnel below).

.. code-block:: yaml

   molmo_endpoint: http://<inference-server>:28320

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

Start the Arm Services on the Robot Host
----------------------------------------

.. warning::

   Starting these services initializes both arms and enables motion and reset commands. Clear the workspace around both arms and keep an operator at the hardware stop.

By default, the right arm service also runs the cameras. If you set ``camera_endpoint``, use the separate camera instructions below in place of the default right arm command. Use two terminals on the robot host for the arms. Run one service per arm with the same lock directory. Leave both services running for resets and the demo.

Run the following commands in both terminals.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate
   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"

Start the left arm service in the first terminal.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

Start the right arm service in the second terminal. It also collects all three RGB-D streams and feedback from both arms.

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml \
     --enable-motion --enable-joint-home

Both arm services enable early rechecks by default. After a Cartesian move, if the arm stops within 5 mm and 6° of the J6 target and stays stable for 0.6 s, RPent can recheck the pose before the 4 s timeout. Pass ``--no-early-recheck`` to either arm service to wait for the timeout on a near miss.

The final recheck requires fresh, stationary feedback. The gripper center and J6 must each be within 15 mm of their targets, and the orientation error must be at most 18°. These limits apply only to the final Cartesian recheck. Joint resets and trajectory tracking keep their own limits.

With early rechecks enabled, a straight ``move_delta`` or ``move_pose`` can stop more than 15 mm short of the J6 target. If the arm made progress along the path, the gripper remained stable and the controller verified a stationary hold, the receipt reports ``stationary_partial``, ``goal_reached=false`` and ``replan_required=true``. End the cell and inspect the new images and measured pose. Plan a retreat before moving farther in the same direction or closing the gripper. If the hold or path check fails, execution stops.

To limit a task to one arm, add ``--arx-only-arm left`` or ``--arx-only-arm right`` to the planner command. All three views remain available. To record tracking errors, add ``--tracking-config station.yaml`` to the arm service. With ``--adaptive-lift`` also enabled, the controller can slow down a 2–15 cm vertical ``move_delta`` along table +Z when the open gripper lags. Test this option only with an empty gripper and a clear path.

Run the cameras separately (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To keep cameras running when an arm service restarts, choose this layout **before starting the right arm**. Set the top-level field ``camera_endpoint`` to ``http://127.0.0.1:55284`` in ``station.yaml``. Keep the left arm command unchanged. Replace the right arm command above with the following command.

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --enable-motion --enable-joint-home

Open a third terminal on the robot host, activate the same environment and run the camera service from the repository root.

.. code-block:: bash

   python -m robots.arx5.camera_server --station-config station.yaml

Use the same station file for the planner. If the camera driver lacks a timestamped frame cache, set ``live_observation.enabled`` to ``false`` to use full snapshots for observer polling.

.. _arx5-reset:

Reset Both Arms
---------------

Run the reset on the robot host without a planner. This example positions each J6 5 cm forward of its own base origin, with zero lateral offset and a height of 35 cm above the table. Both grippers tilt 45° down.

Check that both services are ready. Before the first reset, open a new terminal on the robot host, enter ``~/RPent``, activate ``.venv-arx5`` and set ``PYTHONPATH`` as above. Preview both paths. The preview leaves the arms and grippers stationary.

``--tabletop`` takes the forward offset, lateral offset and J6 height above the table in meters, followed by the downward tilt in degrees. Each arm uses its own ``table_from_base`` to solve for joint angles. The base origin and +X axis projected onto the table define the origin and forward direction for that arm.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

Check the minimum J6 and gripper center heights, joint travel and duration for both paths.

.. warning::

   The preview does not check for collisions between arms or with obstacles. Empty both grippers and clear both paths. Keep everyone outside the range of motion and an operator at the hardware stop.

End any active task before resetting. As long as both services remain ready, **use this command alone for subsequent resets**.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

Each reset automatically checks both paths. If both pass, it opens the right gripper and moves the right arm to the requested pose, then repeats the sequence on the left. Look for ``right reset complete`` followed by ``left reset complete``. If the sequence stops early, check both arms’ positions before proceeding.

For one arm, replace ``both`` with ``left`` or ``right``. To return to the recorded ``home_joints_rad``, omit ``--tabletop`` and its four arguments from both commands.

.. _arx5-inference:

Deployment Setup
----------------

This guide connects the **robot host** (running the RPent planner, both arm services and camera capture) to an **inference server** (serving Qwen for planning and Molmo for grounding).

Leave both arm services running. Open an interactive planner terminal (use ``ssh -t`` for remote login). Activate the environment here and use this shell for service checks, grounding and the pick.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: Optional: Connect from a Separate Planner Host

   On a separate Linux x86_64 planner host, install the same RPent revision and the PyRUA sandbox as described above. The arm services listen on the robot host’s loopback interface. From the planner host’s RPent checkout, replace the SSH destination, copy the calibration file and forward both ports.

   If you run the camera service separately, insert ``-L 127.0.0.1:55284:127.0.0.1:55284`` just before ``"$ROBOT_HOST"`` in the SSH command. Use the port in ``camera_endpoint``.

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml
      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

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

   ``--arx-only-arm right`` restricts this task to the right arm and its gripper. Both controllers remain enabled. Empty both grippers, clear both arms’ paths and keep an operator at the hardware stop.

Set the task in the same shell you used to check the inference services. You can change the object description to match your scene.

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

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

If ``result.status`` is ``partial`` in ``code_policy/calls.jsonl``, the original goal is still pending. Check ``result.tool_result.status``. A ``stationary_partial`` requires a retreat or a stop. After ``completed_ik_half_step``, replan from the measured midpoint. In both cases, ``result.replan_required`` ends further tool calls in that cell.

#. In ``code_policy/calls.jsonl``, check that ``result.tool_result.goal_reached`` is ``true`` for the lift and compare the right arm’s ``tcp_xyz`` before and after it. Table-frame Z should increase by about 0.05 m.
#. Match ``result.state.observation_id`` with the three image IDs in the next ``stateless/turn_*.json``. Use ``result.step`` to find the corresponding frames in ``head.png/`` and ``right_wrist.png/``. Confirm that the bear rose with the gripper and stayed between the fingers.
#. If the receipt or frames are missing, check ``run.log`` and the actual arm positions before issuing another command.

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
