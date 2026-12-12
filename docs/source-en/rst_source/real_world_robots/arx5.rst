ARX5 Dual Arm
=============

Connect two ARX5 arms and three RealSense RGB-D cameras to RPent. Both arm services start in read-only mode by default.

.. figure:: ../../../_static/arx5-dual-arm.jpg
   :alt: Two ARX5 arms mounted side by side with their grippers facing the work area
   :figclass: rpent-robot-figure
   :align: center

   ARX5 dual-arm workstation.

Installation
------------

Use an Ubuntu 24.04 x86_64 host with Git and uv. Connect one SocketCAN adapter per arm and one camera on the head and each wrist. The pinned SDK requires CPython 3.12. In each new terminal, return to ``~/RPent`` and activate ``.venv-arx5``.

.. code-block:: bash

   cd "$HOME"
   git clone --depth 1 --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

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

Configure the Station
---------------------

Enter the measured calibration in ``station.yaml``. Use meters for translations and verify that table +Z points up.

* **Arms.** Set each ``endpoint`` to its local service address. For each ``table_from_base``, enter the rigid 4×4 transform from that arm's base into table coordinates. For a joint reset, set each arm’s ``home_joints_rad`` to its six measured joint angles in radians. Leave it blank for a tabletop reset.
* **Cameras.** Match each quoted ``serial`` to its physical camera. Choose a ``size`` supported by both color and depth. The template uses 1280×720 for the head and 640×480 for each wrist.
* **Gripper.** Measure ``j6_to_tcp_m`` from J6 to the gripper center in J6 coordinates (the template uses 0.12 m along local +X).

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

Check the file before connecting the hardware. This checks the configuration structure, serial numbers and rigid transforms.

.. code-block:: bash

   python -c 'from pathlib import Path; from robots.arx5.observation import ArxConfig; ArxConfig.load(Path("station.yaml")); print("OK")'

Start the Arm Services on the Robot Host
----------------------------------------

.. warning::

   Opening the SDK initializes the arm even in read-only mode. Clear the workspace and keep an operator at the hardware stop during startup and motion.

Start the left service, then the right service in a second terminal on the robot host. Use the same lock directory for all RPent services that access these CAN interfaces. The right service opens all three cameras and combines aligned RGB-D with feedback from both arms.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME"

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml

.. _arx5-smoke-test:

Run an RPent Smoke Test
-----------------------

Keep both services in read-only mode. In a third terminal, return to ``~/RPent`` and activate ``.venv-arx5``.

.. dropdown:: Check All Three RGB-D Streams and Both Arm Poses Without a Model

   .. code-block:: bash

      python - <<'PY'
      from contextlib import closing
      from pathlib import Path
      from robots.arx5.env_client import Arx5EnvClient
      from robots.arx5.observation import ArxConfig, SnapshotClient

      config = ArxConfig.load(Path("station.yaml"))
      with closing(Arx5EnvClient("right", config.arms["right"])) as right:
          obs = SnapshotClient(config, right).capture()
      print(obs.observation_id)
      for name, frame in obs.frames.items():
          print(name, frame.rgb.shape, frame.depth_m.shape)
      for side, state in obs.j6.items():
          print(side, state["tcp_xyz_m"])
      PY

   Expect one observation ID, RGB and depth dimensions for all three cameras, and both J6 positions in meters in their respective SDK zero frames. The right service combines both arms and all cameras in one response.

Follow the :ref:`API planner setup <planner-api>` and choose an OpenAI Chat Completions endpoint that supports images and tool calls. Replace the placeholders below. Run this check in an interactive terminal. It sends the three images and both arm poses to the selected model.

.. code-block:: bash

   export OPENAI_BASE_URL="http://<model-host>:<port>/v1"
   export OPENAI_API_KEY="<api-key>"
   export MODEL_ID="<model-id>"
   rpent --robot arx5 --arx-config station.yaml \
     --planner api --policy-mode tools --model "openai-chat:$MODEL_ID" \
     --task-language 'Call observe once. Report the camera names and both TCP positions in the table frame. Then call finish. Do not move either arm or operate the grippers.'

Open the ``transcript_*.json`` file printed in the terminal. Expect only ``observe`` followed by ``finish``. The ``observe`` result should include three image records and table-frame ``tcp_xyz`` for both arms. In read-only mode, both arms report ``controller_ready`` as ``false``.

.. dropdown:: Optional: Raise the Right Gripper by 3 cm with RPent

   This step moves the robot. Empty both grippers, clear the space above the right gripper and along the links, and keep an operator at the hardware stop. Support the right arm and stop its service normally. Once it exits, restart it with ``--enable-motion`` appended to the original command. Keep the left service read-only.

   Run this command in the same RPent terminal. The planner chooses actions from the prompt, so supervise the motion.

   .. code-block:: bash

      rpent --robot arx5 --arx-config station.yaml \
        --planner api --policy-mode tools --model "openai-chat:$MODEL_ID" \
        --task-language 'Observe both arms. Call move_delta once with arm="right" and dxyz=[0,0,0.03]. Keep the wrist fixed. Report the measured change in right TCP Z, then finish. Do not retry or issue any other action.'

   Check for exactly one right-arm ``move_delta`` and a receipt with ``goal_reached`` set to true. Compare ``tcp_xyz`` before and after the move. Right TCP Z should increase by about 0.03 m while the left arm stays still. If the receipt is missing or the result differs, inspect the robot and controller before issuing another command.

.. _arx5-reset:

Reset Both Arms
---------------

Run the reset on the robot host without a planner. This example positions each J6 5 cm forward of its own base origin, with zero lateral offset and a height of 35 cm above the table. Both grippers tilt 45° down.

Stop the task, support both arms and shut down the existing services normally. Once they exit, start the left and right services in separate terminals. Keep the same CAN interfaces, arm models and lock directory.

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml \
     --enable-motion --enable-joint-home

In a third terminal, set ``PYTHONPATH`` as above and preview both paths. The preview leaves the arms and grippers stationary.

``--tabletop`` takes the forward offset, lateral offset and J6 height above the table in meters, followed by the downward tilt in degrees. Each arm uses its own ``table_from_base`` to solve for joint angles. The base origin and +X axis projected onto the table define the origin and forward direction for that arm.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

Check the minimum J6 and gripper center heights, joint travel and duration for both paths.

.. warning::

   The preview does not check for collisions between arms or with obstacles. Empty both grippers and clear both paths. Keep everyone outside the range of motion and an operator at the hardware stop.

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

The reset checks both paths again. If both pass, it opens the right gripper and returns the right arm home, then repeats the sequence on the left. Look for ``right reset complete`` followed by ``left reset complete``. If the sequence stops early, check both arms’ positions before proceeding.

For one arm, replace ``both`` with ``left`` or ``right``. To return to the recorded ``home_joints_rad``, omit ``--tabletop`` and its four arguments from both commands.

For a grasping example, see :doc:`ARX5 <../real_world_demos/arx5>`.
