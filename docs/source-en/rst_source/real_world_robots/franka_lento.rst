.. _franka-native-lento:

Set Up Lento for a Single Franka Arm
====================================

Start the task on the robot host. It owns the cameras, arm and gripper. It launches a GPU worker over SSH and exchanges observations and actions with it. The worker runs the Lento planner, observer and grounding client alongside RUAInfer.

Initial Setup
---------------

Install ``robot-franka`` and calibrate both cameras as described in :doc:`franka`. Install the :ref:`Python sandbox <pyrua-sandbox>` on the planner host and put ``nono`` on its executable search path. Follow the `RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_ to start the inference services on the GPU server. The examples use the H100 profile ports.

Prepare a real-time kernel and activate the Robotiq gripper on the robot host. Download the Linux package from the `Orbbec SDK releases <https://github.com/orbbec/OrbbecSDK_v2/releases>`_ page. Set ``native.orbbec_sdk`` to the directory containing ``include/`` and ``lib/libOrbbecSDK.so``. On Ubuntu, install the C++17 compiler, JPEG headers and FFmpeg for recording.

.. code-block:: bash

   sudo apt install build-essential libjpeg-turbo8-dev ffmpeg

Activate the environment in the repository root and copy the configuration template.

.. code-block:: bash

   source .venv-franka-real/bin/activate
   cp -n robots/franka/config/native.yaml ~/franka-native.yaml

Fill in every ``null`` field in ``~/franka-native.yaml`` and verify the calibration files and SDK path.

- Set the controller IP, gripper serial port and camera serial numbers under ``robot`` and ``cameras.devices``.
- Enter the measured pose limits in ``workspace`` in meters and radians.
- Set the FR3 URDF path and measured pad center in the flange frame (meters) under ``native``. ``native.femto_rotation_deg`` must be set to one of two integer values, ``180`` for an upside-down Femto or ``0`` for an upright one. The SDK rotates color and depth together and the bridge adjusts intrinsics. Recalibrate after repositioning the mount.

Check the cameras before starting the hardware service. The first check builds and caches the Femto bridge.

.. code-block:: bash

   python -m robots.franka.native.check_cameras --robot-config ~/franka-native.yaml

The check opens only the cameras. Look for ``[OK]`` for both planner and observer, each with wrist and global images of shape ``(512, 512, 3)``. The planner check also requires valid global depth.

Control the FR3 locally with CUA Panel
------------------------------------------------

For manual control, complete the :ref:`hardware safety checks <franka-hardware-safety>` and stop any other task using the arm. Run the following command in a terminal on the robot host. This mode uses the native controller and needs no GPU worker or inference service.

.. code-block:: bash

   python -m robots.franka.native.panel --robot-config ~/franka-native.yaml

Open the printed URL on the same host. The panel starts disconnected. Once the workspace is clear, type ``FR3`` in the terminal and press Enter to enable control.

Click a pixel with valid depth in a stationary view to read its base-frame coordinates. **Use point** copies XYZ into the target field. **Move to target** commands motion. Three values specify XYZ in millimeters and preserve orientation. Append roll, pitch and yaw in degrees to set an absolute orientation.

Press Enter in the terminal to disconnect before starting another task.

Prepare the GPU Worker
------------------------------------------------

Check out the same revision in ``~/RPent`` on the GPU server. Place the site configuration at ``~/franka-native.yaml`` there, with matching workspace limits and copies of the files referenced by ``perception.calibration`` at their GPU paths. Only the robot host uses the devices and SDK.

.. code-block:: bash

   cd "$HOME/RPent"
   ./rpent-install.sh install robot-franka --venv .venv-franka-real
   source .venv-franka-real/bin/activate
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

Check for ``[OK]`` for all three roles. Install ``nono`` in the GPU user’s ``~/.local/bin`` or on the non-interactive SSH path. Set ``OPENAI_API_KEY`` in the GPU session environment if required.

.. _franka-lento-check:

Start from the Robot Host
------------------------------------------------

Configure ``gpu-host`` in the robot host’s ``~/.ssh/config``. Verify the host key on first login. Check that the account supports key-based commands and terminal allocation. The launcher opens two SSH sessions, one for the operator terminal and one for data.

Prepare the :doc:`corn example <../real_world_demos/single_franka>` and complete the :ref:`hardware safety checks <franka-hardware-safety>`. Run the following in the activated environment on the robot host.

.. code-block:: bash

   python -m robots.franka.native.cloud --worker gpu-host --async-observer \
     --franka-task "Find the corn on the table and keep the initial gripper orientation throughout. Grasp it firmly, lift vertically off the table, and place it into the red plate. After placing it stably, open the gripper, retreat upward, and finish the task."

Override the GPU checkout, configuration and inference address with ``--worker-root``, ``--worker-config`` and ``--ruainfer-url``. Use an absolute checkout path or one relative to the SSH home directory.

Observation prefetching is enabled by default. To disable it, pass ``--no-franka-observation-overlap``.

View Results
------------------------

On the planner host, open ``logs/<timestamp>_franka_custom/``. Inspect tool calls in ``code_policy/calls.jsonl``, planner status in ``stateless/report.json`` and observations in ``stateless/async_observer.jsonl``. Verify the physical placement even if the planner reports ``success``.

The robot host writes motion logs to ``logs/<timestamp>_franka_native/``. Override it with ``--output-dir``. Add ``--franka-record-femto`` to save ``demo_raw.mkv`` there. Cameras stream even when recording is off.

Stop and Recover
------------------------

Press Ctrl+C in the launch terminal to interrupt the task. On exit the launcher releases devices and closes the SSH sessions.

After an unexpected stop, follow the :ref:`hardware safety checks <franka-hardware-safety>`. Inspect the scene, the controller and ``native_motion.jsonl`` in the hardware output directory. Resolve the fault before starting a new task.

Manual Controls Between Tasks
-----------------------------

.. warning::

   Complete the :ref:`hardware safety checks <franka-hardware-safety>`. Confirm the arm is idle. Keep an operator outside the workspace at the hardware emergency stop. Clear the motion path and fingers, and support any load before opening the gripper.

Run these commands on the robot host after the task exits. Use ``--robot-config`` to override ``~/franka-native.yaml``. Cameras and inference can stay off.

Save the seven joint angles at the starting pose. The default file is ``franka-native.home.json`` beside the configuration. The command refuses to overwrite it.

.. code-block:: bash

   python -m robots.franka.native.manual save-home

Read the gripper status.

.. code-block:: bash

   python -m robots.franka.native.manual status

Support the load before opening the gripper.

.. code-block:: bash

   python -m robots.franka.native.manual open

Clear the fingers before closing. Feedback ``gOBJ=2`` means object detection and ``gOBJ=3`` means the fingers reached the requested position.

.. code-block:: bash

   python -m robots.franka.native.manual close

Homing moves the joints and leaves the gripper unchanged. Review the current and target angles, check clearance along the entire path and type ``HOME`` to move. The command checks measured poses without planning around obstacles. To use an existing file, append ``--home-file ~/home.json``. The file must contain seven angles in ``q`` and set ``joint_unit`` to ``rad``. Check that legacy files belong to this arm.

.. code-block:: bash

   python -m robots.franka.native.manual home

The repository includes the FR3 reference pose from our lab. Check the mounting, tool and motion path for your setup. Run this command from the repository root to use the reference pose without changing your saved pose.

.. code-block:: bash

   python -m robots.franka.native.manual home --home-file robots/franka/config/fr3_home.json

.. _franka-lento-observer:

Asynchronous Observation and Motion Interruption
------------------------------------------------

The launcher defaults to synchronous execution. With ``--async-observer``, it polls every 0.5 seconds during planning and every 0.1 seconds during motion. Checks start at the first motion sample. Two confirmations in the last three checks request an interruption.

Use ``--async-observer --no-observer-mid-act`` for observation during planning and between actions only. Tune motion polling with ``--observer-mid-act-poll-interval-s`` and ``--observer-mid-act-min-steps``.

Custom Inference Services
-------------------------

Follow the `RUAInfer service and role contracts <https://rlinf.github.io/RUAInfer/en/rst_source/architecture/protocol.html>`_.

Native Backend Reference
------------------------

``native.global_depth_offset_base_m`` adjusts global projections. ``native.global_grasp_offset_base_m`` adjusts global pre-grasp targets only. Both are base-frame translations in meters and default to ``[0, 0, 0]``.

The output directory contains motion diagnostics in ``native_motion.jsonl``.

.. dropdown:: Optional XVisio Wrist Camera

   For RGB-only XVisio, set ``cameras.devices.wrist_1.type`` to ``xvisio_fisheye``, omit ``perception.calibration.wrist`` and set ``native.xvisio_bridge`` to the compiled program.

.. dropdown:: Pen Calibration and Writing

   Pivot the pen about a fixed tip at several orientations. In the calibration JSON, ``grasp_tcp_flange_xyz_m`` must match the configured pad center. Store the measured tip offset in ``result.offset_tcp_m``. Measure the board height in the robot base frame. Use meters throughout.

   Supply ``--franka-pen-calibration`` and ``--franka-board-z-m`` together on the robot host. Use a GPU-side path for ``--franka-reference-image``. Motion targets and workspace limits refer to the pen tip.
