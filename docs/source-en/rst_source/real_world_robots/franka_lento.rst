.. _franka-native-lento:

Set up Lento for a single Franka arm
====================================

Lento is RPent’s stateless code planner. Configure the FR3, Robotiq and both cameras on the robot host. Choose a deployment based on where the planner runs.

- :ref:`Run the planner on the robot host <franka-lento-rlark>` with either direct SSH or RLark. The robot host runs RPent and the GPU server runs RUAInfer.
- :ref:`Run the planner on the GPU server <franka-lento-direct>` and use SSH remote port forwarding to reach a separate hardware service on the robot host.

Initial setup
---------------

Install ``robot-franka`` and calibrate both cameras as described in :doc:`franka`. Install the :ref:`Python sandbox <pyrua-sandbox>` on the planner host and put ``nono`` on its executable search path. Follow the `RUAInfer Quick Start <https://rlinf.github.io/RUAInfer/en/rst_source/get_started/quickstart.html>`_ to start Lento on the GPU server. The examples use the H100 profile ports.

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

.. dropdown:: Network settings for the planner terminal

   These examples use unauthenticated loopback endpoints. If the shell inherits proxy settings, run the following once in the planner terminal.

   .. code-block:: bash

      unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy

.. _franka-lento-rlark:

Run the planner on the robot host
--------------------------------------

Complete the initial setup on the robot host and forward the GPU server’s inference ports over SSH. Reuse the tunnel across tasks.

- **Direct SSH**. Replace ``rlark-cloud`` below with ``user@gpu-host`` or the SSH alias of the GPU server.
- **RLark**. Local is the robot host and Cloud is the GPU server. Set ``HostName`` for the ``rlark-cloud`` SSH alias to the private IPv4 address of Cloud. Check the route with ``ip route get <Cloud-IP>`` and look for ``dev gnet0``.

.. dropdown:: Open a persistent SSH tunnel for multiple tasks

   On the robot host, forward the discovery, Qwen and Molmo ports. Match the ports to the role URLs advertised by Cloud. The planner and observer share Qwen.

   .. code-block:: bash

      ssh -MNf -S ~/.ssh/rpent-rlark.sock -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
        -L 127.0.0.1:8080:127.0.0.1:8080 \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:28320:127.0.0.1:28320 rlark-cloud

   Check the connection with ``ssh -S ~/.ssh/rpent-rlark.sock -O check rlark-cloud``. Close it after the last task with ``ssh -S ~/.ssh/rpent-rlark.sock -O exit rlark-cloud``.

Prepare the planner terminal in the RPent root on the robot host. Check that all three roles show ``[OK]``.

.. code-block:: bash

   source .venv-franka-real/bin/activate
   export OPENAI_API_KEY=EMPTY
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

Set up the :doc:`corn demo <../real_world_demos/single_franka>` and complete the :ref:`hardware safety checks <franka-hardware-safety>`. Run this command for each task. With ``--franka-native``, RPent starts the hardware service and stops it on exit.

.. code-block:: bash

   rpent --robot franka --franka-native --robot-config ~/franka-native.yaml \
     --planner stateless --policy-mode code --stateless-backend api --no-am \
     --ruainfer-url http://127.0.0.1:8080 \
     --franka-task "在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。"

To record video, add ``--franka-record-femto`` to the ``rpent`` command above. Both cameras keep streaming with recording off.

.. _franka-lento-direct:

Run the planner on the GPU server
----------------------------------------

Use the same RPent revision on both hosts. Copy the configuration and both calibration files to the GPU server and update its ``perception.calibration`` paths. Complete the :ref:`hardware safety checks <franka-hardware-safety>` and start the service on the robot host. Use a fresh output directory for each session.

.. code-block:: bash

   HW_DIR="$(mktemp -d "$HOME/franka-hw.XXXXXXXX")" && \
   python -m robots.franka.native.server --robot-config ~/franka-native.yaml \
     --port 9700 --output-dir "$HW_DIR"

In another terminal on the robot host, log in to the GPU server with an account that permits remote forwarding.

.. code-block:: bash

   ssh -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
     -R 127.0.0.1:9700:127.0.0.1:9700 user@gpu-host

.. _franka-lento-check:

Check the two-host connection
-------------------------------

Run from the RPent root on the GPU server. The first check reads both cameras through the tunnel. The second verifies the three RUAInfer roles.

.. code-block:: bash

   source .venv-franka-real/bin/activate
   export OPENAI_API_KEY=EMPTY
   python -m robots.franka.native.check_cameras --env-endpoint http://127.0.0.1:9700
   rpent check-inference --ruainfer-url http://127.0.0.1:8080 --roles planner observer grounder

Once all checks show ``[OK]``, run the :doc:`corn demo <../real_world_demos/single_franka>` in this SSH session. After the task, press Ctrl+C on the robot host to stop the service and then exit SSH.

Manual controls between tasks
--------------------------------

With ``--franka-native``, RPent releases the devices on exit. Run the following commands on the robot host after the task ends. If you used ``--env-endpoint``, stop the standalone hardware service first. Check that the arm is idle, keep the path and fingers clear, and support any load before opening the gripper. The commands use ``~/franka-native.yaml`` by default. Pass ``--robot-config`` to select another configuration. Cameras and inference services can stay off.

With the arm in the desired starting pose, save its seven measured joint angles once. The default file is ``franka-native.home.json`` beside the configuration. The command refuses to overwrite an existing file.

.. code-block:: bash

   python -m robots.franka.native.manual save-home

Choose one command to read gripper feedback, open the gripper or close it. After closing, ``gOBJ=2`` indicates object detection and ``gOBJ=3`` indicates that the fingers reached the requested position.

.. code-block:: bash

   python -m robots.franka.native.manual status
   python -m robots.franka.native.manual open
   python -m robots.franka.native.manual close

Homing moves the joints and leaves the gripper unchanged. Review the current and target angles, check clearance along the entire path and type ``HOME`` to move. The command checks measured poses without planning around obstacles. To use an existing file, append ``--home-file ~/home.json``. The file must contain seven angles in ``q`` and set ``joint_unit`` to ``rad``. Check that legacy files belong to this arm.

.. code-block:: bash

   python -m robots.franka.native.manual home

The repository includes the FR3 reference pose from our lab. Check the mounting, tool and motion path for your setup. Run this command from the repository root to use the reference pose without changing your saved pose.

.. code-block:: bash

   python -m robots.franka.native.manual home --home-file robots/franka/config/fr3_home.json

.. _franka-lento-observer:

Asynchronous observation and motion interruption
------------------------------------------------

With ``--planner stateless``, choose one of the following modes for either direct SSH or RLark.

- **No asynchronous observation** (default). Omit all observer flags or pass ``--no-async-observer``.
- **Observe during planning and after actions**. Pass ``--async-observer --no-observer-mid-act``. The observer can request replanning when it detects an anomaly.
- **Also poll during motion**. Pass ``--async-observer --observer-mid-act-poll-interval-s 0.5 --observer-mid-act-min-steps 1``. Enabling the observer enables ``--observer-mid-act`` by default, but the polling interval defaults to zero. Set a positive interval to poll the cameras during blocking Franka motions.

With these flags, the observer polls every 0.5 seconds and checks the first sample. With the default ``--observer-mid-act-confirm-count`` of 2, two confirmed anomalies in the last three checks trigger an interruption request. The separate ``--observer-planning-poll-interval-s`` setting defaults to 0.5 seconds. Inspect ``stateless/async_observer.jsonl`` in the run directory for observer results.

Interfaces for custom inference services
----------------------------------------

Implement the following interfaces using the `RUAInfer service and role contracts <https://rlinf.github.io/RUAInfer/en/rst_source/architecture/protocol.html>`_.

- **Discovery.** ``GET /v1/ruainfer/manifest`` returns ``roles`` with ``url``, ``protocol`` and ``model_id`` for each role. Direct endpoints use ``--planner-url``, ``--planner-model``, ``--observer-url``, ``--observer-model`` and ``--grounder-url``. Pass the plain model ID to ``--observer-model`` without the ``openai-chat:`` prefix.
- **Planning and observation.** ``openai_http`` uses a base URL ending in ``/v1`` and accepts multimodal ``POST /v1/chat/completions`` requests. The planner supports tool calls. Health checks query ``GET /health`` or ``GET /v1/models``.
- **Grounding.** ``role_rpc`` serves ``GET /health`` and ``POST /rpc``. Requests contain ``method`` and ``kwargs``. ``grounder.describe`` returns metadata. ``grounder.ground`` takes ``image``, ``query`` and ``mode=manipulation``. The response's ``result`` includes ``found`` and ``point_xy`` in pixel column, row order. PNG bytes travel as binary in MessagePack or as ``{"__bytes__": true, "data": "<base64>"}`` in JSON.

Native backend reference
------------------------

``native.global_depth_offset_base_m`` adjusts global projections. ``native.global_grasp_offset_base_m`` adjusts global pre-grasp targets only. Both are base-frame translations in meters and default to ``[0, 0, 0]``.

The output directory contains motion diagnostics in ``native_motion.jsonl``.

.. dropdown:: Optional XVisio Wrist Camera

   For RGB-only XVisio, set ``cameras.devices.wrist_1.type`` to ``xvisio_fisheye``, omit ``perception.calibration.wrist`` and set ``native.xvisio_bridge`` to the compiled program.

.. dropdown:: Pen Calibration and Writing

   Pivot the pen about a fixed tip at several orientations. In the calibration JSON, ``grasp_tcp_flange_xyz_m`` must match the configured pad center. Store the measured tip offset in ``result.offset_tcp_m``. Measure the board height in the robot base frame. Use meters throughout.

   Pass ``--franka-pen-calibration`` and ``--franka-board-z-m`` together on the hardware service command line or on ``rpent --franka-native``. Pass ``--franka-reference-image`` to ``rpent``. Motion targets and workspace limits refer to the tip. Wrist projection uses the controller end-effector pose.
