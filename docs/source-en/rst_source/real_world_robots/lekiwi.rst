LeKiwi
======

LeKiwi is a three-wheeled omnidirectional mobile base: three Feetech STS3215
wheel servos on one serial bus and a front USB camera. RPent drives it through
RLinf's public robot and mobile-base interfaces. The planner requests a body
velocity for a duration, or a relative rotation angle. The environment server
stops the wheels after each action, then records the state and front-camera
view.

Two computers take part. The robot computer (usually a Raspberry Pi) owns the
servo bus and the camera and runs the environment server. The agent machine
(often a laptop on the same network) runs RPent and the planner.

Before starting, follow the `RLinf LeKiwi guide
<https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/lekiwi.html>`_
to verify the motor IDs, wheels, and camera. Once the hardware works, follow
this page to install RPent, generate the robot configuration, start the
environment server, and run a task.

What You Need
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Requirement
   * - Base
     - LeKiwi mobile base with three Feetech STS3215 wheel servos, its servo
       controller, and the kit's power supply.
   * - Camera
     - UVC webcam mounted on the front, connected to the robot computer.
   * - Robot computer
     - Linux computer with Python 3.10–3.12, ``uv``, a USB port for the servo
       controller, and enough memory to run the environment server. No GPU is
       needed.
   * - Agent machine
     - Linux or macOS computer with Python 3.10–3.12 and ``uv`` that can reach
       the robot computer over the network. It needs no hardware of its own.

Installation
------------

Install ``uv`` on both machines if it is not already available (see
:doc:`../get_started/installation`), then clone RPent and install the
``robot-lekiwi`` component on **both** the robot computer and the agent
machine:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-lekiwi --venv .venv-lekiwi --torch-backend cpu
   source .venv-lekiwi/bin/activate
   uv pip check

Ensure the agent machine can reach the robot computer over the network.

Generate the LeKiwi YAML
------------------------

Run the detection script on the robot computer to write a LeKiwi YAML with the
detected serial port and camera identifiers:

.. code-block:: bash

   python -m robots.lekiwi.detect --output /path/to/lekiwi.yaml

The script never commands motion. It pings the serial bus at every baud rate,
opens each camera once to confirm it produces a frame, and prints what it
found:

.. code-block:: text

   == LeKiwi detection ==
   serial ports scanned: ['/dev/ttyACM0']
     /dev/ttyACM0: motor ids [7, 8, 9]
   wheel bus: /dev/ttyACM0
   camera /dev/v4l/by-id/usb-USB_Camera_USB_Camera_2505280051-video-index0: ok at 640x480
   wrote /path/to/lekiwi.yaml
   review before the first run:
     - robot.wheel_radius / robot.base_radius: measure with a ruler (m)
     - drive.max_linear_velocity / max_angular_velocity: policy; start low
     - drive.frame_size: camera output size; raise from 128x128 if needed
     - drive.step_frequency: control rate; 10 Hz suits the STS3215 bus
     - drive.camera_max_age: frame reuse window; 0.05 tracks a 15 fps camera

Pass ``--skip-motors`` or ``--skip-cameras`` to probe only one side. The
generated YAML has the following structure:

.. code-block:: yaml

   robot:
     serial_port: /dev/ttyACM0
     wheel_radius: 0.05
     base_radius: 0.125
     max_raw: 3000

   cameras:
     devices:
       front:
         serial: "<front-camera-serial>"
         type: uvc
         main: true

   drive:
     step_frequency: 10.0
     camera_max_age: 0.05
     max_linear_velocity: 0.3
     max_angular_velocity: 60.0
     frame_size: [128, 128]

Measure and set ``wheel_radius`` (wheel radius) and ``base_radius`` (distance
from the base centre to a wheel), both in metres.

Safety
------

.. warning::

   Clear the floor around the base and keep people, pets, and loose cables out
   of its path. These tools do not provide obstacle avoidance. Start with low
   velocity limits and the smoke-test task, with an operator watching the base.

   Each action commands a stop before returning; check its ``status`` and
   ``stop_confirmed`` fields. Cancelling a task in the Dashboard or closing the
   agent requests a stop, but a lost network connection can prevent that
   request from reaching the robot computer. Keep the motor power switch
   accessible and cut motor power if the base does not stop. Confirm the wheels
   have stopped before touching the base or restarting a task.

Tasks
-----

Select a task with ``--task-id``.

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - ID
     - Task
     - Behavior
   * - 0
     - ``drive_smoke_test``
     - One conservative forward drive, one rotation, and an inspection of the
       camera view after each. Drive at most 2 s at 0.1 m/s and 30 deg/s;
       rotate at most 30 degrees per call.
   * - 1
     - ``room_survey``
     - Drives bounded segments around the room and reports what the camera
       sees. Drive at most 3 s at 0.2 m/s and 45 deg/s; rotate at most
       90 degrees per call.

Start the Environment Server
----------------------------

On the robot computer, bind the environment server to the interface the agent
machine can reach:

.. code-block:: bash

   python -m robots.lekiwi.env_server \
     --robot-config /path/to/lekiwi.yaml \
     --transport http --host 0.0.0.0 --port 8120

It prints a local readiness address:

.. code-block:: text

   RPC server listening on http://127.0.0.1:8120

Attach from the Agent Machine
-----------------------------

Configure planner credentials using :doc:`../guides/configure_planner`, then
connect to the robot computer's network address (replace ``<robot-host>`` with
its IP or hostname). The robot configuration is loaded by the environment
server; it is not needed on the agent machine:

.. code-block:: bash

   rpent --robot lekiwi --task-id 0 \
     --env-endpoint http://<robot-host>:8120 \
     --planner api --model PROVIDER:MODEL_ID

To monitor live observations and cancel an active motion from a browser, add
``--dashboard`` (see :doc:`../guides/dashboard`):

.. code-block:: bash

   rpent --robot lekiwi --task-id 0 --dashboard \
     --env-endpoint http://<robot-host>:8120 \
     --planner api --model PROVIDER:MODEL_ID

View Results
------------

By default, RPent writes each run under ``logs/<timestamp>_lekiwi_t<task_id>/``
(override with ``--output-dir``), saving ``states.json``, per-step images under
``front.png/``, camera metadata under ``camera_meta.json/``, and planner logs.
Because the base reports no native task-success signal, a planner ``finish``
call or clean exit does not certify physical completion; confirm the outcome on
site or from the saved images and state snapshots.

Stop and Shutdown
-----------------

Press ``Ctrl-C`` on the agent machine (or click stop in the Dashboard) to
cancel an active run; RPent sends a stop command before disconnecting. When
finished, press ``Ctrl-C`` on the robot computer to close the environment
server cleanly and release the serial bus and camera.

RLinf Teleoperation and Recording
---------------------------------

RLinf's keyboard teleoperation helper runs from an RLinf source checkout
pinned to the same commit as ``robot-lekiwi``
(``8b6902c45aaf5f806508dc4ef1d1fd77850671c3``). Clone RLinf on both the robot
computer and the keyboard computer, and activate ``.venv-lekiwi`` on each:

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git
   cd RLinf
   git checkout 8b6902c45aaf5f806508dc4ef1d1fd77850671c3
   source /path/to/RPent/.venv-lekiwi/bin/activate

Stop the normal environment server first so that only RLinf's receiver opens
the motor port. To record video at the same time, start the environment server
with ``--camera-only``; this mode opens only the YAML's ``main: true`` camera
and cannot move the base.

On the robot computer, run these commands in separate terminals.

Terminal 1 (from the RLinf checkout, owning the motor bus):

.. code-block:: bash

   python -m toolkits.realworld_check.test_lekiwi_env teleop \
     --listen --port /dev/ttyACM0

Terminal 2 (from the RPent checkout, owning only the main camera):

.. code-block:: bash

   python -m robots.lekiwi.env_server --camera-only \
     --robot-config /path/to/lekiwi.yaml \
     --transport http --host 0.0.0.0 --port 8120

On the keyboard computer, from the RLinf checkout (with ``.venv-lekiwi``
active):

.. code-block:: bash

   python -m toolkits.realworld_check.test_lekiwi_env teleop --remote <robot-host>

For keys and speed options, see the `RLinf LeKiwi guide
<https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/lekiwi.html>`_.

Independent Recording
---------------------

With the environment server running (normal or ``--camera-only`` mode), run
this on any computer that can reach it:

.. code-block:: bash

   python -m robots.lekiwi.record \
     --env-endpoint http://<robot-host>:8120 \
     --recording-dir /path/to/recordings

Recording starts immediately and saves files on the computer running the
command, including stationary frames. ``Ctrl-C`` or ``SIGTERM`` finishes
writing the video and exits. Starting or stopping recording does not affect
robot control.

Defaults are 600 seconds and up to 10 frames/s. Adjust them with ``--duration``
(maximum 3600 seconds) and ``--fps`` (maximum 60).

Tools
-----

The planner has ``drive``, ``rotate``, ``stop``, and the read-only
``view_env_state(step)``.

- ``drive(velocity=[forward, left, turn], duration_s=...)``: ``forward`` and
  ``left`` are body-frame linear velocities in ``m/s`` (positive moves forward
  / left); ``turn`` is angular velocity in ``deg/s`` (positive turns
  counter-clockwise / left).
- ``rotate(angle_deg=...)``: relative rotation in degrees (positive turns
  counter-clockwise / left, negative turns clockwise / right).

Examples:

.. code-block:: python

   drive(velocity=[0.1, 0.0, 0.0], duration_s=2.0)  # Forward for 2 seconds.
   drive(velocity=[0.0, 0.1, 0.0], duration_s=1.0)  # Strafe left for 1 second.
   rotate(angle_deg=90)                            # Turn left 90 degrees.
