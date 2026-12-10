ARX5 Dual Arm
=============

RPent runs the ARX5 station through its native tool and Python policy modes.
Two operator-owned arm services give RPent feedback and accept motion commands.
The station's camera service supplies synchronized head and wrist RGB-D with
exposure-time J6 poses. A Molmo grounder supplies image points.

Station setup
-------------

Install the RPent robot component with
``./rpent-install.sh install robot-arx5 --venv .venv-arx5``.
The arm hosts need Linux SocketCAN and a working ARX5 SDK and RLinf environment.
The controller was ported from a station using RLinf commit
``dc98374db797d5d56362d049d5a799d7f4f81829``. Keep the SDK and RLinf paths
visible to the Python environment used to start the arm servers.

Copy the example configuration at ``robots/arx5/config/example.yaml``. Set
the arm endpoints, calibrated table-from-base transforms, camera serials and
image sizes. For the head camera, set the table-from-optical-camera transform.
For each wrist, set J6-from-optical-camera. Supply measured home joint angles
in radians if the operator uses joint-home reset. Set the tool offset in the
J6 frame and verify it with the fitted gripper.

Use the station's synchronized ARX ZIP snapshot endpoint and a
``grounder.ground``-compatible Molmo endpoint. The snapshot contains
``capture.json``, three RGB frames and aligned depths, and the two
``pico-<arm>-pose.json`` J6 records. Those filenames are the deployed wire
format. The arm and camera hosts must share the same edge monotonic clock.
When the camera service requires authentication, set the path to the bearer
token file in the station config. The controller and camera services remain
under operator ownership throughout the task.

Run a task
----------

Start each arm server on the hardware host. Pass that arm's CAN interface,
RPC port and shared CAN lock directory. Motion is opt-in with
``--enable-motion`` and joint home is opt-in with ``--enable-joint-home``.
Run this command for the station-specific options:

.. code-block:: bash

   python -m robots.arx5.env_server --help

Reuse the station snapshot service or start the ARX capture service on the edge.
It reads SocketCAN feedback passively while the controller owns motor commands.
Pass the same interfaces used by the controllers:

.. code-block:: bash

   python -m robots.arx5.cameras --config station.yaml --left-can can1 --right-can can3

The stateless Python planner requires Linux with the RPent ``nono`` runtime installed.

With the servers and calibrated snapshot endpoint ready, use the RPent CLI
from the checkout. The following example expects the configured station file
at ``station.yaml`` and the standard RPent planner credentials:

.. code-block:: bash

   rpent --robot arx5 --planner stateless --arx-config station.yaml \
     --task-language 'Identify the objects on the table.'

The physical tools expose table-frame targets in metres and unit
``xyzw`` quaternions. A translation of 2 mm to 50 cm is allowed by the
default motion profile. The configured workspace, IK and trajectory checks
still apply. Grounding uses the current observation and prefers head depth.
After each action RPent records measured feedback and the next synchronized
camera view. Planner completion is distinct from hardware-native task success.

Operator reset
--------------

To preview the configured joint-home paths without issuing motor commands:

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

With the workspace clear and the grippers ready to open, use ``--execute``
to open each gripper and return its arm to the prechecked joint target.
Keep an operator at the hardware stop during motion. A failed or unconfirmed
stop requires checking the station before starting a new task.
