Single-Arm Franka
=================

.. Product image: https://store.clearpathrobotics.com/products/franka-research-3

.. figure:: https://cdn.shopify.com/s/files/1/1750/5061/products/FR3_image3_x700.png?v=1663341441
   :alt: Full view of a Franka Research 3 arm and gripper
   :figclass: rpent-robot-figure
   :align: center

   Franka arm for real-world experiments.

RPent can control one physical Franka arm through an RLinf ``RealWorldEnv``
worker.

Install
-------

Install the Franka environment with ``--robot franka`` from the RPent repository root:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot franka --venv .venv-franka-real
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

Use ROS `easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_ to
calibrate the external camera (eye-on-base). If you also use the wrist
camera for positioning, calibrate it too (eye-on-hand). Add the YAML
paths to the robot configuration. Omit ``wrist`` for external-only use.

.. code-block:: yaml

   perception:
     calibration:
       external: ~/.ros/easy_handeye/fr3_external_apriltag_eye_on_base.yaml
       wrist: ~/.ros/easy_handeye/fr3_wrist_apriltag_ee_eye_on_hand.yaml

By default, easy_handeye saves files in ``~/.ros/easy_handeye/``. RPent
resolves relative paths from the directory where you start it.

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

Set the node rank before starting Ray, because Ray captures the environment at
startup:

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head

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

RPent starts the local Franka environment service with the current interpreter,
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

Controls and recordings
-----------------------

In the Dashboard, use ``move_delta`` to translate the end effector,
``rotate_delta`` to rotate it, and ``set_gripper`` to open or close the
gripper.

After each action, RPent writes the robot state to ``states.json`` and
saves images, camera metadata, and any available aligned depth maps from
the wrist and external cameras.

.. _franka-flash:

Franka Flash plans (task cards)
--------------------------------

Use ``--planner flash`` to replay a reviewed JSON plan. Single-arm Franka
generates v2 plans and dual Franka uses v1.

.. warning::

   For single-arm v1 plans with translations, regenerate a v2 plan from
   the original recording and annotations. Verify the offsets before replay.

Flash follows the recorded action order without calling a planner. Before
each translation, Molmo locates the anchor in a fresh image. Flash uses
the demonstrated offset from the anchor to the final position of the
tool center point (TCP).

Configure the robot and cameras as described above, start Molmo, and
record one successful run. Do not reset the scene after the first action.
Review ``states.json`` and write ``annotations.json`` using the recorded
step numbers::

   {
     "1": {"intent": "approach the box", "phrase": "center of the box lid", "camera": "third_person"},
     "2": {"intent": "align the gripper", "rotation_mode": "relative"}
   }

For each translation, choose an anchor away from object edges to avoid
sampling depth from a neighboring surface. Use a calibrated camera with
depth data. Choose ``third_person`` or ``wrist`` on single-arm Franka, or
``base``, ``d455``, ``left_wrist``, or ``right_wrist`` on dual Franka.
For each rotation, specify the intent and choose ``relative`` or ``fixed``.

Record a new run if ``recording_fingerprint.json`` is missing or the robot
configuration or calibration has changed. Flash checks the configuration
and calibration again before replay.

For dual Franka, replace the robot and task options with
``--robot dual_franka --task dual_franka_t0``. With Molmo running,
generate the plan without connecting to the robot::

   python -m robots.franka.flash.generate \
     --robot franka --task franka_t0 \
     --robot-config /path/to/robot.yaml \
     --run-dir /path/to/successful-run --annotations annotations.json \
     --molmo-endpoint http://localhost:9000 --destination plan.json

Confirm that the demonstration succeeded when prompted. The generator
does not overwrite existing files. If you see a foreground depth warning,
check the image taken before that step. Adjust the anchor and regenerate
the plan if needed.

With an operator present, replay and verify the plan on the intended robot
from a dedicated terminal::

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000

For dual Franka, use ``--robot dual_franka`` with the corresponding plan and
configuration. Configure the Env and VLA endpoints as described in the
robot setup guide. Single-arm plans with ``vla_grasp`` need ``--am-endpoint``.
Flash cannot run with ``--tui``, ``--dashboard``, or ``--explore``.

Confirm before driver initialization, which may reset the robot, and
again before execution. Each step is limited to 0.20 m of TCP translation
and 0.35 rad of rotation. Invalid pixels or depth, workspace violations,
excessive motion, and primitive errors stop replay. The left arm uses
its own base frame for workspace checks.

On single-arm Franka, Flash stops before moving if only one of the two
anchor selections (demonstration or replay) used nearby foreground depth
and the depths differ by more than 4 cm. The optional
:ref:`grounding agent <optional-agent-grounding-fallback>` can retry once
before Flash stops. Regenerate older v2 plans without anchor depths to
enable this check.

The operator decides whether the task succeeded. Flash saves the verdict
in ``flash_outcome.json`` and the issued actions in ``flash_recipe.jsonl``.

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

Stop the Run
------------

Press Ctrl+C in the terminal to request RPent shutdown; use the hardware emergency stop for an emergency. Check the arm and gripper before shutting down services through the controller’s shutdown procedure.
