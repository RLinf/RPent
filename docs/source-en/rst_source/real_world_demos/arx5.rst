ARX5
====

Use the right arm to pick up a brown teddy bear and lift it vertically by 5 cm with the wrist orientation fixed. Locate the white belly in the head view. After the gripper closes, check the right wrist view to confirm that the fingers hold the torso.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item::
      :columns: 12 12 7 7

      .. figure:: ../../../_static/arx5-pick-head.png
         :alt: Right arm above the teddy bear on the right side of the table, partly obscuring its torso
         :width: 100%

         Head camera · Right arm above the bear

   .. grid-item::
      :columns: 12 12 5 5

      .. figure:: ../../../_static/arx5-pick-wrist.png
         :alt: Open right gripper with the pink bow and white belly visible between the fingers
         :width: 100%

         Right wrist · Check alignment before lowering

Deployment Setup
----------------

By default, the robot host runs the RPent Lento planner, both arm services and the three cameras. A remote GPU server runs Qwen for planning and Molmo for grounding through RUAInfer. See the `RLark networking guide <https://rlark.readthedocs.io/en/latest/quickstart/>`_ for an example of connecting the two hosts.

Follow the :doc:`ARX5 setup guide <../real_world_robots/arx5>` to :ref:`calibrate all three cameras <arx5-camera-calibration>` and start both read-only services. Open a new terminal on the robot host for the planner.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: Optional: Connect from a Separate Planner Host

   On a separate Linux x86_64 planner host, install the same RPent revision using the installation step in the setup guide. The arm services listen on the robot host’s loopback interface. From the planner host’s RPent checkout, replace the SSH destination, copy the calibration file and forward both ports.

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml

   Keep the tunnel running in this terminal. In a second terminal on the planner host, return to ``~/RPent`` and activate ``.venv-arx5`` before continuing.

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

Connect to Qwen and Molmo on RUAInfer
-------------------------------------

This example uses RUAInfer on a remote A800 to serve a Qwen vision model fine-tuned for Lento and a Molmo grounder. Qwen must support tool calls through the OpenAI-compatible Chat Completions API. RPent uses ``--planner-url`` and ``--planner-model`` to select the Qwen service and adds the ``openai-chat:`` protocol prefix automatically. No OpenAI account or key is required. Molmo must support ``grounder.ground`` in surface mode.

.. dropdown:: Forward the Cloud Inference Ports over SSH

   Open a separate terminal on the planner host. Replace the SSH user and GPU host, adjust the ports to your deployment and leave the connection open. This example forwards Qwen from remote port ``26793`` to local port ``26793`` and Molmo from remote port ``28320`` to local port ``33683`` to match ``molmo_endpoint`` in ``station.yaml``.

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes -p 2222 \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:33683:127.0.0.1:28320 "<user>@<gpu-host>"

Install and check the :ref:`PyRUA sandbox <pyrua-sandbox>`. Back in the planner terminal, clear any existing OpenAI key for this shell and list the remote model IDs. Use ``EMPTY`` only for a service without authentication. Otherwise, use the key issued for your deployment. If you connect directly, use the remote service URLs and update ``molmo_endpoint`` in ``station.yaml`` to match.

.. code-block:: bash

   unset OPENAI_API_KEY
   export RUAINFER_API_KEY=EMPTY
   export QWEN_URL=http://127.0.0.1:26793/v1
   export MOLMO_URL=http://127.0.0.1:33683
   curl -fsS -H "Authorization: Bearer $RUAINFER_API_KEY" "$QWEN_URL/models" \
     | python -m json.tool

Find the Qwen model fine-tuned for Lento in the ``data`` list. Replace ``<qwen-model-id>`` with its exact ``id`` and use this terminal for all planner commands.

.. code-block:: bash

   export QWEN_MODEL_ID="<qwen-model-id>"
   rpent check-inference --roles planner grounder --planner-url "$QWEN_URL" \
     --planner-model "$QWEN_MODEL_ID" --planner-api-key "$RUAINFER_API_KEY" \
     --grounder-url "$MOLMO_URL"

An ``[OK]`` for each role confirms endpoint health. The grounding check and lift below exercise the models.

Locate a Target Without Moving
------------------------------

Place the brown teddy bear within reach of the right arm with its white belly facing up. On the planner host, locate the center of the white patch below the pink bow.

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

A successful check prints JSON with ``"found": true``, an ``observation_id``, table-frame ``xyz`` in meters and the ``depth_camera`` that supplied the depth. If the command exits nonzero, check the target, camera visibility, depth and calibration before attempting motion.

Compare ``xyz`` with the measured table-frame coordinates of the same point. If a wrist camera also sees the point, repeat with ``--camera left_wrist`` or ``--camera right_wrist``. Check ``depth_camera`` before comparing results. Both queries can use head depth, so matching values alone do not verify the wrist calibration.

Test a 3 cm Lift with the Empty Right Gripper
---------------------------------------------

On the robot host, support the right arm and stop its read-only service. Once it exits, start the motion service in the same terminal with the original CAN port and arm type (add ``--arm-type 2`` for X5-2025). Keep the left service read-only.

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml --enable-motion

Clear the space above the right gripper and along the arm links. Run the lift from an interactive terminal on the planner host (use ``ssh -t`` over SSH). Use a fresh output directory for each run. ARX5 does not support ``--tui`` or ``--dashboard``.

The lift and pick commands both use ``--no-async-observer`` to run synchronously. The planner uses the previous turn’s action results and fresh camera views to decide what to do next.

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language 'Record both TCP positions. Use move_delta once on the right arm with dxyz=[0,0,0.03] in table coordinates and fixed orientation. End the cell. Next turn, report final minus initial right TCP Z and check that the left TCP stayed still. Finish without another move.' \
     --output-dir runs/arx5-lift

Confirm that the right gripper rose about 3 cm and the left arm stayed still before attempting the pick.

.. dropdown:: Check the Lift Receipt and Camera Frames

   Use the receipts and images in ``runs/arx5-lift/`` to verify the lift.

   #. In ``code_policy/calls.jsonl``, find one ``move_delta`` for the right arm with ``dxyz`` equal to ``[0, 0, 0.03]``. In ``result.tool_result``, a full lift has ``goal_reached`` set to true, ``tcp_error_mm`` and ``j6_error_mm`` at most 5, and ``orientation_error_deg`` at most 3.
   #. Match ``result.state.observation_id`` from the move to all three ``images[].observation_id`` values in the next ``stateless/turn_*.json``. In table-frame ``tcp_xyz``, final Z minus initial Z should be about 0.03 m for the right arm. Check that the left TCP stayed still.
   #. Use ``result.step`` to find the matching numbered images under ``head.png/``, ``left_wrist.png/`` and ``right_wrist.png/``. The planner's ``finish`` ends the run. Verify the physical outcome against the images and the actual station.
   #. If the receipt or images are missing, inspect ``run.log`` for the controller or observation error before issuing another command.

.. dropdown:: Motion Commands and Units

   In table coordinates, ``move_pose`` takes a gripper-center position, ``move_delta`` takes a displacement, and ``move_path`` takes a sequence of gripper-center positions, all in meters. For rotation, ``move_pose`` accepts a unit quaternion (``quaternion_xyzw``), and ``move_delta`` accepts a table-frame rotation vector in radians (``rotation_vector_world``). Both hold the measured wrist orientation when rotation is omitted. ``move_path`` holds it throughout the path. The default minimum translation is 2 mm.

Run the Pick
------------

Clear the approach and lift paths. Keep an operator at the hardware stop.

Set the task in the planner terminal. You can change the object description to match your scene.

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

Run the command below to move the right arm. Choose a new output directory for each attempt.

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml \
     --planner stateless --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language "$TASK" --output-dir runs/arx5-pick

Verify the Pick
---------------

Compare the right gripper’s table-frame ``tcp_xyz`` immediately before and after the lift in ``runs/arx5-pick/code_policy/calls.jsonl``. The Z coordinate should increase by about 0.05 m. Check the corresponding frames in ``head.png/`` and ``right_wrist.png/`` to confirm that the bear rose with the gripper and stayed off the table.

Support the bear before opening the gripper or resetting the arm.

Stop and Recover
----------------

* To cancel a task, press Ctrl+C in the planner terminal. An active command requests a hold and checks feedback.
* For an immediate stop, use the hardware stop.
* For ``execution_unknown`` or ``operator_stop_unconfirmed``, secure the arms. Check the physical pose and CAN feedback on the robot host before restarting the affected controller.
* After an observation failure, check the last motion receipt, SSH tunnel and camera streams before moving again.

For a gripper task, ``stationary_contact`` means that the gripper stopped closing short of its closed position. Verify the object in the camera views.

Remove the bear and clear both paths, then follow :ref:`Reset Both Arms <arx5-reset>` on the robot host.
