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

Start Qwen and Molmo on the GPU Server
--------------------------------------

Install `RUAInfer <https://github.com/RLinf/RUAInfer>`_ on the GPU server and follow the `quick start guide <https://github.com/RLinf/RUAInfer/blob/main/docs/source-en/rst_source/get_started/quickstart.rst>`_ to prepare the weights and start inference. Skip this step if the services are already running.

For eight A800 GPUs, set ``endpoints.qwen27b.model`` to the Qwen checkpoint fine-tuned for Lento and check ``endpoints.molmo.model`` in the `Lento configuration <https://github.com/RLinf/RUAInfer/blob/main/configs/lento/a800_8gpu.yaml>`_. This preset also starts the segmenter, so replace ``/path/to/models/FastSAM-x.pt`` with the actual checkpoint path. Run this command from the RUAInfer repository root.

.. code-block:: bash

   ruainfer serve --config configs/lento/a800_8gpu.yaml

Deployment Setup
----------------

This example uses `RLark <https://rlark.readthedocs.io/en/latest/quickstart/>`_ to connect the two hosts. The **Local host** runs the RPent Lento planner, both arm services and camera capture. The **Cloud node** serves Qwen for planning and Molmo for grounding.

Follow the :doc:`ARX5 setup guide <../real_world_robots/arx5>` to :ref:`calibrate all three cameras <arx5-camera-calibration>`. Place the brown teddy bear within reach of the right arm with its white belly facing up. Once everyone is clear of the workspace, :ref:`start both arm services <arx5-arm-services>`. Open a new terminal on the robot host for the planner.

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: Optional: Connect from a Separate Planner Host

   On a separate Linux x86_64 planner host, install the same RPent revision using the installation step in the setup guide. The arm services listen on the robot host’s loopback interface. From the planner host’s RPent checkout, replace the SSH destination, copy the calibration file and forward both ports.

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml

   Keep the tunnel running in this terminal. In a second terminal on the planner host, return to ``~/RPent`` and activate ``.venv-arx5`` before continuing. In this setup, run the cloud SSH tunnel and all planner commands below on that separate host.

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

Connect to Qwen and Molmo on RUAInfer
-------------------------------------

Run SSH, RPent and the checks below **on the Local host**, outside the RLark Local container. This example assumes the Cloud node already has your public key and your local SSH agent holds the matching private key.

.. dropdown:: Forward the Cloud Inference Ports over SSH with RLark
   :open:

   Open another terminal on the Local host. Copy the SSH connection details for the Cloud node of your current RLark job. Replace the jump host, SSH ports, username and node name below. Check the remote service ports, run the command and leave this terminal open.

   .. code-block:: bash

      export SSH_AUTH_SOCK=/run/user/$(id -u)/gcr/ssh
      ssh -N -o ExitOnForwardFailure=yes \
        -J 8.145.38.113:8306 \
        -p 2222 \
        -L 127.0.0.1:26793:127.0.0.1:26793 \
        -L 127.0.0.1:33683:127.0.0.1:28320 \
        root@jo-89a4eb6709424d1c-cloud-0

   * ``SSH_AUTH_SOCK`` points to the local SSH agent socket. ``$(id -u)`` returns your numeric user ID. The first line assumes a GNOME GCR agent at this path. Skip it if you already have a working agent. Use ``ssh-add -l`` to list loaded keys.
   * ``-N`` keeps the tunnel open without starting a remote shell. A successful connection can stay silent.
   * ``-o ExitOnForwardFailure=yes`` makes SSH exit if it cannot set up a forward, for example if a local port is busy. Check model availability separately below.
   * ``-J 8.145.38.113:8306`` selects the RLark jump host and its SSH port.
   * ``-p 2222`` selects the SSH port on the Cloud node. In ``root@jo-89a4eb6709424d1c-cloud-0``, ``root`` is the login user and the name after ``@`` identifies the Cloud node for this job.
   * Each ``-L`` takes ``local_address:local_port:remote_address:remote_port``. The first ``127.0.0.1`` refers to the Local host and the second to the Cloud node.

Return to the planner terminal on the Local host. Install and check the :ref:`PyRUA sandbox <pyrua-sandbox>`. Use the local port from each ``-L`` option for the planner URLs.

.. list-table::
   :header-rows: 1

   * - Service
     - Cloud port
     - Local port
     - Planner setting
   * - Qwen
     - ``26793``
     - ``26793``
     - ``QWEN_URL=http://127.0.0.1:26793/v1``
   * - Molmo
     - ``28320``
     - ``33683``
     - ``MOLMO_URL=http://127.0.0.1:33683``

``rpent check-inference`` checks ``MOLMO_URL``, while grounding reads ``molmo_endpoint`` from ``station.yaml``. Set both to ``http://127.0.0.1:33683``. If you change the local port, update both settings.

Qwen must support tool calls through the OpenAI-compatible Chat Completions API. Molmo must support ``grounder.ground`` in surface mode. RPent uses ``--planner-url`` and ``--planner-model`` to select the remote Qwen service and adds the ``openai-chat:`` protocol prefix automatically. No OpenAI account is required.

Clear any existing OpenAI key in this shell and list the remote model IDs. Use ``EMPTY`` only for a service without authentication. Otherwise, use the key issued for your deployment.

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

An ``[OK]`` for each role confirms endpoint health. The grounding check and pick below exercise the models.

Locate a Target Without Moving
------------------------------

On the planner host, locate the center of the white patch below the pink bow.

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

A successful check prints JSON with ``"found": true``, an ``observation_id``, table-frame ``xyz`` in meters and the ``depth_camera`` that supplied the depth. If the command exits nonzero, check the target, camera visibility, depth and calibration before attempting motion.

Compare ``xyz`` with the measured table-frame coordinates of the same point. If a wrist camera also sees the point, repeat with ``--camera left_wrist`` or ``--camera right_wrist``. Check ``depth_camera`` before comparing results. Both queries can use head depth, so matching values alone do not verify the wrist calibration.

Run the Pick
------------

.. warning::

   The task requests motion only from the right arm, but both arms can accept commands. Empty both grippers, clear both arms’ paths and keep an operator at the hardware stop.

Set the task in an interactive terminal on the planner host. Use ``ssh -t`` over SSH. You can change the object description to match your scene.

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

The command below uses ``--no-async-observer`` to run the pick synchronously. Choose a new output directory for each attempt. ARX5 does not support ``--tui`` or ``--dashboard``.

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml \
     --planner stateless --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --planner-url "$QWEN_URL" --planner-model "$QWEN_MODEL_ID" \
     --planner-api-key "$RUAINFER_API_KEY" \
     --task-language "$TASK" --output-dir runs/arx5-pick

.. dropdown:: Motion Commands and Units

   In table coordinates, ``move_pose`` takes a gripper-center position, ``move_delta`` takes a displacement, and ``move_path`` takes a sequence of gripper-center positions, all in meters. For rotation, ``move_pose`` accepts a unit quaternion (``quaternion_xyzw``), and ``move_delta`` accepts a table-frame rotation vector in radians (``rotation_vector_world``). Both hold the measured wrist orientation when rotation is omitted. ``move_path`` holds it throughout the path. The default minimum translation is 2 mm.

Stop and Recover
----------------

* To cancel a task, press Ctrl+C in the planner terminal. An active command requests a hold and checks feedback.
* For an immediate stop, use the hardware stop.
* For ``execution_unknown`` or ``operator_stop_unconfirmed``, secure the arms. Check the physical pose and CAN feedback on the robot host before restarting the affected controller.
* After an observation failure, check the last motion receipt, SSH tunnel and camera streams before moving again.

For a gripper task, ``stationary_contact`` means that the gripper stopped closing short of its closed position. Verify the object in the camera views.

Remove the bear and clear both paths, then follow :ref:`Reset Both Arms <arx5-reset>` on the robot host.
