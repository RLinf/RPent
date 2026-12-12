Move Corn onto a Plate With a Single Franka Arm
================================================

Use Lento to pick up an ear of corn, place it on a plate and withdraw the gripper while keeping its initial orientation. The example uses the native FR3 backend with an asynchronous observer.

.. figure:: ../../../_static/franka-corn.jpg
   :align: center
   :width: 95%
   :alt: Corn to the right of the plate, held by the gripper, lifted over the plate and released on it.

   Four frames from one RPent Femto recording, read left to right across each row. The plate called red in the recorded instruction appears pink on camera.

Prepare the Scene
-----------------

#. Follow the :ref:`native FR3 setup <franka-native-lento>` and :ref:`hardware safety checks <franka-hardware-safety>`. Confirm the calibrated camera view, workspace limits and gripper state. The recording used an inverted Femto (``native.femto_rotation_deg`` set to ``180``) and a RealSense wrist camera.
#. In the global view, put an empty plate in the middle and the corn on its right. Leave both sides of the corn clear for the fingers. The red pepper on the left is optional and should stay in place.
#. Provide an OpenAI-compatible vision model and a Molmo grounder that supports ``grounder.ground`` in surface mode. The recording used ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged`` for both planning and observation, and Molmo2-8B for grounding.

Run the Task
------------

In the activated Franka environment, replace the config path, served model ID, API key and endpoints with your deployment values. The example keeps the original Chinese instruction. The planner uses the ``openai-chat:`` prefix and the observer takes the plain model ID.

.. code-block:: bash

   CONFIG="$HOME/franka-native.yaml"
   MODEL="Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged"
   API_URL="http://127.0.0.1:42693/v1"
   GROUNDER_URL="http://127.0.0.1:42820"
   export OPENAI_API_KEY="<your-api-key>"
   RUN_DIR="$(mktemp -d "$HOME/franka-corn.XXXXXXXX")" && \
   rpent --robot franka --franka-native --robot-config "$CONFIG" \
     --planner stateless --policy-mode code --stateless-backend api \
     --model "openai-chat:$MODEL" --base-url "$API_URL" \
     --grounder-url "$GROUNDER_URL" --no-am --franka-record-femto \
     --async-observer --observer-model "$MODEL" --observer-base-url "$API_URL" \
     --observer-mid-act --observer-mid-act-poll-interval-s 0.5 \
     --observer-mid-act-min-steps 1 --observer-mid-act-confirm-count 2 \
     --output-dir "$RUN_DIR" \
     --franka-task '在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。'

Verify the Placement
--------------------

Review ``demo_raw.mkv`` in ``$RUN_DIR``. The corn must clear the table, stay in the gripper during transfer and rest on the plate after the fingers open and withdraw. Check that the plate and pepper stayed in place.

Compare the action receipts in ``states.json`` with the video. In the recorded run, step 3 closed the gripper, step 4 lifted the corn, step 7 opened the gripper and step 8 withdrew it. The planner reported ``success`` after five turns in ``stateless/report.json``. The observer polled 19 times without interrupting a motion. Use the video to confirm the physical outcome even when the planner reports success.
