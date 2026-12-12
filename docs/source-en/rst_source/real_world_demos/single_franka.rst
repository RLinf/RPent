Move Corn Onto a Plate with a Single Franka Arm
================================================

Use Lento, RPent’s stateless code planner, to pick up an ear of corn, place it on a plate and withdraw the gripper while keeping its initial orientation. The example uses the native FR3 backend with an asynchronous observer.

.. figure:: ../../../_static/franka-corn.jpg
   :align: center
   :width: 95%
   :alt: Corn to the right of the plate, held by the gripper, lifted over the plate and released on it.

   Four frames from one RPent Femto recording, read left to right across each row. The plate called red in the recorded instruction appears pink on camera.

Prepare the Scene
-----------------

#. Follow the :ref:`native FR3 setup <franka-native-lento>` and :ref:`hardware safety checks <franka-hardware-safety>`. Confirm the calibrated camera view, workspace limits and gripper state. The recording used an inverted Femto (``native.femto_rotation_deg`` set to ``180``) and a RealSense wrist camera.
#. In the global view, put an empty plate in the middle and the corn on its right. Leave both sides of the corn clear for the fingers. The red pepper on the left is optional and should stay in place.
#. The recording used ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged`` for planning and observation (port 42693) and Molmo2-8B for grounding (port 42820).

Run the Task
------------

If the planner runs on the robot host, use the :ref:`local launch command <franka-lento-rlark>`. If it runs on the GPU server, complete the :ref:`connection checks <franka-lento-check>` and run the following there.

.. code-block:: bash

   rpent --robot franka --robot-config "$HOME/franka-native.yaml" \
     --env-endpoint http://127.0.0.1:9700 \
     --planner stateless --policy-mode code --stateless-backend api \
     --ruainfer-url http://127.0.0.1:8080 --no-am \
     --franka-task "在桌面找到玉米，全程保持夹爪初始朝向。夹稳后竖直抬离桌面，放进红色盘子。放稳后松开夹爪，向上退开，结束任务。"

To reproduce the recorded run with asynchronous observation, append these flags to the task command. See :ref:`observer settings <franka-lento-observer>` for details.

.. code-block:: text

     --async-observer \
     --observer-mid-act-poll-interval-s 0.5 \
     --observer-mid-act-min-steps 1

Verify the Placement
--------------------

For video, pass ``--franka-record-femto`` when starting the hardware service. When the planner runs on the robot host, the video goes in the local run directory. With a separate hardware service, press Ctrl+C on the robot host and review ``$HW_DIR/demo_raw.mkv``. The corn must clear the table, stay in the gripper during transfer and rest on the plate after the fingers open and withdraw. Check that the plate and pepper stayed in place.

On the planner host, compare the action receipts in ``logs/<timestamp>_franka_custom/states.json`` with the video. In the recorded run, step 3 closed the gripper, step 4 lifted the corn, step 7 opened the gripper and step 8 withdrew it. The planner reported ``success`` after five turns in ``stateless/report.json``. The observer polled 19 times without interrupting a motion.
