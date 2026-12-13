Move Corn Onto a Plate with a Single Franka Arm
================================================

Use Lento, RPent’s stateless code planner, to pick up an ear of corn, place it on a plate and withdraw the gripper while keeping its initial orientation. The example uses the native FR3 backend with an asynchronous observer.

.. figure:: ../../../_static/franka-corn.jpg
   :align: center
   :width: 95%
   :alt: Corn to the right of the plate, held by the gripper, lifted over the plate and released on it.

   Four frames from one RPent Femto recording, read left to right, then top to bottom. The plate called red in the recorded instruction appears pink on camera.

Prepare the Scene
-----------------

#. Check camera calibration, workspace limits and gripper state following :doc:`../real_world_robots/franka_lento`. Complete the :ref:`hardware safety checks <franka-hardware-safety>`.
#. In the global view, put an empty plate in the middle and the corn on its right. Leave both sides of the corn clear for the fingers. The red pepper on the left is optional and should stay in place.

Run the Task
------------------------

Follow the :ref:`launch instructions <franka-lento-check>` and run the corn command once with your SSH alias. The example enables :ref:`asynchronous observation <franka-lento-observer>`. Add ``--franka-record-femto`` to record video.

Verify the Placement
------------------------

Watch the placement or review ``demo_raw.mkv``. The corn should clear the table, stay in the gripper during transfer and rest on the plate after release and withdrawal. Check that the plate and pepper stayed in place.

Inspect ``code_policy/calls.jsonl`` in ``logs/<timestamp>_franka_custom/`` on the planner host. A ``success`` value in ``stateless/report.json`` is the planner’s assessment. Verify completion against the physical result.

Recorded Run Conditions
------------------------

The images show one run with an inverted Femto and a RealSense wrist camera. Planning and observation shared ``Qwen3.8-27B-all-bench-r64-history-first-epoch5-step3230-merged``, a fine-tuned checkpoint supplied by the lab. Grounding used Molmo2-8B. The exact RPent and RUAInfer revisions for this recording are unverified.
