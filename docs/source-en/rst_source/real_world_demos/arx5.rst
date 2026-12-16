ARX5
====

Picking Up a Brown Teddy Bear
-----------------------------

The task is to locate a brown teddy bear, grasp it with the right arm, lift it vertically by 5 cm and hold it there. Keep the right wrist orientation fixed throughout.

For installation and calibration, follow the :doc:`ARX5 dual-arm guide <../real_world_robots/arx5>`. Once the station is ready, :ref:`connect the inference services <arx5-inference>`, then :ref:`check the target location and run the pick <arx5-run-task>`.

The example runs synchronously with ``--no-async-observer``. Only the right arm and gripper can move in this task. If a move returns ``partial``, use the next observation to replan. :ref:`Check the result <arx5-results>` against the measured lift and camera frames.
