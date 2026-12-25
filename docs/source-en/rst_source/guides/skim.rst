Using SKIM
================

SKIM selects history before Codex sends each model request. With fixed thresholds (SKIM-Zero), you set the thresholds on the command line. No training is required. See :doc:`SKIM <../resources/skim>` for the method and experimental results.

Supported Configurations
---------------------------

- :doc:`LIBERO <../simulators/libero>` and :doc:`RoboCasa <../simulators/robocasa>` support both fixed and adaptive thresholds.
- :doc:`Dual-Franka <../real_world_robots/dual_franka>` and :doc:`YAM <../real_world_robots/yam>` support fixed thresholds only.
- Sign in with a :ref:`Codex account <planner-codex>`. Leave ``CODEX_API_KEY`` and ``CODEX_BASE_URL`` unset. Keep the defaults ``--policy-mode tools`` and ``--context-strategy default`` and leave exploration off.

.. _skim-quick-start:

Quick Start with Fixed Thresholds
------------------------------------

Install the Components
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prepare the simulator resources in the :doc:`LIBERO guide <../simulators/libero>`. From the repository root, install the robot component and ``infra-skim`` together in the planner environment. For other platforms, replace ``robot-libero`` with the corresponding robot component.

.. code-block:: bash

   ./rpent-install.sh install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

Run a Task
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run LIBERO-PRO Object task 1 with seed 0.

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --model gpt-6-astra --reasoning-effort low \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

Tune the Fixed Thresholds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``--rho-image``, ``--rho-action`` and ``--rho-text`` together to control past images, action feedback and text. Each threshold takes a value in ``(0, 1]``. For each category, SKIM keeps candidates in descending score order until their combined score reaches the specified fraction of the total.

For example, with ``--rho-image 0.1``, a single image is enough if it accounts for at least 10% of the total image score. Raise ``--rho-image`` to retain more visual history. SKIM keeps protected images separately.

``--rho-memory`` defaults to ``1``, which keeps all memory the agent has read. Lower it to select individual sections.

Inspect Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``transcript_*.json`` in the output directory and inspect ``stats.skim``. The first entry reports encoder warmup in ``warmup_s``. Each request reports selection time in ``selection_s``. Both use seconds. Compare ``selection.images.candidates`` with ``selection.images.kept`` to see how many candidate images survived selection.

For a Full History comparison, remove all ``--rho-*`` flags and rerun with the same task, seed, model and memory settings. Compare model-reported tokens and record task success, elapsed time and request count for each run. See the :doc:`CLI reference <cli>` for all options.

Optional Adaptive Thresholds
---------------------------------

On LIBERO and RoboCasa, SKIM-Adapt can adjust thresholds each turn using a trained policy. In ``skim.json``, set initial values for ``rho_image``, ``rho_action`` and ``rho_text`` and the path to the trained weights in ``policy_checkpoint``. Replace all ``--rho-*`` flags in the example with ``--skim-config skim.json``.
