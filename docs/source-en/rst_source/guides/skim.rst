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

From the repository root, install the robot component and ``infra-skim`` together in the planner environment. For other platforms, replace ``robot-libero`` with the corresponding robot component.

.. code-block:: bash

   ./rpent-install.sh install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

Run a Task
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the environment active, prepare the simulator resources as described in the :doc:`LIBERO guide <../simulators/libero>`. Run LIBERO-PRO Object task 1 with seed 0.

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --model gpt-6-astra --reasoning-effort low \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

Tune the Fixed Thresholds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``--rho-image``, ``--rho-action`` and ``--rho-text`` together to control past images, action feedback and text. Each threshold takes a value in ``(0, 1]``. For each category, SKIM keeps candidates in descending score order until their combined score reaches the specified fraction of the total.

For example, with ``--rho-image 0.1``, a single image is enough if it accounts for at least 10% of the total image score. Raise ``--rho-image`` to retain more visual history. SKIM keeps protected images separately.

``--rho-memory`` defaults to ``1``, which keeps all memory the agent has read and moves recognized reads into the stable prefix. Lower it to select sections in complete Markdown files with level-two headings. The index, JSON, JSONL and truncated reads remain intact.

Inspect Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``transcript_*.json`` in the output directory and inspect ``stats.skim``. The first entry reports encoder warmup in ``warmup_s``. Each request reports selection time in ``selection_s``. Both use seconds. Compare ``selection.images.candidates`` with ``selection.images.kept`` to see how many candidate images survived selection.

For a Full History comparison, remove all ``--rho-*`` flags and rerun with the same task, seed, model and memory settings. Compare model-reported tokens and record task success, elapsed time and request count for each run. The model may choose different tools and actions even with the same seed. With the default prompt, SKIM adds one instruction asking Codex to forward MCP images and text separately in order, to avoid printing encoded images as text. Full History omits that instruction.

In ``result.json``, check ``valid`` before reading ``environment_success`` for LIBERO or ``success`` for RoboCasa. See the :doc:`CLI reference <cli>` for all options.

Compare RoboCasa Runs with Local Memory
----------------------------------------

Install ``robot-robocasa`` and ``infra-skim`` together and follow the :doc:`RoboCasa guide <../simulators/robocasa>` to prepare the simulator and RLDX checkpoint. From the repository root, run the following example with Codex in tools mode.

.. code-block:: bash

   rpent --robot robocasa --planner codex --task-name OpenDrawer --seed 0 \
     --model gpt-6-astra --reasoning-effort low --prompt-profile compact \
     --am-checkpoint ./checkpoints/rldx-1-ft-rc365 --cuda-device 0 \
     --memory-profile local --memory-dir examples/skim/robocasa/memory \
     --max-turns 80 --planner-timeout-s 900 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

For Full History, remove only the last line and the preceding backslash. Both runs use the same compact prompt, including the instruction to forward MCP images and text separately. The default prompt and Hugging Face memory remain available without the profile flags.

Replace ``OpenDrawer`` with ``TurnOnMicrowave``, ``PrepareCoffee`` or ``WashLettuce`` to try the other examples. Check ``memory.json`` for the available global and task notes and ``memory_reads.jsonl`` for actual reads. These Markdown examples omit the JSON audit and JSONL recipe, so warnings about missing layers are expected. Use the official Target50 protocol for benchmark results.

Optional Adaptive Thresholds
---------------------------------

On LIBERO and RoboCasa, SKIM-Adapt can adjust thresholds each turn using a trained policy. In ``skim.json``, set initial values for ``rho_image``, ``rho_action`` and ``rho_text`` and the path to the trained weights in ``policy_checkpoint``. Replace all ``--rho-*`` flags in the example with ``--skim-config skim.json``.
