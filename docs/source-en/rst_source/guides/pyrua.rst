.. _pyrua-mode:

PyRUA Mode
==========

Use ``--policy-mode code`` to let the planner make multiple robot tool calls
in one Python cell and use each result to decide what to do next. For the
method, see the `PyRUA-Lean paper <https://arxiv.org/abs/2610.01939>`_.

The CLI and :doc:`Dashboard <dashboard>` support PyRUA with ``api``,
``claude_code``, ``codex``, ``gemini_cli``, and ``opencode``. Use the default
``tools`` mode for task memory, action sequence export, ``--explore``, or
``--planner flash``. See the :doc:`CLI reference <cli>` for all options.

.. _pyrua-sandbox:

Set Up the Sandbox
------------------

Install nono on the Linux host running RPent, with Landlock and seccomp
enabled. PyRUA uses nono to restrict Python cells' access to host files and
the network.

On x86-64 Ubuntu, install nono in your user directory and check its version:

.. code-block:: bash

   sudo apt install libseccomp2
   curl -fLO https://github.com/nolabs-ai/nono/releases/download/v0.82.0/nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz
   tar -xzf nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz nono
   install -Dm755 nono "$HOME/.local/bin/nono"
   export PATH="$HOME/.local/bin:$PATH"
   nono --version

For other Linux setups, install the package that provides
``libseccomp.so.2`` on your distribution and choose the matching CPU
archive from the
`nono v0.82.0 release <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_.

Run a LIBERO-PRO Task
---------------------

Follow steps 1 and 2 of :doc:`../get_started/quickstart` for GPU requirements,
installation, assets, and checkpoints. In the same environment, configure
:ref:`Codex <planner-codex>` and run ``rpent-check-llm --planner codex``.

This command runs Object Swap task 2 with seed 0. Choose a new
``--output-dir`` for each run.

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/pyrua

.. _pyrua-run-records:

Inspect a Run
-------------

Open ``transcript_*.json`` in the output directory. LIBERO marks the task
as successful when ``environment_success`` is ``true``.

The ``code_policy/`` directory contains the Python execution records.

- ``cell_*.py`` and ``cell_*.json`` contain the submitted code,
  output, and exceptions.
- ``calls.jsonl`` lists robot calls, results, and durations.
- ``scratch/`` holds files written by Python cells.

The planner can receive tool images in cell replies. Use ``--no-images`` to
omit them.

.. _pyrua-no-am:

Run Without an Action Model
---------------------------

Use ``--no-am`` for direct control on standard LIBERO. For a fresh setup,
install ``robot-libero`` in step 1 of :doc:`../get_started/quickstart`
and configure the :ref:`sandbox <pyrua-sandbox>`,
:ref:`SAM3 <libero-sam3>`, and :ref:`Codex <planner-codex>`.

Download the standard LIBERO assets, then run Object task 0 with seed 0.

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

On standard LIBERO with ``--no-am``, the planner can call
``view_env_state`` to get images after a move.

.. dropdown:: Other Supported Robots and Simulators

   Follow each guide for environment, perception, and operator setup.

   - Simulators include :doc:`RoboDojo <../simulators/robodojo>`,
     :doc:`RoboCasa365 <../simulators/robocasa>`, :doc:`RoboTwin <../simulators/robotwin>`,
     :doc:`RoboLab <../simulators/robolab>`, and :doc:`EFE <../simulators/efe>`.
   - On :doc:`Franka <../real_world_robots/franka>`,
     :doc:`Dual Franka <../real_world_robots/dual_franka>`, and
     :doc:`YAM <../real_world_robots/yam>`, use task 0 to verify direct control.
     Dual Franka also supports direct control on task 2. Franka and Dual
     Franka task 1 and YAM sorting tasks 1–2 require an action model.

   .. warning::

      Read the linked robot guide's safety instructions before running hardware.
      Use the hardware emergency stop when motion must stop immediately.

.. _pyrua-troubleshooting:

Troubleshoot a Run
------------------

- **Python fails to start.** Check ``code_policy/worker.stderr.log`` and
  run ``nono --version`` on the RPent host.
- **A cell times out or exceeds its call limit.** Check ``code_policy/cell_*.json``.
  The defaults are 120 seconds, including tool calls, and 100 robot calls
  per cell. Set ``--code-timeout-s`` or ``--code-max-calls`` to adjust them.

If a cell times out or is cancelled, RPent clears the Python variables
and waits for active robot calls to end. Completed actions still take
effect. Check the robot state before continuing.

LIBERO-PRO Evaluation
---------------------

With PyRUA, LIBERO-PRO recorded 668 successes in 800 episodes (83.50%). See
:doc:`Performance <../leaderboard/performance>` and
:doc:`Time & Token Costs <../leaderboard/time-token-costs>`.

.. dropdown:: Evaluation protocol and suite results

   The evaluation covered Spatial, Object, Goal, and
   Long, with task and swap suites, tasks 0–9, and seeds 1–10 in each suite.
   Only the final attempt of each episode counts. The success rate uses all 800
   episodes and counts an episode as successful when LIBERO records
   ``environment_success`` as ``true`` in the transcript. Failed and incomplete
   episodes, including timeouts, count as failures.

   Mean time and mean total tokens per episode use the 795 complete final
   records, including 668 successes and 127 failures. Five episodes reached
   the episode time limit without producing complete final time and token
   records and are excluded from both means. Elapsed time excludes service startup and includes
   run cleanup. Input tokens include cached input.

   The evaluation used the API planner with DeepSeek V4.1 Flash
   (``deepseek-v4.1-flash-1017``), high reasoning effort, the frozen
   ``RLinf-Pi05-LIBERO-130-fullshot-SFT`` Pi0.5 checkpoint, and no task memory.
   Runs allowed up to 100 planner turns.
   Each Python cell allowed 120 seconds and 100 robot tool calls.

   These results combine the original evaluation with reruns using updated
   RPent code. The original evaluation used a 1,800-second episode limit.
   The first rerun round removed this limit; the final five reruns restored
   a 1,800-second wall-clock limit, including initialization. The merged
   results therefore use different code and timeout settings.

   The evaluation logs do not identify the RPent commit for each episode.
   Local checkpoint download metadata records revision
   ``6222623f635769bfc73c9472e29fab9b7fd8e027``.

   .. list-table:: PyRUA evaluation on LIBERO-PRO (800 cases; merged results)
      :header-rows: 1

      * - Suite
        - Success Rate (successes/cases)
        - Mean Total Tokens (input + output)
        - Mean Time (s)
        - Complete Records Excluding Timeouts
      * - Spatial Task
        - 96.00% (96/100)
        - 1,101,432.73
        - 568.99
        - 100
      * - Spatial Swap
        - 88.00% (88/100)
        - 1,589,221.57
        - 694.12
        - 97
      * - Object Task
        - 100.00% (100/100)
        - 435,436.86
        - 217.44
        - 100
      * - Object Swap
        - 98.00% (98/100)
        - 527,173.55
        - 263.90
        - 100
      * - Goal Task
        - 82.00% (82/100)
        - 1,860,923.92
        - 814.53
        - 98
      * - Goal Swap
        - 90.00% (90/100)
        - 1,951,382.73
        - 861.88
        - 100
      * - Long Task
        - 60.00% (60/100)
        - 3,345,833.40
        - 1,387.30
        - 100
      * - Long Swap
        - 54.00% (54/100)
        - 3,621,965.83
        - 1,515.42
        - 100
      * - Overall
        - 83.50% (668/800)
        - 1,804,839.68
        - 790.75
        - 795
