.. _pyrua-mode:

PyRUA Mode
==========

In PyRUA Mode, a planner can call several robot tools in one Python cell
and use their results to decide what to do next. This guide runs a LIBERO-PRO
task and shows where to find its result, code, and tool calls. For standard
LIBERO with SAM3 only, see :ref:`pyrua-no-am`.

For the research on composing robot primitives in Python and selecting which
observations to return to the planner, see the
`PyRUA-Lean paper <https://arxiv.org/abs/2610.01939>`_.

.. _pyrua-sandbox:

Set Up the Sandbox
------------------

On the RPent host, use Linux with Landlock and seccomp enabled. Add the
``nono`` binary from the
`v0.82.0 release <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_
to your ``PATH`` and check it with ``nono --version``. On Ubuntu, install
the seccomp library with ``sudo apt install libseccomp2``.

Run a LIBERO-PRO Task
---------------------

- Use an NVIDIA GPU with a driver compatible with your PyTorch CUDA build.
- Follow steps 1 and 2 of :doc:`../get_started/quickstart` to install
  LIBERO-PRO and download its assets and checkpoints. Keep the environment active.
- Set up :ref:`Codex <planner-codex>` and check the connection with
  ``rpent-check-llm --planner codex``.

Run Object Swap task 2 with seed 0:

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/pyrua

After the run, check ``environment_success`` in
``./runs/pyrua/transcript_*.json`` for LIBERO's task verdict.
Choose a new ``--output-dir`` when rerunning either example.

Pass ``--policy-mode code`` in the CLI or :doc:`Dashboard <dashboard>` with
``api``, ``claude_code``, ``codex``, ``gemini_cli``, or ``opencode``.
Use the default ``tools`` mode for task memory, action sequence export,
exploration, and the Flash planner. See :doc:`cli` for options.

.. _pyrua-no-am:

Run Without an Action Model
---------------------------

Add ``--no-am`` to use the robot's native controls without an action model.
With LIBERO, select ``--libero-type standard``. For a fresh setup, follow
step 1 of :doc:`../get_started/quickstart` to install ``robot-libero``.
Then set up the :ref:`sandbox <pyrua-sandbox>`,
:ref:`SAM3 <libero-sam3>`, and :ref:`Codex <planner-codex>`.
You can also connect to a running SAM3 service with ``--sam3-endpoint``.

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

Check ``environment_success`` in ``./runs/pyrua-no-am/transcript_*.json``
for the task verdict. With ``--no-am``, the planner can call
``view_env_state`` for images. Review its calls in
``./runs/pyrua-no-am/code_policy/calls.jsonl``.

These robots and simulators also support ``--policy-mode code --no-am``.
Follow the linked guides for environment, perception, and operator setup.

.. list-table::
   :header-rows: 1

   * - Robot or simulator
     - Control available with ``--no-am``
   * - :doc:`RoboDojo <../simulators/robodojo>`
     - Native ARX-X5 controls.
   * - :doc:`RoboCasa365 <../simulators/robocasa>` and :doc:`RoboTwin <../simulators/robotwin>`
     - Scripted motion and gripper tools.
   * - :doc:`RoboLab <../simulators/robolab>`
     - Native DROID actions.
   * - :doc:`EFE <../simulators/efe>`
     - Tools from the connected EFE controller. EFE already runs without an RPent action model.
   * - :doc:`Franka <../real_world_robots/franka>`, :doc:`Dual Franka <../real_world_robots/dual_franka>` and :doc:`YAM <../real_world_robots/yam>`
     - Native motion and gripper tools with the backend's operator controls.

.. warning::

   Before running hardware, read the safety and emergency-stop instructions in
   the linked robot guide. Use the hardware emergency stop when motion must
   stop immediately.

Use task 0 to verify native control on Franka, Dual Franka, or YAM.
Franka and Dual Franka task 1 require an action model. Dual Franka task 2
allows direct control. For YAM sorting tasks 1–2, follow the VLA setup in
the :doc:`YAM guide <../real_world_robots/yam>`.

.. _pyrua-run-records:

Inspect a Run
-------------

Open ``code_policy/`` under the directory set by ``--output-dir``.

.. list-table::
   :header-rows: 1

   * - Path
     - Contents
   * - ``cell_*.py`` and ``cell_*.json``
     - Submitted code and its execution result, including output and exceptions.
   * - ``calls.jsonl``
     - Robot calls made from Python, with their results and durations.
   * - ``worker.stderr.log``
     - Startup and runtime diagnostics.
   * - ``scratch/``
     - Files written by Python cells during the session.

.. _pyrua-troubleshooting:

Troubleshoot a Run
------------------

If the Python worker fails to start, check ``worker.stderr.log`` for
sandbox errors. Run ``nono --version`` on the RPent host to check the
installed version.

If a cell times out or exceeds the call limit, check its ``cell_*.json``
for the error. Adjust ``--code-timeout-s`` or ``--code-max-calls`` for the
next run if the cell needs more time or calls.

Run Limits and Sandbox
----------------------

By default, each cell has 120 seconds, including tool execution, and up to 100 robot calls.
Change these limits with ``--code-timeout-s`` and ``--code-max-calls``.
``--max-turns`` counts the planner's Python and operator tool calls.
Operator requests run outside the cell timeout.

Python cells can use the standard library and NumPy and write to ``scratch/``.
nono restricts the worker's access to host files and the network.
Codex shell permissions are configured separately with ``--codex-sandbox``.

The cell reply can include images from a robot tool. Use ``--no-images``
to omit them.

Use ``getattr(robo, name)`` for external MCP tool names with hyphens or
a leading digit. For a no-argument tool named ``3d-dock__read-status``,
call ``getattr(robo, "3d-dock__read-status")()``. The tool reference lists
the keyword arguments for each tool.

Python variables carry over between cells. An accepted ``robo.finish()`` ends
the cell and clears its variables. A timeout or cancellation also clears them
and waits for any active robot call to exit. Check the robot state before
continuing because completed actions remain in effect.

LIBERO-PRO Evaluation
---------------------

PyRUA Mode succeeded in 663 of 800 LIBERO-PRO episodes (82.88%). See
:doc:`Performance <../leaderboard/performance>` and
:doc:`Time & Token Costs <../leaderboard/time-token-costs>`.

.. dropdown:: Evaluation protocol and suite results

   The evaluation covered Spatial, Object, Goal, and
   Long, with task and swap suites, tasks 0–9, and seeds 1–10 in each suite.
   Only the final attempt of each episode counts. The success rate uses all 800
   episodes and counts an episode as successful when LIBERO records
   ``environment_success`` as ``true`` in the transcript. Failed and incomplete
   episodes, including timeouts, count as failures.

   Mean time and mean total tokens per episode use the 786 complete final
   records, including 663 successes and 123 failures. The 14 timeouts are
   excluded from both means. Elapsed time excludes service startup and includes
   run cleanup. Input tokens include cached input.

   The evaluation used the API planner with DeepSeek V4.1 Flash
   (``deepseek-v4.1-flash-1017``), high reasoning effort, the frozen
   ``RLinf-Pi05-LIBERO-130-fullshot-SFT`` Pi0.5 checkpoint, and no task memory.
   Runs allowed up to 100 planner turns.
   Each Python cell allowed 120 seconds and 100 robot tool calls.

   The evaluation summary reports aggregate results. It omits the RPent
   commit, checkpoint revision, and episode timeout needed for an exact rerun.

   .. list-table:: PyRUA evaluation on LIBERO-PRO (800 cases)
      :header-rows: 1

      * - Suite
        - Success Rate (successes/cases)
        - Mean Total Tokens (input + output)
        - Mean Time (s)
        - Complete Records Excluding Timeouts
      * - Spatial Task
        - 95.00% (95/100)
        - 1,104,045.70
        - 567.25
        - 99
      * - Spatial Swap
        - 87.00% (87/100)
        - 1,550,259.47
        - 663.28
        - 94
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
        - 79.00% (79/100)
        - 1,775,835.65
        - 769.18
        - 93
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
        - 82.88% (663/800)
        - 1,791,802.63
        - 781.98
        - 786
