.. _pyrua-mode:

PyRUA Mode
==========

PyRUA Mode lets the planner use robot tool results to make further calls
within the same Python cell. In the default ``tools`` mode, tool results
return to the planner between model turns.

For the research on composing robot primitives in Python and selecting which
observations to return to the planner, see the
`PyRUA-Lean paper <https://arxiv.org/abs/2610.01939>`_.

Run a Task
----------

- Use Linux with Landlock and seccomp enabled.
- Put the ``nono`` binary from the
  `v0.82.0 release <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_
  on your ``PATH``. On Ubuntu, install the worker's seccomp library with
  ``sudo apt install libseccomp2``.
- Complete steps 1 and 2 of :doc:`../get_started/quickstart` to install
  LIBERO-PRO and download its assets and checkpoints.
- Set up :ref:`Codex <planner-codex>` and check the connection with
  ``rpent-check-llm --planner codex``.

Run LIBERO-PRO Object Swap task 2 with seed 0. The
``--policy-mode code`` option enables PyRUA Mode.

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex \
     --policy-mode code --reasoning-effort low --output-dir ./runs/pyrua

After the run, open ``./runs/pyrua/``. The ``environment_success`` field
in ``transcript_*.json`` reports whether LIBERO marked the task successful.
Use a new ``--output-dir`` each time you rerun either example on this page.
See :ref:`pyrua-run-records` for the code and tool logs, and
:ref:`pyrua-troubleshooting` if the worker fails to start.

Use ``api``, ``claude_code``, ``codex``, ``gemini_cli``, or ``opencode`` in the CLI or
:doc:`Dashboard <dashboard>`. Pass ``--policy-mode code`` when starting the
Dashboard. Code mode rejects ``--planner flash`` and ``--explore`` and
disables task memory and recipe export (``*_recipe.jsonl``). Use
``--policy-mode tools`` for those features. See :doc:`cli` for options.

Run Without an Action Model
---------------------------

Add ``--no-am`` to skip the action model for this run. The planner can use
the robot's native controls. With LIBERO, ``--no-am`` requires
``--libero-type standard``. Using ``pro`` or ``plus`` raises a startup error.

The ``robot-libero`` component from the quickstart includes standard LIBERO
and LIBERO-PRO. Keep that environment active and reuse the Codex
configuration above. See :doc:`../simulators/libero` for setup details.

SAM3 is the only checkpoint this example uses because ``--no-am`` skips
the action model. Set ``SAM3_CHECKPOINT_PATH`` to start SAM3 locally, or
pass ``--sam3-endpoint`` to connect to an existing service.

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

Check ``environment_success`` in ``./runs/pyrua-no-am/transcript_*.json`` for
LIBERO's task result. Open ``./runs/pyrua-no-am/code_policy/calls.jsonl`` to
review motion and gripper calls. Standard LIBERO action replies omit images
in this mode, so the planner calls ``view_env_state`` when it needs a fresh
observation. Those calls appear in the same log.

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

On Franka, Dual Franka, and YAM, use task 0 to verify native motion and
gripper control with ``--no-am``. Task 1 on Franka and Dual Franka rejects
``--no-am`` at startup. The CLI accepts the flag for Dual Franka task 2 and
YAM tasks 1–2. Their robot guides specify VLA for those sorting tasks.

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

Each cell has 120 seconds, including tool calls, and up to 100 robot calls
by default. Change the limits with ``--code-timeout-s`` and
``--code-max-calls``. A call beyond the limit raises a Python error.
The task budget set by ``--max-turns`` counts planner calls to the Python
and operator tools. Robot calls made inside a cell count against that
cell's call limit.
Time spent waiting for an operator's scene reset or verdict is outside
the cell timeout.

Python cells can use the standard library and NumPy and write to ``scratch/``.
nono restricts the worker's access to host files and the network.
Codex shell permissions are configured separately with ``--codex-sandbox``.

Python variables carry over between cells. A timeout or cancellation clears
them. Completed robot actions remain in effect, so check the current robot
state before continuing.

LIBERO-PRO Evaluation
---------------------

PyRUA Mode succeeded in 663 of 800 LIBERO-PRO episodes (82.88%).
The evaluation covered Spatial, Object, Goal, and
Long, with task and swap suites, tasks 0–9, and seeds 1–10 in each suite.
Only the final attempt of each episode counts. The success rate uses all 800
episodes and counts an episode as successful when LIBERO records
``environment_success`` as ``true`` in the transcript. Failed and incomplete
episodes, including timeouts, count as failures. See
:doc:`Performance <../leaderboard/performance>`.

Mean time and mean total tokens per episode use the 786 complete final
records, including 663 successes and 123 failures. The 14 timeouts are
excluded from both means. Elapsed time excludes service startup and includes
run cleanup. Input tokens include cached input. See
:doc:`Time & Token Costs <../leaderboard/time-token-costs>`.

The evaluation used the API planner with DeepSeek V4.1 Flash
(``deepseek-v4.1-flash-1017``), high reasoning effort, the frozen
``RLinf-Pi05-LIBERO-130-fullshot-SFT`` Pi0.5 checkpoint, and no task memory.
Runs allowed up to 100 planner turns.
Each Python cell allowed 120 seconds and 100 robot tool calls.

An exact rerun also requires the original RPent revision, Pi0.5 checkpoint
revision, and episode timeout. Use the per-episode records to verify the
aggregates.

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

Citation
--------

.. code-block:: bibtex

   @misc{si2026fewertokensbetteraction,
     title={{Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14\% Higher Success Rate but 65\% Fewer Tokens}},
     author={Ruiyang Si and Jianxin Bi and Shunyu Yang and Rui Ni and Wenbo Huang and
             Qiang Wang and Shulong Jiang and Yintianrun Zhang and Feixiang Ruan and
             Kewei Zhang and Duomin Wang and Xiuyu Li and Haiwen Feng and Zhen Dong and
             Daquan Zhou},
     year={2026},
     eprint={2610.01939},
     archivePrefix={arXiv},
     primaryClass={cs.CV},
     url={https://arxiv.org/abs/2610.01939}
   }
