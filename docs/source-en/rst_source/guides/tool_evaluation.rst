Tool Evaluation
===============

Export recorded tool calls as test cases to evaluate a tool without rerunning
the planner. After changing the tool, use the same cases to check which
failures you fixed and whether previously successful calls still pass.

Supported Tools
---------------

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - Tool
     - What the evaluation checks
     - Supported environments
   * - ``move_to``
     - Whether the tool reports that the end effector reached the target
     - LIBERO, RoboCasa365, RoboTwin, RoboDojo

You can run ``rpent tool-eval --help`` to list supported tools and
``rpent tool-cases move_to --help`` to see export options, even if you
installed only the core wheel.

Before exporting or replaying cases, follow :doc:`../get_started/installation`
to set up a robot environment from an RPent source checkout. To add support
for another robot, see :ref:`add-robot-tool-evaluation`.

For the LIBERO examples below, activate the default environment with
``source .rpent/venvs/robot-libero/bin/activate`` or pass ``--venv <dir>``
immediately after ``rpent tool-cases`` or ``rpent tool-eval``.

Export Cases
------------

This example evaluates ``move_to`` on LIBERO. To :doc:`record a trajectory
<flywheel>`, run a task in evaluation mode with
``--record-trajectory --output-dir outputs/``. Make sure the recording
includes ``move_to`` calls.

Use ``rpent tool-cases`` to export failed calls from the LIBERO recordings
under ``outputs/`` to ``cases.json``. Export runs offline. This command also
samples one successful call for regression testing if available.

.. code-block:: bash

   rpent tool-cases move_to --robot libero --input outputs/ \
       --good-sample 1 --output cases.json

Run the Evaluation
------------------

Set up the simulator and assets as described in the
:doc:`LIBERO guide <../simulators/libero>`. Run ``rpent tool-eval`` to evaluate
``move_to`` against the cases in ``cases.json`` and save the results to
``report.json``.

.. code-block:: bash

   rpent tool-eval move_to --cases cases.json --output report.json

For each case, RPent resets the environment and replays actions in execution
order to restore the state just before the original call. It then builds
the robot's toolkit and runs the registered ``move_to`` with the recorded
arguments.

Replay starts after the last completed reset or at the beginning of the
trajectory. It stops just before the original call's first action. If the
call produced no actions, RPent uses tool call timestamps to determine
where to stop. The exporter skips the case if it cannot determine which
actions to replay.

Read the Report
---------------

``report.json`` records the result of each case. A ``move_to`` case passes
only if the call completes without error and reports both ``reached=True``
and a motion status of ``reached``. The environment determines overall task
success separately.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Field
     - Meaning
   * - ``tool_name``, ``metadata.robot``
     - The tool and robot evaluated.
   * - ``total``, ``succeeded``, ``failed``
     - Total, passing, and failing case counts.
   * - ``success_rate``
     - Fraction of cases that passed.
   * - ``failure_breakdown``
     - Number of failed cases by reason.
   * - ``by_tag.bucket``
     - Total cases, passing cases, and pass rate for each group.
       ``bad_case`` includes calls that originally failed.
       ``regression_pass`` is a sample of calls that originally succeeded.
   * - ``metrics_summary``
     - Count, mean, median, 95th percentile, and maximum for each numeric
       metric.
   * - ``cases[].success``
     - Whether the case passed.
   * - ``cases[].failure_reason``
     - Why the case failed, or ``null`` if it passed.
   * - ``cases[].metrics``
     - Tool-specific measurements for the case.

If the recorded ``action_contract`` differs from the current tool's contract,
RPent reports ``action_contract_mismatch`` and skips the target call.
For ``exception:ToolValidationError``, check ``cases[].details.errors``
for each invalid argument's path (``loc``) and error message (``msg``).

If a failed ``move_to`` case includes position data, check
``replay_before_error_m`` in ``cases[].metrics`` first. It measures how far
the end effector was from its recorded position just before the call.
Then check ``position_error_m`` for the final distance to the target.
Both distances are in meters.

If a service error such as a failed environment reset stops the evaluation,
the command exits with code ``1``. With ``--output report.json``, RPent leaves
any existing ``report.json`` untouched and writes ``report.partial.json`` only
if at least one case finished.

In the partial report, ``planned_total`` counts all planned cases and
``report.total`` counts completed cases. The statistics under ``report`` cover
only completed cases. Check ``aborted_case_id`` and ``error`` to see where
the run stopped and why.

Case Selection
--------------

Each file contains cases for one robot. If the input directory contains
recordings from several robots, use ``--robot`` to export each separately.
The exporter skips trajectories recorded with ``--explore`` on any robot
or with ``--random`` on RoboDojo.

- By default, the ``move_to`` exporter keeps only failures classified as
  ``not_reached``, ``plan_failed``, ``degenerate_orientation``, or ``call_failed``.
- ``--good-sample`` sets the number of successful calls to sample and defaults
  to ``0``. Use the same ``--seed`` (default ``0``) with the same recordings
  to reproduce the sample.
- The exporter skips cancelled, unexecuted, and unfinished calls, as well as
  calls with the motion status ``episode_ended``.
- If RPent cannot confirm whether the environment executed an action,
  the exporter skips subsequent calls until the next reset completes.
  The call that issued the action remains eligible if RPent can restore
  its starting state. In ``cases.json``,
  ``summary.ignored_breakdown.unconfirmed_execution`` counts the skipped calls.
- In LIBERO, RoboTwin, and RoboDojo, replay stops when an action ends the
  episode. The exporter skips subsequent calls until the next completed
  reset. RoboCasa365 allows actions after task success, so subsequent calls
  remain eligible.
