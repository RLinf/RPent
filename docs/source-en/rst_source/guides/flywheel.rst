.. _libero-data-flywheel:

Data Flywheel
=============

The RPent data flywheel records trajectories from task planning through action
execution and turns them into VLA training data and tool evaluation bundles.

With the ``api``, ``claude_code``, or ``codex`` planner, ``--record-trajectory``
records vision-language model (VLM) requests and responses, along with tool calls
and their results. Environments that support action recording also capture the
subtask instructions given to the vision-language-action (VLA) model, the actions
the robot executes, and the corresponding observations.

``rpent-flywheel`` supports two export paths: it writes VLA samples from
successful trajectories to a LeRobot dataset for supervised fine-tuning with
RLinf, and exports tool bad cases and regression samples through
``rpent-flywheel tool-cases`` for evaluation with ``rpent-tool-eval``.

Installation
------------

The example below uses LIBERO-PRO. Follow :doc:`../get_started/installation`
for environment setup and :doc:`../get_started/quickstart` for simulator
assets; configure API credentials in :doc:`configure_planner`. ``robot-libero``
requires ``tool-flywheel``, so the LIBERO environment installed from the
installation page already carries the exporter.

To export existing trajectories without installing a simulator, create a
standalone exporter environment with
``./rpent-install.sh install tool-flywheel --venv .venv-flywheel``.

Record a Trajectory
-------------------

Recording is off by default. Recording with ``--planner claude_code`` requires
``claude-agent-sdk 0.2.154+`` and ``Claude Code 2.1.274+``.
LIBERO, RoboCasa365, RoboTwin, and RoboDojo record executed actions and observations
only in evaluation mode.

Enable recording and choose a run directory:

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

- ``--record-trajectory``: Enable trajectory recording as described above.
- ``--output-dir /path/to/run``: Set the output root directory for this run.
  Replace ``/path/to/run`` with your desired save path.

The evaluation example saves its trajectory under
``/path/to/run/trajectories/<task_id>/`` and attachments in the ``artifacts/``
subdirectory.

Trajectory Data Format
----------------------

The directory tree shows how a trajectory is stored, and the tables describe
the data format of each file.

.. code-block:: text

   /path/to/run/trajectories/<task_id>/
   ├── task.json
   ├── planners.jsonl
   ├── predictions.jsonl
   ├── actions.jsonl
   └── artifacts/

.. list-table:: ``task.json`` records the instruction, configuration, and outcome of one task run
   :header-rows: 1

   * - Field
     - Meaning
   * - ``task.task_id``
     - Unique ID for this run, used as the trajectory directory name ``<task_id>``.
   * - ``task.instruction``
     - Task instruction for this run.
   * - ``task.config``
     - Run configuration. The settings are stored in ``task.config.data``.
   * - ``task.result``
     - Run outcome. ``task.result.data.environment_success`` indicates whether the task succeeded.

.. list-table:: ``planners.jsonl`` (one model call per line)
   :header-rows: 1

   * - Field
     - Meaning
   * - ``planner_id``
     - Unique ID of this model call within the trajectory.
   * - ``backend``
     - Planner backend that made the call (``api``, ``claude_code``, or ``codex``).
   * - ``status``
     - State of this model call (``open``, ``completed``, ``failed``, or ``cancelled``).
   * - ``request``
     - The request sent to the model, with conversation context and available
       tools in the backend's format.
   * - ``response``
     - Model output, which can include text or requests to call tools.

.. list-table:: ``predictions.jsonl`` (one VLA prediction per line)
   :header-rows: 1

   * - Field
     - Meaning
   * - ``prediction_id``
     - Unique ID of this prediction within the trajectory.
   * - ``instruction``
     - Instruction the VLA used for this prediction.
   * - ``action_ids``
     - The ``action_id`` values in ``actions.jsonl`` for actions executed from
       this prediction, in execution order.

.. list-table:: ``actions.jsonl`` (one executed environment action per line)
   :header-rows: 1

   * - Field
     - Meaning
   * - ``action_id``
     - Unique ID of this action within the trajectory.
   * - ``source``
     - ``vla`` for a policy prediction, ``tool_computed`` for an action the tool
       computes and executes, or ``direct`` for a control value submitted through
       the direct action tool.
   * - ``action.format``
     - Action format used by the robot.
   * - ``action.data``
     - Control command the environment executed at this step.
   * - ``before_observation``
     - Environment observation before this action.

Export Training Data
--------------------

Export recorded trajectories from one robot to a new output directory:

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

``--vla`` exports only VLA training data. This is also the default when the
flag is omitted.

By default, the exporter compresses and saves one image at a time
(``--image-writer-threads 0``). To write images in parallel, specify a thread
count in the command above, for example ``--image-writer-threads 4``.

``--input-root`` accepts a trajectory directory containing ``task.json`` or a
parent directory containing multiple runs. Export each robot separately;
``--output-dir`` must not exist.

If several runs are saved in separate directories like these, you can export
them together:

.. code-block:: text

   /path/to/
   ├── run_001/trajectories/<task_id_1>/
   └── run_002/trajectories/<task_id_2>/

Set ``--input-root`` to their parent directory and use ``--pattern`` to select
run directories whose names start with ``run_``:

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to \
     --pattern 'run_*' \
     --output-dir /path/to/lerobot/combined

The command searches these run directories and their subdirectories for
trajectories, applies the selection rules below, and writes the results to
``/path/to/lerobot/combined/train/``. Keep the quotes around ``run_*``.

The exporter selects and organizes training data using the following rules:

- Success criterion: ``environment_success`` in the task result must explicitly
  be ``true``. Failed tasks, missing results, and tasks whose success cannot be
  confirmed are excluded.
- Action source: Only executed actions uniquely linked to a valid VLA prediction
  record are retained. The prediction must contain a non-empty instruction and
  belong to the same tool call as the action. The exporter skips non-VLA actions
  (such as actions the tool computes itself) and predicted actions that were
  never executed.
- Data organization: Each continuous segment is saved as a separate LeRobot
  episode. Each executed action corresponds to one frame containing the
  observation before execution, the action, and the corresponding VLA instruction.

The dataset is written to the ``train/`` subdirectory of ``--output-dir`` without
an automatic validation split. ``report.json`` in the output directory lists
export counts and exclusions. If no actions qualify, only the report is
written. Original recordings are left unchanged.

Train with RLinf
----------------

For the LIBERO example, use the exported LeRobot dataset for Pi0.5 supervised
fine-tuning in a separate RLinf environment. RPent handles collection and
export; RLinf handles model training, logging, and checkpoint saving.

For environment setup and training configuration, see the
`RLinf OpenPI SFT guide <https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/sft_openpi.html>`_.
Set ``data.train_data_paths`` to the exported ``train/`` directory containing
``meta/info.json``.

Use an RLinf environment with LIBERO LeRobot data-loading support. Prepare a
Pi0.5 LIBERO SFT configuration at
``/path/to/sft-config/libero_pi05_sft.yaml``, then run:

.. code-block:: bash

   cd /path/to/RLinf
   unset PYTHONPATH
   export PYTHONPATH="$PWD"
   export EMBODIED_PATH="$PWD/examples/sft"

   .venv/bin/python examples/sft/train_vla_sft.py \
     --config-path /path/to/sft-config \
     --config-name libero_pi05_sft \
     data.train_data_paths=/path/to/lerobot/goal-task-00/train \
     actor.model.model_path=/path/to/pi05-checkpoint \
     runner.logger.log_path=/path/to/new-training-output

Match the configuration's resource placement and batch size to your available
GPUs, and use the checkpoint and normalization settings for the selected model
and dataset.

SFT Experiment Results
----------------------

LIBERO-PRO VLA Fine-Tuning Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Successful trajectories collected with RPent were used to fine-tune
``RLinf-Pi05-LIBERO-130-fullshot-SFT``. The resulting VLA model was evaluated
against the original model within RPent.

Evaluation covered tasks 0–9 and seeds 25–34 in ``libero_goal_swap``, for 100 runs
per model. Both groups used the same DeepSeek-V4.1-Flash-1017 planner with reasoning
effort set to ``none`` and loaded task memory from ``libero/GPT_5.5_xhigh`` in the
``RLinf/RPent-memory`` dataset on Hugging Face.

Success rates:

.. list-table::
   :header-rows: 1

   * - Model
     - Successes / runs
     - Success rate
   * - Original model
     - 70/100
     - 70%
   * - SFT model (step 300)
     - 73/100
     - 73%

In this evaluation, the SFT model succeeded in three more runs, increasing the
success rate by three percentage points.

RoboTwin VLA Fine-Tuning Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Successful trajectories collected with RPent were used to fine-tune
``LingBot-VLA-RoboTwin-EEF-ckpt1500``. The resulting VLA model was evaluated
against the original model within RPent.

Evaluation covered the same 10 tasks used for training in RoboTwin's
``demo_randomized`` configuration, with five fixed test scenes per task and
50 runs per model. Both groups used the same DeepSeek-V4.1-Flash-1017 planner
with reasoning effort set to ``none`` and loaded the task memory generated by GPT-5.5
(``xhigh``) from ``robotwin/`` in the ``RLinf/RPent-memory`` dataset on Hugging Face.

Success rates:

.. list-table::
   :header-rows: 1

   * - Model
     - Successes / runs
     - Success rate
   * - Original model
     - 24/50
     - 48%
   * - SFT model (step 500)
     - 36/50
     - 72%

In this evaluation, the SFT model succeeded in 12 more runs, increasing the
task success rate from 48% to 72%, a gain of 24 percentage points.

Evaluate Tool Cases
-------------------

To evaluate tool cases from recorded trajectories, export a case bundle with
``rpent-flywheel tool-cases`` and evaluate it in the simulator with
``rpent-tool-eval``. This workflow supports ``move_to`` on LIBERO,
RoboCasa365, RoboTwin, and RoboDojo.

``rpent-flywheel tool-cases`` uses core RPent dependencies and does not require
``lerobot``. ``rpent-tool-eval`` runs inside the target robot's installed
simulator environment.

Export ``move_to`` bad cases (and optionally sample successful calls) from one
or more run directories:

.. code-block:: bash

   rpent-flywheel tool-cases move_to \
     --input-root /path/to/run \
     --robot libero \
     --good-sample 20 \
     --output /path/to/libero_move_to_cases.json

- ``--input-root``: Trajectory directory or parent directory (repeatable; filter
  child directories with ``--pattern``).
- ``--robot``: Keep trajectories from one robot (required when multiple robots
  exist under the input roots).
- ``--good-sample``: Number of successful ``move_to`` calls to sample alongside
  failed calls, default ``0`` (pass ``--seed`` to sample the same subset across
  repeated exports).
- ``--output``: Destination path for the exported case bundle.

The exporter selects failed ``move_to`` calls (``not_reached``, ``plan_failed``,
``degenerate_orientation``, or tool errors) and skips cancelled calls and calls
that stopped when the episode ended. So that evaluation can restore the robot's
state before the call, each case stores the scene arguments (such as task name
and seed) and the actions executed between the most recent environment reset and
that call.

Evaluate the exported bundle in the simulator:

.. code-block:: bash

   rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
     --output /path/to/libero_move_to_report.json

``rpent-tool-eval`` reads the tool name and robot from the bundle, starts a
local simulator per episode, replays each case's prefix actions to restore
state, and runs ``move_to``. When finished, it prints a JSON summary to the
terminal with success rate, failure breakdown, position and orientation errors,
and prefix replay drift. Passing ``--output`` also saves the full per-case
report to that file.

.. dropdown:: Extra Runtime Flags and External Environment Limits

   Alongside evaluator flags (such as ``--no-progress`` to disable the progress
   bar), ``rpent-tool-eval`` accepts the target robot's environment flags (such
   as ``--env-cuda-device`` to pick the simulator GPU or
   ``--robotwin-assets-path`` for RoboTwin):

   .. code-block:: bash

      rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
        --env-cuda-device 0 \
        --no-progress \
        --output /path/to/libero_move_to_report.json

   ``rpent-tool-eval`` starts and stops local simulator environments as needed.
   Multi-episode bundles restart the environment between episodes, and
   RoboCasa365 restarts it before each case for determinism, so neither mode
   supports reusing an external ``--env-endpoint``.
