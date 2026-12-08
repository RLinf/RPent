.. _libero-data-flywheel:

Data Flywheel
=============

The RPent data flywheel records trajectories from task planning through action
execution and turns them into VLA/VLM training data and tool cases.

With the ``api``, ``claude_code``, or ``codex`` planner, ``--record-trajectory``
records vision-language model (VLM) requests and responses, along with tool calls
and their results. Environments that support action recording also capture the
subtask instructions given to the vision-language-action (VLA) model, the actions
the robot executes, and the corresponding observations.

``rpent-flywheel`` supports two training-data modes (``--vla`` and ``--vlm``)
and the ``tool-cases`` subcommand:

- ``--vla`` (default): Exports executed VLA action segments from confirmed
  successful trajectories to a LeRobot dataset for supervised fine-tuning (SFT)
  with RLinf.
- ``--vlm``: Exports recorded ``api`` planner (Pydantic AI) turns to
  ``samples.jsonl`` and a deduplicated ``images/`` directory for VLM
  training. This mode does not yet support ``claude_code`` or ``codex``.
- ``rpent-flywheel tool-cases`` subcommand: Exports tool bad cases and
  successful samples for replay evaluation with ``rpent-tool-eval`` (see
  :ref:`flywheel-tool-cases`).

In controlled evaluations, fine-tuning on exported trajectories improved task
success (see :ref:`flywheel-sft-results` for full setups and results):

- **VLA SFT** (fixed DeepSeek-V4.1-Flash-1017 planner): Pi0.5 rose from 70% to
  73% on LIBERO-PRO, and LingBot-VLA rose from 48% to 72% on RoboTwin.
- **VLM SFT** (original LingBot-VLA fixed): Qwen3.8-27B rose from 16% to 30% on
  RoboTwin.

.. _flywheel-installation:

Installation
------------

Environment requirements by export type:

- ``--vla``: Requires LeRobot and an environment that includes
  ``tool-flywheel`` (such as ``robot-libero`` or the standalone environment
  below).
- ``--vlm`` and ``rpent-flywheel tool-cases``: Use only core RPent
  dependencies and run directly in any RPent environment installed from source.

The walkthrough below uses LIBERO-PRO for recording and export. Installing
``robot-libero`` from :doc:`../get_started/installation` covers recording and
all export commands; follow :doc:`../get_started/quickstart` for simulator
assets and :doc:`configure_planner` for API credentials.

To export existing trajectories without installing a simulator, create a
standalone ``tool-flywheel`` environment:

.. code-block:: bash

   ./rpent-install.sh install tool-flywheel --venv .venv-flywheel
   source .venv-flywheel/bin/activate

Record a Trajectory
-------------------

Trajectory recording is off by default; pass ``--record-trajectory`` to enable
it. Export-specific requirements:

- **VLA training data**: LIBERO, RoboCasa365, RoboTwin, and RoboDojo record
  executed actions and observations only in evaluation mode (the default,
  without ``--explore``).
- **VLM training data**: Record with ``--planner api``.
- **Tool cases**: Record in evaluation mode so executed actions are captured for
  prefix replay.

Enable recording and choose a run directory:

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

- ``--record-trajectory``: Enable trajectory recording as described above.
- ``--output-dir /path/to/run``: Set the output root directory for this run.
  Replace ``/path/to/run`` with your desired save path.

The evaluation example saves its trajectory under
``/path/to/run/trajectories/<task_id>/`` and attachments in the ``artifacts/``
subdirectory. See :ref:`trajectory-data-format` for the file layout and fields.

.. note::

   Recording with ``--planner claude_code`` requires
   ``claude-agent-sdk 0.2.154+`` and ``Claude Code 2.1.274+``.

Export Training Data
--------------------

For training data, ``rpent-flywheel`` runs in either ``--vla`` or ``--vlm``
mode. Both modes share these input and output rules:

- ``--input-root`` accepts a single trajectory directory containing
  ``task.json``, a single run directory (such as ``/path/to/run``), or a parent
  directory containing multiple runs. When runs live in separate subdirectories,
  pass their parent directory and filter with ``--pattern`` (quote shell
  wildcards, for example ``--pattern 'run_*'``):

  .. code-block:: text

     /path/to/
     ├── run_001/trajectories/<task_id_1>/
     └── run_002/trajectories/<task_id_2>/

- ``--output-dir`` must not exist. Original recordings remain unchanged.
- Neither mode creates an automatic validation split. Both write
  ``report.json`` in ``--output-dir`` with export counts and exclusions.

Export VLA Training Data
~~~~~~~~~~~~~~~~~~~~~~~~

Export recorded trajectories from one robot:

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

Export each robot separately. By default, images are compressed and written one
at a time (``--image-writer-threads 0``); pass a thread count such as
``--image-writer-threads 4`` to write images in parallel.

To aggregate run directories whose names start with ``run_``:

.. code-block:: bash

   rpent-flywheel \
     --vla \
     --input-root /path/to \
     --pattern 'run_*' \
     --output-dir /path/to/lerobot/combined

This searches matching run directories and their subdirectories and writes the
dataset to ``/path/to/lerobot/combined/train/``.

VLA export rules:

- Success criterion: ``environment_success`` in the task result must explicitly
  be ``true``. Failed tasks, missing results, and tasks whose success cannot be
  confirmed are excluded.
- Action source: Only executed actions uniquely linked to a valid VLA prediction
  record are retained. The prediction must contain a non-empty instruction and
  belong to the same tool call as the action. Non-VLA actions (such as actions
  computed by tools) and predicted actions that were never executed are skipped.
- Data organization: Each continuous segment is saved as a separate LeRobot
  episode. Each executed action corresponds to one frame containing the
  observation before execution, the action, and the corresponding VLA instruction.

The dataset is written under ``<output_dir>/train/``. If no actions qualify,
only ``report.json`` is written.

Export VLM Training Data
~~~~~~~~~~~~~~~~~~~~~~~~

Export recorded trajectories to ``samples.jsonl`` and deduplicated images:

.. code-block:: bash

   rpent-flywheel \
     --vlm \
     --input-root /path/to/run \
     --output-dir /path/to/vlm/goal-task-00

VLM export rules:

- Trajectory selection: By default, ``environment_success`` in the task result
  must explicitly be ``true``. Pass ``--include-unsuccessful`` to include failed
  runs or runs without an environment success verdict.
- Turn validity: Only completed ``api`` turns are exported. Each turn must have
  complete request and response payloads, a normal finish reason (not truncated,
  content-filtered, or errored), valid JSON-object tool arguments, and at least
  one visible text reply or tool call.
- Sample layout and thinking removal: Each row pairs the recorded conversation
  history and tool definitions sent to the model with one assistant response to
  supervise. Internal thinking content is removed from both earlier assistant
  messages and the target response, leaving only visible text and tool calls.
- Image deduplication: Each distinct referenced image is copied once into
  ``images/`` (named by content hash) and referenced by its relative path in
  ``samples.jsonl`` so the output directory is self-contained. Turns with
  missing image files are excluded.

Output layout:

.. code-block:: text

   /path/to/vlm/goal-task-00/
   ├── samples.jsonl
   ├── images/
   └── report.json

``--vlm`` can combine trajectories across multiple robots in one export, and it
still creates an empty ``samples.jsonl`` and ``images/`` directory when zero
turns qualify.

.. dropdown:: ``samples.jsonl`` main fields

   .. list-table::
      :header-rows: 1

      * - Field
        - Meaning
      * - ``episode_id``
        - Task ID (``task.task_id``) of the trajectory this turn comes from.
      * - ``turn_id``
        - Planner turn ID (``planner_id``) within the trajectory.
      * - ``messages``
        - Conversation history sent to the model for this turn, containing
          ``system``, ``user``, ``assistant``, and ``tool`` messages with text,
          image references under ``images/``, and prior tool calls.
      * - ``tools``
        - Tool definitions exposed to the model on this turn.
      * - ``target``
        - The single ``assistant`` response to supervise, containing visible text
          or tool calls.
      * - ``metadata``
        - Source metadata for the turn, containing ``backend`` (``api``) and
          ``model``.

   Example record (stored on a single line in ``samples.jsonl``):

   .. code-block:: json

      {
        "episode_id": "3f8c2a1b4e5d4a6b9c0d1e2f3a4b5c6d",
        "turn_id": "P1",
        "messages": [
          {"role": "system", "content": [{"type": "text", "text": "You control a robot arm."}], "tool_calls": [], "tool_call_id": null},
          {
            "role": "user",
            "content": [
              {"type": "text", "text": "Put the bowl on the plate."},
              {"type": "image", "path": "images/<sha256>.png", "media_type": "image/png"}
            ],
            "tool_calls": [],
            "tool_call_id": null
          }
        ],
        "tools": [
          {
            "name": "pi0_pick",
            "description": "Execute a VLA subtask instruction.",
            "input_schema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
          }
        ],
        "target": {
          "role": "assistant",
          "content": [{"type": "text", "text": "Picking up the bowl."}],
          "tool_calls": [{"id": "call_1", "name": "pi0_pick", "arguments": {"prompt": "pick up the bowl"}}],
          "tool_call_id": null
        },
        "metadata": {"backend": "api", "model": {"provider": "anthropic", "name": "claude-opus-4-8"}}
      }

.. dropdown:: ``report.json`` summary fields and exclusion reasons (``--vlm``)

   .. list-table::
      :header-rows: 1

      * - Field
        - Meaning
      * - ``include_unsuccessful``
        - Whether ``--include-unsuccessful`` was enabled for this export.
      * - ``episode_count``
        - Total trajectories read under ``--input-root``.
      * - ``selected_episode_count``
        - Trajectories passing the success filter (all trajectories when
          ``--include-unsuccessful`` is passed).
      * - ``exported_episode_count``
        - Trajectories that yielded at least one exported sample.
      * - ``turn_count``
        - Total planner turns read across all trajectories.
      * - ``sample_count``
        - Supervised samples written to ``samples.jsonl``.
      * - ``image_count``
        - Unique deduplicated image files copied to ``images/``.
      * - ``skipped_backend_counts``
        - Counts of skipped turns in selected trajectories, grouped by non-``api``
          backend name.
      * - ``excluded_episode_counts``
        - Counts of unselected trajectories (keyed by
          ``no_confirmed_environment_success``).
      * - ``excluded_turn_counts``
        - Counts of excluded turns grouped by the six ``reason`` values below.
      * - ``excluded``
        - Per-turn exclusion records with ``episode_id``, ``turn_id``, ``reason``,
          and optional diagnostic fields (``backend``, ``detail``, or ``paths``).

   Exclusion ``reason`` values:

   .. list-table::
      :header-rows: 1

      * - Reason
        - Meaning
      * - ``no_confirmed_environment_success``
        - Trajectory lacks confirmed ``environment_success: true``. Without
          ``--include-unsuccessful``, every turn from an unselected trajectory
          is recorded under this reason.
      * - ``unsupported_backend``
        - Turn was recorded by a non-``api`` planner backend.
      * - ``incomplete_response``
        - Turn did not finish cleanly (not ``completed``, missing or incomplete
          request/response, abnormal finish reason, or no visible text or tool
          calls).
      * - ``invalid_tool_arguments``
        - A tool call contains arguments that are not a valid JSON object.
      * - ``missing_images``
        - One or more referenced image artifact files are missing.
      * - ``invalid_turn``
        - Turn structure or content format is unsupported or malformed.

Use ``samples.jsonl`` and ``images/`` directly with RLinf's VLM SFT pipeline.

.. _train-with-rlinf:

Train a VLA with RLinf
----------------------

For the LIBERO example, use the LeRobot dataset exported by ``--vla`` for Pi0.5
supervised fine-tuning in a separate RLinf environment. RPent handles collection
and export; RLinf handles model training, logging, and checkpoint saving.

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

.. _flywheel-sft-results:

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

RoboTwin VLA Fine-Tuning Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Successful trajectories collected with RPent were used to fine-tune
``LingBot-VLA-RoboTwin-EEF-ckpt1500``. The resulting VLA model was evaluated
against the original model within RPent.

Evaluation covered the same 10 tasks used for training in RoboTwin's
``demo_randomized`` configuration, with five seeds per task (one fixed scene per
seed) and 50 runs per model. Both groups used the same DeepSeek-V4.1-Flash-1017
planner with reasoning effort set to ``none`` and loaded the task memory
generated by GPT-5.5 (``xhigh``) from ``robotwin/`` in the ``RLinf/RPent-memory``
dataset on Hugging Face.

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

RoboTwin VLM Fine-Tuning Results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Successful trajectories collected with RPent and exported with
``rpent-flywheel --vlm`` were used to fine-tune ``Qwen3.8-27B``. The resulting
VLM planner was evaluated against the original model within RPent.

Evaluation covered the same 10 tasks used for training in RoboTwin's
``demo_randomized`` configuration, with five seeds per task (one fixed scene per
seed) and 50 runs per model; 10 of the 50 task-seed pairs overlap with the
training trajectories and 40 do not. Both groups used
``LingBot-VLA-RoboTwin-EEF-ckpt1500`` as the VLA model, set planner reasoning
effort to ``medium``, and loaded task memory from ``robotwin/`` in the
``RLinf/RPent-memory`` dataset on Hugging Face.

Success rates:

.. list-table::
   :header-rows: 1

   * - Evaluation slice
     - Original model
     - SFT model (step 48)
   * - All 50 task-seeds
     - 8/50 (16%)
     - 15/50 (30%)
   * - Overlapping with training (10)
     - 5/10 (50%)
     - 8/10 (80%)
   * - Non-overlapping (40)
     - 3/40 (7.5%)
     - 7/40 (17.5%)

.. _flywheel-tool-cases:

Export and Evaluate Tool Cases
------------------------------

Reproduce and evaluate failed ``move_to`` calls from ``--record-trajectory``
recordings on LIBERO, RoboCasa365, RoboTwin, and RoboDojo directly in the
simulator without re-running a planner or VLA.

See :ref:`flywheel-installation` for ``tool-cases`` export requirements, and
prepare the target simulator environment and assets from
:doc:`../simulators/index` before running ``rpent-tool-eval``.

Export ``move_to`` bad cases and optional successful samples from one or more
run directories:

.. code-block:: bash

   rpent-flywheel tool-cases move_to \
     --input-root /path/to/run \
     --robot libero \
     --good-sample 20 \
     --output /path/to/libero_move_to_cases.json

- ``--input-root``: Trajectory directory or parent directory. Repeat to scan
  multiple roots, and add ``--pattern`` to filter subdirectories.
- ``--robot``: Robot to include (required when multiple robots appear under
  ``--input-root``).
- ``--good-sample``: Number of successful ``move_to`` calls to sample
  (default: ``0``). Pass ``--seed`` for reproducible sampling.
- ``--output``: Destination path for the exported case bundle.

Evaluate the exported case bundle in the simulator:

.. code-block:: bash

   rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
     --output /path/to/libero_move_to_report.json

``rpent-tool-eval`` reads the tool name and robot from the bundle and starts
and stops local simulators automatically. Before running ``move_to``, it
replays the case's *prefix actions*—the executed actions recorded between the
most recent environment reset and that call—to restore the robot state.

``rpent-tool-eval`` prints a JSON summary to the terminal and writes the full
per-case report when ``--output`` is set. The summary reports tool-level
arrival success rate, failure breakdown, position and orientation errors, and
prefix replay drift. Illustrative summary output:

.. code-block:: json

   {
     "tool": "move_to",
     "robot": "libero",
     "total": 25,
     "succeeded": 21,
     "failed": 4,
     "success_rate": 0.84,
     "failure_breakdown": {
       "not_reached": 4
     },
     "metrics_summary": {
       "position_error_m": {
         "count": 25,
         "mean": 0.0112,
         "median": 0.0085,
         "p95": 0.0314,
         "max": 0.0421
       },
       "replay_before_error_m": {
         "count": 25,
         "mean": 0.0004,
         "median": 0.0002,
         "p95": 0.0011,
         "max": 0.0018
       }
     },
     "by_tag": {
       "bucket": {
         "bad_case": {"total": 5, "succeeded": 1, "success_rate": 0.2},
         "regression_pass": {"total": 20, "succeeded": 20, "success_rate": 1.0}
       }
     }
   }

- ``succeeded`` and ``success_rate``: Tool-level arrival counts and rate
  judged against the robot's ``move_to`` position and orientation tolerances
  (distinct from end-to-end task completion). After updating ``move_to``,
  previously exported ``bad_case`` entries can pass during replay evaluation
  (for example, ``"succeeded": 1`` under ``bad_case`` above).
- ``replay_before_error_m``: Prefix replay drift in meters before ``move_to``
  starts (expected near 0).
- ``regression_pass``: Results on the successful calls sampled with
  ``--good-sample`` for regression checks, reported alongside ``bad_case``.

.. dropdown:: Case Selection and Bundle Contents

   ``rpent-flywheel tool-cases move_to`` exports a call as a bad case
   (``bad_case``) when it does not reach the target within tolerance
   (``not_reached``), fails motion planning (``plan_failed``), encounters a
   singular end-effector orientation during yaw control
   (``degenerate_orientation``), or raises a tool error.

   The exporter skips cancelled calls, calls cut short when the trajectory
   ends, and calls from older trajectories whose ``move_to`` results lack
   ``move_status``.

   Each exported case stores the scene arguments (such as task name and seed)
   and prefix actions needed to restore the robot state before ``move_to``.

.. dropdown:: Runtime Flags and External Simulators

   Pass evaluator flags and the target robot's environment flags directly to
   ``rpent-tool-eval``—for example, ``--no-progress`` to disable the progress
   bar or ``--env-cuda-device`` to pick the simulator GPU:

   .. code-block:: bash

      rpent-tool-eval --cases /path/to/libero_move_to_cases.json \
        --env-cuda-device 0 \
        --no-progress \
        --output /path/to/libero_move_to_report.json

   Pass ``--env-endpoint`` to reuse an external simulator service only when all
   cases come from the same trajectory and the robot is not RoboCasa365. For
   multi-trajectory bundles and RoboCasa365 (which requires restarting the
   simulator before each case for determinism), ``rpent-tool-eval`` starts and
   stops local simulator environments automatically.

.. _trajectory-data-format:

Trajectory Data Format
----------------------

Each recorded trajectory uses this directory layout:

.. code-block:: text

   /path/to/run/trajectories/<task_id>/
   ├── task.json
   ├── planners.jsonl
   ├── predictions.jsonl
   ├── actions.jsonl
   └── artifacts/

.. dropdown:: ``task.json``: instruction, configuration, and outcome of one task run

   .. list-table::
      :header-rows: 1

      * - Field
        - Meaning
      * - ``task.task_id``
        - Unique ID for this run, used as the trajectory directory name ``<task_id>``.
      * - ``task.instruction``
        - Task instruction for this run.
      * - ``task.config``
        - Run configuration stored in ``task.config.data``, including CLI and run
          settings, the system prompt, and registered tool definitions.
      * - ``task.result``
        - Run outcome. ``task.result.data.environment_success`` indicates whether the task succeeded.

.. dropdown:: ``planners.jsonl``: one model call per line

   .. list-table::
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

.. dropdown:: ``predictions.jsonl``: one VLA prediction per line

   .. list-table::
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

.. dropdown:: ``actions.jsonl``: one executed environment action per line

   .. list-table::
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
