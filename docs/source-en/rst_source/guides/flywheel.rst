.. _libero-data-flywheel:

Data Flywheel
=============

The RPent data flywheel records trajectories from task planning through action
execution and turns successful trajectories into training data.

With the ``api``, ``claude_code``, or ``codex`` planner, ``--record-trajectory``
records vision-language model (VLM) requests and responses, along with tool calls
and their results. Environments that support action recording also capture the
subtask instructions given to the vision-language-action (VLA) model, the actions
the robot executes, and the corresponding observations.

``rpent flywheel`` exports VLA or VLM training data:

- ``--vla`` (default): Exports executed VLA action segments from confirmed
  successful trajectories to a LeRobot dataset for supervised fine-tuning (SFT)
  with RLinf.
- ``--vlm``: Exports recorded turns to ``samples.jsonl`` and saves deduplicated
  images in ``images/`` for VLM training. It supports ``api`` (Pydantic AI) and
  accepts ``codex`` trajectories only if recorded in :doc:`code_as_policy` mode
  with the default context strategy (``--policy-mode code --context-strategy
  default``; ``reconstructed_history`` is not supported for ``codex``).
  ``claude_code`` is not supported.

In controlled evaluations, fine-tuning on exported trajectories improved task
success (see :ref:`flywheel-sft-results` for full setups and results):

- **VLA SFT** (fixed DeepSeek-V4.1-Flash-1017 planner): Pi0.5 rose from 70% to
  73% on LIBERO-PRO, and LingBot-VLA rose from 48% to 72% on RoboTwin.
- **VLM SFT** (original LingBot-VLA fixed): Qwen3.8-27B rose from 16% to 30% on
  RoboTwin.

Installation
------------

Environment requirements by export mode:

- ``--vla``: Requires LeRobot and an environment with the flywheel tool
  installed (such as one created with ``--robot libero`` or with
  ``--tool flywheel`` below).
- ``--vlm``: Uses only core RPent dependencies and runs directly in any
  RPent environment installed from source.

The walkthrough below uses LIBERO-PRO for recording and export. Installing
with ``--robot libero`` from :doc:`../get_started/installation` covers recording
and both export modes; follow :doc:`../get_started/quickstart` for simulator
assets and :doc:`configure_planner` for planner installation and authentication.

To export existing trajectories without installing a simulator, make sure the
``rpent`` launcher is installed (``uv tool install ./cli``; see
:doc:`../get_started/installation`), then create a standalone export
environment with ``--tool flywheel``:

.. code-block:: bash

   rpent install --tool flywheel --venv .venv-flywheel
   source .venv-flywheel/bin/activate

Record a Trajectory
-------------------

Trajectory recording is off by default; pass ``--record-trajectory`` to enable
it. Mode-specific requirements:

- **VLA training data**: LIBERO, RoboCasa365, RoboTwin, and RoboDojo record
  executed actions and observations only in evaluation mode (the default,
  without ``--explore``).
- **VLM training data**: Record with ``--planner api`` or
  ``--planner codex --policy-mode code`` (using the default
  ``--context-strategy default``).

Enable recording and choose a run directory (``api`` planner):

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner api --model anthropic:claude-opus-4-8 \
     --record-trajectory \
     --output-dir /path/to/run

The Codex example below uses :doc:`code_as_policy` mode (see
:ref:`code-as-policy-sandbox` for execution limits):

.. code-block:: bash

   rpent --robot libero \
     --suite libero_goal_swap --task 0 --seed 0 \
     --planner codex --policy-mode code \
     --record-trajectory \
     --output-dir /path/to/run-codex

- ``--record-trajectory``: Enable trajectory recording as described above.
- ``--output-dir``: Choose a new output directory for each run, replacing the
  example path with your own.

Each command saves its trajectory under
``<output_dir>/trajectories/<task_id>/`` and attachments in the ``artifacts/``
subdirectory. See :ref:`trajectory-data-format` for the file layout and fields.

.. note::

   Recording with ``--planner claude_code`` requires
   ``claude-agent-sdk 0.2.154+`` and ``Claude Code 2.1.274+``.

Export Training Data
--------------------

``rpent flywheel`` runs in either ``--vla`` or ``--vlm`` mode. Both modes share
these input and output rules:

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

   rpent flywheel \
     --vla \
     --input-root /path/to/run \
     --output-dir /path/to/lerobot/goal-task-00

Export each robot separately. By default, images are compressed and written one
at a time (``--image-writer-threads 0``); pass a thread count such as
``--image-writer-threads 4`` to write images in parallel.

To aggregate run directories whose names start with ``run_``:

.. code-block:: bash

   rpent flywheel \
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

   rpent flywheel \
     --vlm \
     --input-root /path/to/run \
     --output-dir /path/to/vlm/goal-task-00

VLM export rules:

- **Trajectory selection**: By default, ``environment_success`` in the task result
  must explicitly be ``true``. Pass ``--include-unsuccessful`` to include failed
  runs or runs without an environment success verdict.
- **Sample layout**: Each qualifying planner turn produces one training sample.
  The input contains the conversation history and tool definitions. The target
  is the assistant response for that turn. For Codex samples, the exporter
  reconstructs conversation history from recorded task prompts and RPent tool
  calls and results. The exporter removes thinking from earlier replies and
  the target, keeping visible text and tool calls. In
  Code as Policy mode, the target preserves the full ``python`` tool call,
  with the submitted Python code in its ``code`` argument, even if that code
  calls ``robo.*`` multiple times.
- **Turn selection**: ``api`` turns must be completed, have complete request and
  response payloads, a normal finish reason (not truncated, content-filtered,
  or errored), valid JSON-object tool arguments, and at least one visible text
  reply or tool call. ``codex`` turns must be recorded in Code as Policy mode,
  call an RPent tool, and have a complete conversation history. The exporter
  excludes Codex turns that do not call RPent tools, such as checking available
  tools or waiting for results, and counts them under ``internal_turn``.
- **Image deduplication**: Each distinct referenced image is copied once into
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

Use ``samples.jsonl`` and ``images/`` directly with RLinf's VLM SFT pipeline.

.. dropdown:: Optional: Compact Codex Conversation History

   When training a VLM on Codex trajectories, long conversation histories can
   make samples too large for the model's context window. Set ``--context-window``
   during export to shorten the input history. This option is off by default and
   applies only to Codex Code as Policy trajectories; ``api`` samples retain their
   recorded context.

   Pass ``--context-window`` to specify the context window size as a positive
   integer in tokens. This example uses a window of 65536 tokens:

   .. code-block:: bash

      rpent flywheel \
        --vlm \
        --context-window 65536 \
        --input-root /path/to/run-codex \
        --output-dir /path/to/vlm/goal-task-00-64k

   The exporter estimates input tokens from the conversation history and tool
   definitions, excluding the target response. If the estimate exceeds 80% of
   the window, the exporter compacts the history in this order:

   1. Replace tool results older than the most recent 6 prior turns with
      ``[tool result cleared]``.
   2. If still above the threshold, replace tool results within those 6 turns,
      starting with the oldest and leaving the most recent prior turn intact.
   3. If still above the threshold, drop whole turns starting with the oldest,
      retaining at least the most recent prior turn.

   In Code as Policy mode, each cell runs standalone without preserving local
   variables or functions across turns, so later cells rely on ``memo`` and prior turns in
   the conversation history. Step 3 can still remove earlier turn context that
   later code references. To find samples that lost whole turns, filter ``samples.jsonl``
   for records where ``metadata.dropped_turns`` is ``true``.

   The exporter also keeps the system prompt and task instruction intact.
   It writes the sample even if the estimated input still exceeds the
   window. Before training, check the full sample length with the target
   model's tokenizer and image processor.

   See the ``report.json`` dropdown below for compaction counters.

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
        - Messages in conversation order. Each message has a ``system``,
          ``user``, ``assistant``, or ``tool`` role and can include text, image
          references under ``images/``, or earlier tool calls.
      * - ``tools``
        - Tool definitions included in the training input.
      * - ``target``
        - The single ``assistant`` response to supervise, containing visible text
          or tool calls.
      * - ``metadata``
        - Source metadata for the turn, containing ``backend`` (``api`` or
          ``codex``) and ``model``.
          Each ``codex`` sample also includes ``dropped_turns``, a boolean indicating
          whether compaction removed any whole turns from the conversation history.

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
      * - ``context_window``
        - Positive context window size in tokens passed via ``--context-window``
          for compacting ``codex`` conversation history in Code as Policy mode,
          or ``null`` when disabled.
      * - ``episode_count``
        - Total trajectories read under ``--input-root``.
      * - ``selected_episode_count``
        - Trajectories passing the success filter (all trajectories when
          ``--include-unsuccessful`` is passed).
      * - ``exported_episode_count``
        - Trajectories that yielded at least one exported sample.
      * - ``turn_count``
        - Total model call records read across all trajectories, including
          turns that are not exported.
      * - ``sample_count``
        - Supervised samples written to ``samples.jsonl``.
      * - ``image_count``
        - Unique deduplicated image files copied to ``images/``.
      * - ``skipped_backend_counts``
        - Counts of turns in selected trajectories skipped because their planner
          or mode does not support VLM export, grouped by planner name. Codex
          turns excluded for not calling RPent tools are not included.
      * - ``excluded_episode_counts``
        - Counts of unselected trajectories (keyed by
          ``no_confirmed_environment_success``).
      * - ``excluded_turn_counts``
        - Number of turns excluded for each reason listed below.
      * - ``excluded``
        - Per-turn exclusion records with ``episode_id``, ``turn_id``, ``reason``,
          and optional diagnostic fields (``backend``, ``detail``, or ``paths``).

   If ``turn_count`` is ``0``, check ``planners.jsonl`` for model call records.
   For ``codex`` runs, also check ``task.result.data.stats.codex_trace.errors``
   in ``task.json`` for trace import errors.

   The following three fields count only exported Codex Code as Policy samples.
   All are ``0`` unless ``--context-window`` is enabled.

   .. list-table::
      :header-rows: 1

      * - Field
        - Meaning
      * - ``compacted_sample_count``
        - Samples whose input history has been compacted.
      * - ``dropped_turn_sample_count``
        - Samples whose input history has had complete turns removed.
      * - ``over_window_sample_count``
        - Samples whose estimated input length still exceeds the window set by
          ``--context-window``.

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
        - The planner or mode does not support VLM export, such as
          ``claude_code``, ``codex`` without Code as Policy mode, or ``codex``
          with ``--context-strategy reconstructed_history``.
      * - ``internal_turn``
        - The Codex turn did not call an RPent tool, so it produces no training
          sample. Examples include only checking available tools or waiting for
          results.
      * - ``incomplete_response``
        - The model call did not complete (status other than ``completed``), or
          its response is missing or incomplete.

          For ``api``, this also includes a missing or incomplete request, a
          truncated, content-filtered, or errored response, or a response with
          no visible text or tool calls.

          If RPent cancels a ``codex`` turn after accepting ``finish``, the
          exporter keeps it as long as it meets all other export criteria.
      * - ``invalid_tool_arguments``
        - A tool call contains arguments that are not a valid JSON object.
      * - ``missing_images``
        - One or more referenced image artifact files are missing.
      * - ``invalid_turn``
        - The turn has an invalid structure or content format, or the exporter
          cannot reconstruct a continuous ``codex`` history. Examples include
          missing tool results or required timestamps, non-RPent tool calls,
          missing or changed Codex rollout, thread, or turn IDs, and follow-up
          user messages.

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
``rpent flywheel --vlm`` were used to fine-tune ``Qwen3.8-27B``. The resulting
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
