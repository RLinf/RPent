.. _pyrua-mode:

PyRUA Mode
==========

Add ``--policy-mode code`` to enable PyRUA Mode so the planner can submit
a Python cell that calls multiple robot tools, inspects each result, and
branches or loops before returning. Variables persist across cells until a
timeout or cancellation clears them. In contrast, the default ``tools`` mode
can issue multiple calls in one turn, but cannot keep Python state or branch
on one call's result before issuing the next. For the method, see the
`PyRUA-Lean paper <https://arxiv.org/abs/2610.01939>`_.

The CLI and :doc:`Dashboard <dashboard>` support ``--policy-mode code`` with
``api``, ``claude_code``, ``codex``, ``gemini_cli``, and ``opencode``, and
:ref:`--policy-mode stateless <pyrua-stateless>` with ``api`` and ``codex``.

PyRUA Mode does not support task memory, action sequence export,
``--explore``, or ``--planner flash``; use the default ``tools`` mode when
you need those features.

Tool images are returned in cell replies by default; pass ``--no-images`` to
omit them. See the :doc:`CLI reference <cli>` for all options.

.. _pyrua-sandbox:

Set Up the Sandbox
------------------

PyRUA uses ``nono`` on the RPent host to restrict Python cells' access to
host files and the network. This requires Linux with Landlock and seccomp
enabled.

On x86-64 Ubuntu, install ``nono`` in your user directory and check its version:

.. code-block:: bash

   sudo apt install libseccomp2
   curl -fLO https://github.com/nolabs-ai/nono/releases/download/v0.82.0/nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz &&
   echo '2d81384d9025c7ff9c9e29b8f5e83d39cc6739ba37ba8a0c50fe50ceea4653de  nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz' | sha256sum --check &&
   tar -xzf nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz nono &&
   install -Dm755 nono "$HOME/.local/bin/nono" &&
   export PATH="$HOME/.local/bin:$PATH" &&
   nono --version

``export PATH`` applies only to the current shell; add
``export PATH="$HOME/.local/bin:$PATH"`` to ``~/.bashrc`` (or your shell
profile) so new terminals find ``nono``.

For other Linux setups, install the package that provides
``libseccomp.so.2`` on your distribution and choose the matching CPU
archive from the
`nono v0.82.0 release <https://github.com/nolabs-ai/nono/releases/tag/v0.82.0>`_.

Run a Task (LIBERO-PRO Example)
-------------------------------

PyRUA works with any RPent robot or simulator—add ``--policy-mode code`` to
its usual command. The walkthrough below uses LIBERO-PRO as an example.

Check the GPU requirements in :doc:`../get_started/quickstart` and follow
steps 1 and 2 to install LIBERO-PRO and download assets and checkpoints.
In the same environment, configure :ref:`Codex <planner-codex>` and run
``rpent-check-llm --planner codex``.

This command runs Object Swap task 2 with seed 0. RPent starts the
LIBERO-PRO, Pi0.5, and SAM3 services automatically and writes submitted
Python cells and tool calls under ``./runs/pyrua/code_policy/``. Choose a
new ``--output-dir`` for each run.

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/pyrua

.. _pyrua-run-records:

Inspect a Run
-------------

Open ``transcript_*.json`` in the output directory. LIBERO marks the task
as successful when ``environment_success`` in that file is ``true``.

The ``code_policy/`` directory contains the Python execution records.

- ``cell_*.py`` saves the submitted code; ``cell_*.json`` saves its output,
  exceptions, and timing.
- ``calls.jsonl`` lists robot calls, results, and durations.
- ``scratch/`` holds files written by Python cells.

.. dropdown:: Example saved cell (``code_policy/cell_000001.py``)

   .. code-block:: python

      state = robo.view_env_state(step=-1)
      pos = robo.segment(prompt="alphabet soup", camera="agentview")["world_xyz"]
      result = robo.move_to(xyz=[pos[0], pos[1], pos[2] + 0.08])
      if result.get("terminated"):
          robo.finish(status="success", summary="Task completed.")

.. _pyrua-no-am:

Run Without an Action Model
---------------------------

Pass ``--policy-mode code --no-am`` (or ``--policy-mode stateless --no-am``) to
skip starting the action model and
hide action-model tools (such as ``pi0_pick`` and ``pi0_doubled`` on LIBERO)
while keeping perception and native controls available.

``--no-am`` works across RPent simulators and real robots—follow each
backend's guide for environment, perception, operator, and safety setup:

- **Simulators**: :doc:`standard LIBERO <../simulators/libero>`, :doc:`RoboDojo <../simulators/robodojo>`,
  :doc:`RoboCasa365 <../simulators/robocasa>`, :doc:`RoboTwin <../simulators/robotwin>`,
  :doc:`RoboLab <../simulators/robolab>`, and :doc:`EFE <../simulators/efe>`.
  On LIBERO, ``--no-am`` supports standard LIBERO only (pass
  ``--libero-type standard`` or omit ``--libero-type`` with a standard suite;
  ``pro`` and ``plus`` raise an error).
- **Real robots**: :doc:`Franka <../real_world_robots/franka>`,
  :doc:`Dual Franka <../real_world_robots/dual_franka>`, and
  :doc:`YAM <../real_world_robots/yam>` all support task 0 for verifying direct
  control. Franka task 1 and Dual Franka task 1 reject ``--no-am`` at startup;
  Dual Franka task 2 remains available without an action model because its task
  instructions allow direct control; YAM tasks 1–2 start without raising an
  error under ``--no-am`` but depend on an action model to complete in practice.

The walkthrough below uses standard LIBERO as an example. If you already
installed ``robot-libero`` for LIBERO-PRO above, reuse that environment. For a
fresh setup, install ``robot-libero`` in step 1 of
:doc:`../get_started/quickstart` and configure the :ref:`sandbox <pyrua-sandbox>`,
:ref:`SAM3 <libero-sam3>`, and :ref:`Codex <planner-codex>`.

Download the standard LIBERO assets, then run Object task 0 with seed 0:

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/pyrua-no-am

With ``--no-am``, standard LIBERO actions return state without images.
The planner calls ``view_env_state`` when it needs an image after a move.

.. _pyrua-stateless:

Run in Stateless Mode
---------------------

Unlike ``--policy-mode code`` (which keeps a growing multi-turn conversation where
the model decides when to call ``python``), **stateless mode**
(``--policy-mode stateless``) starts a fresh model request on every turn. Each
request includes the task instruction, earlier Python cells and their execution
results, and the latest observation (current state and camera images). The model
submits one Python cell per turn while sandbox variables persist across cells.

Use stateless mode with models that have a limited context window or models
trained for single-turn input-to-code decisions. Stateless mode supports
``--planner api`` and ``--planner codex``; other planners reject it:

.. code-block:: bash

   export OPENAI_API_KEY="your-api-key"
   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner api --model openai-chat:glm-5.2 \
     --policy-mode stateless \
     --output-dir ./runs/pyrua-stateless

Defaults and limits in stateless mode:

- ``--max-turns 120`` (submitted Python cells per task), ``--code-timeout-s 600``,
  ``--code-max-calls 32``, and ``--reasoning-effort high``.
- ``--planner-timeout-s`` is unset by default. When set, it stops new turns from
  starting after the wall-clock limit; an already-running cell is bounded
  separately by ``--code-timeout-s``.
- Each model request times out after ``CELL_TIMEOUT_S`` seconds (default ``600``)
  for ``api``, or ``CODEX_TIMEOUT_S`` seconds (default ``1800``) for ``codex``.
- With ``--planner api``, ``--context-window`` sets the per-turn estimated text
  input token limit (UTF-8 bytes divided by 3, excluding images and tool schemas;
  default ``300000``), ending the run with ``token_window_exceeded`` if exceeded;
  ``--planner codex`` rejects this flag.

For ``--planner codex`` model selection, WebSocket setup, and MCP isolation in
stateless mode, see :ref:`planner-codex`.

Stateless mode uses ``--reasoning-effort high`` by default. To disable model
thinking (for example, with models trained without thinking):

- Pass ``--reasoning-effort none`` when the server supports ``none`` under
  OpenAI ``reasoning_effort`` semantics.
- For servers that control thinking through a chat-template switch (such as
  vLLM or SGLang deployments), pass
  ``--model-settings '{"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'``.
  RPent omits ``reasoning_effort`` automatically when ``enable_thinking`` is
  ``false``.

By default, stateless mode forces the model to call the ``python`` tool on each
turn. On vLLM or SGLang deployments where forced tool calling breaks multiline
code formatting, set ``"tool_choice": "auto"`` in ``--model-settings`` (valid in
stateless mode only). With ``"tool_choice": "auto"``, the model chooses whether to
call ``python``, and RPent appends explicit Python tool-call formatting
instructions to the system prompt:

.. code-block:: bash

   export OPENAI_API_KEY="EMPTY"
   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner api --model openai-chat:Qwen/Qwen3.8-27B \
     --base-url http://127.0.0.1:8000/v1 \
     --policy-mode stateless --no-am \
     --model-settings '{"tool_choice":"auto","extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}' \
     --output-dir ./runs/pyrua-stateless-auto

Stateless runs save artifacts under ``stateless/`` in ``--output-dir`` (alongside
``code_policy/`` for sandbox execution logs):

- ``system_prompt.txt`` — the final system prompt sent to the model.
- ``turn_*.json`` — per-turn records with token usage, submission attempts, and
  cell execution summaries.
- ``submissions/turn_*.py`` and ``submissions/turn_*.json`` — accepted Python
  source and submission receipt for each turn.
- ``input-images/`` — per-turn input images archived by ``--planner codex``.
- ``report.json`` — run summary with stop reason, cell and tool-call counts, token
  totals, retries, and elapsed time.

.. _pyrua-troubleshooting:

Troubleshoot a Run
------------------

- **Python sandbox fails to start.** Check ``code_policy/worker.stderr.log`` for
  startup errors and run ``nono --version`` to confirm ``nono`` is installed
  and on ``PATH`` on the RPent host.
- **A cell times out or exceeds its call limit.** Check ``code_policy/cell_*.json``.
  The defaults are 120 seconds, including tool calls, and 100 robot calls
  per cell (600 seconds and 32 robot calls under ``--policy-mode stateless``).
  Set ``--code-timeout-s`` or ``--code-max-calls`` to adjust them.

If a cell times out or is cancelled, RPent stops the Python process,
clears its variables, and waits for active robot calls to end. Completed
actions still take effect. Check the robot state before continuing.

.. warning::

   A physical robot can keep moving after Python stops. Use the hardware
   emergency stop when motion must stop immediately.

LIBERO-PRO Evaluation
---------------------

With PyRUA, LIBERO-PRO recorded 668 successes in 800 episodes (83.50%). See
:doc:`Performance <../leaderboard/performance>` and
:doc:`Time & Token Costs <../leaderboard/time-token-costs>`.

.. dropdown:: Evaluation Protocol and Suite Results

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
   Runs allowed up to 100 planner turns and used an 1800-second episode
   limit (``--planner-timeout-s 1800``).
   Each Python cell allowed 120 seconds and 100 robot tool calls.

   This record does not pin the RPent commit or Pi0.5 checkpoint revision
   required for an exact rerun.

   .. list-table:: PyRUA evaluation on LIBERO-PRO (800 cases)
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
