.. _pyrua-mode:
.. _code-as-policy-mode:

Code as Policy
==============

Add ``--policy-mode code`` to enable Code as Policy mode so the planner can
submit an isolated sandboxed Python cell that calls multiple robot tools,
inspects each result, and branches or loops before returning. Each cell runs in
a built-in `pydantic-monty <https://github.com/pydantic/monty>`_ sandbox
(a lightweight Python interpreter sandbox) with ``robo`` (the robot tool proxy)
and a JSON ``memo`` dictionary preloaded. Local variables and functions do not
persist across cells; to carry state forward, the planner writes standard JSON
values to ``memo``, which saves when a cell finishes cleanly and rolls back on
failure (details in :ref:`code-as-policy-sandbox`). In contrast, the default ``tools`` mode can
issue multiple calls in one turn, but does not
provide ``memo`` and cannot branch on one call's result before issuing the next.
For a related code-as-policy approach, see the
`PyRUA-Lean paper <https://arxiv.org/abs/2610.01939>`_.

You can pair ``--policy-mode code`` with ``--context-strategy``:

- ``--context-strategy default`` (default): planner-managed conversation loop across
  CLI, ``--tui``, and :doc:`Dashboard <dashboard>` with ``api``,
  ``claude_code``, ``codex``, ``gemini_cli``, and ``opencode``.
- ``--context-strategy reconstructed_history``: one Python cell per turn with each
  prompt rebuilt from structured execution history across CLI, ``--tui``, and
  :doc:`Dashboard <dashboard>` with ``api`` and ``codex``
  (see :ref:`code-as-policy-stateless`).
- ``--context-strategy prefix_compaction``: preserves multi-turn conversation
  prefixes for KV cache reuse with ``--policy-mode code`` and ``api`` or
  ``codex`` planners across CLI, ``--tui``, and :doc:`Dashboard <dashboard>`
  (see :ref:`code-as-policy-prefix-compaction`).

``--policy-mode code`` (with any ``--context-strategy``) does not support task memory, action sequence
export, ``--explore``, or ``--planner flash``; use the default ``tools`` mode
when you need those features.

Under ``--context-strategy default``, tool images are returned in cell replies;
under ``reconstructed_history``, only the latest observation images are
attached; under ``prefix_compaction``, recent images are kept and older ones
are pruned during compaction. Pass ``--no-images`` to omit images in all three
strategies. See the :doc:`CLI reference <cli>` for all options.

Run a Task (LIBERO-PRO Example)
-------------------------------

Code as Policy mode works with any RPent robot or simulator—add ``--policy-mode code`` to
its usual command. The walkthrough below uses LIBERO-PRO as an example.

Check the GPU requirements in :doc:`../get_started/quickstart` and follow
steps 1 and 2 to install LIBERO-PRO and download assets and checkpoints.
In the same environment, configure :ref:`Codex <planner-codex>` and run
``rpent-check-llm --planner codex``.

The command below runs Object Swap task 2 with seed 0. RPent starts the
LIBERO-PRO, Pi0.5, and SAM3 services automatically and writes submitted
Python cells and tool calls under ``./runs/code-as-policy/code_policy/``. Choose a
new ``--output-dir`` for each run.

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --output-dir ./runs/code-as-policy

.. _pyrua-run-records:
.. _code-as-policy-run-records:

Inspect a Run
-------------

Open ``transcript_*.json`` in the output directory. LIBERO marks the task
as successful when ``environment_success`` in that file is ``true``.

The ``code_policy/`` directory contains the Python execution records.

- ``cell_*.py`` saves the submitted code; ``cell_*.json`` saves its ``outcome``,
  output, saved ``memo``, exceptions, and timing.
- ``calls.jsonl`` lists robot calls, results, and durations.

.. dropdown:: Example saved cell (``code_policy/cell_000001.py``)

   .. code-block:: python

      state = robo.view_env_state(step=-1)
      pos = robo.segment(prompt="alphabet soup", camera="agentview")["world_xyz"]
      result = robo.move_to(xyz=[pos[0], pos[1], pos[2] + 0.08])
      if result.get("terminated"):
          robo.finish(status="success", summary="Task completed.")

Use ``--record-trajectory`` to record model requests, replies, and tool calls
(see :doc:`flywheel`).

.. _pyrua-sandbox:
.. _code-as-policy-sandbox:

Execution Limits and Sandbox Rules
----------------------------------

Each Code as Policy cell runs in the built-in
`pydantic-monty <https://github.com/pydantic/monty>`_ sandbox, which RPent
installs automatically. Isolation
operates at the Python interpreter level: cells have no access to the host
filesystem, host environment variables, host network, or third-party packages
such as NumPy.

.. dropdown:: Sandbox capabilities and resource limits

   - **Preloaded names**: ``robo`` (robot tool proxy) and ``memo`` (transactional JSON dictionary).
   - **Standard library and syntax**: Available modules include
     ``math``, ``json``, ``re``, ``collections``, ``itertools``,
     ``time``, ``random``, ``functools``, ``datetime``, ``copy``, ``bisect``,
     and ``pathlib`` (pure path manipulation only; no filesystem I/O). Functions,
     lambdas, classes, sets, comprehensions, f-strings, and
     ``try/except/finally`` are supported; ``del`` is unsupported (use
     ``dict.pop(...)`` or slicing instead).
   - **Early termination**: Calling ``robo.finish(...)`` ends the cell and task
     immediately, skipping remaining code including ``except``/``finally``
     blocks.
   - **Resource caps**:

     - Source size: ``64 KiB``
     - Memory: ``64 MiB``
     - Recursion depth: ``200``
     - Cumulative ``sleep``: up to ``10 s`` per cell (capped at ``--code-timeout-s`` if shorter)
     - Output capture: ``24 KiB`` per stream (``stdout`` and ``stderr`` each; excess is marked ``\n[output truncated]``)
     - ``memo`` size: ``64 KiB`` (dict with string keys and standard JSON values, no ``NaN``/``Inf``)
     - Cell timeout: ``--code-timeout-s`` (``120 s`` in ``default``, ``600 s`` in ``reconstructed_history``). RPent enforces a per-cell wall-clock deadline that includes robot tool calls. Pure Python stops at the limit; an already-started robot tool call finishes normally (or via its own timeout or cancellation) before the cell ends as ``outcome: "timed_out"``.
     - Robot call budget: ``--code-max-calls`` (``100`` in ``default``, ``32`` in ``reconstructed_history``)

   - **External interruption**: Pressing ``Esc`` in :doc:`Dashboard <dashboard>` or running ``/interrupt`` in ``--tui`` cancels pure Python immediately and interrupts active robot tool calls.
   - **State rollback**: ``memo`` saves only when a cell finishes cleanly.
     Uncaught errors, invalid or oversized ``memo`` values, exhausting
     ``--code-max-calls`` (recorded as ``outcome: "call_limit"``), timeouts,
     cancellation, or ``robo.finish(...)`` keep the last saved ``memo``;
     completed robot actions remain in effect.

.. _code-as-policy-stateless:

Reconstructed History Context Strategy
--------------------------------------

Use ``--policy-mode code --context-strategy reconstructed_history`` for
long-horizon tasks where raw tool logs and historical images bloat the
conversation context. On every turn, RPent rebuilds a deterministic prompt from
structured execution history so the prompt prefix stays stable for KV cache
reuse, while each Python cell runs in an isolated sandbox with
transactional ``memo`` state persisted across turns.

How ``reconstructed_history`` differs from the default planner-managed loop
(``--context-strategy default``):

- **Supported planners and interactive modes:** Available with ``api`` and
  ``codex`` (not supported for ``claude_code``, ``gemini_cli``, ``opencode``,
  ``flash``, or operator-gated real robots). Works with ``--tui`` and
  ``--dashboard`` for running and interrupting the initial task; in-run and
  post-run follow-up messages are disabled.
- **One cell per turn:** At most one ``python(code=...)`` call is accepted per
  turn; extra calls in the same turn are rejected. For ``codex``, each turn runs
  on an ephemeral Codex thread with client-side Codex tools and host skills
  disabled (see :ref:`planner-codex-isolation`).
- **Structured history rebuild and token budget:** Each turn rebuilds a fresh
  prompt from the task instructions, prior Python cells with structured
  tool-call summaries, and the latest observation, omitting raw
  ``stdout``/``stderr`` logs and historical images. Passing ``--no-images``
  also skips attaching the current turn's observation images (see *Prompt
  Structure and Token Budget* below).

Example command on LIBERO-PRO with Codex:

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --policy-mode code --context-strategy reconstructed_history \
     --output-dir ./runs/reconstructed-history

.. dropdown:: ``reconstructed_history`` Default Overrides

   ``--context-strategy reconstructed_history`` adjusts several CLI defaults (explicit user
   CLI flags always override):

   .. list-table:: ``reconstructed_history`` default overrides
      :header-rows: 1
      :widths: 30 25 45

      * - Option
        - ``default``
        - ``reconstructed_history``
      * - ``--max-turns``
        - ``100``
        - ``120``
      * - ``--code-timeout-s``
        - ``120``
        - ``600``
      * - ``--code-max-calls``
        - ``100``
        - ``32``
      * - ``--planner-timeout-s``
        - Episode limit: ``CODEX_TIMEOUT_S`` (``codex`` only), ``CELL_TIMEOUT_S``, or ``1200``
        - Same episode wall-clock limit. Per-turn timeouts default to ``180`` s for ``api`` and ``300`` s for ``codex`` (overridable via ``RPENT_TURN_TIMEOUT_S``).
      * - ``--reasoning-effort``
        - ``high`` (``api``), ``none`` (``codex``)
        - ``high`` (``api`` and ``codex``)
      * - ``--codex-sandbox``
        - ``full-access``
        - ``read-only``
      * - ``--context-window``
        - Model length, or 200K fallback (``api`` only)
        - ``api``: detected model context length, or ``300000`` when unavailable; ``codex``: ``300000``

.. dropdown:: Prompt Structure and Token Budget

   Each turn renders a fresh prompt in three sections:

   - ``TASK``: the current task instructions.
   - Prior cells and results: every previous Python cell in execution order
     together with the structured return values of each ``robo.*`` tool call
     (excluding images and repeated environment states). Each entry is kept
     once, without raw ``stdout``/``stderr`` logs.
   - ``CURRENT_CONTEXT``: the latest observation, the current ``memo`` state,
     execution limits, remaining cell budget, and
     current observation images (unless ``--no-images`` is set).

   The ``reconstructed_history`` strategy never truncates prior history. When the
   rendered prompt exceeds ``--context-window`` (default ``300000`` for
   ``codex``, or the detected model context length with a ``300000`` fallback
   for ``api``), the run stops immediately with ``token_window_exceeded`` so
   the prompt prefix and KV cache stay intact.

To implement a custom context strategy, see :ref:`planner-context`.

.. _code-as-policy-prefix-compaction:

Prefix Compaction Context Strategy
----------------------------------

Use ``--policy-mode code --context-strategy prefix_compaction`` to keep
multi-turn conversation prefixes stable for KV cache reuse while bounding
context growth. Rather than rebuilding the prompt from scratch on every turn,
RPent retains the conversation prefix and compacts older images, reasoning,
and turns once usage reaches 75% of ``--context-window``.

- **Supported planners and interactive modes:** Available with ``api`` and
  ``codex`` (not supported for ``claude_code``, ``gemini_cli``, ``opencode``,
  ``flash``, or operator-gated real robots). Works with ``--tui`` and
  ``--dashboard`` for running and interrupting the initial task; in-run and
  post-run follow-up messages are disabled.
- **One cell per turn and image handling:** At most one ``python(code=...)``
  call is accepted per turn; extra calls in the same turn are rejected. For
  ``codex``, each turn runs on an ephemeral Codex thread with client-side
  tools and host skills disabled (see :ref:`planner-codex-isolation`). Recent
  images are kept and older ones are pruned during compaction; pass
  ``--no-images`` to omit all observation and tool images.

Example command on LIBERO-PRO with Codex:

.. code-block:: bash

   rpent --robot libero --libero-type pro \
     --suite libero_object_swap --task 2 --seed 0 \
     --planner codex --policy-mode code --context-strategy prefix_compaction \
     --output-dir ./runs/prefix-compaction

.. dropdown:: ``prefix_compaction`` Default Options

   Explicit CLI flags always take precedence. Unlike ``reconstructed_history``,
   ``prefix_compaction`` keeps the standard execution-budget and reasoning
   defaults:

   .. list-table:: ``prefix_compaction`` default options
      :header-rows: 1
      :widths: 30 25 45

      * - Option
        - ``default``
        - ``prefix_compaction``
      * - ``--max-turns``
        - ``100``
        - ``100``
      * - ``--code-timeout-s``
        - ``120``
        - ``120``
      * - ``--code-max-calls``
        - ``100``
        - ``100``
      * - ``--planner-timeout-s``
        - Episode limit: ``CODEX_TIMEOUT_S`` (``codex`` only), ``CELL_TIMEOUT_S``, or ``1200``
        - Same episode wall-clock limit. Per-turn timeouts default to ``180`` s for ``api`` and ``300`` s for ``codex`` (overridable via ``RPENT_TURN_TIMEOUT_S``).
      * - ``--reasoning-effort``
        - ``high`` (``api``), ``none`` (``codex``)
        - ``high`` (``api``), ``none`` (``codex``)
      * - ``--codex-sandbox``
        - ``full-access``
        - ``read-only``
      * - ``--context-window``
        - Model length, or 200K fallback (``api`` only)
        - ``api``: detected model context length, or ``300000`` when unavailable; ``codex``: ``300000`` (compaction triggers at 75%)

.. _pyrua-no-am:
.. _code-as-policy-no-am:

Run Without an Action Model
---------------------------

Pass ``--policy-mode code --no-am`` (optionally with
``--context-strategy reconstructed_history``) to
skip starting the action model and hide action-model tools (such as
``pi0_pick`` and ``pi0_doubled`` on LIBERO) while keeping perception and native
controls available.

``--no-am`` works across RPent simulators and real robots—follow each
backend's guide for environment, perception, operator, and safety setup.

.. dropdown:: Supported simulators and real robots for ``--no-am``

   - **Simulators**: :doc:`standard LIBERO <../simulators/libero>`,
     :doc:`RoboDojo <../simulators/robodojo>`,
     :doc:`RoboCasa365 <../simulators/robocasa>`,
     :doc:`RoboTwin <../simulators/robotwin>`,
     :doc:`RoboLab <../simulators/robolab>`, and :doc:`EFE <../simulators/efe>`.
     On LIBERO, ``--no-am`` supports standard LIBERO only (pass
     ``--libero-type standard`` or omit ``--libero-type`` with a standard suite;
     ``pro`` and ``plus`` raise an error).
   - **Real robots**:

     - **Task 0**: :doc:`Franka <../real_world_robots/franka>`,
       :doc:`Dual Franka <../real_world_robots/dual_franka>`, and
       :doc:`YAM <../real_world_robots/yam>` all allow direct-control
       verification on task 0.
     - **Tasks 1–2**: Franka task 1 and Dual Franka task 1 reject ``--no-am``
       at startup; Dual Franka task 2 allows direct control without an action
       model; YAM tasks 1–2 start without error under ``--no-am`` but depend on
       an action model to complete in practice.

The walkthrough below uses standard LIBERO as an example. If you already
installed ``robot-libero`` for LIBERO-PRO above, reuse that environment. For a
fresh setup, install ``robot-libero`` in step 1 of
:doc:`../get_started/quickstart` and configure
:ref:`SAM3 <libero-sam3>` and :ref:`Codex <planner-codex>`.

Download the standard LIBERO assets, then run Object task 0 with seed 0:

.. code-block:: bash

   libero-download-assets --skip-existing

   rpent --robot libero --libero-type standard \
     --suite libero_object --task 0 --seed 0 \
     --planner codex --reasoning-effort low \
     --policy-mode code --no-am --output-dir ./runs/code-as-policy-no-am

With ``--no-am``, standard LIBERO actions return state without images.
The planner calls ``view_env_state`` when it needs an image after a move.

.. _pyrua-troubleshooting:
.. _code-as-policy-troubleshooting:

Troubleshoot a Run
------------------

- **A cell is rejected or fails due to sandbox or resource limits.**
  Check ``code_policy/cell_*.json`` for the exact error details, and see
  :ref:`code-as-policy-sandbox` for allowed imports, ``memo`` rules, and
  resource caps.
- **A cell times out or exceeds its call limit.** Check ``code_policy/cell_*.json``
  and ``code_policy/calls.jsonl``. Adjust limits with ``--code-timeout-s`` and
  ``--code-max-calls``; see :ref:`code-as-policy-sandbox` for defaults and
  timeout boundary behavior.
- **Codex refuses to start due to host MCP servers** (``reconstructed_history`` or ``prefix_compaction``).
  Remove ``[mcp_servers.rpent]`` and disable or remove any active extra
  ``mcp_servers`` from your Codex config, or isolate user config with a clean
  ``CODEX_HOME``. See :ref:`planner-codex-isolation` for the scanned config
  paths.
- **Run hits the token-window budget** (``token_window_exceeded``).
  See *Prompt Structure and Token Budget* under :ref:`code-as-policy-stateless`
  for how the budget is enforced. Increase ``--context-window`` if your model
  supports a larger window, or pass ``--no-images`` to reduce per-turn image
  tokens.
- **Run ends without code or rejects extra tool calls**
  (``no_code_budget`` / ``model_returned_without_code``). Under a non-default
  ``--context-strategy`` (``reconstructed_history`` or ``prefix_compaction``),
  RPent accepts at most one ``python(code=...)`` call per turn and rejects
  extra calls in the same turn.
  Inspect ``transcript_*.json`` to see the model replies: exhausting retries on
  invalid submissions ends with ``model_returned_without_code``, while
  consecutive plain-text replies without a tool call end with
  ``no_code_budget``.

On failure or interruption, only that cell's ``memo`` updates roll back.
Completed robot actions never roll back—check the robot state before
continuing.

.. warning::

   A physical robot can keep moving after Python stops. Use the hardware
   emergency stop when motion must stop immediately.

LIBERO-PRO Evaluation
---------------------

With Code as Policy (``--policy-mode code``), LIBERO-PRO recorded 668 successes in 800 episodes (83.50%). This figure comes from the previous persistent-process runtime with NumPy and full standard-library access; equivalent benchmark numbers under the ``pydantic-monty`` sandboxed runtime are not yet available. See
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

   .. list-table:: Code as Policy evaluation on LIBERO-PRO (800 cases)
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
