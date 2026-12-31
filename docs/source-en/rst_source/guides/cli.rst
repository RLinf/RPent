Command-Line Reference
======================

Use ``rpent`` to manage environments, run tasks, and maintain local data. Run
``rpent --help`` for top-level subcommands or ``rpent run --robot <name> --help``
for an environment's full task options.

.. code-block:: bash

   rpent --help
   rpent run --robot libero --help

Subcommands
-----------

``rpent`` groups environment management (``install``, ``list``, ``check``, ``doctor``), task execution (``run``), and utilities (``check-llm``, ``memory``, ``flywheel``, ``tool-cases``, ``tool-eval``) under one command.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Command
     - Purpose
   * - ``rpent install``
     - Install robot, simulator, model, tool, or infra components (see :doc:`../get_started/installation`).
   * - ``rpent list`` / ``rpent check``
     - List available components or validate manifests and dependency resolutions.
   * - ``rpent doctor``
     - Check an installed virtual environment against its manifests.
   * - ``rpent run``
     - Run a robot task or Dashboard (replaces the deprecated ``rpent --robot <name> ...`` shortcut).
   * - ``rpent check-llm``
     - Verify planner LLM connectivity and credentials (see :doc:`configure_planner`).
   * - ``rpent memory``
     - Validate, merge, or reindex local task memory (see :doc:`memory`).
   * - ``rpent flywheel``
     - Export recorded trajectories for VLA or VLM training (see :doc:`flywheel`).
   * - ``rpent tool-cases``
     - Export tool evaluation cases from recorded trajectories (see :doc:`tool_evaluation`).
   * - ``rpent tool-eval``
     - Replay the cases and measure tool performance.

.. dropdown:: Environment Selection and ``--venv``

   ``rpent`` selects a target virtual environment in this order:

   1. An explicit ``--venv <dir>`` passed immediately after ``rpent run``, ``rpent check-llm``, ``rpent memory``, ``rpent flywheel``, ``rpent tool-cases``, or ``rpent tool-eval``.
   2. The active virtual environment (``VIRTUAL_ENV``).
   3. A matching default environment under ``.rpent/venvs/`` in the checkout: ``rpent run --robot <name>`` matches ``robot-<name>`` (or a unique composed environment containing it), ``rpent flywheel`` matches ``tool-flywheel``, ``rpent check-llm`` picks an environment with planner dependencies, and ``rpent memory`` uses any installed checkout environment.

   The launcher does not look for a default environment for ``rpent tool-cases`` or ``rpent tool-eval``.

   ``rpent doctor --robot <name>`` always targets the default environment for ``robot-<name>`` directly, ignoring ``VIRTUAL_ENV``. If multiple composed default environments contain the same component, pass ``--venv <dir>`` to choose one.

   .. code-block:: bash

      rpent run --robot metaworld --task button-press-topdown-v3 --planner api --model openai:gpt-5.5
      rpent run --venv .venv-libero --robot libero --suite libero_spatial --task 0 --seed 0
      rpent check-llm --venv .venv-libero --planner api --model anthropic:claude-opus-4-8
      rpent tool-eval --venv .venv-libero move_to --help

Common Options
--------------

These options control the planner, memory, output directory, and Dashboard.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Meaning
   * - ``--robot``
     - ``—``
     - Select a discovered robot or simulator.
   * - ``--planner``
     - ``api``
     - Choose ``api``, ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``, or ``flash``. See :doc:`configure_planner`.
   * - ``--model``
     - ``—``
     - ``api`` requires a provider prefix; ``claude_code``, ``codex``, ``gemini_cli``, and ``opencode`` use their backend defaults unless overridden.
   * - ``--max-turns``
     - ``100``
     - Positive integer (``>= 1``) RPent tool-call budget for the whole task. Resolved by precedence: explicit ``--max-turns`` flag > the selected ``--context-strategy`` default (``120`` for ``reconstructed_history``) > ``100``. In ``code`` mode, each Python cell counts as one call (robot tool calls inside a cell are separately capped by ``--code-max-calls``). Follow-up messages and interrupts do not reset it; see :ref:`planner-limits`.
   * - ``--context-strategy``
     - ``default``
     - Context construction strategy for ``--policy-mode code``: ``default`` (planner-managed conversation loop) or ``reconstructed_history`` (one Python cell per turn, rebuilding each turn's prompt from structured history; ``api`` and ``codex`` only). See :ref:`code-as-policy-stateless`.
   * - ``--policy-mode``
     - ``tools``
     - ``tools`` (direct tool calls) or ``code`` (sandboxed Python cells with transactional ``memo``; pair with ``--context-strategy``). ``code`` cannot be combined with ``--explore`` or ``--planner flash``. See :doc:`code_as_policy` for supported planners and execution limits.
   * - ``--no-am``
     - ``false``
     - Skip the action model and expose the tools that work without it. Requires ``--policy-mode code`` (errors if passed alone). See :doc:`code_as_policy` for supported robots and simulators.
   * - ``--code-timeout-s``
     - ``120``
     - With ``--policy-mode code``, per-cell wall-clock timeout in seconds, including robot tool calls (defaults to ``600`` with ``--context-strategy reconstructed_history``). See :ref:`code-as-policy-sandbox` for deadline and rollback semantics.
   * - ``--code-max-calls``
     - ``100``
     - With ``--policy-mode code``, maximum number of robot tool calls per Python cell (defaults to ``32`` with ``--context-strategy reconstructed_history``).
   * - ``--max-tokens``
     - ``8192``
     - ``api`` only: token limit per model response.
   * - ``--context-window``
     - ``—``
     - Context window limit in tokens for ``api``, or for ``codex`` with ``--context-strategy reconstructed_history`` (other planners reject this flag). Controls compaction for default ``api`` runs (detecting the model's context length, or falling back to ``200000`` when unavailable) and per-turn history budgeting for ``reconstructed_history`` (detecting the model's context length, or falling back to ``300000`` for ``api``; defaulting to ``300000`` for ``codex``). See :ref:`planner-api` and :ref:`code-as-policy-stateless`.
   * - ``--reasoning-effort``
     - ``api``: ``high``; ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``: ``none``
     - Reasoning effort for online planners (defaults to ``high`` for both ``api`` and ``codex`` with ``--context-strategy reconstructed_history``):
       ``none``, ``low``, ``medium``, ``high``, or ``xhigh``, subject to backend
       and model support. Gemini CLI supports up to ``high``; for Gemini CLI and
       OpenCode, ``none`` keeps the CLI configuration. Disabling reasoning
       reduced the average runtime from approximately 13.2 to 7.9 minutes (about
       40%) in our LIBERO Pro Long evaluations. Higher effort may improve task
       success rate but can also increase task duration.
   * - ``--planner-timeout-s``
     - ``—``
     - Wall-clock episode timeout in seconds for online planner runs (default terminal interactive API/Claude sessions are exempt). Defaults by precedence to ``CODEX_TIMEOUT_S`` (``codex`` only), ``GEMINI_CLI_TIMEOUT_S`` (``gemini_cli`` only), ``CELL_TIMEOUT_S``, or ``1200``. With ``--context-strategy reconstructed_history``, per-turn timeouts default to ``180`` s for ``api`` and ``300`` s for ``codex``, and can be overridden with ``RPENT_TURN_TIMEOUT_S``.
   * - ``--codex-sandbox``
     - ``full-access``
     - Codex shell sandbox: ``read-only``, ``workspace-write``, or ``full-access`` (defaults to ``read-only`` with ``--context-strategy reconstructed_history``). Other planners ignore this flag.
   * - ``--base-url``
     - ``—``
     - ``api`` only: override the model endpoint. ``claude_code``, ``codex``, ``gemini_cli``, and ``opencode`` use their existing backend configuration and reject this flag.
   * - ``--mcp-config``
     - ``—``
     - Path to an external MCP YAML file whose ``mcp_servers`` section is registered on the robot's toolkit for every run; supported by online planners (rejected by ``flash``). See :ref:`external-mcp-servers`.
   * - ``--no-images``
     - ``false``
     - Omit images from API planner requests. With ``--policy-mode code``, omit tool images from Python cell replies for every supported planner. With ``--context-strategy reconstructed_history``, ``--no-images`` omits all observation and tool images from model requests.
   * - ``--claude-code-max-budget-usd``
     - ``—``
     - Claude Code dollar budget; defaults to ``MAX_BUDGET_USD`` or 10.
   * - ``--output-dir``
     - ``—``
     - Artifact directory; the environment generates the default name.
   * - ``--record-trajectory``
     - ``false``
     - With ``api``, ``claude_code``, or ``codex``, record the task, model requests and responses, and tool calls. In evaluation mode, supported environments also record executed actions and their observations. See :doc:`flywheel` for collection and export.
   * - ``--memory-profile``
     - ``—``
     - Evaluation normally defaults to ``hf``. Exploration and WAM evaluation use ``local``. RPent ignores all ``--memory-*`` options with ``--policy-mode code``.
   * - ``--memory-dir``
     - ``—``
     - Local memory directory; use with the local profile or exploration.
   * - ``--memory-repo``
     - ``—``
     - HF dataset ID or URL with optional @revision; evaluation only.
   * - ``--explore``
     - ``false``
     - Enable exploration on supported environments.
   * - ``--tui``, ``-t``
     - ``false``
     - Enter instructions in the terminal; see :ref:`terminal-interaction`.
   * - ``--dashboard``
     - ``false``
     - Start a Dashboard session.
   * - ``--dashboard-host``
     - ``127.0.0.1``
     - Dashboard bind address.
   * - ``--dashboard-port``
     - ``0``
     - 0 selects an available port.
   * - ``--dashboard-language``
     - ``en``
     - ``en`` or ``zh-cn``.
   * - ``--verbose``
     - ``false``
     - Enable DEBUG logging.

Environment Options
-------------------

LIBERO selects tasks with ``--suite``, ``--task``, ``--seed``, and ``--libero-type``; when omitted, the variant uses ``LIBERO_TYPE`` if set, otherwise infers ``standard`` for base suites and ``pro`` for perturbation suites. RoboCasa365 and RoboTwin use ``--task-name``. Franka uses ``--task-id`` and ``--robot-config``. See :doc:`../simulators/libero`, :doc:`../simulators/robocasa`, :doc:`../simulators/robotwin`, :doc:`../real_world_robots/franka`, and :doc:`../real_world_robots/dual_franka` for details.

``--env-endpoint``, ``--am-endpoint``, and LIBERO’s ``--sam3-endpoint`` connect to existing environment, action-model (VLA or WAM), and SAM3 services respectively. RPent RPC addresses use ``[protocol://]host:port``, defaulting to ``http``. LingBot uses native WebSocket; see :doc:`../simulators/robotwin`. See :doc:`advanced_deployment` for GPU assignment and remote services.

``--am-backend`` selects one action model supported by the platform. LIBERO
defaults to ``pi05``; RoboTwin supports ``lingbot`` (default), ``fast-wam`` and
``uniwam``. VLA and WAM share
``--am-endpoint`` for existing workers, and ``--am-checkpoint``, ``--am-python``,
``--am-root`` and ``--am-cuda-device`` for local deployment. Explicit local
deployment options are rejected with an endpoint.
``--am-checkpoint`` supplies local weights or a service model identity as required
by the backend. For UniWAM, it selects the resource root described in
:doc:`../simulators/robotwin`. ``--am-python`` selects the provisioned model interpreter;
VLA defaults to the current interpreter. ``--am-root`` selects the working
directory, defaulting to the RPent checkout; Cosmos Policy requires its source
directory.

Cosmos Policy, Cosmos3 and Fast-WAM use the ``local`` memory profile with memory file tools and a
backend-specific directory; ``--memory-dir`` overrides it. WAM currently rejects
HF memory, Flash and exploration for these backends. UniWAM retains RoboTwin
exploration and memory selection; see :doc:`../simulators/robotwin`. See
:doc:`../development/add_action_model` for model launch options and supported pairs.

``--predict-future`` enables future-state/value outputs during local deployment.
Currently only Cosmos Policy supports this option; other backends reject it.
Configure it when starting the worker if connecting with ``--am-endpoint``.
RPent does not yet use these outputs for planning.

``--am-cuda-device`` selects the local model GPU independently of the simulator.
Local model deployment is supported by LIBERO, RoboTwin, RoboCasa, RoboDojo and
dual-Franka. Franka and YAM connect to externally deployed VLA services;
select their GPU when deploying the service.
LIBERO, RoboTwin, RoboCasa and RoboDojo use ``--env-cuda-device`` for the environment.
LIBERO, RoboDojo and dual-Franka use ``--sam3-cuda-device`` for local SAM3.
These services may share a GPU when memory permits. External endpoints
use the GPU configuration set when their services were started.
The original ``--cuda-device`` option remains a shared default for local services.
Per-service options take precedence, independent of argument order; without either
option, services inherit ``CUDA_VISIBLE_DEVICES``. For example,
``--cuda-device 0 --am-cuda-device 1`` starts the environment and SAM3 on GPU 0
and the WAM worker on GPU 1.
Standalone service commands retain their own ``--cuda-device`` where supported.
``rpent --robot libero --am-backend fast-wam --help`` groups connection,
local deployment and selected-model options. Model-specific options retain
their model prefix; options for another model are rejected. The action-model guide separates
one-time worker deployment from repeated task commands and includes examples
for both external services and workers started by RPent.

The following defaults apply to LIBERO; check each other environment’s ``--help`` for its defaults.

.. list-table::
   :header-rows: 1

   * - LIBERO option
     - Default
     - Meaning
   * - ``--seed``
     - ``0``
     - Environment random seed.
   * - ``--memory-version``
     - ``auto``
     - HF corpus: ``auto``, ``GPT_5.5_xhigh``, or ``GPT_6_astra_low``. See :doc:`memory`; explicit versions cannot be combined with local memory or exploration.
   * - ``--max-episode-steps``
     - ``10000``
     - Environment step limit, separate from the tool-call budget (``--max-turns``).

Action-Model Compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the current options in the left column for new commands. The right column
lists hidden aliases retained for existing commands; they do not appear in
``--help`` and write the same configuration fields as their current names.

Common deployment options use ``--am-*``. Model-specific options use
``--pi05-*``, ``--cosmos-*``, ``--cosmos3-*``, ``--fast-wam-*`` or ``--lingbot-*``.
Here ``fast-wam`` is the model name, distinct from the old generic ``--wam-*``
prefix.

.. list-table:: Model option names
   :header-rows: 1

   * - Current option
     - Compatibility alias (hidden)
   * - ``--am-backend``
     - ``--vla-backend``, ``--wam-backend``
   * - ``--am-endpoint``
     - ``--vla-endpoint``, ``--wam-endpoint``
   * - ``--am-checkpoint``
     - ``--vla-model-path``, ``--wam-checkpoint``
   * - ``--am-python``
     - ``--pi05-python``, ``--wam-python``
   * - ``--am-root``
     - ``--wam-root``
   * - ``--am-cuda-device``
     - ``--vla-cuda-device``, ``--wam-cuda-device``
   * - ``--pi05-repo-id``
     - ``--vla-repo-id``
   * - ``--cosmos-text-embeddings``
     - ``--wam-text-embeddings``
   * - ``--cosmos-cached-instructions-only``
     - ``--wam-cached-instructions-only``
   * - ``--fast-wam-config``
     - ``--wam-config``
   * - ``--fast-wam-dataset-stats``
     - ``--wam-dataset-stats``

Model-Service Environment Variables
-----------------------------------

Set the credentials and endpoint for your chosen planner in the launch shell.

.. list-table::
   :header-rows: 1

   * - Planner
     - API key
     - Endpoint
   * - ``api`` / Anthropic; ``claude_code``
     - ``ANTHROPIC_API_KEY``
     - ``ANTHROPIC_BASE_URL``
   * - ``api`` / OpenAI
     - ``OPENAI_API_KEY``
     - ``OPENAI_BASE_URL``
   * - ``api`` / Google
     - ``GOOGLE_API_KEY`` (preferred) or ``GEMINI_API_KEY``
     - ``GEMINI_BASE_URL``
   * - ``codex``
     - ``CODEX_API_KEY``
     - ``CODEX_BASE_URL``

See :doc:`configure_planner` for model selection, endpoint precedence, and local server examples.

Each environment reads its own resource variables, including LIBERO’s ``PI05_CHECKPOINT_PATH`` and ``SAM3_CHECKPOINT_PATH``, RoboCasa365’s ``ROBOCASA_ASSETS_PATH``, and RoboTwin’s ``ROBOTWIN_ASSETS_PATH`` and ``LINGBOT_MODEL_PATH``.

When using external MCP servers via ``--mcp-config``, ``MCP_CALL_TIMEOUT_S`` (positive number of seconds, default ``60``) sets the per-request timeout for tool discovery and tool calls. A server's ``timeout_s`` setting in YAML takes precedence over this variable (see :ref:`external-mcp-servers`).

Tool Evaluation
---------------

Use ``rpent tool-cases`` to export cases from trajectories recorded in
evaluation mode with ``--record-trajectory``. Run ``rpent tool-eval`` to
evaluate the tool on those cases. See :doc:`tool_evaluation` for supported
tools, example commands, and help reading the report.

.. _run-output-files:

Output Files
------------

Use ``--output-dir`` to choose where RPent saves a run's files. Each
environment supplies a default. For example, LIBERO uses
``logs/<timestamp>_<suite>_t<task>_s<seed>/`` under the repository root.

The table covers multiple environments. The files you get depend on the
environment, recording settings, and run outcome.

.. list-table::
   :header-rows: 1

   * - File or path
     - Purpose
   * - ``result.json``
     - The environment's run result. For LIBERO's success and validity fields, see :doc:`../simulators/libero`.
   * - ``transcript_*.json``
     - Planner conversation, tool calls, and completion information.
   * - ``code_policy/``
     - Submitted Python cells (``cell_*.py``), results (``cell_*.json``), and call log (``calls.jsonl``) for Code as Policy mode (``--policy-mode code``). See :ref:`code-as-policy-run-records`.
   * - ``trajectories/<task_id>/``
     - Task records and attachments saved by ``--record-trajectory``. Exploration records are under each ``sessions/session_*/`` directory. See :doc:`flywheel`.
   * - ``episode.mp4``
     - Episode video.
   * - ``run.log``
     - RPent process log.
   * - ``env_server.log`` / ``vla_server.log`` / ``wam_server.log`` / ``sam3_server.log``
     - Logs from environment and model servers started by this run.
   * - ``*_recipe.jsonl``
     - Action sequence exported by supported robots after a successful run in ``tools`` mode (``--policy-mode tools``); not generated for failed runs or under ``--policy-mode code``.
   * - ``states.json``
     - Internal ``EnvState`` manifest. Inspect states through the Dashboard or ``view_env_state``; callers should not parse this file directly.
   * - ``agentview_depth.npz/00.npz``
     - Example step artifact: the directory uses the logical artifact name and contains numbered steps such as ``00.npz`` and ``01.npz``.

Run-level files live at the output root; step observations live in their own subdirectories. Use the native success criterion documented for each environment; a recipe, video, or planner summary does not replace it.
