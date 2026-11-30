Command-Line Reference
======================

Run ``rpent --robot <name> --help`` for the full options of an environment. RPent supplies shared options; each environment adds task selection, resource paths, and service settings.

.. code-block:: bash

   rpent --help
   rpent --robot libero --help
   rpent --robot robocasa --help
   rpent --robot robotwin --help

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
     - RPent tool-call budget for the whole task. Follow-up messages and interrupts do not reset it; see :ref:`planner-limits`.
   * - ``--max-tokens``
     - ``8192``
     - ``api`` only: token limit per model response.
   * - ``--reasoning-effort``
     - ``api``: ``high``; ``claude_code``, ``codex``, ``gemini_cli``, ``opencode``: ``none``
     - Reasoning effort for online planners:
       ``none``, ``low``, ``medium``, ``high``, or ``xhigh``, subject to backend
       and model support. Disabling reasoning reduced the
       average runtime from approximately 13.2 to 7.9 minutes (about 40%) in our
       LIBERO Pro Long evaluations. Higher effort may improve task success rate
       but can also increase task duration.
   * - ``--planner-timeout-s``
     - ``—``
     - Wall-clock timeout in seconds for online planner runs (interactive API/Claude terminal sessions are exempt). Defaults to ``CODEX_TIMEOUT_S`` (``codex`` only), ``GEMINI_CLI_TIMEOUT_S`` (``gemini_cli`` only), ``CELL_TIMEOUT_S``, or ``1200``.
   * - ``--codex-sandbox``
     - ``full-access``
     - Codex shell sandbox: ``read-only``, ``workspace-write``, or ``full-access``. Other planners ignore this flag.
   * - ``--base-url``
     - ``—``
     - ``api`` only: override the model endpoint. ``claude_code``, ``codex``, ``gemini_cli``, and ``opencode`` use their existing backend configuration and reject this flag.
   * - ``--mcp-config``
     - ``—``
     - Path to an external MCP YAML file whose ``mcp_servers`` section is registered on the robot's toolkit for every run; supported by online planners (rejected by ``flash``). See :ref:`external-mcp-servers`.
   * - ``--no-images``
     - ``false``
     - ``api`` only: omit images from model requests.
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
     - Evaluation normally defaults to ``hf``; exploration and WAM evaluation use ``local``.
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
backend-specific directory; ``--memory-dir`` overrides it. These backends reject
HF memory, Flash, and exploration. UniWAM retains RoboTwin
exploration and memory selection; see :doc:`../simulators/robotwin`. See
:doc:`../development/add_action_model` for model launch options and supported pairs.

``--predict-future`` enables future-state/value outputs during local deployment.
Only Cosmos Policy supports this option; other backends reject it.
Configure it when starting the worker if connecting with ``--am-endpoint``.
RPent does not yet use these outputs for planning.

Local services can share a GPU when memory permits, or bind to separate GPUs with per-service flags:

- ``--am-cuda-device``: local model GPU (supported by LIBERO, RoboTwin, RoboCasa, RoboDojo, and dual-Franka).
- ``--env-cuda-device``: local simulator GPU (LIBERO, RoboTwin, RoboCasa, and RoboDojo).
- ``--sam3-cuda-device``: local SAM3 GPU (LIBERO, RoboDojo, and dual-Franka).

``--cuda-device`` remains a shared default for local services, while per-service
options take precedence regardless of argument order; without either option,
services inherit ``CUDA_VISIBLE_DEVICES`` (for example,
``--cuda-device 0 --am-cuda-device 1`` starts the environment and SAM3 on GPU 0
and the WAM worker on GPU 1). External endpoints—including Franka and YAM VLA
services—use the GPU configured when those services were started, and standalone
service commands retain their own ``--cuda-device`` where supported.

``rpent --robot libero --am-backend fast-wam --help`` groups connection,
local deployment, and selected-model options. Model-specific options retain
their model prefix, and options for another model are rejected. The action-model
guide separates one-time worker deployment from repeated task commands and
includes examples for both external services and workers started by RPent.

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
     - ``ANTHROPIC_API_KEY`` (``claude_code`` also accepts ``ANTHROPIC_AUTH_TOKEN``)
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

See :doc:`configure_planner` for model selection, endpoint precedence, and local server examples. Use ``rpent-install`` (or ``./rpent-install.sh`` from a fresh checkout) to create and diagnose component environments (see :doc:`../get_started/installation`), ``rpent-check-llm`` for connectivity checks, and ``rpent-memory`` (which requires ``--memory-dir`` explicitly with no implicit default) for the operations in :doc:`memory`.

Each environment reads its own resource variables, including LIBERO’s ``PI05_CHECKPOINT_PATH`` and ``SAM3_CHECKPOINT_PATH``, RoboCasa365’s ``ROBOCASA_ASSETS_PATH``, and RoboTwin’s ``ROBOTWIN_ASSETS_PATH`` and ``LINGBOT_MODEL_PATH``.

When using external MCP servers via ``--mcp-config``, ``MCP_CALL_TIMEOUT_S`` (positive number of seconds, default ``60``) sets the per-request timeout for tool discovery and tool calls. A server's ``timeout_s`` setting in YAML takes precedence over this variable (see :ref:`external-mcp-servers`).

.. _run-output-files:

Output Files
------------

``--output-dir`` selects the run directory. RPent claims the directory by creating ``run.json`` exclusively and rejects reuse of a directory that already contains ``run.json`` with ``already records a run`` (a non-empty directory without ``run.json`` logs a warning). Without ``--output-dir``, LIBERO writes to ``logs/<timestamp>_<suite>_t<task>_s<seed>/`` under the repository; other environments describe their directory names on their own pages.

The table uses LIBERO as an example. Files depend on the environment, recording, and run outcome.

.. list-table::
   :header-rows: 1

   * - File or path
     - Purpose
   * - ``run.json``
     - Run manifest: installation snapshot, output artifact paths, ``error`` / ``artifact_error``, and unified verdict fields (``accepted``, ``retryable``, ``failure_category``, ``stop_reason``, ``truth_source``).
   * - ``transcript.json``
     - Planner conversation, tool calls, ``recipe_tag``, ``environment_success``, verdict fields, and completion status.
   * - ``trajectories/<task_id>/``
     - Task records and attachments saved by ``--record-trajectory``. Exploration records are under each ``sessions/session_*/`` directory. See :doc:`flywheel`.
   * - ``episode.mp4``
     - Episode video.
   * - ``run.log``
     - RPent process log.
   * - ``env_server.log`` / ``vla_server.log`` / ``wam_server.log`` / ``sam3_server.log``
     - Logs from environment and model servers started by this run.
   * - ``*_recipe.jsonl``
     - Action sequence exported from a successful task; failed runs may not produce this file.
   * - ``states.json``
     - Internal ``EnvState`` manifest. Inspect states through the Dashboard or ``view_env_state``; callers should not parse this file directly.
   * - ``agentview_depth.npz/00.npz``
     - Example step artifact: the directory uses the logical artifact name and contains numbered steps such as ``00.npz`` and ``01.npz``.

Run-level files live at the output root; step observations live in their own subdirectories. Use the native success criterion documented for each environment; a recipe, video, or planner summary does not replace it.

.. _cli-exit-codes:

Exit Codes
----------

Evaluation runs map the unified verdict recorded in ``run.json`` to the process exit status:

.. list-table::
   :header-rows: 1

   * - Code
     - Meaning
   * - ``0``
     - The environment or operator verdict accepted the run (``accepted: true``) with no ``artifact_error``.
   * - ``1``
     - The task failed (``accepted: false``), the run had no verdict with a planner/runtime error (``accepted: null`` and non-null ``error``), or writing run artifacts failed (``artifact_error``).
   * - ``75``
     - The run finished cleanly without a verdict (``accepted: null``, ``error: null``, no ``artifact_error``, ``retryable: true``) — for example, a hidden-success benchmark or an unjudged real-robot evaluation — and may be retried or graded externally.

Exploration runs (``--explore``) publish a corpus rather than an evaluation verdict, so they exit ``0`` unless a planner, runtime, or artifact error occurred (``1``).
