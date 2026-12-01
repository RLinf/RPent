Add a Planner
=============

Planners call models, execute robot tools, and return task results. To add a
backend, subclass ``Planner`` for a custom API or SDK, or subclass ``AcpPlanner``
for a CLI that supports ACP (Agent Client Protocol) to reuse session execution
and interaction. Both paths use the RPent toolkit and require registration and
verification after implementation.

Custom Planners
----------------

Subclass ``Planner`` and implement ``solve`` for your model API or SDK.

The following interface sketch omits model requests and the tool loop; it is not a runnable implementation. See ``rpent/planner/api_loop.py`` for a complete backend.

.. code-block:: python

   # rpent/planner/my_planner.py
   from rpent.planner.base import Planner, PlannerResult

   class MyPlanner(Planner):
       def solve(
           self,
           *,
           system_prompt,
           user_message,
           toolkit,
           max_turns,
           input_queue=None,
           dashboard_interaction=None,
       ):
           tools = toolkit.list_tools()
           # Call the model with system_prompt, user_message, and tools.
           # Execute each tool call through this interface:
           tool_result = toolkit.execute_tool(tool_name, arguments)
           ...
           return PlannerResult(
               finish_result=finish_result,
               messages=messages,
               stats=stats,
               error=error,
               stop_reason=stop_reason,
               stop_info=stop_info,
           )

Any planner must:

1. Accept the rendered ``system_prompt`` and ``user_message``.
2. Read each tool's ``name``, ``description``, and ``input_schema`` from
   ``toolkit.list_tools()`` and execute
   tools with ``toolkit.execute_tool(name, arguments)``.
3. Convert ``ToolResult.to_text()`` and PNG bytes in ``ToolResult.images`` to the
   format expected by the model SDK.
4. Detect ``ToolResult.data.get("_finish")`` and stop according to
   ``max_turns`` and any other limits.
5. Return the finish state, messages, usage statistics, and any error in
   ``PlannerResult``.

A planner calls ``finish`` to request the end of a run. Record why
it stopped in ``stop_reason`` and let the environment judge success.

Exploration (``--explore``) reuses the same environment. If an action might
still be running, the next session could repeat it or act on an outdated
observation. After a cancellation or error, exploration can start another
session only if your planner confirms all four conditions in ``stop_info``
by setting each to ``True``.

- You know the outcome of every action (``execution_certain``).
- All tool results have been delivered (``result_delivery_complete``).
- The previous session has finished cleanup (``cleanup_complete``).
- The planner permits a new session (``allow_new_session``).

Because the RPent tool schemas and prompt-rendering path stay the same,
adding a planner does not require changes to tools or environment
servers. See :doc:`architecture` for the interface, and
:doc:`add_primitive` if you want to expose new tools to
your custom planner.

ACP CLI Adapters
----------------

If the CLI supports ACP, you can reuse ``AcpPlanner`` from
``rpent/planner/utils/acp.py``. Subclass it, set its ``backend`` and display
``label``, and implement ``_create_session`` to prepare the command, environment,
and tool policy and return an ``AcpSession``.

This interface sketch assumes the CLI supports HTTP MCP and ACP model and
reasoning-effort selectors. Replace the placeholder command ``my-cli`` and add
the CLI-specific tool permissions and turn-limit settings before using it.

.. code-block:: python

   # rpent/planner/my_cli.py
   from rpent.planner.utils.acp import AcpPlanner, AcpSession
   from rpent.planner.utils.agent_runtime import agent_environment

   class MyCliPlanner(AcpPlanner):
       backend = "my_cli"
       label = "My CLI"

       def _create_session(
           self,
           root,
           control,
           emit,
           stderr_path,
           *,
           mcp_url,
           tool_names,
           redact,
       ):
           env = agent_environment()
           # Configure the CLI through root or env to allow only the RPent
           # tools in tool_names and disable native model-turn limits.
           ...
           return AcpSession(
               command=["my-cli", "acp"],
               cwd=root,
               env=env,
               mcp_url=mcp_url,
               model=self._model,
               reasoning_effort=self._reasoning_effort,
               control=control,
               emit_event=emit,
               stderr_path=stderr_path,
               redact=redact,
           )

See ``rpent/planner/gemini_cli.py`` for a complete example using ACP for sessions
and HTTP MCP for RPent tools.

``AcpPlanner`` handles sessions, event recording, connection probes, queued input,
cancellation, and cleanup. Each adapter configures the following for its CLI:

- MCP registration: pass the address to ``AcpSession(mcp_url=...)``. The shared
  driver registers the HTTP MCP server through ACP.
- Tool permissions: use the CLI's configuration to allow only registered RPent tools.
- Model selection: pass a model ID to ``AcpSession`` only when using the CLI's
  ACP model selector.
- Authentication: reuse the CLI's authentication configuration.
- Reasoning effort: pass ``reasoning_effort`` to ``AcpSession`` for an ACP
  ``thought_level`` selector, or configure the CLI directly.

The shared driver enforces ``max_turns`` as a task-wide RPent tool-call budget.

Wire and Validate the Planner
-----------------------------

Once implemented, register the backend so RPent can construct it and check its
connection. Dashboard uses the planner selected on the command line, so it needs
no separate integration. Registration depends on the base class:

- Custom ``Planner``: add a construction branch in ``build_planner`` in
  ``rpent/planner/base.py``. For an online backend, register it in ``CHECK_PLANNERS``
  in ``rpent/planner/check.py`` with a diagnostic timeout and connection probe;
  the CLI derives its online planner choices from that list. If the CLI/SDK owns
  its provider configuration, also add it to ``EXTERNALLY_CONFIGURED_PLANNERS``.
- ``AcpPlanner`` adapter: add its name to ``ACP_PLANNERS`` in
  ``rpent/planner/check.py``, set its diagnostic timeout, and select its class in
  ``build_planner`` and ``_check_acp``. ``ACP_PLANNERS`` supplies online planner
  registration and external configuration handling.

After registration, use the test patterns in ``tests/unit_tests/rpent/planner/``
to verify tool dispatch, text and image results, actual ``finish`` calls, tool-call
budgets, errors, queued input, cancellation, and process cleanup offline. Once
those tests pass, validate real model connectivity separately.

.. _deepseek-runtime-bridge:

Use DeepSeek Harness in a Custom Planner
----------------------------------------

DeepSeek Harness lets GPT call your robot's RPent tools. If you are building
a custom planner, use the ``openai-codex`` provider to connect to GPT.
Register your planner as described above to make it available in the CLI.

.. _deepseek-harness-login:

Sign In and Check Your Model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run these commands from your RPent checkout:

.. code-block:: bash

   ./rpent-install.sh install infra-dsh --venv .venv-dsh
   .venv-dsh/bin/rpent-dsh-login --dsh-home ~/.dsh

When you see ``Authorized.``, run this example with ``.venv-dsh/bin/python``
to check the local model catalog and credential metadata. The example prints
the model and its input types without making a model request. Your first
successful live request confirms access to that model.

.. code-block:: python

   from rpent.planner.deepseek_config import preflight_configuration

   config = preflight_configuration(
       dsh_home="~/.dsh", model="gpt-6.1-sol", reasoning_effort="xhigh"
   )
   print(config["model"], config["input_modalities"])

Connect Your Robot's Tools
~~~~~~~~~~~~~~~~~~~~~~~~~~

In your adapter, pass the robot's toolkit and the path to a tool log file.
This sketch uses ``tools.json`` in the session output directory:

.. code-block:: python

   from rpent.planner.deepseek_tools import ToolBoundary

   boundary = ToolBoundary(toolkit, session_dir / "tools.json")
   server = boundary.mcp_server()

For each session, start a fresh SDK runtime with ``HarnessClient`` and
``HarnessConfig``, as shown below. Send the task once its tools are ready. If you cannot confirm an action's outcome or delivery of its result,
stop sending actions. On exit, close the runtime and call ``server.stop()``.

.. dropdown:: Start the SDK for your adapter (developers)

   ``build_runtime_patch`` connects the robot's MCP server to the SDK and
   loads ``deepseek_bridge.mjs`` from the installed RPent package. It disables
   the built-in shell, file tools, subagents and telemetry. It enables
   ``openai-codex`` in ``llm-pi-ai`` and uses native tools with one call at a time.

   This continues the adapter sketch above. Supply the session's system prompt
   and a local directory for image attachments. ``controlPath`` points to a
   file where the bridge reports session status.

   .. code-block:: python

      import json
      from deepseek_harness import HarnessClient, HarnessConfig
      from rpent.planner.deepseek_config import build_runtime_patch

      try:
          url = server.start()
          patch = build_runtime_patch(
              mcp_url=url, attachment_home=attachment_dir, tool_timeout_ms=60_000,
              bridge_config={
                  "toolNames": [f"mcp__rpent__{t.name}" for t in boundary.list_tools()],
                  "systemPrompt": system_prompt, "maxSteps": 100,
                  "expectedSelection": {
                      "provider": config["provider"], "model": config["model"],
                      "reasoningEffort": config["reasoning_effort"],
                  },
                  "toolLedgerPath": str(boundary.ledger_path),
                  "controlPath": str(session_dir / "status.json"),
              },
          )
          patch_path = session_dir / "sdk-patch.json"
          patch_path.write_text(json.dumps(patch))
          with HarnessClient(HarnessConfig(
              profile="sdk", dsh_home=config["dsh_home"], patches=(str(patch_path),)
          )) as client:
              client.initialize(cwd=str(session_dir), provider=config["provider"],
                                model=config["model"], reasoning_effort=config["reasoning_effort"])
      finally:
          server.stop()

   The patch connects ``@deepseek-ai/dsh-mcp-client`` to ``url`` over
   ``streamable-http``. It sets ``agents`` to an empty list and
   ``maxParallelToolCalls`` to 1 on ``agent-loop``, and adds ``rpentBridgeReady``
   to the ``inject`` list on ``sdk-jsonrpc-server`` so initialization waits
   for the tools. Submit tasks through the initialized client inside the
   ``with`` block.

   For a complete working setup, see
   ``tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py``.
   After following the :ref:`offline test setup <deepseek-runtime-tests>`,
   run this example to check that tool results and images reach the local mock model:

   .. code-block:: bash

      .venv-dsh/bin/python -m pytest -q tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py -k prompt_allowlist_and_image_geometry

.. note::

   RPent pins ``deepseek-harness-sdk`` and ``deepseek-harness-runtime-bin`` to
   ``0.2.1rc2``. Both use the MIT license. The runtime includes
   ``THIRD_PARTY_NOTICES.md``. Before upgrading, run the
   :ref:`offline tests <deepseek-runtime-tests>`. The plugin inventory check
   in ``test_deepseek_plugin_inventory.py`` detects changes to the SDK profile.
