Add a Planner
=============

Planners call models, execute robot tools, and return task results. To add a
backend, subclass ``Planner`` for a custom API or SDK, or subclass ``AcpPlanner``
for a CLI that supports ACP (Agent Client Protocol) to reuse session execution
and interaction. Both paths use the RPent toolkit and require registration and
verification after implementation.

For a custom planner that uses GPT, see the optional
:ref:`DeepSeek Harness example <deepseek-runtime-bridge>`.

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

.. _planner-exploration-checks:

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

DeepSeek Harness (dsh) is an agent runtime that lets GPT models from the
``openai-codex`` provider call RPent's robot tools. To use its SDK, implement
the `Custom Planners`_ interface, then follow `Wire and Validate the Planner`_
to register the planner for the CLI.

.. _deepseek-harness-login:

Sign In and Check Your Model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From your RPent checkout, install the SDK and its test tools, then sign in
with a ChatGPT account.

.. code-block:: bash

   ./rpent-install.sh install infra-dsh infra-dev --venv .venv-dsh
   .venv-dsh/bin/rpent-dsh-login --dsh-home ~/.dsh

After you see ``Authorized.``, run this example with ``.venv-dsh/bin/python``.
Choose a model and reasoning effort your account supports. For the example
below, the offline check prints ``gpt-6.1-sol`` and the supported input types
(text and images). Your first live request confirms access to the model.

.. code-block:: python

   from rpent.planner.deepseek_config import preflight_configuration

   config = preflight_configuration(
       dsh_home="~/.dsh", model="gpt-6.1-sol", reasoning_effort="xhigh"
   )
   print(config["model"], config["input_modalities"])

Connect Your Robot's Tools
~~~~~~~~~~~~~~~~~~~~~~~~~~

These sketches fit inside your implementation of ``Planner.solve()``.
Use the ``toolkit``, ``system_prompt``, ``user_message``, and ``max_turns``
arguments to ``solve()`` and the ``config`` returned by preflight. For each
session, create a new output directory, :code:`session_dir`, for its tool log and
status file. Choose a writable local directory, :code:`attachment_dir`, for image
attachments. Use ``pathlib.Path`` objects for both paths.

To prepare the tool server, pass the robot's toolkit and the path for its
tool log:

.. code-block:: python

   from rpent.planner.deepseek_tools import ToolBoundary

   boundary = ToolBoundary(toolkit, session_dir / "tools.json")
   server = boundary.mcp_server()

Your planner creates a ``HarnessClient``, assigns a new ID to each session,
and subscribes to events for that ID. The ``send_task()`` helper sends the
task and returns the reason the turn ended, as reported by ``turn/end``.

.. code-block:: python

   def send_task(client, session_id, subscription, user_message):
       client.session_prompt(
           session_id, [{"type": "text", "text": user_message}],
           notification_subscription=subscription,
       )
       while True:
           notice = subscription.next()
           if notice.method == "session.event":
               event = notice.payload["event"]
               if event["type"] == "turn/end":
                   return event["data"]["reason"]

Define ``runtime_config()`` to tell the SDK where to reach the local tool
server and where the bridge should write the session status file,
``session_dir / "status.json"``.

.. dropdown:: Define the SDK configuration function ``runtime_config()``

   ``build_runtime_patch`` connects the SDK to the robot's MCP server and loads
   the bridge from the installed RPent package. When GPT requests several RPent
   tools, RPent runs them in sequence. The patch disables the built-in shell,
   file tools, subagents, and session telemetry. Set ``DSH_TELEMETRY_DISABLED="1"``
   in ``HarnessConfig(env=...)`` to turn off runtime telemetry as well.

   Adjust these settings for your robot and network.

   - Choose the tools the robot exposes. In ``bridge_config``, prefix their names
     with ``mcp__rpent__``, then supply the system prompt, expected model settings,
     and paths for the tool log and session status.
   - Set separate limits for model decisions and tool calls. In this example,
     ``maxSteps`` allows 100 decisions. Each tool call counts toward ``max_turns``,
     even when one decision requests several.
   - If you use a proxy, add loopback addresses to ``no_proxy`` in
     ``HarnessConfig(env=...)`` so the SDK can reach the local tool server.

   .. code-block:: python

      import json
      import os

      from deepseek_harness import HarnessConfig
      from rpent.planner.deepseek_config import build_runtime_patch


      def runtime_config(url):
          no_proxy = ",".join(filter(None, (
              os.getenv("no_proxy"), os.getenv("NO_PROXY"), "127.0.0.1,localhost,::1",
          )))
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
          return HarnessConfig(
              profile="sdk", dsh_home=config["dsh_home"], cwd=str(session_dir),
              patches=(str(patch_path),),
              env={
                  "no_proxy": no_proxy, "NO_PROXY": no_proxy,
                  "DSH_TELEMETRY_DISABLED": "1",
              },
          )

Start the tool server and initialize the client with its URL. Subscribe
before calling ``send_task()`` so the first session events reach the planner.
On exit, wait for active tools to stop before closing the subscription,
client, and server.

.. code-block:: python

   from contextlib import ExitStack
   from uuid import uuid4

   from deepseek_harness import HarnessClient

   with ExitStack() as services:
       toolkit.set_tool_budget(max_turns)
       services.callback(toolkit.set_tool_budget, None)
       services.callback(server.stop)
       try:
           url = server.start()
           client = HarnessClient(runtime_config(url))
           services.callback(client.close)
           client.start()
           client.initialize(
               cwd=str(session_dir), provider=config["provider"],
               model=config["model"], reasoning_effort=config["reasoning_effort"],
           )
           session_id = str(uuid4())
           subscription = client.subscribe_session_notifications(session_id)
           services.callback(subscription.close)
           turn_reason = send_task(client, session_id, subscription, user_message)
       finally:
           boundary.cancel_active_and_wait()

When ``turn_reason["kind"]`` is ``"error"``, fill in both planner result fields.

- Set ``PlannerResult.error`` to the SDK error message.
- Set ``PlannerResult.stop_reason`` to the ``stopReason`` value from ``status.json``
  if the bridge recorded a fault. Otherwise use ``"runtime_error"``.

``boundary.finish_result`` records a ``finish`` call accepted by the toolkit.
The environment determines whether the robot completed the task.
If ``boundary.execution_uncertain`` is ``True``, the action may already have
happened. If ``boundary.result_delivery_failed`` is ``True`` or the session's
``status.json`` reports ``tool_transport_error`` or ``image_pipeline_error``
in ``stopReason``, the model may be missing the tool result. In either case,
stop before issuing another action.

For exploration, record whether the :ref:`four conditions for starting a new
session <planner-exploration-checks>` hold in ``PlannerResult.stop_info``.

Run this test from your checkout. It uses a local mock model to call RPent's
test tools through DeepSeek Harness and checks that the model receives two
images in order at their original sizes. See the :ref:`full offline suite
<deepseek-runtime-tests>` for more tests.

.. code-block:: bash

   .venv-dsh/bin/python -m pytest -q tests/unit_tests/rpent/planner/runtime/test_deepseek_foundation.py -k prompt_allowlist_and_image_geometry

.. note::

   RPent uses version ``0.2.1rc2`` of the MIT-licensed ``deepseek-harness-sdk``
   and ``deepseek-harness-runtime-bin`` packages (see ``THIRD_PARTY_NOTICES.md``
   in the runtime for third-party notices). When upgrading, run the
   :ref:`offline tests <deepseek-runtime-tests>` with the new SDK and runtime
   and review any changes to the built-in plugins.
