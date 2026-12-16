Add a Planner
=============

Planners invoke language models, execute robot tools through ``Toolkit``, and
return a ``PlannerResult``. Add a custom API or SDK backend by subclassing
``Planner``, or wrap an ACP-compatible (Agent Client Protocol) CLI by
subclassing ``AcpPlanner``. Because tool schemas and prompt rendering stay
unchanged, adding a planner requires no robot or environment edits.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Dimension
     - Custom ``Planner``
     - ``AcpPlanner`` (ACP CLI)
   * - When to use
     - Direct Python API or vendor SDK backend
     - External CLI supporting ACP + HTTP MCP
   * - Base class & hook
     - ``rpent.planner.base.Planner`` (implement ``solve``)
     - ``rpent.planner.utils.acp.AcpPlanner`` (implement ``_create_session``)
   * - Registration
     - ``build_planner`` + ``CHECK_PLANNERS`` (and ``EXTERNALLY_CONFIGURED_PLANNERS`` if self-configured)
     - ``ACP_PLANNERS`` + ``build_planner`` + ``_check_acp``
   * - Reference implementation
     - ``rpent/planner/api_loop.py``
     - ``rpent/planner/gemini_cli.py``

1. Implement ``Planner`` (Custom API or SDK)
--------------------------------------------

Subclass ``Planner`` and implement ``solve``. The interface sketch below omits
model requests and the turn loop; see ``rpent/planner/api_loop.py`` for a
complete backend:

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
           # Execute each tool call through Toolkit:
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

Every ``Planner`` implementation must follow five rules:

1. Accept the rendered ``system_prompt`` and ``user_message``.
2. Read each tool's ``name``, ``description``, and ``input_schema`` from
   ``toolkit.list_tools()`` and execute calls through
   ``toolkit.execute_tool(name, arguments)``.
3. Convert ``ToolResult.to_text()`` and PNG bytes in ``ToolResult.images`` to
   the format expected by your model SDK.
4. Detect ``ToolResult.data.get("_finish")`` and stop when ``finish`` is called
   or ``max_turns`` / another limit is reached.
5. Return ``PlannerResult`` with finish data, transcript messages, usage stats,
   any error, ``stop_reason``, and ``stop_info``. Calling ``finish`` only ends
   planning; the environment or operator judges task success.

.. dropdown:: Exploration Continuation Contract (``stop_info``)

   Exploration (``--explore``) reuses the same live environment across
   sessions. After a cancellation or error, RPent starts a continuation session
   only when your planner sets all four ``stop_info`` flags to ``True``:

   .. list-table::
      :header-rows: 1
      :widths: 34 66

      * - ``stop_info`` flag
        - Meaning
      * - ``execution_certain``
        - The outcome of every dispatched robot action is known.
      * - ``result_delivery_complete``
        - All completed tool results have been delivered to the caller.
      * - ``cleanup_complete``
        - The previous planner session has finished cleanup.
      * - ``allow_new_session``
        - The planner permits reusing the environment for another session.

2. Implement ``AcpPlanner`` (ACP CLI Adapter)
---------------------------------------------

For a CLI that speaks ACP, subclass ``AcpPlanner`` from
``rpent/planner/utils/acp.py``, set ``backend`` and ``label``, and return an
``AcpSession`` from ``_create_session``. ``AcpPlanner`` handles session
lifecycle, event recording, connection probes, queued input, cancellation,
task-wide ``max_turns`` budgets, and process cleanup.

The sketch below assumes HTTP MCP plus ACP model and reasoning-effort
selectors; replace ``my-cli`` and configure CLI-specific tool permissions
before running (see ``rpent/planner/gemini_cli.py`` for a full adapter):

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

Adapter responsibilities:

- **MCP registration**: pass ``mcp_url`` to ``AcpSession``; the shared driver
  registers RPent's HTTP MCP server over ACP.
- **Tool permissions**: restrict the CLI to the registered RPent ``tool_names``.
- **Model & reasoning effort**: pass ``model`` and ``reasoning_effort`` to
  ``AcpSession`` only when the CLI exposes ACP model / ``thought_level``
  selectors; otherwise pass them through CLI config/flags.
- **Authentication**: reuse the CLI's native authentication setup.

3. Register and Verify
----------------------

Dashboard reuses the CLI-selected planner automatically, so register the
backend once:

- **Custom** ``Planner``: add a branch in ``build_planner``
  (``rpent/planner/base.py``). For online backends, add an entry with a
  diagnostic timeout and connection probe to ``CHECK_PLANNERS`` in
  ``rpent/planner/check.py`` (which also populates ``--planner`` CLI choices),
  and add self-configured CLI/SDK backends to
  ``EXTERNALLY_CONFIGURED_PLANNERS``.
- **ACP CLI adapter** (``AcpPlanner``): add the backend name and diagnostic
  timeout to ``ACP_PLANNERS`` in ``rpent/planner/check.py``, and wire its class
  in ``build_planner`` and ``_check_acp``. ``ACP_PLANNERS`` handles both online
  registration and external configuration automatically.

Add offline unit tests under ``tests/unit_tests/rpent/planner/`` covering tool
dispatch, text and PNG results, ``finish`` handling, ``max_turns`` budgets,
errors, queued input, cancellation, and cleanup:

.. code-block:: bash

   pytest tests/unit_tests/rpent/planner -v

Once offline tests pass, validate real model connectivity through the CLI (for
example ``rpent --robot libero --suite libero_spatial --task 0 --planner my_planner``).
See :doc:`interfaces` for ``Toolkit`` scheduling semantics and
:doc:`add_primitive` to expose new tools.
