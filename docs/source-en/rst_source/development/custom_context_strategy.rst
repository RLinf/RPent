.. _custom-context-strategy:

Custom Context Strategies
=========================

Under ``--policy-mode code``, non-native ``--context-strategy`` runs (such as
the built-in ``history_first`` strategy; see :ref:`code-as-policy-stateless`)
delegate per-turn prompt construction and tool-call control to a pluggable
``ContextStrategy``. Instead of hardcoding a single prompt layout, you can
implement your own strategy in Python and load it with
``--policy-mode code --context-strategy module:Class``.

.. note::

   Custom strategies require ``--policy-mode code`` and work with
   ``--planner api`` and ``--planner codex``.

Prerequisites
-------------

Before writing and running a custom ``ContextStrategy``, ensure you have:

- Installed ``rpent`` in your active Python environment and configured a supported planner (``api`` or ``codex``; see :doc:`../guides/configure_planner`).
- Configured the ``nono`` sandbox on Linux for ``--policy-mode code`` (see :ref:`code-as-policy-sandbox`).
- Placed your strategy module on ``PYTHONPATH`` (or installed it as a package) so ``module:Class`` can be imported at runtime.

Minimal Example: ``SlidingWindowStrategy``
------------------------------------------

Save the strategy below in ``my_pkg/strategies.py``. It keeps only the latest
``k`` executed cells from ``ctx.events.cells`` as structured ``assistant`` /
``tool`` item pairs, followed by the current observation. Because it emits
structured tool items, it declares ``Capability.FULL`` (compatible with ``api``
and ``codex`` via automatic structured item injection).

.. code-block:: python

   from __future__ import annotations

   from rpent.planner.context import (
       BaseContextStrategy, Capability, Decision, Item, Request,
       TextPart, ToolCallPart, ToolResultPart, TurnContext,
   )


   class SlidingWindowStrategy(BaseContextStrategy):
       name = "sliding_window"
       required_capability = Capability.FULL

       def __init__(self, k: int = 3) -> None:
           self.k = k

       def build_request(self, ctx: TurnContext) -> Request:
           items: list[Item] = [Item("user", (TextPart(ctx.task_prompt),))]
           recent = ctx.events.cells[-self.k :] if self.k > 0 else ()
           for cell in recent:
               cid = f"cell_{cell.cell_id}"
               items.extend([
                   Item("assistant", (ToolCallPart(cid, "python", {"code": cell.code}),)),
                   Item("tool", (ToolResultPart(cid, "python", {
                       "calls": list(cell.calls), "error": cell.error, "finished": cell.finished,
                   }, is_error=bool(cell.error)),)),
               ])
           obs = getattr(ctx.observation, "text", None) or str(ctx.observation)
           items.append(Item("user", (TextPart(f"Current observation:\n{obs}"),)))
           return Request(system=ctx.system_prompt, items=tuple(items))

       def on_tool_result(
           self, ctx: TurnContext, call: ToolCallPart, result: ToolResultPart
       ) -> Decision:
           if call.name == "request_scene_reset" or result.is_error:
               return Decision.END_TURN
           return Decision.CONTINUE

.. dropdown:: Example 2: Namespace Variable Inventory Strategy

   In long-horizon runs, models often waste a cell running ``dir()`` or
   ``globals()`` to check which Python variables survived. This strategy injects
   ``ctx.namespace_epoch`` and ``ctx.namespace_vars`` directly into every turn's
   request and marks the static task prompt with ``cache_boundary=True``. Using
   only ``"user"`` text items keeps ``required_capability = Capability.PROMPT_ONLY``,
   so it runs on both ``api`` and ``codex``.

   .. code-block:: python

      from __future__ import annotations

      from rpent.planner.context import (
          BaseContextStrategy,
          Capability,
          Item,
          Request,
          TextPart,
          TurnContext,
      )


      class NamespaceInventoryStrategy(BaseContextStrategy):
          name = "namespace_inventory"
          required_capability = Capability.PROMPT_ONLY

          def __init__(self, max_recent_cells: int = 5) -> None:
              self.max_recent_cells = max_recent_cells

          def build_request(self, ctx: TurnContext) -> Request:
              if ctx.namespace_vars is None:
                  vars_summary = "(unavailable)"
              elif not ctx.namespace_vars:
                  vars_summary = "(empty)"
              else:
                  vars_summary = ", ".join(ctx.namespace_vars)

              inventory = (
                  f"Sandbox namespace_epoch={ctx.namespace_epoch}; "
                  f"live namespace_vars=[{vars_summary}]"
              )
              recent = (
                  ctx.events.cells[-self.max_recent_cells :]
                  if self.max_recent_cells > 0
                  else ()
              )
              history_lines = [
                  f"cell {c.cell_id} (epoch={c.epoch}, error={c.error}): {c.code.strip()}"
                  for c in recent
              ]
              obs = getattr(ctx.observation, "text", None) or str(ctx.observation)
              sections = [
                  inventory,
                  "Recent cells:\n" + ("\n".join(history_lines) if history_lines else "(none)"),
                  f"Current observation:\n{obs}",
              ]
              if ctx.extra_instruction:
                  sections.append(f"Instruction:\n{ctx.extra_instruction}")

              return Request(
                  system=ctx.system_prompt,
                  items=(
                      Item("user", (TextPart(ctx.task_prompt, cache_boundary=True),)),
                      Item("user", (TextPart("\n\n".join(sections)),)),
                  ),
              )

Loading a Strategy
------------------

``load_strategy(spec)`` accepts ``"native"``, ``"history_first"``, or
``"module:Class"``. When given ``module:Class``, RPent imports ``module`` and
looks up ``Class``: if it is a class, RPent instantiates it with no arguments;
if it is already an instance with ``build_request``, RPent validates and uses
it directly.

Before running the LIBERO example below, install ``robot-libero`` and download
the LIBERO assets as described in :doc:`../get_started/quickstart` and
:doc:`../simulators/libero`. Replace ``openai:gpt-5.5`` with any model configured
under :doc:`../guides/configure_planner`. With ``SlidingWindowStrategy`` saved in
``my_pkg/strategies.py``, run it with:

.. code-block:: bash

   PYTHONPATH=. rpent --robot libero --libero-type standard \
     --suite libero_spatial --task 0 --seed 0 \
     --planner api --model openai:gpt-5.5 \
     --policy-mode code \
     --context-strategy my_pkg.strategies:SlidingWindowStrategy

Testing
-------

Validate a custom strategy offline before running a full simulator or robot episode.
For example, create ``tests/test_strategies.py`` at your project root and test
against ``validate_request`` and ``validate_capability``:

.. code-block:: python

   from rpent.planner.context import (
       Capability, ExecutionLimits, HistoryStore, ObservationSnapshot,
       TokenBudget, TurnContext, validate_capability, validate_request,
   )
   from my_pkg.strategies import SlidingWindowStrategy


   def test_sliding_window_validates() -> None:
       strategy = SlidingWindowStrategy(k=2)
       validate_capability(strategy, Capability.FULL)
       ctx = TurnContext(
           turn=1,
           task_prompt="Pick up the bowl.",
           system_prompt="You are a robot planner.",
           events=HistoryStore(),
           observation=ObservationSnapshot(state={"step": 0}),
           namespace_epoch=0,
           namespace_vars=(),
           limits=ExecutionLimits(max_turns=10, code_timeout_s=60.0, code_max_calls=16),
           budget=TokenBudget(window=32000),
           extra_instruction=None,
       )
       req = strategy.build_request(ctx)
       validate_request(req, max_input_tokens=ctx.budget.window)

Run your strategy tests with:

.. code-block:: bash

   PYTHONPATH=. pytest tests/test_strategies.py

The ``ContextStrategy`` Protocol
--------------------------------

Every strategy implements the ``rpent.planner.context.ContextStrategy``
protocol (or subclasses ``BaseContextStrategy`` for default implementations):

- ``name: str`` — non-empty identifier for logging and diagnostics.
- ``required_capability: Capability`` — minimum backend capability needed by
  the strategy (``PROMPT_ONLY`` or ``FULL``).
- ``defaults: StrategyDefaults`` — execution defaults (``max_turns``,
  ``code_timeout_s``, ``code_max_calls``, ``reasoning_effort``,
  ``codex_sandbox``). Required by ``load_strategy`` as a ``StrategyDefaults``
  instance (``BaseContextStrategy`` supplies an empty ``StrategyDefaults()``
  by default).
- ``build_request(self, ctx: TurnContext) -> Request`` *(required)* — builds
  the immutable ``Request(system=..., items=...)`` for the current turn.
- ``on_tool_result(self, ctx: TurnContext, call: ToolCallPart, result: ToolResultPart) -> Decision`` *(required)* —
  returns ``Decision.CONTINUE`` or ``Decision.END_TURN`` after each tool call
  (``BaseContextStrategy`` defaults to ``Decision.CONTINUE``). The host tool
  gate always ends the turn once a ``python`` cell is accepted; returning
  ``Decision.END_TURN`` lets a strategy stop earlier (for example, after a
  rejected call or operator tool).

Two optional hooks are provided on ``BaseContextStrategy`` (standalone
``ContextStrategy`` implementations may omit them or set them to ``None``; if
defined, they must be callable) for strategies that customize the system prompt
or recover from an input token overflow:

- ``adapt_system_prompt(self, system_prompt: str) -> str`` *(optional hook)* —
  transforms the rendered system prompt before it is sent to the backend
  (``BaseContextStrategy`` returns ``system_prompt`` unchanged by default).
- ``next_overflow_window(self, current_window: int, *, estimated_tokens: int | None = None) -> int | None`` *(optional hook)* —
  reactive overflow recovery hook called when a request exceeds the input token
  budget; return a smaller positive target window (``0 < next_window < current_window``)
  to retry building a tighter request, or ``None`` (the ``BaseContextStrategy``
  default) to fail immediately with ``token_window_exceeded``.

Backend-Independent ``Item`` Model and ``TurnContext``
------------------------------------------------------

Strategies construct a backend-independent ``Request(system: str, items: tuple[Item, ...])``
instead of backend-specific payloads. Each ``Item(role, parts)`` has a
``Role`` (``"user"``, ``"assistant"``, ``"tool"``, or ``"system"``—user
strategies must **not** emit ``"system"`` items; pass system instructions
via ``Request.system`` instead) and a tuple of immutable ``Part`` objects:

- ``TextPart(text, cache_boundary=False)`` — plain text; setting
  ``cache_boundary=True`` emits a prompt-cache breakpoint on backends that
  support caching (such as ``api`` via Pydantic AI ``CachePoint``).
- ``ImagePart(data, media_type="", label="")`` — binary image bytes; if
  ``media_type`` is omitted, it is inferred from ``data``.
- ``ToolCallPart(call_id, name, arguments)`` — model-emitted tool call.
- ``ToolResultPart(call_id, name, content=None, is_error=False)`` — host tool
  result paired to a ``ToolCallPart``.

``build_request`` receives an immutable ``TurnContext`` snapshot:

- ``events: HistoryStore`` — read-only view of execution history; do not
  mutate it or its records in place (for example, do not call
  ``append_cell``, ``append_note``, or ``append_operator_tool_call``, and do not
  modify ``CellRecord`` fields). ``cells`` holds executed Python cell records
  (``CellRecord``), ``notes`` holds text notes, ``tool_calls`` holds operator
  tool call records (``ToolCallRecord``), and ``entries`` interleaves all
  three in chronological order (with ``cell_count`` and ``total_entries`` also
  available).
- ``observation`` — current ``ObservationSnapshot`` (``state``, ``text``,
  ``images``, ``step_index``).
- ``namespace_epoch: int`` — monotonic counter incremented whenever the Python
  sandbox namespace resets.
- ``namespace_vars: tuple[str, ...] | None`` — sorted user-defined variable
  names alive in the Python worker, or ``None`` if unavailable.
- ``budget: TokenBudget`` — ``window`` is the per-turn input token limit and
  the source of ``max_input_tokens`` in ``validate_request``.
- ``limits: ExecutionLimits`` — ``max_turns``, ``code_timeout_s``,
  ``code_max_calls``, and ``wall_timeout_s`` (optional, defaults to ``None``).
- ``system_prompt: str``, ``task_prompt: str``, and ``extra_instruction: str | None``.
- ``turn: int``.
- ``output_dir: Path | None`` (optional, defaults to ``None``) — run output directory, or ``None`` if unset.

.. dropdown:: ``CellRecord`` Fields

   Each entry in ``ctx.events.cells`` is a ``CellRecord`` with the following
   fields:

   .. list-table:: ``CellRecord`` Fields
      :header-rows: 1
      :widths: 22 25 53

      * - Field
        - Type / Default
        - Description
      * - ``cell_id``
        - ``int``
        - Sequential 1-based identifier of the executed Python cell.
      * - ``turn``
        - ``int``
        - Planner turn index in which the cell was executed.
      * - ``code``
        - ``str``
        - Python source code submitted in the cell.
      * - ``epoch``
        - ``int`` (``0``)
        - Sandbox namespace epoch when the cell ran.
      * - ``namespace_reset``
        - ``bool`` (``False``)
        - Whether the Python namespace was reset before or during this cell.
      * - ``calls``
        - ``tuple[dict[str, Any], ...]`` (``()``)
        - Structured robot tool calls and return values recorded inside the cell.
      * - ``act_range``
        - ``tuple[int, int] | None`` (``None``)
        - Contiguous ``(start, end)`` action index span assigned by ``HistoryStore``.
      * - ``elapsed_s``
        - ``float`` (``0.0``)
        - Wall-clock execution time of the cell in seconds.
      * - ``stop_reason``
        - ``str`` (``"completed"``)
        - Outcome status (for example, ``"completed"``, ``"timed_out"``, or ``"error"``).
      * - ``error``
        - ``str | None`` (``None``)
        - Error message if the cell failed, or ``None`` on success.
      * - ``finished``
        - ``bool`` (``False``)
        - Whether the cell called ``robo.finish(...)``.
      * - ``assistant_note``
        - ``str | None`` (``None``)
        - Optional assistant text emitted alongside the cell, or ``None``.

.. dropdown:: Persisting Per-Turn Debug Artifacts (``ctx.output_dir``)

   Under ``--policy-mode code``, RPent already writes Python cell records and
   sandbox logs under ``<output-dir>/code_policy/`` (``cell_*.py``,
   ``cell_*.json``, ``calls.jsonl``, and ``worker.stderr.log``; see
   :ref:`code-as-policy-run-records`). When ``ctx.output_dir`` is set, a
   strategy can also persist its own per-turn debug snapshots directly inside
   ``build_request``:

   .. code-block:: python

      def build_request(self, ctx: TurnContext) -> Request:
          request = Request(
              system=ctx.system_prompt,
              items=(Item("user", (TextPart(ctx.task_prompt),)),),
          )
          if ctx.output_dir is not None:
              snap_dir = ctx.output_dir / "strategy_debug"
              snap_dir.mkdir(parents=True, exist_ok=True)
              (snap_dir / f"turn_{ctx.turn:04d}.txt").write_text(
                  f"epoch={ctx.namespace_epoch}\n", encoding="utf-8"
              )
          return request

Backend ``Capability`` Levels
-----------------------------

Different planner backends support different prompt structures: some only take
a flattened text prompt, while others preserve structured multi-turn
``assistant`` tool calls and ``tool`` results. Declaring
``required_capability`` lets RPent verify compatibility—and automatically select
the right backend mode—before a run starts.

``Capability`` is an ordered ``IntEnum``:

- ``Capability.PROMPT_ONLY`` (``0``) — ``codex`` (``CodexTextBackend``):
  flattens ``Request.items`` into a single turn prompt per ephemeral thread.
- ``Capability.FULL`` (``1``) — ``api`` (``ApiBackend``) and ``codex``
  (``CodexItemsBackend``, selected automatically when a strategy requires
  ``Capability.FULL``): preserve structured ``user``, ``assistant`` tool calls,
  and ``tool`` results via native API messages or Codex ``thread/inject_items``.

Before a run starts, ``validate_capability`` checks
``strategy.required_capability <= backend.capability`` and raises
``ContextCapabilityError`` if the selected backend cannot satisfy the
strategy.

Host Invariants (``validate_request``)
--------------------------------------

After ``build_request(ctx)`` returns, the driver calls ``validate_request`` to
enforce structural and budget invariants before any backend call:

1. **Non-empty items and parts** — ``Request.items`` and every ``Item.parts``
   must be non-empty; ``TextPart.text`` must be non-empty; ``ImagePart.data``
   and ``ImagePart.media_type`` must be non-empty (and ``ImagePart`` is only
   allowed in ``"user"`` or ``"tool"`` items).
2. **No system items** — ``role="system"`` is forbidden inside
   ``Request.items``; put system instructions in ``Request.system``.
3. **Strict call_id and name pairing** — ``ToolCallPart`` is only allowed in
   ``"assistant"`` items with unique, non-empty ``call_id`` and ``name``.
   ``ToolResultPart`` is only allowed in ``"tool"`` items, must have non-empty
   ``call_id`` and ``name``, and must match both a pending
   ``ToolCallPart.call_id`` and that call's ``name``. Every ``"tool"`` item
   must contain at least one ``ToolResultPart``, and every pending call must be
   resolved by immediately following ``"tool"`` item(s) before another role or
   the end of ``Request.items``.
4. **Trailing user or tool item** — the final item in ``Request.items`` must
   have ``role="user"`` or ``role="tool"``.
5. **Token budget** — ``estimate_request_tokens(request)`` must not exceed
   ``max_input_tokens``; otherwise ``InputTokenBudgetExceeded`` is raised and
   the run halts with ``token_window_exceeded``.

Troubleshooting
---------------

- **Capability mismatch at startup or turn start** (``ContextCapabilityError``).
  Your strategy declares ``required_capability = Capability.FULL``, while the
  active backend only provides ``Capability.PROMPT_ONLY`` (for example,
  ``CodexTextBackend`` when text-only transport is forced). Switch to
  ``--planner api`` or default ``--planner codex`` (which selects
  ``CodexItemsBackend`` automatically for ``Capability.FULL``), or emit only
  ``"user"`` text/image items and set ``Capability.PROMPT_ONLY``.
- **Run halts on token budget overflow** (``token_window_exceeded``).
  ``estimate_request_tokens`` exceeded the active ``--context-window`` budget.
  Trim or summarize older cells inside ``build_request``, implement
  ``next_overflow_window`` to retry with a tighter target window, pass
  ``--no-images``, or raise ``--context-window`` if your model supports it
  (see :doc:`../guides/cli` for ``--context-window`` and ``--no-images``).
- **Strategy import or validation fails** (``module:Class``).
  ``load_strategy`` raises ``ValueError`` (malformed spec or relative import),
  ``ModuleNotFoundError`` (module missing from ``PYTHONPATH``),
  ``AttributeError`` (class or instance missing from module), or ``TypeError``
  (missing required attributes ``name`` / ``required_capability`` /
  ``defaults``, missing required methods ``build_request`` /
  ``on_tool_result``, or non-callable optional hooks ``adapt_system_prompt`` /
  ``next_overflow_window``).
- **Runtime Python cell failure.** Inspect ``code_policy/cell_*.py``,
  ``code_policy/cell_*.json``, ``code_policy/calls.jsonl``, and
  ``code_policy/worker.stderr.log`` inside ``--output-dir`` (or per-turn debug
  snapshots written via ``ctx.output_dir``; see :ref:`code-as-policy-run-records`).
