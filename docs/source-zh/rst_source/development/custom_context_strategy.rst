.. _custom-context-strategy:

自定义上下文策略
================

RPent 的无状态规划循环将每轮提示词构建与工具调用控制交给可插拔的 ``ContextStrategy``\ 。无需修改框架代码，只需编写一个 Python 策略类并通过 ``--policy-mode code --context-strategy module:Class`` 即可加载运行。

.. note::

   自定义策略需搭配 ``--policy-mode code`` 使用，支持 ``--planner api``\ 、``--planner codex`` 和实验性的 ``--planner codex-items``\ 。

前置条件
--------

在编写并运行自定义 ``ContextStrategy`` 前，请确认：

- 已在当前 Python 环境中安装 ``rpent``\ ，并完成所选规划器（``api``\ 、``codex`` 或实验性 ``codex-items``\ ）的配置（详见 :doc:`../guides/configure_planner`\ ）。
- 已在 Linux 主机上为 ``--policy-mode code`` 配置好 ``nono`` 沙箱（详见 :ref:`code-as-policy-sandbox`\ ）。
- 策略所在模块已加入 ``PYTHONPATH``\ （或已作为 Python 包安装），以便运行时按 ``module:Class`` 导入。

``ContextStrategy`` 协议
------------------------

每个策略都需实现 ``rpent.planner.context.ContextStrategy`` 协议（或继承提供默认实现的 ``BaseContextStrategy``\ ）：

- ``name: str``\ ：非空策略名称，用于日志与诊断输出。
- ``required_capability: Capability``\ ：策略所需的最低后端能力级别（``PROMPT_ONLY`` 或 ``FULL``\ ）。
- ``defaults: StrategyDefaults``\ ：策略推荐的默认执行参数（``max_turns``\ 、``code_timeout_s``\ 、``code_max_calls``\ 、``reasoning_effort``\ 、``codex_sandbox``\ ）。
- ``build_request(ctx: TurnContext) -> Request``\ ：根据当前轮次状态构建不可变的 ``Request(system=..., items=...)``\ 。
- ``on_tool_result(ctx: TurnContext, call: ToolCallPart, result: ToolResultPart) -> Decision``\ ：在每次工具调用返回后返回 ``Decision.CONTINUE`` 或 ``Decision.END_TURN``\ 。需要注意，宿主工具门控在接收到一个合法的 ``python`` 代码单元后会自动结束本轮；返回 ``Decision.END_TURN`` 可让策略更早终止当前模型轮次（例如在拒绝调用或操作员工具后）。

通过 ``--context-strategy`` 加载
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``load_strategy(spec)`` 支持 ``"native"``\ 、``"history_first"`` 或 ``"module:Class"``\ 。传入 ``module:Class`` 时，RPent 会导入 ``module`` 并查找 ``Class``\ ：若是类，则以无参方式实例化；若已是带有 ``build_request`` 方法的实例，则直接校验并复用。

假设下方《示例 1》中的 ``SlidingWindowStrategy`` 保存在 ``my_pkg/strategies.py`` 中，可通过以下命令运行：

.. code-block:: bash

   PYTHONPATH=. rpent --robot libero --libero-type standard \
     --suite libero_spatial --task 0 --seed 0 \
     --planner api --model <provider:model> \
     --policy-mode code \
     --context-strategy my_pkg.strategies:SlidingWindowStrategy

中立 ``Item`` 模型与 ``TurnContext``
------------------------------------

策略构建与具体后端解耦的 ``Request(system: str, items: tuple[Item, ...])``\ 。每个 ``Item(role, parts)`` 包含 ``Role``\ （``"system"``\ 、``"user"``\ 、``"assistant"`` 或 ``"tool"``\ ）以及不可变的 ``Part`` 元组：

- ``TextPart(text, cache_boundary=False)``\ ：纯文本内容；将 ``cache_boundary=True`` 设为真可在支持提示词缓存的后端（如通过 Pydantic AI ``CachePoint`` 的 ``api``\ ）上插入缓存断点。
- ``ImagePart(data, media_type="", label="")``\ ：二进制图像字节；若省略 ``media_type``\ ，会自动根据 ``data`` 推断。
- ``ToolCallPart(call_id, name, arguments)``\ ：模型发出的工具调用。
- ``ToolResultPart(call_id, name, content=None, is_error=False)``\ ：宿主机返回的、与 ``ToolCallPart`` 配对的工具执行结果。

``build_request`` 接收不可变的 ``TurnContext`` 快照：

- ``events: HistoryStore``\ ：只读执行历史视图，提供 ``cells``\ 、``tool_calls``\ 、``notes``\ 、``entries``\ 、``cell_count`` 和 ``total_entries``\ 。
- ``observation``\ ：当前 ``ObservationSnapshot``\ （含 ``state``\ 、``text``\ 、``images``\ 、``step_index``\ ）。
- ``namespace_epoch: int``\ ：单调递增计数器，Python 沙箱命名空间重置时递增。
- ``namespace_vars: tuple[str, ...] | None``\ ：当前 Python 工作进程中存活的用户变量名（已排序），不可用时为 ``None``\ 。
- ``budget: TokenBudget``\ ：包含 ``window``\ 。
- ``limits: ExecutionLimits``\ ：包含 ``max_turns``\ 、``code_timeout_s``\ 、``code_max_calls`` 与 ``wall_timeout_s``\ 。
- ``system_prompt: str``\ 、``task_prompt: str`` 与 ``extra_instruction: str | None``\ 。
- ``turn: int``\ 。
- ``output_dir: Path | None``\ ：本次运行的输出目录，未设置时为 ``None``\ 。

.. note::

   ``ctx.output_dir`` 不为 ``None`` 时，策略可在 ``build_request`` 中直接保存逐轮调试快照：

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

后端 ``Capability`` 能力级别
----------------------------

``Capability`` 是有序的 ``IntEnum``\ ：

- ``Capability.PROMPT_ONLY``\ （``0``\ ）— ``codex``\ （``CodexTextBackend``\ ）：将 ``Request.items`` 扁平化为每个临时线程的单条轮次提示词。
- ``Capability.FULL``\ （``1``\ ）— ``api``\ （``ApiBackend``\ ）与 ``codex-items``\ （``CodexItemsBackend``\ ，实验性）：完整保留结构化的 ``user``\ 、``assistant`` 工具调用与 ``tool`` 结果条目（分别通过原生 API 消息或 Codex ``thread/inject_items`` 传入；其中 ``codex-items`` 已完成 ``codex app-server`` 协议层验证，端到端真实 LLM 实测仍在验证中）。

每轮开始前，\ ``validate_capability`` 会校验 ``strategy.required_capability <= backend.capability``\ ；若后端不满足要求，则抛出 ``ContextCapabilityError``\ 。

宿主机不变量校验（``validate_request``\ ）
------------------------------------------

``build_request(ctx)`` 返回后，驱动器会在调用后端前执行 ``validate_request`` 校验结构与预算不变量：

1. **条目与分片非空** — ``Request.items`` 及每个 ``Item.parts`` 均不能为空；``TextPart.text`` 不能为空字符串；``ImagePart.data`` 和 ``ImagePart.media_type`` 不能为空（且 ``ImagePart`` 仅允许出现在 ``"user"`` 或 ``"tool"`` 条目中）。
2. **禁止 system 条目** — ``Request.items`` 中禁止出现 ``role="system"``\ ，系统提示词必须放在 ``Request.system`` 中。
3. **严格的 call_id 与 name 配对** — ``ToolCallPart`` 仅允许出现在 ``"assistant"`` 条目中，且 ``call_id`` 和 ``name`` 必须非空、\ ``call_id`` 全局唯一。``ToolResultPart`` 仅允许出现在 ``"tool"`` 条目中，``call_id`` 和 ``name`` 必须非空，且必须同时匹配尚未关闭的 ``ToolCallPart.call_id`` 与对应调用的 ``name``\ ；每个 ``"tool"`` 条目至少包含一个 ``ToolResultPart``\ ，且所有待处理的工具调用必须在后续紧邻的 ``"tool"`` 条目中全部闭合，不能跨越其他角色或悬空到 ``Request.items`` 末尾。
4. **Token 预算检查** — ``estimate_request_tokens(request)`` 不能超过 ``max_input_tokens``\ ，否则抛出 ``InputTokenBudgetExceeded`` 并以 ``token_window_exceeded`` 终止运行。

示例 1：滑动窗口策略（<= 40 行代码）
------------------------------------

该策略仅保留 ``ctx.events.cells`` 中最近的 ``k`` 个已执行代码单元作为结构化的 ``assistant`` / ``tool`` 条目对，并在末尾附上当前观测。由于使用了结构化工具条目，策略声明 ``Capability.FULL``\ （适用于 ``api`` 和 ``codex-items``\ ）。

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
           if call.name == "python" and not result.is_error:
               return Decision.END_TURN
           return Decision.CONTINUE

示例 2：命名空间变量清单策略
----------------------------

在长程任务中，模型常常会额外提交一个单元执行 ``dir()`` 或 ``globals()`` 来确认哪些 Python 变量仍然存活。该策略直接将 ``ctx.namespace_epoch`` 与 ``ctx.namespace_vars`` 注入每轮请求，并在静态任务提示词上标记 ``cache_boundary=True``\ 。由于仅使用 ``"user"`` 文本条目，策略只需 ``Capability.PROMPT_ONLY``\ ，可在 ``api``\ 、``codex`` 与 ``codex-items`` 上通用。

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

测试与验证
----------

在接入真实仿真器或真机运行前，可先在本地离线验证自定义策略：

1. 构造包含 ``HistoryStore``\ 、``ExecutionLimits`` 与 ``TokenBudget`` 的 ``TurnContext``\ ，确认 ``validate_request(strategy.build_request(ctx), max_input_tokens=...)`` 通过校验。
2. 调用 ``validate_capability(strategy, backend_capability)`` 验证策略与目标后端的兼容性。
3. 运行上下文策略单元测试集，检查加载器、结构校验与后端适配器不变量：

.. code-block:: bash

   pytest tests/unit_tests/rpent/planner/context/
