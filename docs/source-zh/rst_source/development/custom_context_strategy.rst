.. _custom-context-strategy:

自定义上下文策略
================

在 ``--policy-mode code`` 下，非 ``native`` 的 ``--context-strategy`` 运行模式（例如内置的 ``history_first`` 策略，见 :ref:`code-as-policy-stateless`\ ）将每轮提示词构建与工具调用控制交给可插拔的 ``ContextStrategy``\ 。无需修改框架代码，只需编写一个 Python 策略类并通过 ``--policy-mode code --context-strategy module:Class`` 即可加载运行。

.. note::

   自定义策略需搭配 ``--policy-mode code`` 使用，支持 ``--planner api`` 与 ``--planner codex``\ 。

前置条件
--------

在编写并运行自定义 ``ContextStrategy`` 前，请确认：

- 已在当前 Python 环境中安装 ``rpent``\ ，并完成所选规划器（``api`` 或 ``codex``\ ）的配置（详见 :doc:`../guides/configure_planner`\ ）。
- 已在 Linux 主机上为 ``--policy-mode code`` 配置好 ``nono`` 沙箱（详见 :ref:`code-as-policy-sandbox`\ ）。
- 策略所在模块已加入 ``PYTHONPATH``\ （或已作为 Python 包安装），以便运行时按 ``module:Class`` 导入。

最小示例：\ ``SlidingWindowStrategy``
-------------------------------------

将下方策略保存到 ``my_pkg/strategies.py``\ 。该策略仅保留 ``ctx.events.cells`` 中最近的 ``k`` 个已执行代码单元作为结构化的 ``assistant`` / ``tool`` 条目对，并在末尾附上当前观测。由于使用了结构化工具条目，策略声明 ``Capability.FULL``\ （适用于 ``api`` 以及自动启用结构化条目注入的 ``codex``\ ）。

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

.. dropdown:: 示例 2：命名空间变量清单策略

   在长程任务中，模型常常会额外提交一个单元执行 ``dir()`` 或 ``globals()`` 来确认哪些 Python 变量仍然存活。该策略直接将 ``ctx.namespace_epoch`` 与 ``ctx.namespace_vars`` 注入每轮请求，并在静态任务提示词上标记 ``cache_boundary=True``\ 。由于仅使用 ``"user"`` 文本条目，策略只需 ``Capability.PROMPT_ONLY``\ ，可在 ``api`` 与 ``codex`` 上通用。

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

加载策略
--------

``load_strategy(spec)`` 支持 ``"native"``\ 、``"history_first"`` 或 ``"module:Class"``\ 。传入 ``module:Class`` 时，RPent 会导入 ``module`` 并查找 ``Class``\ ：若是类，则以无参方式实例化；若已是带有 ``build_request`` 方法的实例，则直接校验并复用。

运行下方 LIBERO 示例前，请先按 :doc:`../get_started/quickstart` 与 :doc:`../simulators/libero` 安装 ``robot-libero`` 并下载仿真资源，再将 ``openai:gpt-5.5`` 替换为 :doc:`../guides/configure_planner` 中已配置的模型。将上方的 ``SlidingWindowStrategy`` 保存在 ``my_pkg/strategies.py`` 后，可通过以下命令运行：

.. code-block:: bash

   PYTHONPATH=. rpent --robot libero --libero-type standard \
     --suite libero_spatial --task 0 --seed 0 \
     --planner api --model openai:gpt-5.5 \
     --policy-mode code \
     --context-strategy my_pkg.strategies:SlidingWindowStrategy

测试与验证
----------

在接入真实仿真环境或真机运行前，可先在本地离线验证自定义策略。例如在项目根目录创建 ``tests/test_strategies.py``\ ，使用 ``validate_request`` 和 ``validate_capability`` 校验策略：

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

运行策略测试：

.. code-block:: bash

   PYTHONPATH=. pytest tests/test_strategies.py

``ContextStrategy`` 协议
------------------------

每个策略都需实现 ``rpent.planner.context.ContextStrategy`` 协议（或继承提供默认实现的 ``BaseContextStrategy``\ ）：

- ``name: str``\ ：非空策略名称，用于日志与诊断输出。
- ``required_capability: Capability``\ ：策略所需的最低后端能力级别（``PROMPT_ONLY`` 或 ``FULL``\ ）。
- ``defaults: StrategyDefaults``\ ：策略默认执行参数（``max_turns``\ 、``code_timeout_s``\ 、``code_max_calls``\ 、``reasoning_effort``\ 、``codex_sandbox``\ ）。\ ``load_strategy`` 要求自定义实现提供 ``StrategyDefaults`` 实例（``BaseContextStrategy`` 默认提供空的 ``StrategyDefaults()``\ ）。
- ``build_request(self, ctx: TurnContext) -> Request``\ （必选）：根据当前轮次状态构建不可变的 ``Request(system=..., items=...)``\ 。
- ``on_tool_result(self, ctx: TurnContext, call: ToolCallPart, result: ToolResultPart) -> Decision``\ （必选）：在每次工具调用返回后返回 ``Decision.CONTINUE`` 或 ``Decision.END_TURN``\ （``BaseContextStrategy`` 默认返回 ``Decision.CONTINUE``\ ）。宿主工具门控在接收到一个合法的 ``python`` 代码单元后会自动结束本轮；返回 ``Decision.END_TURN`` 可让策略更早终止当前模型轮次（例如在拒绝调用或操作员工具后）。

以下两个可选钩子由 ``BaseContextStrategy`` 提供默认实现（独立的 ``ContextStrategy`` 实现可省略它们或将其设为 ``None``\ ；若已定义，则必须为可调用对象），用于定制系统提示词或从输入 token 溢出中恢复：

- ``adapt_system_prompt(self, system_prompt: str) -> str``\ （可选钩子）：在系统提示词发往后端前改写其内容（``BaseContextStrategy`` 默认原样返回 ``system_prompt``\ ）。
- ``next_overflow_window(self, current_window: int, *, estimated_tokens: int | None = None) -> int | None``\ （可选钩子）：响应式溢出恢复钩子，在请求超出输入 token 预算时触发；返回更小的正整数目标窗口（``0 < next_window < current_window``\ ，单位：token）即可尝试构建更精简的请求重试，返回 ``None``\ （``BaseContextStrategy`` 默认值）则直接以 ``token_window_exceeded`` 中止。

与后端无关的统一 ``Item`` 模型与 ``TurnContext``
------------------------------------------------

策略构建与具体后端解耦的 ``Request(system: str, items: tuple[Item, ...])``\ 。每个 ``Item(role, parts)`` 包含 ``Role``\ （``"user"``\ 、``"assistant"``\ 、``"tool"`` 或 ``"system"``\ ——注意用户策略\ **不得**\ 在 ``Request.items`` 中输出 ``"system"`` 条目，系统提示词请通过 ``Request.system`` 传入）以及不可变的 ``Part`` 元组：

- ``TextPart(text, cache_boundary=False)``\ ：纯文本内容；设置 ``cache_boundary=True`` 可在支持提示词缓存的后端（如通过 Pydantic AI ``CachePoint`` 的 ``api``\ ）上插入缓存断点。
- ``ImagePart(data, media_type="", label="")``\ ：二进制图像字节；若省略 ``media_type``\ ，会自动根据 ``data`` 推断。
- ``ToolCallPart(call_id, name, arguments)``\ ：模型发出的工具调用。
- ``ToolResultPart(call_id, name, content=None, is_error=False)``\ ：宿主机返回的、与 ``ToolCallPart`` 配对的工具执行结果。

``build_request`` 接收不可变的 ``TurnContext`` 快照：

- ``events: HistoryStore``\ ：只读执行历史视图，切勿原地修改该对象或其内部记录（例如不要调用 ``append_cell``\ 、``append_note`` 或 ``append_operator_tool_call``\ ，也不要改写 ``CellRecord`` 字段）。``cells`` 保存已执行的 Python 代码单元记录（``CellRecord``\ ），``notes`` 保存文本备注，``tool_calls`` 保存操作员工具调用记录（``ToolCallRecord``\ ），``entries`` 按时间顺序交错汇总上述三类记录（同时提供 ``cell_count`` 与 ``total_entries`` 便捷属性）。
- ``observation``\ ：当前 ``ObservationSnapshot``\ （含 ``state``\ 、``text``\ 、``images``\ 、``step_index``\ ）。
- ``namespace_epoch: int``\ ：单调递增计数器，Python 沙箱命名空间重置时递增。
- ``namespace_vars: tuple[str, ...] | None``\ ：当前 Python 工作进程中存活的用户变量名（已排序），不可用时为 ``None``\ 。
- ``budget: TokenBudget``\ ：\ ``window`` 表示单轮输入 token 上限，也是 ``validate_request`` 中 ``max_input_tokens`` 的来源。
- ``limits: ExecutionLimits``\ ：包含 ``max_turns``\ 、``code_timeout_s``\ 、``code_max_calls`` 与 ``wall_timeout_s``\ （可选，默认为 ``None``\ ）。
- ``system_prompt: str``\ 、``task_prompt: str`` 与 ``extra_instruction: str | None``\ 。
- ``turn: int``\ 。
- ``output_dir: Path | None``\ （可选，默认为 ``None``\ ）：本次运行的输出目录，未设置时为 ``None``\ 。

.. dropdown:: ``CellRecord`` 字段说明

   ``ctx.events.cells`` 中的每个元素都是一个 ``CellRecord``\ ，字段契约如下：

   .. list-table:: ``CellRecord`` 字段说明
      :header-rows: 1
      :widths: 22 25 53

      * - 字段
        - 类型 / 默认值
        - 说明
      * - ``cell_id``
        - ``int``
        - 已执行 Python 代码单元的顺序编号（从 1 开始）。
      * - ``turn``
        - ``int``
        - 执行该代码单元时的规划轮次索引。
      * - ``code``
        - ``str``
        - 该单元提交的 Python 源码。
      * - ``epoch``
        - ``int``\ （``0``）
        - 执行该单元时的沙箱命名空间代次。
      * - ``namespace_reset``
        - ``bool``\ （``False``）
        - 该单元执行前或执行期间是否发生过命名空间重置。
      * - ``calls``
        - ``tuple[dict[str, Any], ...]``\ （``()``）
        - 单元内记录的结构化机器人工具调用及返回值。
      * - ``act_range``
        - ``tuple[int, int] | None``\ （``None``）
        - ``HistoryStore`` 分配的连续动作索引区间 ``(start, end)``\ 。
      * - ``elapsed_s``
        - ``float``\ （``0.0``）
        - 单元执行的墙钟耗时（秒）。
      * - ``stop_reason``
        - ``str``\ （``"completed"``）
        - 结束状态（如 ``"completed"``\ 、``"timed_out"`` 或 ``"error"``）。
      * - ``error``
        - ``str | None``\ （``None``）
        - 单元失败时的错误信息，成功时为 ``None``\ 。
      * - ``finished``
        - ``bool``\ （``False``）
        - 单元内是否调用了 ``robo.finish(...)``\ 。
      * - ``assistant_note``
        - ``str | None``\ （``None``）
        - 随单元附带的助手文本备注，无则为 ``None``\ 。

.. dropdown:: 保存逐轮调试产物（``ctx.output_dir``\ ）

   在 ``--policy-mode code`` 下，RPent 已默认将 Python 代码单元记录与沙箱日志写入 ``<output-dir>/code_policy/``\ （包括 ``cell_*.py``\ 、``cell_*.json``\ 、``calls.jsonl`` 与 ``worker.stderr.log``\ ，详见 :ref:`code-as-policy-run-records`\ ）。``ctx.output_dir`` 不为 ``None`` 时，策略还可在 ``build_request`` 中直接保存自定义逐轮调试快照：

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

后端 ``Capability`` 级别
------------------------

不同规划器后端支持的提示词结构不同：有的后端仅接受扁平文本提示词，有的后端则支持多轮结构化的 ``assistant`` 工具调用与 ``tool`` 返回条目。策略通过声明 ``required_capability``\ ，让 RPent 在运行前完成兼容性校验，并自动选择匹配的后端模式。

``Capability`` 是有序的 ``IntEnum``\ ：

- ``Capability.PROMPT_ONLY``\ （``0``\ ）：\ ``codex``\ （``CodexTextBackend``），将 ``Request.items`` 扁平化为单条提示词并提交到临时线程。
- ``Capability.FULL``\ （``1``\ ）：\ ``api``\ （``ApiBackend``）与 ``codex``\ （策略要求 ``Capability.FULL`` 时自动启用 ``CodexItemsBackend``），完整保留结构化的 ``user``\ 、``assistant`` 工具调用与 ``tool`` 结果条目（分别通过原生 API 消息或 Codex ``thread/inject_items`` 传入）。

在运行开始前，\ ``validate_capability`` 会校验 ``strategy.required_capability <= backend.capability``\ ；若后端不满足要求，则抛出 ``ContextCapabilityError``\ 。

宿主侧不变量校验（``validate_request``\ ）
--------------------------------------------

``build_request(ctx)`` 返回后，驱动器会在调用后端前执行 ``validate_request`` 校验结构与预算不变量：

1. **条目与分片非空：**\ ``Request.items`` 及每个 ``Item.parts`` 均不能为空；``TextPart.text`` 不能为空字符串；``ImagePart.data`` 和 ``ImagePart.media_type`` 不能为空（且 ``ImagePart`` 仅允许出现在 ``"user"`` 或 ``"tool"`` 条目中）。
2. **禁止 system 条目：**\ ``Request.items`` 中禁止出现 ``role="system"``\ ，系统提示词必须放在 ``Request.system`` 中。
3. **严格的 call_id 与 name 配对：**\ ``ToolCallPart`` 仅允许出现在 ``"assistant"`` 条目中，``call_id`` 与 ``name`` 均不能为空且 ``call_id`` 须全局唯一。``ToolResultPart`` 仅允许出现在 ``"tool"`` 条目中，``call_id`` 与 ``name`` 不能为空且须与未闭合的 ``ToolCallPart`` 一一对应；每个 ``"tool"`` 条目至少包含一个 ``ToolResultPart``\ ，且所有未闭合的调用必须在紧随其后的 ``"tool"`` 条目中全部返回，不能跨越其他角色或悬空至列表末尾。
4. **末尾条目角色限制：**\ ``Request.items`` 的最后一条必须为 ``role="user"`` 或 ``role="tool"``\ 。
5. **Token 预算检查：**\ ``estimate_request_tokens(request)`` 不能超过 ``max_input_tokens``\ ，否则抛出 ``InputTokenBudgetExceeded`` 并以 ``token_window_exceeded`` 终止运行。

常见问题排查
------------

- **启动或轮次开始时能力不匹配**\ （``ContextCapabilityError``）。策略声明了 ``required_capability = Capability.FULL``\ ，而当前后端仅支持 ``Capability.PROMPT_ONLY``\ （例如显式指定了纯文本传输的 ``CodexTextBackend``\ ）。请改用 ``--planner api`` 或默认 ``--planner codex``\ （要求 ``Capability.FULL`` 时会自动启用 ``CodexItemsBackend``\ ），或将策略改为仅输出 ``"user"`` 文本/图像条目并声明 ``Capability.PROMPT_ONLY``\ 。
- **运行因超出 token 预算而中止**\ （``token_window_exceeded``）。``estimate_request_tokens`` 超出了当前 ``--context-window`` 预算。可在 ``build_request`` 中裁剪或摘要早期代码单元、实现 ``next_overflow_window`` 返回更小的重试目标窗口、传入 ``--no-images``\ ，或在模型支持时调高 ``--context-window``\ （``--context-window`` 与 ``--no-images`` 参数说明见 :doc:`../guides/cli`\ ）。
- **策略导入或校验失败**\ （``module:Class``）。``load_strategy`` 会按错误类型抛出异常：spec 格式非法或使用相对导入时抛出 ``ValueError``\ ；模块不在 ``PYTHONPATH`` 中时抛出 ``ModuleNotFoundError``\ ；模块中找不到对应类或实例时抛出 ``AttributeError``\ ；缺少必需属性（``name``\ 、``required_capability``\ 、``defaults``\ ）、缺少必需方法（``build_request``\ 、``on_tool_result``\ ），或可选钩子（``adapt_system_prompt``\ 、``next_overflow_window``\ ）不可调用时抛出 ``TypeError``\ 。
- **运行期 Python 代码单元异常。** 可查看 ``--output-dir`` 下的 ``code_policy/cell_*.py``\ 、``code_policy/cell_*.json``\ 、``code_policy/calls.jsonl`` 与 ``code_policy/worker.stderr.log``\ （或通过 ``ctx.output_dir`` 保存的逐轮调试快照，详见 :ref:`code-as-policy-run-records`\ ）。
