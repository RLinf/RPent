记忆机制
========

具身智能体需要在多次运行间沉淀可复用的经验与动作序列，同时避免评测过程篡改共享语料。RPent 通过 ``MemoryManager``\ （``rpent/memory/manager.py``）组织各机器人的经验文件、控制读写权限并合并探索草稿。日常 CLI 命令和 Hugging Face 缓存配置见 :doc:`../guides/memory`。

目录结构与层级
--------------

Hugging Face 公开语料与本地评测目录采用同一套结构（默认本地根目录为 ``memory/<robot>/``，可用 ``--memory-dir`` 覆盖）：

.. code-block:: text

   <memory-root>/
   ├── MEMORY.md
   ├── global/
   ├── task-family/
   ├── task-specific/
   │   ├── <cell>.json
   │   ├── <cell>_recipe.jsonl
   │   └── <task_key>.md
   └── _internal/inbox/<cell>/

各机器人按需使用以下三层记忆：

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - 记忆层级
     - 保存内容
     - 复用范围
   * - 通用记忆（``global/``）
     - 跨任务通用规律与常见失败模式
     - 所有任务
   * - 任务族记忆（``task-family/``）
     - 在某一任务族中验证过的策略与注意事项
     - 同类任务及其变体
   * - 单任务记忆（``task-specific/``）
     - 单个任务的执行审计、动作序列与笔记
     - 仅当前任务

``MEMORY.md`` 是 ``global/`` 与 ``task-family/`` 的可选索引，并非独立层级。RoboCasa 的 HF 语料使用 ``global/GLOBAL_MEMORY.md``，本地语料可包含多份 ``global/*.md`` 文件。

访问权限
--------

启用记忆时，各工具包根据 ``RunConfig`` 构造 ``MemoryManager``：

- **评测模式**：对当前机器人的语料只读访问；规划器按需查阅相关笔记，无需在执行动作前读完所有文件。
- **探索模式**：保留只读权限，并将写权限限制在当前任务的草稿目录 ``_internal/inbox/<cell>/``。
- **机器人约束**：LIBERO 本地评测会校验语料存在；RoboCasa 要求通用记忆文件存在，且单任务 JSON 与 recipe 文件必须成对存在或成对缺失。

.. dropdown:: 迁移旧版记忆目录

   新版目录名为 ``task-specific/`` 与 ``task-family/``\ （任务族笔记使用 ``scope: task-family``，文件名形如 ``task-family_libero10_task_t2.md``，benchmark 的 ``suite`` 字段不变）。升级 RPent 时，将新版 HF 语料下载到空目录，并更新自有笔记中的索引和链接。未迁移的旧目录会直接报错而非静默忽略，记忆工具也不会暴露旧缓存路径。

探索与合并
----------

探索模式（``--explore``）会保存各轮尝试的状态与工具记录，并在 ``_internal/inbox/<cell>/`` 下生成带来源标记的经验草稿。运行器取得环境或操作员的成败判定后，调用 ``MemoryManager.merge_memory`` 合并草稿并刷新索引（任务审计记录与动作序列各自有独立的发布条件）。

- **仿真环境**：默认自动合并，传入 ``--no-auto-merge-memory`` 可保留草稿供人工审阅。
- **真实机器人**：双臂 Franka 默认关闭自动合并，依赖操作员判定结果。
- **手动合并与校验**：``rpent-memory merge --solved`` 直接信任调用方传入的成功标志，仅在确认真实任务成功后使用；``rpent-memory validate`` 只校验目录和文件格式，不验证任务是否成功。

同步与贡献
----------

``hf`` 模式从公开数据集 ``RLinf/RPent-memory`` 同步语料（LIBERO 按模型分目录，其他机器人使用 ``<robot>/``）。离线运行需要目标版本及 revision 的完整本地缓存（见 :doc:`../guides/memory`\ ）。

公开记忆由维护者审核发布。贡献经验时，在 RPent issue 中附上记忆文件、代码与模型版本、任务参数及成功证据；仓库不提供自动上传入口。
