.. 开发与扩展指南模板：复制本文件，替换所有 <...>，并删除这些注释。
.. 规则见 .agents/skills/docs/rules/development.md 和 rules/chinese.md。

<扩展或理解组件标题>
====================

<一段话说明要解决的工程问题、新增的内容以及接入后能完成什么任务。>

前置条件
--------

- 已安装开发与测试环境（``rpent install --infra dev --venv .venv-dev`` 会安装 ``dev`` 基础设施组件，包含核心 RPent、规划器层以及 pytest/docutils 等开发测试工具）。
- <所需的上游依赖、权重或仿真/硬件条件。>

扩展点与改动文件
----------------

.. list-table::
   :header-rows: 1

   * - 步骤
     - 文件
     - 契约说明
   * - 1
     - ``<path>``
     - <需要实现或注册的接口。>

最小端到端示例
--------------

<一句话说明示例展示的结果（如为示意代码请明确标出）。>

.. code-block:: python

   # 最小示例（按当前 main 分支接口编写）。

接口与生命周期说明
------------------

<按调用顺序说明输入、返回值与资源生命周期归属。>

本地验证
--------

运行目录边界检查、组件清单校验与离线 CPU 单元测试：

.. code-block:: bash

   ./tests/tooling/run.sh layout
   rpent check --all
   pytest tests/unit_tests/<area>/ -v
