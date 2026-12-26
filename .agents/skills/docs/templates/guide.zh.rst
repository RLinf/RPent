.. 使用指南模板：复制本文件，替换所有 <...>，并删除这些注释。
.. 规则见 .agents/skills/docs/rules/guide.md、rules/chinese.md 和 docs/STYLE_GUIDE.md。

<面向任务的指南标题>
====================

<一两句话说明本指南解决什么问题、何时使用。>

前置条件
--------

- 已按 :doc:`../get_started/installation` 安装对应组件环境（例如 ``./rpent-install.sh install robot-libero --venv .venv-libero``）。
- 已按 :doc:`configure_planner` 配置规划器凭证。
- <其他所需的权重、服务地址或硬件条件。>

<主流程操作标题>
----------------

<一句话说明主路径命令的作用：>

.. code-block:: bash

   rpent --robot <robot_id> --planner <planner> <关键参数>

常用可调参数（完整参数见 :doc:`cli`）：

- ``<flag>``：<作用与默认值>。

查看输出
--------

<说明 ``--output-dir`` 下生成的产物以及如何验证预期结果。>

常见问题
--------

- **<现象>**：<明确原因与解决方法>。
