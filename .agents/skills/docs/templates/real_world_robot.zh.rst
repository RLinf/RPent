.. 真实机器人指南模板：复制本文件，替换所有 <...>，并删除这些注释。
.. 规则见 .agents/skills/docs/rules/simulator.md 和 rules/chinese.md。

<机器人名称>
============

.. figure:: https://raw.githubusercontent.com/<org>/<repo>/<branch>/<path>
   :alt: <机器人名称> 硬件平台
   :width: 90%
   :align: center
   :figclass: rpent-robot-figure

   <图示说明，如有上游来源请注明出处。>

在 <机器人名称> 上部署 RPent，执行<任务类型>任务。

.. warning::

   每次真机运行前确认工作空间无障碍物，并确保急停按钮触手可及。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      <支持的 VLA/WAM 或解析式动作原语。>

   .. grid-item-card:: 规划器

      ``api``、``claude_code``、``codex``、``gemini_cli``、``opencode``

   .. grid-item-card:: 任务

      <支持的真机任务范围。>

   .. grid-item-card:: 硬件

      <机械臂控制器、相机、GPU 主机与网络连接。>

安装
----

先执行 ``uv tool install ./cli`` 安装 ``rpent`` 启动器（如已安装可跳过，详见 :doc:`../get_started/installation`），再用 ``--robot <name>`` 安装机器人环境：

.. code-block:: bash

   rpent install --robot <name> --venv .venv-<name>
   source .venv-<name>/bin/activate

标定与配置
----------

<相机标定步骤、``robots/<name>/config/`` 配置文件说明与控制器网络配置。>

验证基础运动
------------

<运行完整任务前的低幅度运动与夹爪连通性检查。>

运行任务
--------

.. code-block:: bash

   rpent --robot <robot_id> --robot-config robots/<name>/config/example.yaml --planner <planner>

查看结果与安全停止
------------------

<``--output-dir`` 产物说明、安全停止流程与人工复位要求。>
