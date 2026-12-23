.. _lento-mode:

使用 Lento 模式
================

Lento 模式下，无状态规划器直接用 Python 控制机器人，不需要动作模型。规划器每轮写一段 Python 代码片段，用 ``data.*`` 读取观测，用 ``robo.*`` 控制机器人。Molmo 在相机图像中定位目标，FastPerception 可选地维护语义地图；可选的异步观察器在后台查看机器人状态，必要时中断当前代码片段，让规划器重新规划。

用 ``--planner stateless --policy-mode code --code-api lento`` 选择 Lento 模式。\ :doc:`PyRUA 模式 <pyrua>` 同样执行规划器编写的 Python 代码，但使用 ``api``、``claude_code``、``codex``、``gemini_cli`` 或 ``opencode`` 规划器和各机器人默认的工具。

.. _lento-supported:

支持的机器人和仿真环境
----------------------

下表各页面包含安装步骤和完整的运行命令。

.. list-table::
   :header-rows: 1

   * - 机器人或仿真环境
     - 如何选择 Lento
   * - :doc:`VLABench <../simulators/vlabench>`、\ :doc:`RoboPaint <../simulators/robopaint>` 和 :doc:`RoboColiseum <../simulators/robocoliseum>`
     - 只支持 Lento 一种模式，页面中的运行命令即为 Lento 运行。
   * - :ref:`RoboCasa365 <robocasa-lento>`、\ :ref:`RoboTwin <robotwin-lento>`、\ :ref:`RoboDojo <robodojo-lento>` 和 :ref:`RoboLab <robolab-lento>`
     - 添加 ``--code-api lento``\ 。默认的 ``--code-api default`` 使用动作模型流程。
   * - :doc:`单臂 Franka（原生 FR3） <../real_world_robots/franka_lento>`
     - 在机器人主机上运行启动器，由它在 GPU worker 上启动 Lento。

.. _lento-prepare:

准备沙箱和推理服务
------------------

首次运行前，在规划器所在主机上完成以下准备：

#. 按 :ref:`pyrua-sandbox` 安装 ``nono``\ 。Lento 的每段 Python 代码都在该沙箱中执行。
#. 按 `RUAInfer 快速开始 <https://rlinf.github.io/RUAInfer/zh/rst_source/get_started/quickstart.html>`_ 启动 RUAInfer 服务，并用 ``--ruainfer-url`` 传入其地址。RPent 会从该服务读取可用的推理服务。
#. 确认服务提供本次运行用到的角色：

.. code-block:: bash

   export RUAINFER_URL=http://127.0.0.1:18080
   rpent check-inference --ruainfer-url "$RUAINFER_URL" --roles planner observer grounder segmenter

每个角色都应显示 ``[OK]``\ 。运行用不到的角色可从 ``--roles`` 中删去：

.. list-table::
   :header-rows: 1

   * - 角色
     - 服务
     - 使用场景
   * - ``planner``
     - 规划模型
     - ``--stateless-backend api``
   * - ``observer``
     - 视觉模型
     - 异步观察器
   * - ``grounder``
     - Molmo
     - ``--pointing-mode molmo`` 和 ``robo.ground``
   * - ``segmenter``
     - FastPerception
     - ``--map``

使用 ``--stateless-backend codex`` 时，规划器通过 :ref:`Codex <planner-codex>` 登录，不使用 ``planner`` 角色。不经 RUAInfer、直接使用模型 API 时，见 :ref:`planner-stateless-api`\ 。

.. _lento-flags:

调整运行参数
------------

以下参数在上述七个仿真环境中含义相同。某个仿真环境不支持某参数或默认值不同时，在其页面中说明。

.. list-table::
   :header-rows: 1

   * - 参数
     - 作用
   * - ``--stateless-backend``
     - ``codex``\ （默认）通过 Codex 运行规划器；``api`` 调用 ``planner`` 角色。
   * - ``--pointing-mode``
     - ``molmo``\ （默认）用 ``grounder`` 角色定位目标。支持 ``none`` 的仿真环境在该模式下不提供 ``robo.ground``\ ，\ ``robo.move_pose`` 改用 ``xyz``\ 。RoboLab 始终使用 Molmo，不接受该参数。
   * - ``--map`` / ``--no-map``
     - 开启或关闭语义地图（默认开启；RoboPaint 不支持 ``--map``\ ）。使用 ``--no-map`` 时，\ ``data.state()`` 返回的 ``semantic_map`` 为 ``None``\ 。
   * - ``--async-observer`` / ``--no-async-observer``
     - 开启或关闭异步观察器。只要 RPent 能从 RUAInfer 或 ``--observer-url`` 与 ``--observer-model`` 得到观察器地址和模型，就会自动开启异步观察器，除非传入 ``--no-async-observer``\ 。
   * - ``--max-cells``
     - 每局最多执行的 Python 代码片段数（默认 ``120``\ ，RoboPaint 默认 ``800``\ ）。

开启 Molmo 定位却没有配置定位服务，或开启语义地图却没有配置分割服务时，运行会在启动阶段停止。

.. dropdown:: 可选：直接指定服务地址

   不使用 RUAInfer 时，把 ``--ruainfer-url "$RUAINFER_URL"`` 替换为规划器的 ``--planner-url`` 和 ``--planner-model``\ 、Molmo 的 ``--grounder-url`` 以及语义地图的 ``--segmenter-url``\ 。要使用异步观察器，再加上 ``--observer-url`` 和 ``--observer-model``\ ；不配置观察器时，同时去掉 ``--async-observer``\ 。使用 ``--pointing-mode none`` 时省略 ``--grounder-url``\ ，使用 ``--no-map`` 时省略 ``--segmenter-url``\ 。

.. _lento-python-api:

Python 接口
-----------

上述七个仿真环境提供下表中的接口（另有说明的除外）。各仿真环境页面列出相机和额外的原语，完整的接口说明会写入规划器的系统提示词。调用 ``robo.*`` 方法时使用关键字参数。调用失败和成功时都会返回结果字典，规划器应先检查其中的状态再继续。

.. list-table::
   :header-rows: 1

   * - 接口
     - 作用
   * - ``data.state()``
     - 返回当前状态，不移动机器人，也不推进仿真：\ ``observation_id``\ 、\ ``robot``\ （末端位姿，以及各环境支持的夹爪、关节、接触、底盘或躯干状态）、\ ``semantic_map``\ 、此前成功定位得到的 ``measurements``\ 、\ ``observation_refs``\ 、\ ``actions_executed`` 和 ``environment_terminal``\ 。
   * - ``data.read(ref)``
     - 返回 ``observation_refs`` 中某个数组的 NumPy 副本：RGB、以米为单位的深度、相机内参或 ``world_from_camera``\ 。\ ``ref`` 可以是引用字符串，也可以是列表中的条目。
   * - ``robo.move_pose``
     - 把末端移到 ``target``\ ：用 ``query`` 和 ``camera`` 指定可见表面，可加世界坐标系下以米为单位的 ``offset_xyz``\ （\ ``--pointing-mode none`` 时改用 ``xyz``\ ）。\ ``quaternion_xyzw`` 指定绝对姿态；只传该参数时原地旋转。
   * - ``robo.move_delta``
     - 让末端在世界坐标系中移动 ``dxyz``\ （单位为米），可加以弧度为单位的 ``rotation_vector_world``\ 。
   * - ``robo.set_gripper``
     - 打开或闭合夹爪（RoboPaint 不提供该接口）。
   * - ``robo.ground``
     - 根据文字 ``query``\ （及可选 ``camera``\ ）定位可见表面上的一点，返回其世界坐标（\ ``--pointing-mode none`` 时不提供）。
   * - ``robo.finish``
     - 传入 ``status="success"`` 或 ``status="stuck"`` 以及 ``summary`` 请求结束会话。调用它不代表任务成功。

RoboCasa365、RoboTwin、RoboDojo 和 RoboColiseum 还提供 ``robo.parallel(actions=[...])``\ ，在同一个控制流中执行多个动作。每个动作是带 ``"primitive"`` 键的字典，各计为一次动作。RPent 会先完成所有动作的定位与规划准备再开始运动，因此准备或规划失败时机器人不会动。后续步骤失败时，已执行的运动不会回退。

.. _lento-results:

查看结果
--------

任务是否成功只以环境的原生判定为准，各仿真环境页面写明该结果所在的文件（通常为 ``result.json``\ ，RoboTwin 为 ``task_status.json``\ ）和字段。操作员取消运行、清理失败或动作结果无法确认时，该字段为 ``null``\ ，本次运行没有判定结果。

输出目录中的以下文件记录了规划过程：

- ``stateless/report.json``\ ：本次运行的规划器状态。
- ``stateless/system_prompt.txt`` 和 ``stateless/turn_*.json``\ ：系统提示词和每轮输入。
- ``stateless/async_observer.jsonl``\ ：异步观察器的检查和中断记录，开启观察器时写入。
- ``code_policy/``\ ：提交的代码片段、机器人调用和 worker 日志（见 :ref:`pyrua-run-records`）。
- ``run.log``\ ：RPent 主进程日志。

.. _lento-limits:

使用限制
--------

Lento 运行不读取也不写入任务记忆，\ ``--planner stateless`` 不接受 ``--explore``\ 。要使用 :doc:`记忆 <memory>`\ ，请使用仿真环境的默认模式。
