使用 SKIM
================

SKIM 在 Codex 向模型发出请求前筛选历史记录。使用固定阈值（SKIM-Zero）无需训练，只需在启动命令中指定各类记录的保留阈值。筛选原理和实验结果见 :doc:`SKIM <../resources/skim>`。

支持范围
----------------

- :doc:`LIBERO <../simulators/libero>`、:doc:`RoboCasa <../simulators/robocasa>` 支持固定阈值和自适应阈值。
- :doc:`Dual-Franka <../real_world_robots/dual_franka>`、:doc:`YAM <../real_world_robots/yam>` 仅支持固定阈值。
- 使用 :ref:`Codex 账号登录 <planner-codex>`，保持 ``CODEX_API_KEY`` 和 ``CODEX_BASE_URL`` 未设置。使用默认的 ``--policy-mode tools`` 和 ``--context-strategy default``，关闭探索模式。

.. _skim-quick-start:

快速开始：固定阈值
------------------

安装组件
~~~~~~~~~~~~~~~~~~

在仓库根目录运行以下命令，在规划器环境中一起安装机器人组件和 ``infra-skim``。使用其他平台时，将 ``robot-libero`` 换成对应的机器人组件。

.. code-block:: bash

   ./rpent-install.sh install robot-libero infra-skim --venv .venv-libero-skim
   source .venv-libero-skim/bin/activate

运行任务
~~~~~~~~~~~~~~~~~~~~~~~~

激活环境后，按 :doc:`LIBERO 指南 <../simulators/libero>` 准备仿真资源。以 LIBERO-PRO Object 任务 1、种子 0 为例。

.. code-block:: bash

   rpent --robot libero --planner codex --libero-type pro \
     --model gpt-6-astra --reasoning-effort low \
     --suite libero_object_task --task 1 --seed 0 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

调整固定阈值
~~~~~~~~~~~~~~~~~~

同时指定 ``--rho-image``、``--rho-action`` 和 ``--rho-text``，分别控制历史图像、动作反馈和文本。各阈值取值范围为 ``(0, 1]``。SKIM 对每类候选记录分别按得分从高到低保留，直到累计得分达到该类总分的指定比例。

``--rho-memory`` 默认为 ``1``，保留已读取的经验，并将识别出的经验内容移到固定前缀。

在 RoboCasa 中使用本地经验运行 SKIM
--------------------------------------------

在同一环境中安装 ``robot-robocasa`` 和 ``infra-skim``，按 :doc:`RoboCasa 指南 <../simulators/robocasa>` 准备仿真环境和 RLDX 权重。在仓库根目录运行以下命令，使用精简提示词和本地经验执行 ``OpenDrawer`` 任务。

.. code-block:: bash

   rpent --robot robocasa --planner codex --task-name OpenDrawer --seed 0 \
     --model gpt-6-astra --reasoning-effort low --prompt-profile compact \
     --am-checkpoint ./checkpoints/rldx-1-ft-rc365 --cuda-device 0 \
     --memory-profile local --memory-dir examples/skim/robocasa/memory \
     --max-turns 80 --planner-timeout-s 900 \
     --rho-image 0.1 --rho-action 0.1 --rho-text 0.1 --rho-memory 1

用 ``--memory-dir`` 指定本地经验目录。要运行其他示例，将 ``OpenDrawer`` 换成 ``TurnOnMicrowave``、``PrepareCoffee`` 或 ``WashLettuce``。

可选：自适应阈值
--------------------

在 LIBERO 和 RoboCasa 上，SKIM-Adapt 可用训练好的策略逐轮调整阈值。在 ``skim.json`` 中填写 ``rho_image``、``rho_action``、``rho_text`` 的初值和策略权重路径 ``policy_checkpoint``，再用 ``--skim-config skim.json`` 替换示例中的全部 ``--rho-*`` 参数。
