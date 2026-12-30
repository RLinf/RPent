单臂 Franka
=============

.. Product image: https://store.clearpathrobotics.com/products/franka-research-3

.. figure:: https://cdn.shopify.com/s/files/1/1750/5061/products/FR3_image3_x700.png?v=1663341441
   :alt: Franka Research 3 机械臂与夹爪全貌
   :figclass: rpent-robot-figure
   :align: center

   用于真机实验的 Franka 机械臂。

RPent 可以通过 RLinf 的 ``RealWorldEnv`` worker 控制单台 Franka 机械臂。

安装
----

在 RPent 仓库根目录用 ``--robot franka`` 安装独立环境：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot franka --venv .venv-franka-real
   source .venv-franka-real/bin/activate

该组件包含 RLinf、``rpent-openpi`` 以及 Franka 的相机、夹爪和遥操作依赖。其中的 ``franky-control`` wheel 已打包 libfranka 0.19.0，通常无需单独安装系统库；替换内置 wheel 或使用 ROS 工具时，再按 `libfranka 官方快速安装指南 <https://docs.ros.org/en/humble/p/libfranka/__README.html#quick-install>`_ 安装 0.19.0。

下文命令直接运行 ``.venv-franka-real/bin/rpent``，先激活环境再运行 ``rpent`` 效果相同。

标定（Calibration）
----------------------

用 ROS 的 `easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_ 标定外部相机（eye-on-base）。若还要用腕部相机定位，请同时标定腕部相机（eye-on-hand）。在机器人配置中填入标定文件路径，只用外部相机时可省略 ``wrist``。

.. code-block:: yaml

   perception:
     calibration:
       external: ~/.ros/easy_handeye/fr3_external_apriltag_eye_on_base.yaml
       wrist: ~/.ros/easy_handeye/fr3_wrist_apriltag_ee_eye_on_hand.yaml

easy_handeye 默认将标定文件保存在 ``~/.ros/easy_handeye/`` 下。相对路径以启动 RPent 时的工作目录为准。

开发配置
--------

仓库中给出的值是开发默认值，在启用机械臂运动前必须逐项核对：

* ``robots/franka/config/example.yaml``，包含机器人身份（机器人 IP、相机序列号、夹爪）、工作空间几何（目标/复位位姿、安全边界）和 easy_handeye YAML 映射（见上方标定说明）。示例设置 ``backend: franky`` 和 ``realtime_config: ignore``。如果需要强制 RPent 在 PREEMPT_RT 内核上运行，可将 ``realtime_config`` 改为 ``enforce``，此时若 RPent 无法获得实时保证，将拒绝启动。

RPent 会把这份机器人配置转换成内部的 RLinf cluster 和环境对象。如需改用其他文件，请传入 ``--robot-config /path/to/robot_config.yaml``。

启动 Ray
--------

Ray 在启动时会捕获环境变量，因此必须先设置 node rank 再启动：

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head

安全要求
--------

.. warning::

   开启机器人运动时，操作员必须值守在硬件急停（E-stop）旁，并在执行任何运动命令前确认工作空间净空。尝试抓取前，先用极小幅度动作验证任务 ``0``。一旦相机与状态结果不一致、目标运动未到位，或任何标定存在疑问，应立即触发急停。急停或异常停止后，先检查现场并清除障碍，复位机器人控制器后再重启会话。

运行冒烟测试
------------

先按 :doc:`../guides/configure_planner` 配置规划器与模型服务。

冒烟测试用于验证基本的解析式运动和夹爪动作是否正常工作。运行时指定任务 ``0``：

.. code-block:: bash

   # replace --robot-config with your own config
   .venv-franka-real/bin/rpent --robot franka --task-id 0 \
     --planner claude_code --model claude-opus-4-8 \
     --robot-config robots/franka/config/example.yaml

RPent 会使用当前解释器启动本地 Franka 环境服务：加载机器人配置、生成内部的 RLinf 适配器配置、连接 Ray、等待 ``healthz``，并将初始状态记录为第 ``0`` 步。

VLA 抓取演示
-------------

RPent 提供了一个使用 VLA 抓取物品的演示。任务 ``1`` 提供 ``vla_grasp`` 工具。当前单臂 Franka 需要兼容的外部 VLA 服务，其观测布局、动作布局、checkpoint 和归一化统计必须与 Franka 训练配置一致：

.. code-block:: bash

   .venv-franka-real/bin/rpent --robot franka --task-id 1 \
     --am-endpoint http://VLA_HOST:PORT \
     --planner claude_code --model claude-opus-4-8 \
     --robot-config robots/franka/config/example.yaml

目前 VLA 服务需要单独部署。若未设置 ``--am-endpoint``，解析式运动和夹爪工具仍然可用，但 ``vla_grasp`` 会抛出运行时错误。

手动控制与运行记录
------------------

在 Dashboard 中，用 ``move_delta`` 平移末端，用 ``rotate_delta`` 旋转末端，用 ``set_gripper`` 开合夹爪。

每次动作后，RPent 将机器人状态写入 ``states.json``，并按步骤保存腕部和外部相机的图像、相机参数及可用的对齐深度图。

.. _franka-flash:

Franka Flash 任务卡
------------------------

用 ``--planner flash`` 回放经过人工审阅的 JSON 任务卡。单臂 Franka 生成 v2 任务卡，双臂使用 v1。

.. warning::

   单臂 v1 任务卡若包含平移动作，须先用原始记录和标注重新生成 v2 任务卡，并核对偏移量。

Flash 按示范顺序执行动作，不调用规划模型。每次平移前，Molmo 在新图像中定位锚点，Flash 根据示范中工具中心点（TCP）与锚点的最终相对位置确定目标。

按上文配置机器人和相机，启动 Molmo，录制一次成功的操作。开始动作后不要重置场景。查看 ``states.json``，按录制时的步骤编号填写 ``annotations.json``::

   {
     "1": {"intent": "approach the box", "phrase": "center of the box lid", "camera": "third_person"},
     "2": {"intent": "align the gripper", "rotation_mode": "relative"}
   }

平移时，尽量选取远离物体边缘的锚点，以免取到相邻表面的深度。相机须已标定并有深度数据。单臂可选 ``third_person`` 或 ``wrist``，双臂可选 ``base``、``d455``、``left_wrist`` 或 ``right_wrist``。旋转时，注明意图并选择 ``relative`` 或 ``fixed`` 模式。

若缺少 ``recording_fingerprint.json``，或机器人配置、标定文件有变，请重新录制。回放前 Flash 会再次核对配置和标定。

双臂请将机器人和任务参数换成 ``--robot dual_franka --task dual_franka_t0``。保持 Molmo 服务运行，离线生成任务卡::

   python -m robots.franka.flash.generate \
     --robot franka --task franka_t0 \
     --robot-config /path/to/robot.yaml \
     --run-dir /path/to/successful-run --annotations annotations.json \
     --molmo-endpoint http://localhost:9000 --destination plan.json

按提示确认示范成功。生成器不会覆盖已有文件。若收到前景深度警告，请检查该步执行前的图像，必要时调整锚点并重新生成任务卡。

请在操作员值守下，使用独立终端在目标机器人上回放并验证任务卡::

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000

双臂使用 ``--robot dual_franka`` 及相应的任务卡和配置。按机器人部署文档配置 Env 和 VLA 端点。含 ``vla_grasp`` 的单臂任务卡需要 ``--am-endpoint``。Flash 不能与 ``--tui``、``--dashboard``、``--explore`` 同用。

驱动初始化前和执行动作前都需要确认。初始化可能会使机器人复位。TCP 单步平移上限为 0.20 m，单步旋转上限为 0.35 rad。像素或深度无效、目标超出工作空间、运动超限或原语执行失败时，Flash 会停止回放。左臂以自身的基座坐标系检查工作空间。

单臂回放时，如果示范和回放中只有一次采用了邻近的前景深度，且锚点深度相差超过 4 cm，Flash 会在移动前停止。若启用 :ref:`辅助选点 <optional-agent-grounding-fallback>`，Flash 会先让 Agent 重选一次。未记录锚点深度的旧版 v2 任务卡需重新生成才能启用这项检查。

操作员负责判定任务是否成功。Flash 将结果写入 ``flash_outcome.json``，将已下发的动作写入 ``flash_recipe.jsonl``。

.. _agent:
.. _optional-agent-grounding-fallback:

Flash 模式加入大模型 Agent 介入选点
------------------------------------------

在 Flash 模式下，Molmo 找不到目标、选点的像素或深度无效，或请求失败时，
可以由 Agent 重新选点。

开启后，RPent 会先刷新观测，再让 Agent 在同一目标部位重试一次。
再次失败则停止回放，不执行本次运动。下一次平移仍先用 Molmo。

此功能默认关闭，只用于 Flash 模式的实时回放，不用于离线生成任务卡。

在回放命令中增加 ``--grounding-agent-model`` 即可开启：

.. code-block:: bash

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000 \
     --grounding-agent-model codex:YOUR_MODEL

用户可以指定 Astra 等 RPent 已支持的大模型来介入选点，以此提高选点成功率。
将 ``YOUR_MODEL`` 换成对应的模型名称，所选模型需要支持图像输入和结构化输出。
双臂 Franka 使用 ``--robot dual_franka``，并换成对应的任务卡和机器人配置。

模型登录和 API 配置参见 :doc:`../guides/configure_planner`。
使用 Codex CLI 时填写 ``codex:model``，使用 API 模型时填写 ``provider:model``。
需要更换模型端点时，可增加 ``--grounding-agent-base-url``。


Codex 复用已有的模型/provider 配置和文件登录，来加载介入的agent，不加载用户的 MCP 和插件。
如果检测到启用的 MCP，发送图片前会停止请求。若登录凭据只保存在系统钥匙串中，
请改用文件登录或设置 ``CODEX_API_KEY``。

每次尝试保存到对应步骤的 ``flash_grounding.json``。Agent 请求可能产生模型费用，
当前设置的超时时间为 90 秒；Agent 选点请求产生的 token 不计入 Flash 规划器的统计。

停止运行
------------

在终端按 Ctrl+C 请求结束 RPent；紧急情况下使用硬件急停按钮。确认机械臂与夹爪状态后，再按控制节点的停机流程关闭服务。
