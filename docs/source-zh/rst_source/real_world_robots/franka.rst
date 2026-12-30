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

手眼标定使用 ROS 的 `easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_ 完成。它为每台相机生成一个 YAML （外部相机为 eye-on-base，腕部相机为 eye-on-hand），默认保存在 ``~/.ros/easy_handeye/`` 下。

RPent 会直接加载这些 YAML 文件：在机器人配置的 ``perception.calibration`` 下，将每台相机映射到对应的 easy_handeye YAML 即可（仓库中的 ``robots/franka/config/example.yaml`` 已经包含该映射）：

.. code-block:: yaml

   perception:
     calibration:
       external: ~/.ros/easy_handeye/fr3_external_apriltag_eye_on_base.yaml
       wrist: ~/.ros/easy_handeye/fr3_wrist_apriltag_ee_eye_on_hand.yaml

路径可以是绝对路径、以 ``~`` 开头的路径或相对路径；相对路径会相对启动 RPent 时的工作目录解析。

调用 ``view_perception_setup`` 查看设置或只用外部相机反投影时，可以省略 ``wrist``。用腕部相机或同时用两台相机反投影时，需要两份标定文件。配置中列出的 YAML 文件都必须有效。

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

工具与状态产物
--------------

Franka 扩展提供 ``view_env_state``、``view_camera_meta``、``view_perception_setup``、``back_project``、``back_project_correspondence``、``move_delta``、``rotate_delta``、``set_gripper`` 和 ``vla_grasp``。所有会改变环境状态的工具都会把机器人状态、腕部与外部 RGB 图像、可选的对齐深度数组和相机元数据保存到 ``states.json`` 及每步的图像和深度文件中。

单臂用 ``set_gripper`` 控制夹爪。传入 ``open=True`` 或 ``mode="open"`` 打开夹爪，传入 ``open=False`` 或 ``mode="close"`` 闭合夹爪。同时填写两个参数时，开合方向必须一致。双臂用 ``open_gripper`` 和 ``close_gripper``，并指定左臂或右臂。

在 Dashboard 的 **Primitive 控制** 面板中选择 ``set_gripper``。把 ``open`` 保持为“不设置”，在 ``mode`` 下拉框中选择 ``open`` 或 ``close``，然后点击“执行”。

在物体边缘选点时，``back_project`` 可能会取较近的前景深度。可对比实际采用的 ``depth_m`` 和中心像素的原始深度 ``raw_depth_at_pixel_m``。中心深度无效时，后者为 ``null``。如果 ``foreground_replaced`` 为真，请先确认目标确实在前景上，再使用返回的坐标。

如果 RealSense 录制数据的畸变模型为 ``brown_conrady`` 或 ``inverse_brown_conrady``，且五个畸变系数均为零，反投影时无需安装 ``pyrealsense2``。

.. _franka-flash:

Franka Flash 任务卡
------------------------

用 ``--planner flash`` 回放经过人工审阅的 JSON 任务卡。单臂 Franka 生成 v2 任务卡，双臂使用 v1。任务卡记录动作顺序和运动意图。每次平移前，Molmo 在最新图像中选点，Flash 结合深度和标定信息将选点转换为机器人坐标。回放不调用规划模型。

.. warning::

   如果单臂 v1 任务卡包含 ``move_delta``，Flash 会在连接硬件前拒绝回放。请根据原始记录和标注重新生成 v2 任务卡，并复核偏移量。其余单臂 v1 任务卡仍可回放。

平移偏移量等于示范中 **实际到达的 TCP 终点** 减去示范锚点的位置。回放时，Flash 将当前锚点的位置加上偏移量得到新目标，再减去当前 TCP 位置得到移动量。控制器按录制顺序对各段运动做插值。

单臂任务卡会记录锚点深度，以及是否用前景深度替换了中心像素的深度。回放时，如果替换标记与示范不同，且深度相差超过 4 cm，Flash 会在移动前停止回放。若已启用 :ref:`辅助选点 <optional-agent-grounding-fallback>`，Flash 会先让 Agent 重选一次，仍未通过检查才会停止。旧版 v2 任务卡如果缺少这两个字段，需要重新生成才能启用这项检查。

先按本页配置机器人及 ``perception.calibration``，启动 Molmo 服务，并记录一次
成功操作。检查 ``states.json``，按原始步骤编号填写 ``annotations.json``::

   {
     "1": {"intent": "approach the cup rim", "phrase": "visible cup rim", "camera": "third_person"},
     "2": {"intent": "align the gripper", "rotation_mode": "relative"}
   }

每次平移都需要语义锚点；每次旋转都需要意图及 ``relative`` 或 ``fixed`` 模式。
单臂可使用 ``third_person``、``wrist``；双臂可使用 ``base``、``d455``、
``left_wrist``、``right_wrist``。所选视角必须具有深度和有效标定。

回放时，TCP 单步平移上限为 0.20 m，单步旋转上限为 0.35 rad。

从审阅后的记录生成任务卡；此操作不连接机器人，但需要可访问的 Molmo 服务::

   python -m robots.franka.flash.generate \
     --robot franka --task franka_t0 \
     --robot-config /path/to/robot.yaml \
     --run-dir /path/to/successful-run --annotations annotations.json \
     --molmo-endpoint http://localhost:9000 --destination plan.json

按提示确认原始操作成功。生成器拒绝不支持的命令，且不会覆盖已有目标文件。
新记录保存 ``recording_fingerprint.json``，包含机器人配置及标定文件的哈希。
生成器在定位锚点前拒绝缺少指纹或录制后配置、标定发生变化的记录；此时需重新录制，
没有来源指纹的旧记录不能使用。回放仍检查任务卡与当前文件是否一致。
已知观察、确认记录及初始确认的场景重置不进入任务卡；任务动作之后的重置会被拒绝，
避免拼接不同尝试。
双臂改用 ``--robot dual_franka --task dual_franka_t0``。

如果生成任务卡时提示采用了前景深度，请核对相应步骤执行前的图像。物体移动后，即使回放时选中了同一表面，也可能触发 4 cm 检查。可修改 ``annotations.json`` 中该步的 ``phrase``，把锚点选在远离边缘的位置，再重新生成任务卡。

请在操作员值守下，使用独立终端在目标机器人上回放并验证任务卡::

   rpent --robot franka --planner flash --task-id 0 \
     --robot-config /path/to/robot.yaml --flash-plan plan.json \
     --molmo-endpoint http://localhost:9000

双臂使用 ``--robot dual_franka`` 及相应任务卡和配置。按机器人部署文档配置 Env/VLA
端点；含 ``vla_grasp`` 的单臂任务卡需要 ``--am-endpoint``。回放在驱动初始化
（可能复位机器人）前、执行前请求确认，结束后由操作员判定任务是否成功。
本模式不能与 ``--tui``、``--dashboard``、``--explore`` 同用。

像素或深度无效、目标超出工作空间、运动过大、原语执行失败都会停止回放。
左臂工作空间检查使用左臂基座坐标系。RPC 成功不代表任务成功，最终结果由操作员
确认。``flash_outcome.json`` 和 ``flash_recipe.jsonl`` 保存结果和已下发动作。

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
