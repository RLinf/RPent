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

在 RPent 仓库根目录把 ``robot-franka`` 安装到独立环境：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-franka --venv .venv-franka-real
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

RPent 会使用当前解释器启动 ``robots/franka/env_server.py``：加载机器人配置、生成内部的 RLinf 适配器配置、连接 Ray、等待 ``healthz``，并将初始状态记录为第 ``0`` 步。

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

Franka 扩展提供 ``view_env_state``、``view_camera_meta``、``move_delta``、 ``rotate_delta``、``open_gripper``、``close_gripper`` 和 ``vla_grasp``。所有会改变环境状态的工具都会把机器人状态、腕部与外部 RGB 图像、可选的对齐深度数组和相机元数据保存到 RPent 统一的 ``EnvState`` 中。

.. _franka-flash:

Franka Flash 任务卡
------------------------

单臂和双臂 Franka 可通过 ``--planner flash`` 回放经过人工审阅的 v1 JSON
任务卡。任务卡固定动作顺序和运动意图；每次平移前，Molmo 在最新相机图像中
选点，再通过已有的深度反投影和标定转换为机器人坐标。回放不调用规划模型。

平移偏移取自示范中 **实际到达的 TCP 终点** 与示范锚点位置之差。回放时，
用当前定位的锚点加上该偏移得到新目标，再减去当前 TCP 位置得到移动量。
动作顺序保持不变，连续运动的插值仍由现有控制器负责。

先按本页配置机器人及 ``perception.calibration``，启动 Molmo 服务，并记录一次
成功操作。检查 ``states.json``，按原始步骤编号填写 ``annotations.json``::

   {
     "1": {"intent": "approach the cup rim", "phrase": "visible cup rim", "camera": "third_person"},
     "2": {"intent": "align the gripper", "rotation_mode": "relative"}
   }

每次平移都需要语义锚点；每次旋转都需要意图及 ``relative`` 或 ``fixed`` 模式。
单臂可使用 ``third_person``、``wrist``；双臂可使用 ``base``、``d455``、
``left_wrist``、``right_wrist``。所选视角必须具有深度和有效标定。
单步平移限制为 0.20 m，单步旋转限制为 0.35 rad。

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

在独立操作员终端中回放::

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

仅支持审阅后的 v1 任务卡；实验版 v2 的分阶段监督回放、阶段拼接、参考图选点及
历史点复用不属于本接口。运行需要对应机器人环境及操作员验证；离线单测不能证明
真机任务成功。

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

运行 Lento 无状态规划任务
--------------------------------

按上文配置并验证机械臂和相机标定后，可通过任务文本启动无状态 Python 规划器。以下命令在本机启动 Franka 环境，并连接兼容 OpenAI 接口的规划服务。

.. code-block:: bash

   rpent --robot franka --robot-config "$FRANKA_CONFIG" \
     --planner stateless --policy-mode code --stateless-backend api \
     --model "$MODEL" --base-url "$PLANNER_URL" --no-am \
     --franka-task '夹起绿色积木，再放回原位。'

规划器每轮收到最近一个完整步骤的机械臂实测状态和可用的 RGB 图像，全局视角在前，腕部视角在后。Python 可以用 ``data.state()`` 读取同一步骤的状态。平移、旋转和夹爪开合沿用 Franka 已有的动作接口。工作空间和 TCP 按现场配置填写，连接环境时沿用上文的启动与复位流程。

若要连接已启动的机器人端环境，可追加 ``--env-endpoint "$ENV_URL"``。若要按文字定位物体，可通过 ``--grounder-url "$GROUNDER_URL"`` 指定 RPent 定位服务。 ``ground`` 使用同一步骤的深度和相机标定，将选中的像素投影为基座系下以米为单位的点。缺少有效深度时会返回定位错误。开启异步观察可追加 ``--async-observer --observer-model "$OBSERVER_MODEL"``；如观察模型使用单独的服务，另行指定其端点。观察器中断规划后，重新规划前会再次采集现场状态。

使用 ``move_pose(position_xyz=[x, y, z])`` 可保持当前朝向，将 TCP 平移到指定的基座系坐标。坐标单位为米，目标须位于配置的工作空间内。通过 ``set_gripper(open=False)`` 闭爪。该动作回报实测开合状态，是否夹住目标需结合下一帧判断。

FR3 原生控制、Robotiq 与笔尖 TCP
--------------------------------

对通过 Franky 控制的 FR3 和已激活的 Robotiq，在上述 stateless 命令中加入
``--franka-native``。环境连接机械臂当前位姿，执行原生笛卡尔轨迹并等待实测静止。\
夹爪回执提供目标位置回显和物体检测状态。闭爪走到行程终点且未检测到物体时，\
框架报告抓取失败。

复制机器人 YAML，填写现场的控制器 IP、夹爪串口、腕部相机和 Femto 序列号、\
相机外参与当前 TCP 的工作空间边界。顶层 ``native`` 配置包含以下字段：

* ``robot_urdf``、``orbbec_sdk``、``femto_bridge`` 分别指向 FR3 的 URDF、
  Orbbec SDK 安装目录和编译出的采集程序。
* ``grasp_tcp_flange_xyz_m`` 是指垫中心在法兰系内的三个实测坐标，单位为米。
* 使用仅提供图像的 XVisio 腕部相机时，将 ``cameras.devices.wrist_1.type``
  设为 ``xvisio_fisheye``，并填写 ``native.xvisio_bridge``。RealSense 腕部相机\
  提供对齐的 RGB-D。Femto 采集程序通过 SDK 将倒装相机的 RGB-D 旋转 180 度。
* ``global_depth_offset_base_m`` 修正全局相机的深度投影。
  ``global_grasp_offset_base_m`` 仅在全局相机的 ``ground(..., intent="pregrasp")``
  结果上叠加抓取偏移。两者默认均为零。可选的 ``default_force_threshold`` 和
  ``default_torque_threshold`` 传给 Franky；省略时沿用 Franky 的碰撞保护默认值。

在连接硬件的机器上使用相应厂商的 SDK 编译采集程序：

.. code-block:: bash

   g++ -std=c++17 robots/franka/native/femto_record_stream.cpp -I"$ORBBEC_SDK/include" \
     -L"$ORBBEC_SDK/lib" -lOrbbecSDK -ljpeg -pthread -o femto_record_stream
   # 仅 XVisio 腕部相机需要
   g++ -std=c++17 robots/franka/native/xvisio_capture.cpp -I/usr/include/xvsdk \
     -lxvsdk -pthread -o xvisio_capture

写字时传入 ``--franka-pen-calibration "$PEN_JSON" --franka-board-z-m "$BOARD_Z"``。\
标定文件包含工具轴下的 ``result.offset_tcp_m`` 和对应的 ``grasp_tcp_flange_xyz_m``。\
此时实测位置、动作目标和工作空间边界都以笔尖为准。腕部相机投影继续使用控制器
EE 位姿。``--franka-reference-image "$TARGET"`` 将参考图提供给每一轮规划，
``--franka-record-femto`` 使用 FFmpeg 录制全局视频。原生轨迹诊断写入
``native_motion.jsonl``，其中的 jerk 阈值用于日志比较。

动作中途观察可加 ``--async-observer --observer-model "$OBSERVER_MODEL"
--observer-mid-act``。单独部署环境时，在硬件端运行
``python -m robots.franka.native.server --help`` 查看参数，规划端使用
``--env-endpoint "$ENV_URL"`` 接入。笔尖标定和录像参数由持有设备的进程读取。
