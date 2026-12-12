单臂 Franka
=============

.. Product image: https://store.clearpathrobotics.com/products/franka-research-3

.. figure:: https://cdn.shopify.com/s/files/1/1750/5061/products/FR3_image3_x700.png?v=1663341441
   :alt: Franka Research 3 机械臂与夹爪全貌
   :figclass: rpent-robot-figure
   :align: center

   用于真机实验的 Franka 机械臂。

RPent 可以通过 RLinf 的 ``RealWorldEnv`` 或 FR3 原生后端控制单台 Franka 机械臂。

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

手眼标定使用 ROS 的 `easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_ 完成。它为每台相机生成一个 YAML （全局相机固定在机械臂外部，采用 eye-on-base，腕部相机为 eye-on-hand），默认保存在 ``~/.ros/easy_handeye/`` 下。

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

使用 ``--franka-native`` 时，硬件服务在本机直接运行，可跳至 :ref:`franka-native-lento`。

Ray 在启动时会捕获环境变量，因此必须先设置 node rank 再启动：

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head

.. _franka-hardware-safety:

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

Franka 扩展提供 ``view_env_state``、``view_camera_meta``、``move_delta``、 ``rotate_delta``、``open_gripper``、``close_gripper`` 和 ``vla_grasp``。执行改变环境状态的动作后，RPent 会记录机器人状态、腕部相机与全局相机的 RGB 图像和相机元数据；相机提供配准深度时，也会记录深度图。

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

.. _franka-native-lento:

在 FR3 上使用原生后端运行 Lento
------------------------------------------

Lento 是一种无状态代码规划器，每轮根据相机画面和已有动作反馈规划下一步。它既可配合上文的 RLinf 环境使用，也可按以下步骤使用 FR3 原生后端。

准备硬件主机
~~~~~~~~~~~~

硬件主机需要实时内核、Franky、已激活的 Robotiq 夹爪、Orbbec SDK、libjpeg 开发头文件和 C++17 编译器。录像还需安装 FFmpeg。在运行 RPent 的主机上，按 :ref:`planner-stateless-api` 配置模型 API，并按 :doc:`../guides/pyrua` 安装 nono 沙箱。

在仓库根目录编译倒装 Femto 的采集程序。将 SDK 路径换成实际安装目录。该程序会将彩色图和深度图同时旋转 180 度。

.. code-block:: bash

   FRANKA_CONFIG="$HOME/franka-native.yaml"
   cp -n robots/franka/config/example.yaml "$FRANKA_CONFIG"
   ORBBEC_SDK="/opt/OrbbecSDK"
   g++ -std=c++17 robots/franka/native/femto_record_stream.cpp -I"$ORBBEC_SDK/include" \
     -L"$ORBBEC_SDK/lib" -lOrbbecSDK -ljpeg -pthread -o "$HOME/femto_record_stream"

编辑复制出的配置，填入控制器 IP、夹爪串口、两台相机的序列号、标定文件路径和工作空间边界。添加下面的配置，把 URDF 路径换成实际文件，并把三个占位符换成指垫中心在法兰坐标系中的实测坐标，单位为米。

.. code-block:: yaml

   native:
     robot_urdf: /path/to/fr3.urdf
     orbbec_sdk: /opt/OrbbecSDK
     femto_bridge: ~/femto_record_stream
     grasp_tcp_flange_xyz_m: [<measured_x>, <measured_y>, <measured_z>]

RealSense 腕部相机提供配准深度。

``native.global_depth_offset_base_m`` 和 ``native.global_grasp_offset_base_m`` 均为基座系中的三维平移量 [x, y, z]，单位为米，默认值均为 [0, 0, 0]。前者修正全局相机的投影点，后者仅用于全局相机定位的预抓取点。

运行并确认任务结果
~~~~~~~~~~~~~~~~~~

移动机械臂或转动工具标定笔尖前，请按 :ref:`franka-hardware-safety` 检查工作区、相机画面和急停。将 API 地址和模型名换成实际部署值，并设置 OPENAI_API_KEY；使用占位值需模型服务支持。在 Bash 中运行以下命令。

.. code-block:: bash

   MODEL="openai-chat:your-served-model"
   PLANNER_URL="http://localhost:8000/v1"
   : "${OPENAI_API_KEY:?Set the model service API key}"
   RUN_DIR="$HOME/franka-runs/$(date +%Y%m%d-%H%M%S)"
   args=(--robot franka --robot-config "$FRANKA_CONFIG" --planner stateless
         --policy-mode code --stateless-backend api --no-am --model "$MODEL"
         --base-url "$PLANNER_URL" --output-dir "$RUN_DIR"
         --franka-task "Lift the green block and put it back where it started.")
   rpent "${args[@]}" --franka-native

确认起始位姿和相机画面与现场一致。本例中，木块应明显离开桌面、回到原位，并在松爪后保持稳定。动作记录保存在运行目录中，硬件主机的输出目录另有 ``native_motion.jsonl`` 可供诊断。

定位、录像和异步观察
~~~~~~~~~~~~~~~~~~~~

图像定位需在 rpent 命令中添加 ``--grounder-url`` 并指定定位服务的 RPC 地址。给控制硬件的进程添加 ``--franka-record-femto`` 可保存 ``demo_raw.mkv``。如需在观察到变化后中断动作，可用以下命令替换上面的任务命令。示例复用同一模型 API，每秒轮询一次。

.. code-block:: bash

   rpent "${args[@]}" --franka-native --async-observer --observer-model "$MODEL" \
     --observer-base-url "$PLANNER_URL" --observer-mid-act \
     --observer-mid-act-poll-interval-s 1.0 --observer-mid-act-min-steps 1 \
     --observer-mid-act-confirm-count 1

可选配置：XVisio 腕部相机
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

若使用仅输出图像的 XVisio，将设备类型设为 ``xvisio_fisheye``，可省略腕部手眼标定项 ``perception.calibration.wrist``。使用 XVisio SDK 编译采集程序，将生成文件的路径填入 ``native.xvisio_bridge``。

.. code-block:: bash

   g++ -std=c++17 robots/franka/native/xvisio_capture.cpp -I/usr/include/xvsdk -lxvsdk -pthread -o "$HOME/xvisio_capture"

单独部署原生后端
~~~~~~~~~~~~~~~~

先在硬件主机启动服务。同机两个终端可使用回环地址；分机部署时，应使用受信机器人网络中可达的地址。

.. code-block:: bash

   python -m robots.franka.native.server --robot-config "$FRANKA_CONFIG" \
     --host 127.0.0.1 --port 9700 --output-dir "$HOME/franka-runs/native"

在运行 RPent 的终端沿用同一机器人配置及标定文件，供工作空间检查和相机投影使用。异机运行时请替换硬件服务地址。

.. code-block:: bash

   rpent "${args[@]}" --env-endpoint http://127.0.0.1:9700

笔尖标定与书写
~~~~~~~~~~~~~~

让笔尖保持在同一固定点，在多个姿态下采样并求解工具坐标系中的笔尖偏移。标定 JSON 顶层的 ``grasp_tcp_flange_xyz_m`` 必须与配置中的指垫中心一致，嵌套字段 ``result.offset_tcp_m`` 保存实测的三个笔尖偏移分量，单位为米。另需实测板面在机械臂基座坐标系中的 Z 坐标，单位同为米。

将 ``--franka-pen-calibration`` 指定的标定 JSON 路径和 ``--franka-board-z-m`` 指定的实测板面高度传给独立硬件服务；单机运行时将这两项传给 ``rpent --franka-native``。参考图路径 ``--franka-reference-image`` 始终传给 rpent 命令。运动目标和工作空间边界以笔尖为准，腕部相机投影仍使用控制器报告的末端位姿。

处理动作失败
~~~~~~~~~~~~

抓取失败后，先查看最新相机画面和夹爪实测状态，再决定是否重抓。若发生运动故障或触发反射保护，先停止任务并检查硬件和控制器故障；完成恢复后，再重启原生后端。运动记录中的加加速度与 FR3 FCI 标称值的对比用于诊断。碰撞阈值默认采用 Franky 设置，也可在硬件配置中显式指定。

停止运行
------------

在终端按 Ctrl+C 请求结束 RPent；紧急情况下使用硬件急停按钮。确认机械臂与夹爪状态后，再按控制器的停机流程关闭服务。
