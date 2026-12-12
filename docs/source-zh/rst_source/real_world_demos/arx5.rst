ARX5
====

用右臂抓起棕色小熊，保持腕姿不变，竖直抬高 5 cm。先用头部相机定位小熊的白色腹部，闭爪后再看右腕画面，确认两指夹住了躯干。

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item::
      :columns: 12 12 7 7

      .. figure:: ../../../_static/arx5-pick-head.png
         :alt: 右臂悬在桌面右侧的小熊上方，遮住了部分躯干
         :width: 100%

         头部相机 · 右臂移到小熊上方

   .. grid-item::
      :columns: 12 12 5 5

      .. figure:: ../../../_static/arx5-pick-wrist.png
         :alt: 右爪张开，能看到小熊的粉色蝴蝶结和白色腹部
         :width: 100%

         右腕相机 · 下探前检查两指与躯干的位置

端云部署
--------

默认在机器人主机上运行 RPent Lento 规划器、双臂控制服务和三路相机采集。云端 GPU 服务器通过 RUAInfer 提供 Qwen 规划和 Molmo 定位服务。两台主机之间的通信可参考\ `RLark 跨集群网络配置 <https://rlark.readthedocs.io/zh-cn/latest/quickstart/>`_。

按\ :doc:`ARX5 双臂配置指南 <../real_world_robots/arx5>`\ 完成\ :ref:`三台相机的标定 <arx5-camera-calibration>`，启动两个只读服务。在机器人主机上另开一个终端，运行以下命令。

.. code-block:: bash

   cd ~/RPent
   source .venv-arx5/bin/activate

.. dropdown:: 可选：从独立的规划器主机连接工作站

   如果规划器单独部署在另一台 Linux x86_64 主机上，请先按双臂配置指南的安装步骤安装相同版本的 RPent。机械臂服务只监听机器人主机的回环地址。在规划器主机的 RPent 目录下，替换 SSH 用户名和主机名，复制标定文件并转发两个端口。

   .. code-block:: bash

      export ROBOT_HOST="<user>@<robot-host>"
      scp "$ROBOT_HOST:RPent/station.yaml" station.yaml

   保持 SSH 转发运行。在规划器主机另开一个终端，进入 ``~/RPent`` 并激活 ``.venv-arx5``，再继续下文的检查。

   .. code-block:: bash

      ssh -N -o ExitOnForwardFailure=yes \
        -L 127.0.0.1:55283:127.0.0.1:55283 \
        -L 127.0.0.1:59295:127.0.0.1:59295 "$ROBOT_HOST"

检查推理服务
------------

选用支持 OpenAI Chat Completions 工具调用的 Qwen 视觉模型。Molmo Role RPC 需支持 ``grounder.ground`` 表面点定位。将规划器可访问的 Molmo 地址填入 ``station.yaml`` 的 ``molmo_endpoint``，模板默认为 ``http://127.0.0.1:33683``。

按\ :ref:`PyRUA 沙箱说明 <pyrua-sandbox>`\ 安装并检查沙箱。将示例中的 Qwen 地址和模型 ID 替换为实际值。如果服务需要密钥，取消密钥设置行的注释并填入实际值。将 ``--grounder-url`` 改为 ``station.yaml`` 中的 ``molmo_endpoint``。如果模型服务监听在其他主机的回环地址，先把端口转发至规划器主机。

.. code-block:: bash

   export BASE_URL="http://<qwen-host>:<port>/v1"
   export MODEL_ID="<qwen-model-id>"
   # export OPENAI_API_KEY="<api-key>"
   rpent check-inference --roles planner grounder --planner-url "$BASE_URL" \
     --planner-model "$MODEL_ID" --planner-api-key "${OPENAI_API_KEY:-}" \
     --grounder-url http://127.0.0.1:33683

两个角色都显示 ``[OK]`` 表示服务可达。下文的定位和抬升任务会实际调用模型。

只读定位
--------

把棕色小熊放在右臂可达范围内，白色腹部朝上。在规划器主机上运行以下命令，定位粉色蝴蝶结下方的白色腹部中心。

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera head --query 'center of the white belly of the brown teddy bear just below the pink bow'

成功后返回的 JSON 含 ``"found": true``、``observation_id``、桌面坐标系下以米为单位的 ``xyz``，以及提供深度的 ``depth_camera``。若退出码非零，先检查目标是否可见、深度是否有效以及标定是否正确。

将 ``xyz`` 与该点在桌面坐标系下的实测位置对照。如果腕部相机也能看到这个点，可用 ``--camera left_wrist`` 或 ``--camera right_wrist`` 复测。先看 ``depth_camera``，两次定位都可能使用头部深度。此时即使坐标一致，也无法单独验证腕部标定。

空爪测试：右臂上移 3 cm
-----------------------

在机器人主机上，托稳右臂并停止右臂只读服务。等服务退出后，在同一终端用原来的 CAN 接口和机械臂型号启动运动服务。X5-2025 须加上 ``--arm-type 2``。左臂服务保持只读。

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml --enable-motion

清空右夹爪上方和连杆运动路径。在规划器主机的交互终端运行抬升命令，远程登录可用 ``ssh -t``。每次运行使用新的输出目录。ARX5 不支持 ``--tui`` 或 ``--dashboard``。

空爪抬升和抓取都采用同步模式。两条命令都用 ``--no-async-observer`` 关闭异步观察器，规划器根据上一轮的动作回执和新画面决定下一步。

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --planner-api-key "${OPENAI_API_KEY:-}" \
     --task-language 'Record both TCP positions. Use move_delta once on the right arm with dxyz=[0,0,0.03] in table coordinates and fixed orientation. End the cell. Next turn, report final minus initial right TCP Z and check that the left TCP stayed still. Finish without another move.' \
     --output-dir runs/arx5-lift

确认右夹爪上移约 3 cm，左臂保持静止，再开始抓取。

.. dropdown:: 核对抬升回执和三路图像

   用 ``runs/arx5-lift/`` 中的回执和图像核验本次抬升。

   #. 打开 ``code_policy/calls.jsonl``，确认右臂只调用了一次 ``move_delta``，且 ``dxyz`` 为 ``[0, 0, 0.03]``。查看动作回执 ``result.tool_result``，其中的 ``goal_reached`` 应为真。夹爪中心和 J6 的位置误差（``tcp_error_mm`` 和 ``j6_error_mm``）均应不超过 5 mm，姿态误差 ``orientation_error_deg`` 应不超过 3°。
   #. 核对动作后的 ``result.state.observation_id`` 与下一轮 ``stateless/turn_*.json`` 中三项 ``images[].observation_id`` 是否一致。根据桌面坐标 ``tcp_xyz`` 计算右夹爪终点与起点的 Z 坐标差，结果应约为 0.03 m。确认左夹爪的位置保持不变。
   #. 按 ``result.step`` 在 ``head.png/``、``left_wrist.png/`` 和 ``right_wrist.png/`` 中找到同一步的图片。规划器调用 ``finish`` 后结束运行，操作员对照图片和现场验收。
   #. 回执或图片缺失时，先用 ``run.log`` 排查控制器或观测错误，再决定下一步操作。

.. dropdown:: 移动指令和单位

   在桌面坐标系下，``move_pose`` 指定夹爪中心的位置，``move_delta`` 指定位移，``move_path`` 指定一系列夹爪中心路点，单位都是米。需要旋转时，``move_pose`` 可传入单位四元数 ``quaternion_xyzw``，``move_delta`` 可传入桌面坐标系下的旋转向量 ``rotation_vector_world``，单位为弧度。两者省略姿态参数时均保持实测腕姿。``move_path`` 全程保持腕姿。默认最小平移量为 2 mm。

运行抓取任务
------------

清空接近和抬升路径，安排现场操作员守在急停装置旁。

在规划器终端中设置任务提示词。可以根据实际场景替换目标描述。

.. code-block:: bash

   TASK="Keep the right wrist orientation fixed throughout the task. Locate the \
   brown teddy bear, grasp it with the right arm, then lift it vertically by \
   5 cm. Stop and hold it in place once the lift is complete."

运行下方命令会让右臂执行抓取任务。每次运行请使用新的输出目录。

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml \
     --planner stateless --stateless-backend api --stateless-tool-choice python \
     --no-async-observer \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --planner-api-key "${OPENAI_API_KEY:-}" \
     --task-language "$TASK" --output-dir runs/arx5-pick

确认抓取结果
------------

在 ``runs/arx5-pick/code_policy/calls.jsonl`` 中对比抬升前后右夹爪的桌面坐标 ``tcp_xyz``，Z 坐标应增加约 0.05 m。再查看同一步的 ``head.png/`` 和 ``right_wrist.png/`` 图像，确认小熊随夹爪升起，离开桌面后仍夹在两指之间。

张爪或复位前，先托住小熊。

停止与恢复
----------

* 要取消任务，在规划器主机的终端按 Ctrl+C。若动作正在执行，控制器会请求保持当前位置并检查反馈。
* 需要立即停机时，使用硬件急停。
* 出现 ``execution_unknown`` 或 ``operator_stop_unconfirmed`` 时，先托稳机械臂，在机器人主机上核对实际姿态和 CAN 反馈，再重启受影响的控制器。
* 动作后的观测失败时，先核对上一次动作回执，检查 SSH 转发和相机数据，再决定是否继续运动。

夹取任务中的 ``stationary_contact`` 表示夹爪在完全闭合前停止收拢，仍需从相机画面确认物体是否夹稳。

取下小熊、清空两臂回程路径后，在机器人主机上按\ :ref:`双臂复位 <arx5-reset>`\ 的步骤预检并复位。
