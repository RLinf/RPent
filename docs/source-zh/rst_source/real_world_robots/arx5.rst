ARX5 双臂
=========

使用 RPent 原生规划器运行 ARX5 桌面任务。规划器读取头部和双腕的 RGB-D 图像，用 Molmo 定位目标，每次向一只臂发送动作。动作结束后，用实测回执和新画面继续规划。

安装与台架配置
--------------

双臂与三台 RealSense 相机接到同一台 Linux SocketCAN 主机。边缘主机需要 Python 3.10–3.12、官方 RLinf（版本 ``534de60e5086563db5ffd2b1eecc30d0897bb238``），以及版本为 ``6768e886935c7a8a368e4dc29adfe10a8b7ca473`` 的 ARX5 SDK。确认运行环境能导入 ``rlinf`` 和 ``bimanual``。

从 RPent 仓库根目录安装组件并复制配置模板：

.. code-block:: bash

   ./rpent-install.sh install robot-arx5 --venv .venv-arx5
   source .venv-arx5/bin/activate
   cp robots/arx5/config/example.yaml station.yaml

在边缘主机上，将以下路径换为官方 RLinf 源码目录和包含 ``bimanual`` 的 SDK 目录。控制服务使用的 Python 环境需已装好两者的依赖，在同一环境检查接口：

.. code-block:: bash

   export PYTHONPATH="/path/to/RLinf:/path/to/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'import bimanual; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera'

启动服务前，按实际台架填写配置：

.. list-table::
   :header-rows: 1

   * - 配置项
     - 填写内容
   * - ``arms``
     - 左右臂各自的 RPC 地址，以及从该臂基座变换到桌面坐标系的 4×4 刚体矩阵。需要复位时，在 ``home_joints_rad`` 填写每只臂的六个实测关节角，单位为弧度。
   * - ``cameras``
     - 各相机的序列号和 RGB 分辨率。头部的 ``parent_from_camera`` 从相机光学系变换到桌面系，腕部则从相机光学系变换到对应的 J6 坐标系。
   * - ``j6_to_tcp_m``
     - 在 J6 坐标系中，从 J6 原点指向实际夹爪中心的向量，单位为米。模板值为沿局部 +X 方向 0.12 m。
   * - ``molmo_endpoint``
     - 兼容 RPent 的 Molmo 定位服务地址。

启动服务
--------

以下示例用左臂 ``can1``、右臂 ``can3``，端口分别是 55283 和 59295。先核对实际接线，再在边缘主机的两个终端中分别启动。每个终端都需要激活环境。

.. warning::

   启动控制服务会初始化 SDK 连接。先清空运动区域，并按台架的上电流程准备好双臂。启用动作后，现场人员应能随时操作硬件急停。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --station-config station.yaml --lock-dir "$HOME" --enable-motion --enable-joint-home

占用同一组 CAN 接口的进程应使用同一个锁目录。需要只读运行时，启动两路服务时都省略两个启用参数。此时仍会初始化 SDK。两路 RPC 都监听回环地址。可在边缘主机上运行 规划器，也可把连接转发到现场服务。

右臂服务在一次观测中返回三路 RGB-D 和双臂位姿，每只臂从自己的 SDK 连接读取反馈。每轮先刷新双臂状态，再读取三台相机。彩色和深度流都使用配置中的 ``size``，示例中头部为 1280×720，驱动将深度像素对齐到彩色图。原生采集按主机收帧时间判断新鲜度，不逐帧匹配曝光和关节反馈。动作后只接受驱动在动作回执之后收到的帧。旧配置可以保留 ``depth_size``，原生采集以 ``size`` 为准。沿用已有快照服务时，省略 ``--station-config``，在 规划器 配置中填写 ``snapshot_url``；需要认证时填写 ``snapshot_token_file``。

在规划器主机上验证定位
----------------------

规划器所在的 Python 环境也要安装 ``robot-arx5``，相机畸变校正会在这台主机上调用 ``pyrealsense2``。启动双臂服务和 Molmo 后，将查询描述换成所选相机画面中的一个可见点，再从仓库根目录运行只读检查：

.. code-block:: bash

   python -m tests.e2e_tests.arx5.ground --config station.yaml \
     --camera right_wrist --query 'center of the orange toy'

脚本只取一组观测。定位成功后输出 ``found: true``、目标点的桌面坐标 ``xyz`` （米），以及实际提供深度的相机 ``depth_camera``。找不到目标点或服务出错时，脚本以非零状态退出。

离线回归测试使用模拟硬件和回环 RPC。在装有 ARX5 组件和 pytest 的开发环境中运行以下命令。原生 Python worker 用例需要 Linux，且系统路径中能找到 ``nono``。

.. code-block:: bash

   python -m pytest -q -rs tests/unit_tests/robots/arx5

复位预检与执行
--------------

控制服务就绪、复位关节角已填写后，先检查两臂回程：

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both

查看两臂的 J6 和夹爪中心最低高度、关节行程以及预计耗时。预检只读取实测反馈。确认回程路径清空，两只夹爪都可以张开，再执行：

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both --execute

程序会先预检双臂，再依次张爪并复位右臂、左臂。查看输出，确认两臂都完成。

运行任务与查看结果
------------------

使用无状态 Python 规划时，先在规划器主机上配置 :ref:`PyRUA 沙箱 <pyrua-sandbox>` 和 :ref:`Codex 规划器 <planner-codex>`。首次启动用只观察的任务，确认三路画面：

.. code-block:: bash

   rpent --robot arx5 --planner stateless --arx-config station.yaml \
     --task-language 'Observe the three camera views and describe the objects. Do not move either arm.' \
     --output-dir runs/arx5-observe

用 OpenAI 兼容服务测试右臂上抬 3 cm 时，将 ``MODEL_ID`` 和 ``BASE_URL`` 设为实际模型名和服务地址，并按 :ref:`planner-api` 配置凭证。以下命令会在启用运动的服务上驱动真机，先清空右爪上方和连杆的运动路径：

.. code-block:: bash

   rpent --robot arx5 --arx-config station.yaml --planner stateless \
     --stateless-backend api --stateless-tool-choice python \
     --model "openai-chat:$MODEL_ID" --base-url "$BASE_URL" \
     --task-language 'Use move_delta once to raise the right gripper by 3 cm along table +Z. Keep its orientation fixed. Check the new observation and finish.' \
     --output-dir runs/arx5-lift

在 ``code_policy/calls.jsonl`` 中确认右臂的指令位移为 ``[0, 0, 0.03]`` 米，查看夹爪中心实测误差。核对 ``stateless/`` 中下一轮规划收到的观测 ID 与动作后返回的 ID 一致。

``move_pose``、``move_delta`` 和 ``move_path`` 使用桌面坐标系，平移单位为米。绝对姿态使用 ``xyzw`` 单位四元数。省略姿态参数时，沿用实测腕姿。

平移的默认最小距离为 2 mm。绝对位姿和相对平移均采用插值轨迹，执行前检查逆解、关节限位、轨迹偏差和时长。

在输出目录的 ``run.log`` 和任务记录中查看实测回执。各步骤的画面分别保存在 ``head.png/``、``left_wrist.png/`` 和 ``right_wrist.png/`` 目录。``stationary_contact`` 表示夹爪接触后开度稳定。在最终画面或台架上核实任务结果。

停止与故障恢复
--------------

在 RPent 终端按 Ctrl+C 取消任务。正在执行动作的控制器会尝试保持位置并复测反馈。需要立即停机时使用现场硬件急停。收到 ``operator_stop_unconfirmed`` 或 ``execution_unknown`` 时，先检查台架再恢复。

如果回执为 ``controller_not_ready``，检查对应控制器的输出、供电和 CAN 反馈。观测失败时，检查观测 RPC、三路相机和双臂 J6 反馈。若动作后取图失败，先查该条动作的回执和现场位姿，再决定下一步。
