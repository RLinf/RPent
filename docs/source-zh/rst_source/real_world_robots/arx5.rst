ARX5 双臂
=========

将两台 ARX5 机械臂和三台 RealSense RGB-D 相机接入 RPent。两臂服务默认只读。

.. figure:: ../../../_static/arx5-dual-arm.jpg
   :alt: 两台 ARX5 机械臂并排安装在桌边，夹爪朝向工作区
   :figclass: rpent-robot-figure
   :align: center

   ARX5 双臂工作站实拍。

安装
----

在 Ubuntu 24.04 x86_64 主机上准备 Git 和 uv。左右臂各接一个 SocketCAN 适配器，头部和左右腕各接一台相机。以下 SDK 版本需要 CPython 3.12。每次打开新终端，先进入 ``~/RPent`` 并激活 ``.venv-arx5``。

.. code-block:: bash

   cd "$HOME"
   git clone --depth 1 --branch dev/rpent-lento https://github.com/RLinf/RPent.git
   cd RPent
   ./rpent-install.sh install robot-arx5 --python 3.12 --venv .venv-arx5
   source .venv-arx5/bin/activate

准备机器人主机
--------------

在 RPent 目录下安装驱动依赖。RLinf 导入相机驱动时会加载调度模块，因此还需要 Ray 和 PyTorch。这里用 CPU 版 PyTorch，无需启动 Ray 集群。

.. code-block:: bash

   git clone https://github.com/RLinf/RLinf.git "$HOME/RLinf"
   git -C "$HOME/RLinf" checkout --detach 534de60e5086563db5ffd2b1eecc30d0897bb238
   git clone https://github.com/ARXroboticsX/ARX5_beta.git "$HOME/ARX5_beta"
   git -C "$HOME/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
   uv pip install -r "$HOME/RLinf/requirements/embodied/envs/arx5.txt"
   uv pip install --torch-backend cpu 'ray>=2.47' 'torch>=2.5'
   uv pip check

在机器人主机的每个服务终端设置模块搜索路径，检查驱动能否导入。以下检查不会打开设备。

.. code-block:: bash

   export PYTHONPATH="$HOME/RLinf:$HOME/ARX5_beta${PYTHONPATH:+:$PYTHONPATH}"
   python -c 'from bimanual import SingleArm; from rlinf.robotics.parts.arms.arx5 import ARX5Arm; from rlinf.robotics.parts.cameras import RealSenseCamera; import pyrealsense2'

按 `厂商 CAN 配置说明 <https://github.com/ARXroboticsX/ARX5_beta/blob/6768e886935c7a8a368e4dc29adfe10a8b7ca473/readme-CN.md>`_ 分别配置并启动两个接口。下文左臂用 ``can1``，右臂用 ``can3``，默认型号为 X5-2023。X5-2025 需在对应服务命令中加上 ``--arm-type 2``。检查接口和相机序列号后复制标定模板。

.. code-block:: bash

   ip -brief link show can1
   ip -brief link show can3
   python -c 'import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])'
   cp robots/arx5/config/example.yaml station.yaml

填写工作站配置
--------------

将实测标定值填入 ``station.yaml``。平移量用米，桌面坐标系的 +Z 应指向上方。

* **双臂**：``endpoint`` 填各自的本地服务地址。``table_from_base`` 填该臂从基座坐标系到桌面坐标系的 4×4 刚体变换矩阵。按关节角复位时，在各自的 ``home_joints_rad`` 中填入实测的六个关节角（弧度）。按桌面位姿复位时可留空。
* **相机**：逐台核对安装位置和序列号，给 ``serial`` 的值加上引号。``size`` 要选彩色和深度流都支持的分辨率。模板中头部为 1280×720，两腕为 640×480。
* **夹爪**：``j6_to_tcp_m`` 填从 J6 到夹爪中心的实测向量，用 J6 坐标表示。模板值沿局部 +X 方向 0.12 m。

.. _arx5-camera-calibration:

标定三台相机
------------

安装好相机后，按自己的工作站布局分别标定头部、左腕和右腕相机的外参。RPent 从 RealSense 彩色图像流读取内参。请将各相机从彩色光学坐标系到下表目标坐标系的变换填入 ``station.yaml`` 中对应的 ``parent_from_camera``。

.. list-table::
   :header-rows: 1
   :widths: 22 32 46

   * - 相机
     - 目标坐标系
     - 标定方法
   * - ``head``
     - 桌面坐标系
     - 测量标定板在桌面上的位姿，用固定的头部相机观测标定板。
   * - ``left_wrist``
     - 左臂 J6 坐标系
     - 用左腕图像和对应时刻的左臂 J6 位姿做手眼标定。
   * - ``right_wrist``
     - 右臂 J6 坐标系
     - 用右腕图像和对应时刻的右臂 J6 位姿单独做手眼标定。

标定每台腕部相机时，固定标定板，从多个腕部姿态采集图像，并逐帧记录同侧 J6 位姿。相机安装位置变动后，需要重新标定该相机。抓取前，用未参与标定的标定板角点复核定位结果。

矩阵 ``A_from_B`` 将 B 坐标系中的点变换到 A 坐标系。把 3×3 旋转矩阵放在左上角，平移量以米为单位填在最后一列，最后一行填 ``[0, 0, 0, 1]``。如果标定工具输出的变换方向相反，先求逆。

连接硬件前，运行以下命令检查配置结构、相机序列号和刚体变换矩阵。

.. code-block:: bash

   python -c 'from pathlib import Path; from robots.arx5.observation import ArxConfig; ArxConfig.load(Path("station.yaml")); print("OK")'

启动机械臂服务
--------------

.. warning::

   即使只读，打开 SDK 也会初始化机械臂。启动服务或执行动作前先清空工作区，并安排现场操作员守在急停装置旁。

先启动左臂服务，再在机器人主机的另一个终端启动右臂服务。同一台主机上访问这些 CAN 接口的所有 RPent 服务都要使用相同的锁目录。右臂服务负责三台相机，将对齐的 RGB-D 图像和双臂反馈合为一次观测。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME"

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml

.. _arx5-smoke-test:

运行 RPent 冒烟测试
-------------------

保持两个服务只读。在第三个终端进入 ``~/RPent``，激活 ``.venv-arx5``。

.. dropdown:: 先检查三路 RGB-D 和双臂位姿（无需模型）

   .. code-block:: bash

      python - <<'PY'
      from contextlib import closing
      from pathlib import Path
      from robots.arx5.env_client import Arx5EnvClient
      from robots.arx5.observation import ArxConfig, SnapshotClient

      config = ArxConfig.load(Path("station.yaml"))
      with closing(Arx5EnvClient("right", config.arms["right"])) as right:
          obs = SnapshotClient(config, right).capture()
      print(obs.observation_id)
      for name, frame in obs.frames.items():
          print(name, frame.rgb.shape, frame.depth_m.shape)
      for side, state in obs.j6.items():
          print(side, state["tcp_xyz_m"])
      PY

   终端应输出一个观测 ID、三台相机的彩色图和深度图尺寸，以及左右臂各自的 J6 位置（SDK 零位坐标系，单位为米）。右臂服务汇总双臂反馈和三路图像，所以只需向它请求一次。

按\ :ref:`API 规划器配置 <planner-api>`\ 设置支持图像和工具调用的 OpenAI Chat Completions 服务。用实际值替换以下变量。该测试会把三路图像和双臂位姿发给所选模型，请在交互式终端中运行。

.. code-block:: bash

   export OPENAI_BASE_URL="http://<model-host>:<port>/v1"
   export OPENAI_API_KEY="<api-key>"
   export MODEL_ID="<model-id>"
   rpent --robot arx5 --arx-config station.yaml \
     --planner api --policy-mode tools --model "openai-chat:$MODEL_ID" \
     --task-language 'Call observe once. Report the camera names and both TCP positions in the table frame. Then call finish. Do not move either arm or operate the grippers.'

检查终端提示的 ``transcript_*.json``。应只调用 ``observe`` 和 ``finish``，并在 ``observe`` 回执中看到三路图像信息及双臂在桌面坐标系下的 ``tcp_xyz``。只读模式下两臂的 ``controller_ready`` 均为 ``false``。

.. dropdown:: 可选：用 RPent 控制右臂上移 3 cm

   此步骤会让真机运动。确认夹爪为空、上方和连杆路径已清空，操作员守在急停旁。托稳右臂，正常停止右臂服务。确认退出后，在原启动命令末尾加上 ``--enable-motion``，重新启动右臂服务。左臂保持只读。

   在刚才运行 RPent 的终端中执行以下命令。规划器根据提示词选择动作，现场操作员需监督执行。

   .. code-block:: bash

      rpent --robot arx5 --arx-config station.yaml \
        --planner api --policy-mode tools --model "openai-chat:$MODEL_ID" \
        --task-language 'Observe both arms. Call move_delta once with arm="right" and dxyz=[0,0,0.03]. Keep the wrist fixed. Report the measured change in right TCP Z, then finish. Do not retry or issue any other action.'

   核对记录中只有一次右臂 ``move_delta``，回执中的 ``goal_reached`` 为真。对比动作前后的 ``tcp_xyz``，右臂 Z 坐标应增加约 0.03 m，左臂应保持静止。若回执缺失或结果异常，先检查现场和控制器状态，不要重复下发。

.. _arx5-reset:

双臂复位
--------

在机器人主机上直接调用控制器，无需规划器。示例中，每侧 J6 的目标位置在各自基座原点前方 5 cm，横向偏移为 0，距桌面 35 cm。夹爪向下倾斜 45°。

停止任务，托稳双臂，正常关闭原服务。确认服务已退出，再在两个终端分别启动左臂和右臂。沿用原来的 CAN 接口、型号和锁目录。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml \
     --enable-motion --enable-joint-home

在第三个终端设置上文的 ``PYTHONPATH``，先预检双臂。此命令不会张爪或移动机械臂。

``--tabletop`` 依次指定前伸量、横向偏移、J6 离桌高度（前三项单位为米）和夹爪下倾角（度）。每只臂以自身基座原点在桌面上的投影为起点，以基座 +X 在桌面上的投影为前方。两臂分别使用各自的 ``table_from_base`` 求解关节角。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

核对两臂预检结果中的 J6 和夹爪中心最低高度、关节行程和预计耗时。

.. warning::

   预检不检查双臂互碰或周围障碍物。执行前确认两爪为空、两臂回程无阻挡，人员已撤出运动范围，操作员守在急停旁。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

控制器重新预检两臂，全部通过后先张开右爪并让右臂回位，再张开左爪并让左臂回位。确认终端依次输出 ``right reset complete`` 和 ``left reset complete``。如果中途停止，先检查两臂的实际位置。

只复位一侧时，把 ``both`` 换成 ``left`` 或 ``right``。如需回到记录的关节角，在预检和执行命令中都省略 ``--tabletop`` 及其四个参数，控制器会使用 ``home_joints_rad``。

抓取示例见\ :doc:`ARX5 <../real_world_demos/arx5>`。
