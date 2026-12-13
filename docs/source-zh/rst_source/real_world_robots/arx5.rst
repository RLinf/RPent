ARX5 双臂
=========

将两台 ARX5 机械臂和三台 RealSense RGB-D 相机接入 RPent。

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

.. _arx5-arm-services:

启动机械臂服务
--------------

.. warning::

   启动服务会初始化机械臂，并允许运动和复位。启动前清空双臂工作区，安排现场操作员守在急停装置旁。

在机器人主机上用两个终端分别启动左臂和右臂。每只臂只启动一个服务，两个服务使用相同的锁目录。保持服务运行，后续复位和演示都使用这两个服务。

先在第一个终端启动左臂服务。

.. code-block:: bash

   python -m robots.arx5.env_server --arm left --can-port can1 \
     --port 55283 --lock-dir "$HOME" --enable-motion --enable-joint-home

再在第二个终端启动右臂服务。该服务还负责采集三路 RGB-D 图像和双臂反馈。

.. code-block:: bash

   python -m robots.arx5.env_server --arm right --can-port can3 \
     --port 59295 --lock-dir "$HOME" --station-config station.yaml \
     --enable-motion --enable-joint-home

.. _arx5-reset:

双臂复位
--------

在机器人主机上直接调用控制器，无需规划器。示例中，每侧 J6 的目标位置在各自基座原点前方 5 cm，横向偏移为 0，距桌面 35 cm。夹爪向下倾斜 45°。

确认两臂服务均已就绪。首次复位前，在机器人主机的第三个终端进入 ``~/RPent``，激活 ``.venv-arx5`` 并按上文设置 ``PYTHONPATH``。先预检双臂，预检不会张爪或移动机械臂。

``--tabletop`` 依次指定前伸量、横向偏移、J6 离桌高度（前三项单位为米）和夹爪下倾角（度）。每只臂以自身基座原点在桌面上的投影为起点，以基座 +X 在桌面上的投影为前方。两臂分别使用各自的 ``table_from_base`` 求解关节角。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45

核对两臂预检结果中的 J6 和夹爪中心最低高度、关节行程和预计耗时。

.. warning::

   预检不检查双臂互碰或周围障碍物。执行前确认两爪为空、两臂回程无阻挡，人员已撤出运动范围，操作员守在急停旁。

结束当前任务后，运行以下命令。只要两臂服务保持就绪，**以后每次复位都只需运行这一条命令**。

.. code-block:: bash

   python -m robots.arx5.reset --config station.yaml --arm both \
     --tabletop 0.05 0 0.35 45 --execute

每次执行都会自动预检双臂。两臂均通过后，先张开右爪并让右臂回位，再张开左爪并让左臂回位。确认终端依次输出 ``right reset complete`` 和 ``left reset complete``。如果中途停止，先检查两臂的实际位置。

只复位一侧时，把 ``both`` 换成 ``left`` 或 ``right``。如需回到记录的关节角，在预检和执行命令中都省略 ``--tabletop`` 及其四个参数，控制器会使用 ``home_joints_rad``。

抓取示例见\ :doc:`ARX5 <../real_world_demos/arx5>`。
